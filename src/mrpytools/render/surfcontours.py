"""Surface contours on volume slices: refreshMLRDisplay.m's displaySurfaceOnVolume (:1013-1088) and
computeIntersection (:1093-1217), without drawing.

    from mrpytools.render.surfcontours import compute_intersection, surface_contours
    contours = compute_intersection(tris, vertices, slice, sliceIndex, rotate, sliceDims)
    lines = surface_contours(v, baseNum, slice, sliceIndex, rotate, sliceDims)   # [(xy, rgb)]

When a volume base is displayed, MATLAB draws over its slice the intersection of every surface
base whose ``baseMultiDisplayContours`` is set (the mlrAnatomy plugin's "Multiple base display"
panel sets it) with the slice: the WM/GM boundary (the surface's ``innerCoords``) in [.9 .4 .9]
and the GM/CSF boundary (``outerCoords``) in [.4 .7 .9]. The surface's coordinates are taken
into the displayed base's voxel frame with ``base2base``; every triangle with a vertex inside the
image (in-plane) and vertices on both sides of the slice (``> slice`` is above) contributes the
segment between its two crossing edges, intersected linearly; the segments are then chained into
polylines where they share an end point exactly.

Coordinates are MATLAB's axes coordinates of the slice image (what ``line(c(:,1), c(:,2))`` draws
over ``image(img)``): x = image column, y = image row, pixel centres at integers -- the
convention of the ROI lines of render/rois.py.

Exactness: the intersection arithmetic is MATLAB's, operation for operation, in MATLAB's order,
and the chaining reproduces MATLAB's ``ismember(...,'rows')`` on exact doubles (the first match
among the remaining first intersections, else among the second ones). The two triangles that
share an edge compute its intersection from opposite ends when they lie on opposite sides of it,
and the two results need not be the same double: MATLAB's contours break there into separate
cells -- and so do these, wherever the vertex coordinates are the same doubles as MATLAB's.

MATLAB caches each surface's contours in the base cache (``viewGet(v,'baseCache',...,iBase)``);
:func:`surface_slice` memoises them (core/memo.py) on the surface's coordinate arrays, the
displayed base, the slice, its orientation and rotation, the image size and ``base2base``, so a
redraw does not intersect the surface again (8-13 ms a slice for both boundaries of the example
session's 281k-triangle hemisphere, 0.2 ms from the memo).
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..core import memo
from ..io.matfile import MatStruct, is_empty

__all__ = ["compute_intersection", "intersection_segments", "chain_segments", "surface_slice",
           "surface_contours", "SURFACE_CONTOUR_COLORS", "NUMBER_DIFFERENT_COLORS",
           "CONTOUR_LINE_WIDTH", "WARN_ROTATION", "WARN_NO_BASE2MAG"]

#: displaySurfaceOnVolume's ``colors`` (refreshMLRDisplay.m:1015-1020): rows 1, 3, 5 the inner
#: (WM/GM) and rows 2, 4, 6 the outer (GM/CSF) boundary of the first, second and third surface
SURFACE_CONTOUR_COLORS = np.array([[.9, .4, .9], [.4, .7, .9], [.9, .4, .4],
                                   [.4, .9, .7], [.9, .9, .4], [.6, .4, .9]])
#: ``numberDifferentColors`` (:1023): how many surfaces get colours of their own -- MATLAB's 1, so
#: every surface is drawn in the first pair
NUMBER_DIFFERENT_COLORS = 1
#: the contours are drawn with ``line``'s default LineWidth (points): MATLAB passes none
CONTOUR_LINE_WIDTH = 0.5

#: the two mrWarnDlg messages of displaySurfaceOnVolume (:1029, :1032)
WARN_ROTATION = ("(refreshMLRDisplay) Surface contours not displayed for rotations that are not "
                 "0 or multiples of 90")
WARN_NO_BASE2MAG = ("(refreshMLRDisplay) Cannot display surface contours because the base "
                    "coordinate system is not defined")

_SWAP_XY = np.array([[0.0, 1.0], [1.0, 0.0]])          # MATLAB's [0 1;1 0]


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _mod(x, y) -> float:
    """MATLAB ``mod(x, y)`` for a positive divisor: in [0, y) (Python's float % is exact here)."""
    return float(x) % float(y)


def _flag(x) -> bool:
    """MATLAB ``if x``: true when x is non-empty and all of it non-zero."""
    if is_empty(x):
        return False
    return bool(np.all(np.asarray(x) != 0))


def _num(x, default=None):
    if is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


# ----------------------------------------------------------------------------------------------
# computeIntersection
# ----------------------------------------------------------------------------------------------
def _triangle_index(triangles) -> np.ndarray:
    """MATLAB's 1-based ``triangles`` (m x 3, as stored in coordMap.tris) as 0-based indices."""
    t = np.asarray(triangles)
    if t.size == 0:
        return np.zeros((0, 3), dtype=np.intp)
    return t.reshape(-1, 3).astype(np.intp) - 1


def intersection_segments(triangles, vertices, current_slice, slice_index, rotate, slice_dims,
                          *, _index=None):
    """computeIntersection (refreshMLRDisplay.m:1093-1181) before its chaining: MATLAB's
    ``firstIntersection`` and ``secondIntersection`` -- for each triangle that crosses the slice,
    in the order of ``triangles``, the intersections of its two crossing edges with the slice
    plane, in the slice image's axes coordinates with the rotation applied: two n x 2 arrays
    (n x 3 for a rotation that is not a multiple of 90 degrees, MATLAB's untested ``otherwise``
    branch, whose third column is the homogeneous 1).

    ``triangles``: m x 3, 1-based (coordMap.tris); ``vertices``: n x 3 (or n x 4 homogeneous)
    voxel coordinates in the displayed base; ``current_slice``: the slice number along
    ``slice_index`` (1, 2, 3); ``slice_dims``: the size of the (rotated) slice image, [rows cols].
    """
    si = int(slice_index)
    # axes2D = fliplr(setdiff([1 2 3],sliceIndex)) (:1094): the image's x (column) is the
    # higher-numbered of the two in-plane dimensions, y (row) the lower
    ax_x, ax_y = [a - 1 for a in (1, 2, 3) if a != si][::-1]
    sd = np.ravel(np.asarray(slice_dims, dtype=float))[:2]
    r = _mod(rotate, 360)
    if r in (0.0, 180.0):                    # case {-180,0,180} (:1096; mod is never negative)
        sd = sd[::-1]
    sd0, sd1 = float(sd[0]), float(sd[1])
    cs = float(current_slice)
    V = np.asarray(vertices, dtype=float)
    idx = _triangle_index(triangles) if _index is None else _index

    # The two tests of :1104-1113 are per vertex: evaluated once per vertex here, then gathered
    # per triangle -- the triangles kept, and their order, are MATLAB's (both tests filter the
    # rows of triangles; MATLAB applies the in-plane test first, the result is the same).
    z = V[:, si - 1]
    above_v = z > cs                                      # isAboveCurrentSlice (:1110)
    cx, cy = V[:, ax_x], V[:, ax_y]
    within_v = (cx > 0.5) & (cx < sd0 + 0.5) & (cy > 0.5) & (cy < sd1 + 0.5)    # isWithinSlice
    above = above_v[idx]
    n_above = np.count_nonzero(above, axis=1)
    keep = np.flatnonzero((n_above > 0) & (n_above < 3))  # any(above,2) & ~all(above,2) (:1113)
    keep = keep[np.any(within_v[idx[keep]], axis=1)]
    t = idx[keep]
    a = above[keep]
    # the vertex alone on its side of the slice (:1118-1120), and the other two in triangle order
    lone = np.column_stack([(a[:, 0] != a[:, 1]) & (a[:, 0] != a[:, 2]),
                            (a[:, 1] != a[:, 0]) & (a[:, 1] != a[:, 2]),
                            (a[:, 2] != a[:, 0]) & (a[:, 2] != a[:, 1])])
    pair = t[~lone].reshape(-1, 2)          # reshape(triangles(~loneVertices),2,n)' (:1122)
    lv = t[lone]                            # triangles(loneVertices) (:1123)
    p1, p2 = pair[:, 0], pair[:, 1]
    zl = V[lv, si - 1]
    xl, yl = V[lv, ax_x], V[lv, ax_y]
    with np.errstate(divide="ignore", invalid="ignore"):
        # MATLAB's expressions term for term (:1126-1132)
        aa = (cs - zl) / (V[p1, si - 1] - zl)
        first = np.column_stack([xl + aa * (V[p1, ax_x] - xl), yl + aa * (V[p1, ax_y] - yl)])
        bb = (cs - zl) / (V[p2, si - 1] - zl)
        second = np.column_stack([xl + bb * (V[p2, ax_x] - xl), yl + bb * (V[p2, ax_y] - yl)])

    # the rotation of the 2-D coordinates (:1135-1181)
    if r == 0.0:
        pass
    elif r == 90.0:                                       # case {90,-270}: flip x, swap x and y
        first[:, 0] = sd0 + 1 - first[:, 0]
        second[:, 0] = sd0 + 1 - second[:, 0]
        first = first @ _SWAP_XY                          # firstIntersection * [0 1;1 0]
        second = second @ _SWAP_XY
    elif r == 180.0:                                      # case {180,-180}: flip x and y
        first[:, 0] = sd0 + 1 - first[:, 0]
        first[:, 1] = sd1 + 1 - first[:, 1]
        second[:, 0] = sd0 + 1 - second[:, 0]
        second[:, 1] = sd1 + 1 - second[:, 1]
    elif r == 270.0:                                      # case {270,-90}: flip y, swap
        first[:, 1] = sd1 + 1 - first[:, 1]
        second[:, 1] = sd1 + 1 - second[:, 1]
        first = first @ _SWAP_XY
        second = second @ _SWAP_XY
    else:
        # MATLAB's 'otherwise' (:1158-1180), "not tested" there and unreachable from
        # displaySurfaceOnVolume (which returns first for such rotations): a rotation about the
        # origin, then a shift by half the image -- kept as written, including the homogeneous
        # third column it leaves in the coordinates
        rad = float(rotate) / 180 * math.pi
        xform = np.eye(3)
        xform[:2, :2] = [[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]]
        first = (xform @ np.column_stack([first, np.ones(len(first))]).T).T
        second = (xform @ np.column_stack([second, np.ones(len(second))]).T).T
        first[:, 0] = sd0 / 2 + first[:, 0]
        first[:, 1] = sd1 / 2 + first[:, 1]
        second[:, 0] = sd0 / 2 + second[:, 0]
        second[:, 1] = sd1 / 2 + second[:, 1]
    return first, second


def _point_index(rows) -> dict:
    """{exact point: deque of the row numbers holding it, ascending}. A point with a NaN is left
    out: MATLAB's ismember compares with ==, which never matches NaN (-0 and 0 do match, as
    they do as dict keys)."""
    index = {}
    for i, row in enumerate(rows):
        if any(x != x for x in row):
            continue
        key = tuple(row)
        q = index.get(key)
        if q is None:
            index[key] = deque((i,))
        else:
            q.append(i)
    return index


def _first_unused(index, point, used) -> int:
    """MATLAB's ``[~,k] = ismember(point, rows, 'rows')`` over the rows not yet removed: the
    first (lowest) remaining row equal to ``point``, or -1."""
    q = index.get(tuple(point))
    if q is None:
        return -1
    while q and used[q[0]]:
        q.popleft()
    return q[0] if q else -1


def chain_segments(first, second) -> list:
    """The chaining of computeIntersection (refreshMLRDisplay.m:1183-1217): segments
    ``first[i] -> second[i]`` joined into polylines where an end point is exactly the start or
    end of a remaining segment. A contour starts with the first remaining segment; the next one
    is the first remaining segment whose first intersection equals the contour's last point (its
    second intersection is appended), else the first whose second intersection does (its first
    is appended) -- MATLAB's ``ismember(...,'rows')`` on exact doubles, segments removed as they
    are used. A list of k x 2 arrays (MATLAB's ``contours`` cell; ``[]`` -- no segment -- is the
    empty list). Linear in the number of segments (a dict of exact points)."""
    F = np.asarray(first, dtype=float)
    S = np.asarray(second, dtype=float)
    n = len(F)
    if n == 0:
        return []
    fl, sl = F.tolist(), S.tolist()
    f_index, s_index = _point_index(fl), _point_index(sl)
    used = bytearray(n)
    contours = []
    start = 0
    while True:
        while start < n and used[start]:
            start += 1
        if start == n:
            break
        used[start] = 1
        pts = [fl[start], sl[start]]
        last = sl[start]
        while True:
            k = _first_unused(f_index, last, used)
            if k >= 0:                     # found in the first intersections: add the second
                last = sl[k]
            else:
                k = _first_unused(s_index, last, used)
                if k < 0:
                    break
                last = fl[k]               # ... and vice versa
            used[k] = 1
            pts.append(last)
        contours.append(np.array(pts, dtype=float))
    return contours


def compute_intersection(triangles, vertices, current_slice, slice_index, rotate,
                         slice_dims) -> list:
    """``contours = computeIntersection(triangles,vertices,currentSlice,sliceIndex,rotate,
    sliceDims)`` (refreshMLRDisplay.m:1093-1217): the intersection of a triangle mesh with the
    slice plane ``current_slice`` along ``slice_index``, as polylines in the slice image's axes
    coordinates (x = column, y = row), rotation ``rotate`` applied. ``triangles`` m x 3, 1-based;
    ``vertices`` n x 3 or n x 4 voxel coordinates in the displayed base; ``slice_dims`` the
    (rotated) image's [rows cols]. Returns MATLAB's cell as a list of k x 2 arrays (k x 3 in
    MATLAB's untested branch for rotations that are not multiples of 90), [] when no triangle
    crosses the slice (:func:`intersection_segments`, :func:`chain_segments`)."""
    first, second = intersection_segments(triangles, vertices, current_slice, slice_index,
                                          rotate, slice_dims)
    return chain_segments(first, second)


# ----------------------------------------------------------------------------------------------
# displaySurfaceOnVolume
# ----------------------------------------------------------------------------------------------
_SURFACE_SLICE_CACHE = memo.register("render.surfcontours.surface_slice", limit=50)
_TRIANGLE_INDEX_CACHE = memo.register("render.surfcontours.triangle_index", limit=4)
_BASE_VERTICES_CACHE = memo.register("render.surfcontours.base_vertices", limit=4)


def _stored_triangle_index(tris) -> np.ndarray:
    """0-based indices of a stored coordMap.tris, memoised on its identity (stored arrays are
    replaced, never modified: core/memo.py)."""
    hit = _TRIANGLE_INDEX_CACHE.get(id(tris))
    if hit is not None and hit[0] is tris:
        return hit[1]
    idx = _triangle_index(tris)
    _TRIANGLE_INDEX_CACHE.put(id(tris), (tris, idx))
    return idx


def _surface_vertices(coords) -> np.ndarray:
    """``permute(coords,[2 4 1 3])`` of a coordMap's 1 x nVtx x 1 x 3 innerCoords/outerCoords:
    nVtx x 3 (refreshMLRDisplay.m:1041-1042)."""
    a = np.asarray(coords, dtype=float)
    a = a.reshape(a.shape + (1,) * (4 - a.ndim))
    return np.transpose(a, (1, 3, 0, 2)).reshape(a.shape[1], a.shape[3] * a.shape[0] * a.shape[2])


def _to_base(base2surf, xyz) -> np.ndarray:
    """``(base2surf\\[xyz ones(n,1)]')'`` (:1045-1046): surface voxel coordinates into the
    displayed base's (n x 4, homogeneous). mldivide of a square matrix is an LU solve, as
    numpy.linalg.solve; a singular matrix gives no coordinates (MATLAB: a warning and Inf/NaN,
    which no slice intersects)."""
    h = np.column_stack([xyz, np.ones(len(xyz))])
    try:
        return np.linalg.solve(np.asarray(base2surf, dtype=float), h.T).T
    except np.linalg.LinAlgError:
        from ..core.mlr import mlr
        mlr.disp("Warning: Matrix is singular to working precision.")
        return np.full(h.shape, np.nan)


def _base_vertices(coords, b2s) -> np.ndarray:
    """:func:`_to_base` of a stored innerCoords/outerCoords, memoised on its identity and the
    matrix: moving through the slices then only intersects (the vertex transform of a 140k-vertex
    surface is half of the work of a slice)."""
    key = (id(coords), b2s.tobytes())
    hit = _BASE_VERTICES_CACHE.get(key)
    if hit is not None and hit[0] is coords:
        return hit[1]
    verts = _to_base(b2s, _surface_vertices(coords))
    _BASE_VERTICES_CACHE.put(key, (coords, verts))
    return verts


def surface_slice(v, base_num, slice_num, slice_index, rotate, slice_dims, surface_base):
    """``surfSlice`` of displaySurfaceOnVolume (refreshMLRDisplay.m:1035-1063) for the surface base
    ``surface_base`` drawn on base ``base_num``: MatStruct(contoursWM, contoursGM), the
    intersections (:func:`compute_intersection`) of its inner (WM/GM) and outer (GM/CSF)
    boundary with the slice. Memoised as MATLAB caches it (its baseCache entry with the surface
    as fifth key): on the surface's innerCoords, outerCoords and tris arrays (by identity), the
    displayed base, slice, sliceIndex, rotate, the image size and base2base -- the result is
    shared, never modify it. None (nothing drawn) where MATLAB fails with an error: a surface
    without innerCoords/outerCoords/tris, or no base2base between the two bases (an empty
    base2mag of the surface); and where MATLAB intersects nothing: a singular sform of the
    surface (viewGet base2base cannot invert its base2mag; MATLAB's inv warns, gives Inf)."""
    base = _vg(v, "baseVolume", surface_base)
    cm = None if base is None else base.get("coordMap")
    # viewGet(view,'baseCoordmap',iBase,0) (:1039) recomputes only the coordMap's coords (at
    # depth 0, unused here); innerCoords, outerCoords and tris are the stored arrays, read here
    # directly (the depth-0 coords would only evict the display's own from their memo)
    if is_empty(cm) or any(k not in cm or is_empty(cm[k])
                           for k in ("innerCoords", "outerCoords", "tris")):
        return None
    try:
        base2surf = _vg(v, "base2base", surface_base)        # (:1044)
    except np.linalg.LinAlgError:
        # viewGet base2base warns and returns Inf for a singular sform, as MATLAB's inv does
        # (core/viewget_base_roi.py, since 2026-11-28; non-finite vertices intersect no slice):
        # kept for a base2base that raises anyway
        from ..core.mlr import mlr
        mlr.disp("Warning: Matrix is singular to working precision.")
        return None
    if is_empty(base2surf):
        return None
    b2s = np.asarray(base2surf, dtype=float)
    inner, outer, tris = cm.innerCoords, cm.outerCoords, cm.tris
    dims = tuple(float(x) for x in np.ravel(np.asarray(slice_dims, dtype=float)))
    key = (id(inner), id(outer), id(tris), int(_num(base_num)), float(_num(slice_num)),
           int(slice_index), float(_num(rotate, 0.0)), dims, b2s.tobytes())
    hit = _SURFACE_SLICE_CACHE.get(key)
    if hit is not None and hit[0] is inner and hit[1] is outer and hit[2] is tris:
        return hit[3]
    idx = _stored_triangle_index(tris)
    res = MatStruct()
    for name, coords in (("contoursWM", inner), ("contoursGM", outer)):
        verts = _base_vertices(coords, b2s)
        first, second = intersection_segments(tris, verts, slice_num, slice_index, rotate,
                                              slice_dims, _index=idx)
        res[name] = chain_segments(first, second)
    _SURFACE_SLICE_CACHE.put(key, (inner, outer, tris, res))
    return res


def surface_contours(v, base_num, slice_num, slice_index, rotate, slice_dims, *,
                     gm_requires_wm=True) -> list:
    """``displaySurfaceOnVolume(view,axis,currentSlice,sliceIndex,rotate,sliceDims,slice,baseNum)``
    (refreshMLRDisplay.m:1013-1088) without drawing: the lines MATLAB draws over the slice
    ``slice_num`` (orientation ``slice_index``, rotation ``rotate``, image size ``slice_dims``)
    of the volume base ``base_num`` -- for every surface base (type 2) whose
    ``baseMultiDisplayContours`` is set, in base order, its WM/GM contours and then its GM/CSF
    contours. Returns ``[(polyline, rgb)]``: k x 2 arrays in the image's axes coordinates
    (x = column, y = row; :func:`compute_intersection`) and an (r, g, b) tuple.

    Colours as MATLAB's: row ``2*rem(cSurf-1,numberDifferentColors)+1`` of
    :data:`SURFACE_CONTOUR_COLORS` for the inner and the next row for the outer boundary --
    with numberDifferentColors 1, [.9 .4 .9] and [.4 .7 .9] for every surface. (MATLAB counts
    cSurf only when the contours are not cached; with one pair of colours that never shows.)

    MATLAB's two mrWarnDlg cases, both before anything of the first contour surface is drawn:
    a rotation that is not a multiple of 90, and a displayed base without base2mag -- a
    warning (``mlr.warn``) and nothing drawn.

    MATLAB quirk (:1073): the GM/CSF contours are drawn only when the WM/GM contours of that
    surface are not empty (the test repeats ``contoursWM``, a typo for ``contoursGM``), so a
    slice that cuts only the outer boundary -- the top of a gyrus -- shows no line. Kept by
    default (the user's bug policy keeps visible quirks); ``gm_requires_wm=False`` draws them
    anyway.
    """
    out = []
    c_surf = 0
    from .multibase import base_fields
    for i_base, b_type, b_contours in base_fields(v, "type", "multiDisplayContours"):
        # viewGet(view,'basetype',iBase)==2 && viewGet(view,'baseMultiDisplayContours',iBase)
        if _num(b_type) != 2 or not _flag(b_contours):
            continue
        from ..core.mlr import mlr
        if _mod(rotate, 90):
            mlr.warn(WARN_ROTATION)
            return out
        if is_empty(_vg(v, "base2mag")):
            mlr.warn(WARN_NO_BASE2MAG)
            return out
        surf_slice = surface_slice(v, base_num, slice_num, slice_index, rotate, slice_dims,
                                   i_base)
        c_surf += 1
        if surf_slice is None:
            continue
        k = 2 * int(math.fmod(c_surf - 1, NUMBER_DIFFERENT_COLORS))
        inner_rgb = tuple(float(c) for c in SURFACE_CONTOUR_COLORS[k])
        outer_rgb = tuple(float(c) for c in SURFACE_CONTOUR_COLORS[k + 1])
        wm, gm = surf_slice.contoursWM, surf_slice.contoursGM
        if wm:
            out.extend((c, inner_rgb) for c in wm)
        if wm or not gm_requires_wm:                     # MATLAB quirk: ~isempty(contoursWM)
            out.extend((c, outer_rgb) for c in gm)
    return out
