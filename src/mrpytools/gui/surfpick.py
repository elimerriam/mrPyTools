"""Picking a surface vertex under the mouse (Qt-free; ``mlrGetMouseCoords`` for surfaces uses
``select3d``: the vertex closest to where the pointer ray hits the surface).

Given the vertices projected to the screen (and a depth per vertex) the front-most triangle that
contains the pointer is found and its vertex nearest to the pointer is returned.
"""

from __future__ import annotations

import numpy as np

__all__ = ["pick_vertex"]


def pick_vertex(screen_xy, tris, point, depth=None, front_is_min=True):
    """``screen_xy`` (N, 2) projected vertices, ``tris`` (F, 3) 0-based, ``point`` (x, y) in the same
    units, ``depth`` (N,) optional (the front-most hit wins; smaller = nearer when
    ``front_is_min``). Returns the vertex index, or None when the pointer is not over the surface."""
    sxy = np.asarray(screen_xy, dtype=float)
    tris = np.asarray(tris, dtype=np.int64)
    px, py = float(point[0]), float(point[1])
    a, b, c = sxy[tris[:, 0]], sxy[tris[:, 1]], sxy[tris[:, 2]]
    # bounding-box prefilter
    lo_x = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])
    hi_x = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])
    lo_y = np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1])
    hi_y = np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1])
    cand = np.flatnonzero((lo_x <= px) & (px <= hi_x) & (lo_y <= py) & (py <= hi_y))
    if cand.size == 0:
        return None
    a, b, c = a[cand], b[cand], c[cand]
    # barycentric coordinates
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / d
        l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / d
    with np.errstate(invalid="ignore"):
        l3 = 1 - l1 - l2
    eps = 1e-9
    with np.errstate(invalid="ignore"):
        inside = ok & (l1 >= -eps) & (l2 >= -eps) & (l3 >= -eps)
    hit = cand[inside]
    if hit.size == 0:
        return None
    if depth is not None:
        dz = np.asarray(depth, dtype=float)[tris[hit]].mean(axis=1)
        hit = hit[np.argmin(dz) if front_is_min else np.argmax(dz)]
    else:
        hit = hit[0]
    tri = tris[int(hit)]
    dist = np.hypot(sxy[tri, 0] - px, sxy[tri, 1] - py)
    return int(tri[int(np.argmin(dist))])
