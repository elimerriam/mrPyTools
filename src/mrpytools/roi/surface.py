"""Polygon ROIs on a surface (``ROI/drawSurfaceROI.m``, ``mlrGetPathBetween.m``).

The user clicks the boundary vertices of the ROI and finally a vertex inside; consecutive boundary
vertices are joined by the shortest path along the mesh edges (Dijkstra on Euclidean edge lengths
of the displayed surface), the region is flood-filled from the inside vertex up to the boundary,
and the ROI voxels are the coordMap coordinates of those vertices at the selected cortical depths.
"""

from __future__ import annotations

import heapq

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get

__all__ = ["MeshGraph", "shortest_path", "surface_polygon_vertices", "surface_polygon_coords"]


class MeshGraph:
    """Vertex adjacency of a triangle mesh with Euclidean edge lengths (find3DNeighbourDists)."""

    def __init__(self, vtcs, tris):
        vtcs = np.asarray(vtcs, dtype=float)
        tris = np.asarray(tris, dtype=np.int64)            # 0-based, F x 3
        self.n = len(vtcs)
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        w = np.linalg.norm(vtcs[e[:, 0]] - vtcs[e[:, 1]], axis=1)
        src = np.concatenate([e[:, 0], e[:, 1]])
        dst = np.concatenate([e[:, 1], e[:, 0]])
        wt = np.concatenate([w, w])
        order = np.argsort(src, kind="stable")
        self.dst, self.wt = dst[order], wt[order]
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=self.n))])

    def neighbours(self, i):
        a, b = self.ptr[i], self.ptr[i + 1]
        return self.dst[a:b], self.wt[a:b]


def shortest_path(graph: MeshGraph, v1: int, v2: int, limit=None):
    """Vertices (0-based) of the shortest path from v1 to v2, both included ([] if unreachable).
    ``limit``: give up -- ``[]`` -- once that many vertices have been settled without reaching v2
    (for a path that is only shown while a point is being moved: the window's hover)."""
    if v1 == v2:
        return [int(v1)]
    dist = {int(v1): 0.0}
    pred = {}
    heap = [(0.0, int(v1))]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        if u == v2:
            break
        if limit is not None and len(done) >= limit:
            return []
        done.add(u)
        nb, w = graph.neighbours(u)
        for x, wx in zip(nb.tolist(), w.tolist()):
            nd = d + wx
            if nd < dist.get(x, np.inf):
                dist[x] = nd
                pred[x] = u
                heapq.heappush(heap, (nd, x))
    if int(v2) not in pred:
        return []
    path = [int(v2)]
    while path[-1] != v1:
        path.append(pred[path[-1]])
    return path[::-1]


def surface_polygon_vertices(graph: MeshGraph, tris, key_vertices):
    """``key_vertices`` (0-based): the boundary vertices in click order, then one vertex inside.
    Returns the sorted array of all vertices of the ROI (boundary paths + interior), or None when
    fewer than 4 vertices were given (MATLAB: 'Not enough vertices selected')."""
    key = [int(k) for k in key_vertices]
    if len(key) < 4:
        mlr.warn("(drawSurfaceROI) Not enough vertices selected, you need at least 4")
        return None
    boundary, inside = key[:-1], key[-1]
    loop = boundary + [boundary[0]]
    edge = set()
    for a, b in zip(loop[:-1], loop[1:]):
        edge.update(shortest_path(graph, a, b))
    # flood fill from the inside vertex, not crossing the boundary vertices
    seen = {inside}
    frontier = [inside]
    while frontier:
        nxt = []
        for u in frontier:
            nb, _ = graph.neighbours(u)
            for x in nb.tolist():
                if x not in seen and x not in edge:
                    seen.add(x)
                    nxt.append(x)
        frontier = nxt
    seen -= edge
    return np.array(sorted(seen | edge), dtype=np.int64)


def surface_polygon_coords(v, key_vertices):
    """drawSurfaceROI: 4 x N voxel coordinates (unique rows) of the ROI described by
    ``key_vertices`` (0-based; see :func:`surface_polygon_vertices`) for the current surface base
    and cortical depth range, or None."""
    surf = view_get(v, "baseSurface")
    tris = np.asarray(surf.tris, dtype=np.int64) - 1
    graph = MeshGraph(surf.vtcs, tris)
    verts = surface_polygon_vertices(graph, tris, key_vertices)
    if verts is None:
        return None
    cmap = view_get(v, "baseCoordMap")
    depths = np.ravel(np.asarray(cmap.corticalDepths, dtype=float))
    cd = np.ravel(np.asarray(view_get(v, "corticalDepth"), dtype=float))
    coords = np.asarray(cmap.coords, dtype=float)
    coords = coords.reshape(coords.shape + (1,) * (5 - coords.ndim), order="F")        # (1, V, 1, 3, nDepths)
    rows = []
    for k, d in enumerate(depths):
        if cd[0] <= d <= cd[-1]:
            rows.append(coords[0, verts, 0, :, k])
    if not rows:
        return None
    rows = np.unique(np.vstack(rows), axis=0)
    return np.vstack([rows.T, np.ones(rows.shape[0])])
