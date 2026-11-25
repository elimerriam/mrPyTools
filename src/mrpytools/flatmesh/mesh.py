"""The helpers of mrVista's mrFlatMesh as mrTools ships them (mrUtilities/mrFlatMesh/*.m and the
MEX files dijkstra.cpp and assignToNearest.c), line by line.

Indices are 0-based here (MATLAB's are 1-based); index lists keep MATLAB's order, which decides
the order of the patch's vertices and triangles. Sparse matrices are
:class:`~mrpytools.flatmesh.sparse.CSRMatrix`; a connection matrix is a symmetric pattern with
values 1. Messages that MATLAB prints with fprintf/disp go to ``disp`` (a callable taking one
string; the default prints nothing) so that a computation in a worker thread never talks to
``mlr`` (core/jobs.py). Loops that MATLAB could run forever poll ``cancelled()`` and raise
:class:`mrpytools.core.jobs.Cancelled`.

Not ported because nothing in makeFlat's flattening uses their results: connectionBasedSmooth.m
(the curvature blur of ``mesh.uniqueCols``), makeMeshImage.m (griddata image of the distance map),
mfmAreaErrorMap.m, findConnectionMatrix's caller-side ``sumCon`` blur, and statusStringAdd.m's GUI
branch (its no-GUI branch is ``disp``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .sparse import CSRMatrix, gather_rows

__all__ = ["Mesh", "unique_rows", "find_unique_face_index_list", "find_connection_matrix",
           "find_3d_neighbour_dists", "dijkstra", "assign_to_nearest", "find_faces_in_group",
           "find_edges_in_group", "find_group_perimeter", "remove_hanging_nodes",
           "find_bad_perim_nodes", "correct_bad_nodes", "find_legal_perimeters",
           "order_mesh_perimeter_points_all", "flood_fill_find_perim", "mfm_build_sub_mesh",
           "find_np_connection", "scale_connection_matrix_to_dist", "assign_perimeter_positions",
           "find_face_area", "matlab_linspace", "shift", "DBL_EPS"]

#: mxGetEps(): what dijkstra.cpp gives the start node instead of 0, so every distance carries it
DBL_EPS = float(np.finfo(float).eps)


def _no_disp(msg):
    pass


def _check(cancelled):
    if cancelled is not None and cancelled():
        from ..core.jobs import Cancelled
        raise Cancelled()


@dataclass
class Mesh:
    """The fields of mrFlatMesh's ``mesh`` structure that the flattening reads: ``vertices``
    (``uniqueVertices``, n x 3), ``faces`` (``uniqueFaceIndexList``, F x 3, 0-based),
    ``conn`` (``connectionMatrix``) and ``dist`` (``dist``, distance of each vertex from the
    start node, or None)."""
    vertices: np.ndarray
    faces: np.ndarray
    conn: CSRMatrix
    dist: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.vertices.shape[0])


# ----------------------------------------------------------------------------- MATLAB built-ins
def unique_rows(a):
    """``[C, ia, ic] = unique(A, 'rows')``: the distinct rows sorted in increasing order
    (sortrows), ``ia`` the first occurrence of each (MATLAB's default since R2013a) and ``ic``
    with ``C[ic] == A`` -- all 0-based."""
    a = np.asarray(a)
    n = a.shape[0]
    if n == 0:
        return a.copy(), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order = np.lexsort(tuple(a[:, k] for k in range(a.shape[1] - 1, -1, -1)))   # stable
    s = a[order]
    new = np.ones(n, dtype=bool)
    new[1:] = np.any(s[1:] != s[:-1], axis=1)
    ic = np.empty(n, dtype=np.int64)
    ic[order] = np.cumsum(new) - 1
    return s[new], order[new].astype(np.int64), ic


def matlab_linspace(d1, d2, n):
    """MATLAB's ``linspace(d1, d2, n)``: ``d1 + (0:n-1).*(d2-d1)./(n-1)`` with the first and last
    values set to d1 and d2 exactly (numpy multiplies by a precomputed step instead)."""
    n = int(math.floor(n))
    if n < 1:
        return np.zeros(0)
    if n == 1:
        return np.array([float(d2)])
    n1 = n - 1
    y = d1 + (np.arange(n, dtype=float) * (d2 - d1)) / n1
    y[0] = d1
    y[-1] = d2
    return y


def shift(mtx, offset):
    """shift.m for a column vector: ``RES(POS) = MTX(POS-OFFSET)``, circularly (np.roll)."""
    return np.roll(np.asarray(mtx), int(offset))


# --------------------------------------------------------------------------- mesh construction
def find_unique_face_index_list(unique_to_verts, face_index_list, disp=_no_disp):
    """findUniqueFaceIndexList.m: faces renumbered through ``UniqueToVerts``, each sorted low to
    high, duplicates removed (rows sorted)."""
    f = np.asarray(unique_to_verts, dtype=np.int64)[np.asarray(face_index_list, dtype=np.int64)]
    n_faces = f.shape[0]
    f = np.sort(f, axis=1)
    f = unique_rows(f)[0]
    eliminated = f.shape[0] - n_faces
    if eliminated:
        disp("\n%d  faces eliminated in function: findUniqueFaceIndexList" % eliminated)
    return f


def find_connection_matrix(n_verts, faces):
    """findConnectionMatrix.m: the symmetric connection pattern of a triangle list (vertices in a
    face are connected). Values 1."""
    f = np.asarray(faces, dtype=np.int64)
    r = np.concatenate([f[:, 1], f[:, 2], f[:, 2]])            # (2,1), (3,1), (3,2): row, col
    c = np.concatenate([f[:, 0], f[:, 0], f[:, 1]])
    rows = np.concatenate([r, c])                               # connections + connections'
    cols = np.concatenate([c, r])
    m = CSRMatrix.from_coo(rows, cols, 1.0, (n_verts, n_verts))
    return m.with_data(np.ones(m.nnz))                          # (connections ~= 0)


def find_3d_neighbour_dists(conn, vertices, scaling=(1.0, 1.0, 1.0)):
    """find3DNeighbourDists.m: the edge lengths of the connection matrix, each coordinate scaled
    (``scaling``: mm per voxel). As MATLAB: entry (i,j) is
    ``sqrt((x_j*s1 - x_i*s1)^2 + (y_j*s2 - y_i*s2)^2) + (z_j*s3 - z_i*s3)^2)`` -- the same
    operations in the same order, so the lengths are MATLAB's bit for bit -- and edges of length
    0 (coincident vertices, a self-connection) are dropped by the sparse arithmetic."""
    v = np.asarray(vertices, dtype=float)
    s = np.ravel(np.asarray(scaling, dtype=float))
    xs, ys, zs = v[:, 0] * s[0], v[:, 1] * s[1], v[:, 2] * s[2]
    i = conn.row_of_entry()
    j = conn.indices
    dx = xs[j] - xs[i]
    dy = ys[j] - ys[i]
    dz = zs[j] - zs[i]
    d = np.sqrt((dx * dx + dy * dy) + dz * dz)
    keep = d != 0
    if keep.all():
        return conn.with_data(d)
    return CSRMatrix.from_coo(i[keep], j[keep], d[keep], conn.shape)


def dijkstra(g, start):
    """dijkstra.cpp (the MEX file that shadows dijkstra.m): distances from node ``start`` along
    the edges of the sparse matrix ``g`` (entry (i,j): the length of the arc between i and j).

    The start node gets ``mxGetEps()`` (2.2e-16) rather than 0, as in the MEX file, so every
    distance is that plus the edge lengths, summed along the path in the same order -- the
    final distances are the fixed point ``D[v] = min_u (D[u] + w(u,v))``, which does not depend
    on the heap (a binary heap here, a Fibonacci heap there). Unreachable nodes are Inf."""
    n = g.shape[0]
    indptr = g.indptr.tolist()
    idx = g.indices.tolist()
    w = g.data.astype(float).tolist()
    inf = math.inf
    dist = [inf] * n
    dist[start] = DBL_EPS
    heap = [(DBL_EPS, int(start))]
    done = bytearray(n)
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        d, u = pop(heap)
        if done[u]:
            continue
        done[u] = 1
        for k in range(indptr[u], indptr[u + 1]):
            nd = d + w[k]
            v = idx[k]
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    return np.array(dist)


def assign_to_nearest(to_points, from_points, chunk=2048):
    """assignToNearest.c: for each of ``from_points`` the index (0-based) of the nearest of
    ``to_points`` and the squared distance -- ``(dx*dx + dy*dy + dz*dz)`` with d = to - from,
    the first of equally near points, and (MEX quirk) index 0 with distance 9999999 when nothing
    is nearer than that."""
    t = np.asarray(to_points, dtype=float)
    f = np.atleast_2d(np.asarray(from_points, dtype=float))
    nearest = np.zeros(f.shape[0], dtype=np.int64)
    dists = np.full(f.shape[0], 9999999.0)
    for a in range(0, f.shape[0], chunk):
        fb = f[a:a + chunk]
        dx = t[None, :, 0] - fb[:, None, 0]
        dy = t[None, :, 1] - fb[:, None, 1]
        dz = t[None, :, 2] - fb[:, None, 2]
        d = (dx * dx + dy * dy) + dz * dz
        k = np.argmin(d, axis=1)
        dk = d[np.arange(fb.shape[0]), k]
        ok = dk < 9999999.0
        nearest[a:a + chunk] = np.where(ok, k, 0)
        dists[a:a + chunk] = np.where(ok, dk, 9999999.0)
    return nearest, dists


# ----------------------------------------------------------------------------- groups of nodes
def _node_mask(n, nodes):
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(nodes, dtype=np.int64)] = True
    return mask


def find_faces_in_group(mesh, nodes, disp=_no_disp):
    """findFacesInGroup.m: the (increasing) indices of the faces whose three vertices are all in
    ``nodes``."""
    mask = _node_mask(mesh.n, nodes)
    faces = np.flatnonzero(mask[mesh.faces].all(axis=1))
    disp("Found %d faces" % faces.size)
    return faces


def find_edges_in_group(mesh, nodes):
    """findEdgesInGroup.m: the edges of the connection matrix between nodes of the group, as
    ``find(triu(...))`` lists them (column-major; a self-connection counts), each row sorted."""
    mask = _node_mask(mesh.n, nodes)
    i = mesh.conn.row_of_entry()
    j = mesh.conn.indices
    keep = mask[i] & mask[j] & (i <= j)
    r, c = i[keep], j[keep]
    order = np.lexsort((r, c))                                  # column-major order of find()
    return np.sort(np.stack([r[order], c[order]], axis=1), axis=1)


def find_group_perimeter(mesh, nodes, disp=_no_disp):
    """findGroupPerimeter.m: ``(perimeterEdges, eulerCondition)`` of a group of nodes: the edges
    that belong to only one of the group's faces (sorted node pairs, rows in increasing order;
    an empty (0, 2) array and None when the group is closed) and F - E + V."""
    n = mesh.n
    face_list = find_faces_in_group(mesh, nodes, disp)
    n_edges = find_edges_in_group(mesh, nodes).shape[0]
    disp("%d edges in this group" % n_edges)
    if face_list.size == 0:
        raise RuntimeError("No faces found in this group - it's probably a line")
    f = mesh.faces[face_list]
    ids = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        e = np.sort(f[:, [a, b]], axis=1)
        ids.append(e[:, 0] + e[:, 1] * np.int64(n))             # sub2ind([n n], a, b)
    s = np.sort(np.concatenate(ids))
    # an edge is a perimeter edge when it differs from both circular neighbours in the sorted
    # list (MATLAB: diffFromUpper.*diffFromLower ~= 0 with shift.m)
    lone = s[((s - np.roll(s, 1)) != 0) & ((s - np.roll(s, -1)) != 0)]
    if lone.size:
        disp("%d perimeter edges" % lone.size)
        edges = np.stack([lone % n, lone // n], axis=1)
        perimeter_edges = unique_rows(edges)[0]
        euler = int(face_list.size - n_edges + len(nodes))
        return perimeter_edges, euler
    return np.zeros((0, 2), dtype=np.int64), None


def remove_hanging_nodes(mesh, nodes, disp=_no_disp):
    """removeHangingNodes.m: the (sorted) nodes of the group that belong to one of its faces."""
    face_list = find_faces_in_group(mesh, nodes, disp)
    return np.unique(mesh.faces[face_list].ravel())


def find_bad_perim_nodes(n_verts, perimeter_edges):
    """findBadPerimNodes.m: the (increasing) perimeter nodes connected to more than two other
    perimeter nodes. MATLAB fails on a group without perimeter edges (indexing an empty matrix);
    so does this."""
    pe = np.asarray(perimeter_edges, dtype=np.int64)
    if pe.size == 0:
        raise RuntimeError("(findBadPerimNodes) no perimeter edges: the group has no perimeter "
                           "(is the radius larger than the surface?)")
    m = CSRMatrix.from_coo(np.concatenate([pe[:, 0], pe[:, 1]]),
                           np.concatenate([pe[:, 1], pe[:, 0]]), 1.0, (n_verts, n_verts))
    return np.flatnonzero(m.row_counts() > 2)


def correct_bad_nodes(mesh, inside_nodes, bad_nodes):
    """correctBadNodes.m: add the neighbours of the bad nodes to the group (sorted, unique)."""
    pos, _ = gather_rows(mesh.conn.indptr, bad_nodes)
    return np.unique(np.concatenate([np.asarray(inside_nodes, dtype=np.int64).ravel(),
                                     mesh.conn.indices[pos]]))


def find_legal_perimeters(mesh, perim_dist, disp=_no_disp, cancelled=None):
    """findLegalPerimeters.m: the perimeter edges of the nodes within ``perim_dist`` of the start
    node (``mesh.dist <= perim_dist``), the group grown around perimeter nodes that join two
    perimeters until there are none. Returns ``(perimeterEdges, eulerCondition)``."""
    inside = np.flatnonzero(np.asarray(mesh.dist) <= perim_dist)
    inside = remove_hanging_nodes(mesh, inside, disp)
    pe, euler = find_group_perimeter(mesh, inside, disp)
    find_bad_perim_nodes(mesh.n, pe)
    n_bad = 9999999
    while n_bad > 0:
        _check(cancelled)
        pe, euler = find_group_perimeter(mesh, inside, disp)
        disp("Euler number=%s" % ("" if euler is None else euler))
        bad = find_bad_perim_nodes(mesh.n, pe)
        n_bad = bad.size
        disp("There are %d bad perim nodes." % n_bad)
        if n_bad:
            inside = correct_bad_nodes(mesh, inside, bad)
            inside = remove_hanging_nodes(mesh, inside, disp)
    return pe, euler


def order_mesh_perimeter_points_all(n_verts, perimeter_edges, disp=_no_disp):
    """orderMeshPerimeterPointsAll.m: the perimeter(s) as ordered lists of nodes, and the index
    of the biggest. Returns ``(perimeters, sizes, biggest)``.

    As in MATLAB each perimeter starts from the first entry of ``find(edgeConMat)`` -- the
    column-major first: the smallest node that still has an edge (column) and its smallest
    neighbour (row) -- deletes that edge and walks from the row node to its remaining
    neighbour (the smallest if there are several), deleting each edge it takes, until a node has
    none left. ``size`` is the number of steps; a walk of 10000 steps that has not ended fails as
    MATLAB does (its ``orderedPoints{k}.size`` is never set)."""
    adj = {}
    pe = np.asarray(perimeter_edges, dtype=np.int64)
    for a, b in zip(pe[:, 0].tolist(), pe[:, 1].tolist()):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    perimeters, sizes = [], []
    biggest, biggest_size = -1, -math.inf
    while any(adj.values()):
        start_col = min(k for k, s in adj.items() if s)
        start_row = min(adj[start_col])
        points = [start_row]
        this_row, delete_col = start_row, start_col
        adj[this_row].discard(delete_col)                       # one direction only, as MATLAB
        found_end, counter, size = False, 1, None
        while not found_end and counter < 10000:
            adj.setdefault(this_row, set()).discard(delete_col)
            adj.setdefault(delete_col, set()).discard(this_row)
            cols = sorted(adj.get(this_row, ()))
            if len(cols) > 1:
                disp("Warning!! - thiscol has more than 1 entry:")
                disp(" ".join(str(c + 1) for c in cols))
                disp("Perim node is connected to many other perim nodes. Carrying on but expect "
                     "trouble....")
                cols = cols[:1]
            if cols:
                points.append(cols[0])
                delete_col, this_row = this_row, cols[0]
            else:
                found_end, size = True, counter
            counter += 1
        if not found_end:
            raise RuntimeError("(orderMeshPerimeterPointsAll) a perimeter has more than 10000 "
                               "points (MATLAB fails here too)")
        perimeters.append(np.asarray(points, dtype=np.int64))
        sizes.append(size)
        if size > biggest_size:
            biggest_size, biggest = size, len(perimeters) - 1
        disp("%d points" % size)
    disp("Found %d perimeters" % len(perimeters))
    return perimeters, sizes, biggest


def flood_fill_find_perim(mesh, perim_dist, start_node, blocked=None, disp=_no_disp,
                          cancelled=None):
    """floodFillFindPerim.m: the nodes reached from ``start_node`` ring by ring along the
    connection matrix, stopping when no node of the newest ring is within ``perim_dist`` (or
    when nothing new is reached). ``blocked``: nodes whose rows and columns flattenSurfaceMFM
    zeroed (the perimeter), so the fill cannot cross them. Returns ``(insideNodes, info)``,
    insideNodes sorted and unique, info holding MATLAB's ``avDist`` and ``offset`` lists.

    MATLAB's details are kept: each ring zeroes the columns of the nodes it reached, but not the
    start node's, so the second ring contains the start node again; the last ring is included
    even when it lies beyond ``perim_dist``; if that ring's mean distance exceeds 105% of
    ``perim_dist`` the fill is redone, stopping as soon as a ring's mean distance reaches it."""
    n = mesh.n
    indptr, indices = mesh.conn.indptr, mesh.conn.indices
    dist = np.asarray(mesh.dist, dtype=float)
    row_alive = np.ones(n, dtype=bool)
    if blocked is not None and len(blocked):
        row_alive[np.asarray(blocked, dtype=np.int64)] = False
    col_alive0 = row_alive.copy()
    compute, recompute = True, False
    while compute:
        within = True
        inside = [np.array([start_node], dtype=np.int64)]
        current = np.array([start_node], dtype=np.int64)
        counter = 0
        av_dist, offset = [0.0], [0]
        col_alive = col_alive0.copy()
        while within and counter < 10000:
            _check(cancelled)
            cur = current[row_alive[current]]
            pos, _ = gather_rows(indptr, cur)
            nb = indices[pos]
            nb = nb[col_alive[nb]]
            if nb.size:
                connected = np.unique(nb)
                inside.append(connected)
                current = connected
                col_alive[connected] = False
                node_dists = dist[current]
                if recompute:
                    within = bool(node_dists.mean() < perim_dist)
                else:
                    within = bool(np.any(node_dists < perim_dist))
                av_dist.append(float(node_dists.mean()))
                offset.append(int(connected.size))
            else:
                within = False
            counter += 1
        if recompute:
            disp("\n** Warning: new max average perimeter:%.2f mm\n" % av_dist[-1])
            compute = False
        elif av_dist[-1] > perim_dist:
            disp("\n** Warning: flood fill went beyond perimeter (max average: %.2f mm). Have you "
                 "checked/corrected for topological defects?" % av_dist[-1])
            if av_dist[-1] > perim_dist * 1.05:
                recompute = True
                disp("\n** Warning: Recomputing with different stopping criterion...")
            else:
                compute = False
        else:
            compute = False
    return np.unique(np.concatenate(inside)), {"avDist": av_dist, "offset": offset}


def mfm_build_sub_mesh(mesh, perimeter_edges, inside_nodes, ordered_perimeter, disp=_no_disp):
    """mfmBuildSubMesh.m: the part of the mesh made of ``inside_nodes``, in that order (the
    patch's vertex order): its connection matrix, vertices, distances, faces (those of the big
    mesh whose three vertices are inside, in the big mesh's order, renumbered) and the ordered
    perimeter renumbered. Returns ``(sub_mesh, n_faces)``; ``sub_mesh.extra`` holds
    ``orderedUniquePerimeterPoints``.

    MATLAB's ``find(insideNodes == node)`` assignments fail unless every perimeter node occurs
    exactly once among the inside nodes; so does this."""
    inside = np.asarray(inside_nodes, dtype=np.int64)
    counts = np.bincount(inside, minlength=mesh.n)
    need = np.concatenate([np.asarray(perimeter_edges, dtype=np.int64).ravel(),
                           np.asarray(ordered_perimeter, dtype=np.int64).ravel()])
    if need.size and np.any(counts[need] != 1):
        raise RuntimeError("(mfmBuildSubMesh) a perimeter node is missing from, or repeated in, "
                           "the inside nodes")
    if np.any(counts > 1):
        raise RuntimeError("(mfmBuildSubMesh) repeated inside nodes")
    conn = mesh.conn.submatrix(inside, inside)
    face_list = find_faces_in_group(mesh, inside, disp)
    lookup = np.full(mesh.n, -1, dtype=np.int64)
    lookup[inside] = np.arange(inside.size, dtype=np.int64)
    disp("Computing sub-mesh lookup table")
    faces = lookup[mesh.faces[face_list]]
    disp("Finding sub-mesh edges.")
    disp("Finding sub-mesh perim.")
    sub = Mesh(vertices=np.asarray(mesh.vertices)[inside], faces=faces, conn=conn,
               dist=None if mesh.dist is None else np.asarray(mesh.dist)[inside])
    sub.extra["orderedUniquePerimeterPoints"] = lookup[np.asarray(ordered_perimeter,
                                                                  dtype=np.int64)]
    return sub, int(face_list.size)


# ------------------------------------------------------------------------------- the flattening
def find_np_connection(n_verts, ordered_perimeter):
    """findNPConnection.m, the part flattenSurfaceMFM keeps: ``internalNodes``, the nodes that
    are not on the perimeter, in increasing order (its N and P are recomputed by the caller)."""
    mask = np.ones(n_verts, dtype=bool)
    mask[np.asarray(ordered_perimeter, dtype=np.int64)] = False
    return np.flatnonzero(mask)


def scale_connection_matrix_to_dist(d3d):
    """scaleConnectionMatrixToDist.m: the connection matrix weighted by distance, rows summing to
    1: entry (i,j) is ``(S_i - d_ij) * r_i`` with ``S_i = sum(d3d, 2)`` (the row summed in
    column order) and ``r_i = 1/((n_i - 1)*S_i)``, n_i the number of i's neighbours -- MATLAB's
    sparse operations in the same order (``N*spdiags(S)``, minus d3d, times ``spdiags(r)``,
    transposed), so the entries are MATLAB's bit for bit; entries that come out 0 are dropped."""
    s = d3d.row_sums()
    counts = d3d.row_counts().astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1.0 / ((counts - 1.0) * s)
    i = d3d.row_of_entry()
    vals = (s[i] - d3d.data) * r[i]
    nonzero = (s[i] - d3d.data) != 0
    if nonzero.all():
        return d3d.with_data(vals)
    return CSRMatrix.from_coo(i[nonzero], d3d.indices[nonzero], vals[nonzero], d3d.shape)


def assign_perimeter_positions(radius, vertices, ordered_perimeter):
    """assignPerimeterPositions.m: the perimeter nodes evenly spaced on a circle of ``radius``,
    in their order, the angles ``linspace(0, 2*pi, n)`` shifted by the (1-based) position of the
    perimeter node with the largest y coordinate (first of equals). As in MATLAB the first and
    last angles are 0 and 2*pi, so two perimeter nodes share a position."""
    perim = np.asarray(ordered_perimeter, dtype=np.int64)
    n = perim.size
    y = np.asarray(vertices, dtype=float)[perim, 1]
    max_h_index = int(np.argmax(y)) + 1
    angles = shift(matlab_linspace(0.0, 2 * np.pi, n), -max_h_index)
    x_zero = np.zeros((n, 2))
    x_zero[:, 0] = radius * np.cos(angles)
    x_zero[:, 1] = radius * np.sin(angles)
    return x_zero


def find_face_area(vertices, faces):
    """findFaceArea.m: Heron's formula on each face -- with MATLAB's quirk of taking the side
    lengths as ``sqrt(find3DNeighbourDists(...))`` (find3DNeighbourDists returns lengths, not
    their squares, since 2002) -- and ``real(sqrt(...))``, i.e. 0 where rounding makes the
    product negative. Only its zero entries are used (flattenSurfaceMFM's message)."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    lengths = np.zeros((f.shape[0], 3))
    for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        d = v[f[:, b]] - v[f[:, a]]
        lengths[:, k] = np.sqrt(np.sqrt((d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1])
                                        + d[:, 2] * d[:, 2]))
    s = 0.5 * lengths.sum(axis=1)
    p = s * (((s - lengths[:, 0]) * (s - lengths[:, 1])) * (s - lengths[:, 2]))
    return np.where(p > 0, np.sqrt(np.maximum(p, 0)), 0.0)
