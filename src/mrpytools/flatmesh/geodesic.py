"""Geodesic distances between each vertex of a patch and its neighbours within a few mm.

The distance-preserving flattening (:mod:`.distance`) and the metric distortion readout
(:mod:`.distortion`) compare flat distances with distances measured *along the folded surface*.
Path lengths along mesh edges (Dijkstra, as mrFlatMesh uses for the cut) overestimate them by up
to ~15% depending on direction; here they are computed with the fast iterative method (Jeong &
Whitaker 2008, a parallel variant of fast marching: Kimmel & Sethian 1998, "Computing geodesic
paths on manifolds", PNAS 95:8431) with the point-source update of Novotni & Klein (2002,
"Computing geodesic distances on triangular meshes", WSCG): the distance at a vertex q of
triangle (q, a, b) is taken from the virtual source -- the point at the known distances from a
and b on the far side of edge ab, in the triangle's plane unfolded -- when the straight line from
it to q crosses the edge, else along the edges (``D(a) + |qa|``). The update is exact on a plane,
and so on any developable surface whose geodesics pass through triangles; the planar-wavefront
update of fast marching is not, near a point source.

Many sources are processed at once (a batch shares a dense distance table), ring by ring of the
mesh graph out to the radius -- each new ring relaxed three times, so that distances also travel
along the ring --, then relaxed until nothing changes (the active list of the fast iterative
method: only the neighbours of a vertex whose distance went down are relaxed again). The first
ring is the edge lengths, exact.

:func:`neighbour_pairs` keeps, as the metric terms' pairs, every mesh edge and, from a quarter of
the vertices, up to ``per_band`` neighbours in each 1 mm distance band out to ``radius`` --
mris_flatten's sampling ("-distances <nbhd_size> <max_nbrs>": max_nbrs vertices at each distance
out to nbhd_size; 12 out to 7 by default, which FreeSurfer reports as "sampling 12 neighbors out
to a distance of 7 mm"; Fischl, Sereno & Dale 1999, "Cortical surface-based analysis II",
NeuroImage 9:195) with the distances in mm rather than in rings of the mesh, so that a 0.7 mm
surface, with up to 15 rings within 5 mm, gets the same neighbourhood as a 1 mm one. Which
vertices are sources and which neighbours are kept is decided by a hash of the vertex numbers, so
the pairs do not depend on the batch size or the order of processing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sparse import CSRMatrix, gather_rows

__all__ = ["NeighbourPairs", "triangle_incidence", "geodesic_neighbourhoods", "neighbour_pairs",
           "mesh_adjacency", "mesh_edges", "pick_sources", "boundary_vertices", "dijkstra_to"]


@dataclass
class NeighbourPairs:
    """Unordered vertex pairs ``(i, j)`` (i < j) with their geodesic distance ``d`` (mm) on the
    3-D patch, whether that geodesic bends round the patch's boundary (``bent``: a flat map may
    make such a pair closer without distorting anything), and how they were chosen
    (:func:`neighbour_pairs`)."""
    i: np.ndarray
    j: np.ndarray
    d: np.ndarray
    bent: np.ndarray
    radius: float
    n_bands: int
    per_band: int
    source_fraction: float

    def __len__(self):
        return int(self.i.size)

    def describe(self) -> str:
        return ("%d pairs: the mesh edges and up to %d geodesic neighbours per %.3g mm band out "
                "to %.3g mm from %.0f%% of the vertices"
                % (len(self), self.per_band, self.radius / max(self.n_bands, 1), self.radius,
                   100 * self.source_fraction))

    def relative_errors(self, xy):
        """``(flat distance - d) / d`` for each pair of the layout ``xy``, with the pairs whose
        geodesic is ``bent`` counted only when the flat distance is longer."""
        xy = np.asarray(xy, dtype=float)
        r = np.linalg.norm(xy[self.i] - xy[self.j], axis=1)
        e = (r - self.d) / self.d
        return np.where(self.bent, np.maximum(e, 0.0), e)


def mesh_adjacency(n, faces) -> CSRMatrix:
    """The vertex adjacency of a triangle list (symmetric pattern, values 1)."""
    f = np.asarray(faces, dtype=np.int64)
    r = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    c = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    m = CSRMatrix.from_coo(r, c, 1.0, (n, n))
    return m.with_data(np.ones(m.nnz))


@dataclass
class _Incidence:
    """For each vertex q (CSR ``ptr``) its triangles (q, a, b), each laid out with a at the
    origin, b at (c, 0) and q at (qx, qy), qy > 0; ``la`` = |qa|, ``lb`` = |qb|."""
    ptr: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    la: np.ndarray
    lb: np.ndarray


def triangle_incidence(vertices, faces) -> _Incidence:
    """Every (vertex, triangle) incidence with the triangle's shape seen from the vertex."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    q = f.ravel()
    a = f[:, [1, 2, 0]].ravel()
    b = f[:, [2, 0, 1]].ravel()
    order = np.argsort(q, kind="stable")
    q, a, b = q[order], a[order], b[order]
    c = np.linalg.norm(v[b] - v[a], axis=1)
    la = np.linalg.norm(v[q] - v[a], axis=1)
    lb = np.linalg.norm(v[q] - v[b], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        qx = (la * la - lb * lb + c * c) / (2 * c)
        qy = np.sqrt(np.maximum(la * la - qx * qx, 0.0))
    bad = ~(c > 0) | ~np.isfinite(qx)
    qx[bad], qy[bad] = 0.0, 0.0
    ptr = np.zeros(v.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(q, minlength=v.shape[0]), out=ptr[1:])
    return _Incidence(ptr, a, b, c, qx, qy, la, lb)


def _point_source_update(da, db, c, qx, qy, la, lb):
    """Novotni & Klein's update: the distance at q from the virtual source at distances
    ``da``/``db`` from a/b on the far side of ab, if the straight line to q crosses ab; else the
    shorter path through a or b. Returns ``(distance, branch)``, branch 0 for the straight line,
    1 through a, 2 through b."""
    via_a = da + la
    via_b = db + lb
    via = np.minimum(via_a, via_b)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        sx = (da * da - db * db + c * c) / (2 * c)
        h2 = da * da - sx * sx
        sy = -np.sqrt(np.maximum(h2, 0.0))
        t = -sy / (qy - sy)
        xc = sx + t * (qx - sx)
        direct = np.hypot(qx - sx, qy - sy)
        ok = (h2 >= -1e-12 * da * da) & (xc >= 0) & (xc <= c) & (qy > 0) & np.isfinite(direct)
    straight = ok & (direct <= via)
    branch = np.where(straight, 0, np.where(via_a <= via_b, 1, 2)).astype(np.int8)
    return np.where(straight, direct, via), branch


def boundary_vertices(n, faces):
    """Mask of the vertices on an edge that only one triangle uses."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    mask = np.zeros(n, dtype=bool)
    mask[u[c == 1].ravel()] = True
    return mask


def geodesic_neighbourhoods(vertices, faces, radius, *, sources=None, batch=None, max_passes=60,
                            cancelled=None, progress=None, collect=None):
    """Geodesic distances from each of ``sources`` (default: every vertex in a triangle) to every
    vertex within ``radius`` mm. Returns ``(src, dst, ring, dist, bent)`` arrays, one entry per
    pair (the source itself excluded): ``ring`` is the number of mesh edges between them (1 = an
    edge) and ``bent`` says the geodesic passes through a vertex of the patch's boundary -- it
    bends round the edge of the patch, so the straight line between the two points leaves the
    surface and an isometric flat map makes them closer. With ``collect``, each batch's arrays
    are handed to ``collect(src, dst, ring, dist, bent)`` instead and nothing is returned (to
    keep only a sample in memory).

    Each batch of sources is built ring by ring (each new ring relaxed three times), then relaxed
    until nothing changes by more than 1e-9 of the radius: each pass relaxes the vertices next
    to one whose distance went down in the previous pass (the fast iterative method's active
    list), at most ``max_passes`` passes. On a plane this reaches the exact distances.
    ``cancelled()`` is polled between batches."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n = v.shape[0]
    adj = mesh_adjacency(n, f)
    inc = triangle_incidence(v, f)
    on_edge = boundary_vertices(n, f)
    if sources is None:
        sources = np.flatnonzero(np.diff(inc.ptr) > 0)
    sources = np.asarray(sources, dtype=np.int64)
    if batch is None:
        batch = int(max(16, min(512, 2e7 // max(n, 1))))
    table = np.full((batch, n), np.inf)
    ringtab = np.zeros((batch, n), dtype=np.int16)        # 0 unseen, -1 the source, k ring k
    bent = np.zeros((batch, n), dtype=bool)
    out = []
    tol = 1e-9 * max(float(radius), 1.0)                  # (distances to ~1e-8 mm)

    def relax(rr, vv):
        """Relax the pairs (rr, vv); returns the mask of those whose distance went down."""
        starts = inc.ptr[vv]
        cnt = inc.ptr[vv + 1] - starts
        sel = cnt > 0
        rr, vv, starts, cnt = rr[sel], vv[sel], starts[sel], cnt[sel]
        changed = np.zeros(sel.size, dtype=bool)
        total = int(cnt.sum())
        if total == 0:
            return changed
        first = np.cumsum(cnt) - cnt
        k = np.arange(total, dtype=np.int64) - np.repeat(first, cnt) + np.repeat(starts, cnt)
        r2 = np.repeat(rr, cnt)
        ia, ib = inc.a[k], inc.b[k]
        cand, branch = _point_source_update(table[r2, ia], table[r2, ib], inc.c[k], inc.qx[k],
                                            inc.qy[k], inc.la[k], inc.lb[k])
        best = np.minimum.reduceat(cand, first)
        old = table[rr, vv]
        down = best < old - tol
        if down.any():
            # the triangle that gave the minimum: its route bends at the boundary if it goes
            # through a boundary vertex, or if the distances it came from did
            idx = np.where(cand == np.repeat(best, cnt), np.arange(total), total)
            at = np.minimum.reduceat(idx, first)[down]
            rd = rr[down]
            a_, b_, br = ia[at], ib[at], branch[at]
            fa, fb = bent[rd, a_], bent[rd, b_]
            flag = np.where(br == 0, fa | fb, np.where(br == 1, fa | on_edge[a_],
                                                       fb | on_edge[b_]))
            table[rd, vv[down]] = best[down]
            bent[rd, vv[down]] = flag
        changed[np.flatnonzero(sel)[down]] = True
        return changed

    n_batches = (sources.size + batch - 1) // batch
    for bi in range(n_batches):
        if cancelled is not None and cancelled():
            from ..core.jobs import Cancelled
            raise Cancelled()
        if progress is not None:
            progress(bi / max(n_batches, 1), "Geodesic distances")
        src = sources[bi * batch:(bi + 1) * batch]
        rows = np.arange(src.size, dtype=np.int64)
        table[rows, src] = 0.0
        ringtab[rows, src] = -1
        touched_r, touched_v = [rows], [src]
        rings = []
        prev_r, prev_v = rows, src
        ring = 1
        while prev_r.size:
            pos, which = gather_rows(adj.indptr, prev_v)
            nr = prev_r[which]
            nv = adj.indices[pos]
            new = ringtab[nr, nv] == 0
            key = np.unique(nr[new] * n + nv[new])
            nr, nv = key // n, key - (key // n) * n
            if not nr.size:
                break
            ringtab[nr, nv] = ring
            touched_r.append(nr)
            touched_v.append(nv)
            if ring == 1:
                table[nr, nv] = np.linalg.norm(v[nv] - v[src[nr]], axis=1)
            else:
                # three passes let distances travel along the ring; fewer leave more work to the
                # active list below (measured: 2 passes 1.7x, 1 pass 4x slower on a real patch)
                relax(nr, nv)
                relax(nr, nv)
                relax(nr, nv)
            rings.append((nr, nv, ring))
            within = table[nr, nv] <= radius
            prev_r, prev_v = nr[within], nv[within]
            ring += 1
        later = [(r_, v_) for r_, v_, k_ in rings if k_ >= 2]
        if later:
            act_r = np.concatenate([x[0] for x in later])
            act_v = np.concatenate([x[1] for x in later])
            for _ in range(int(max_passes)):
                ch = relax(act_r, act_v)
                if not ch.any():
                    break
                # next: the ring >= 2 neighbours of the vertices that changed
                pos, which = gather_rows(adj.indptr, act_v[ch])
                nr = act_r[ch][which]
                nv = adj.indices[pos]
                keep = ringtab[nr, nv] >= 2
                key = np.unique(nr[keep] * n + nv[keep])
                act_r, act_v = key // n, key - (key // n) * n
                if not act_r.size:
                    break
        batch_out = []
        for r_, v_, k_ in rings:
            d = table[r_, v_]
            keep = d <= radius
            batch_out.append((src[r_[keep]], v_[keep], np.full(int(keep.sum()), k_, np.int16),
                              d[keep], bent[r_[keep], v_[keep]]))
        if batch_out:
            arrays = tuple(np.concatenate([o[k] for o in batch_out]) for k in range(5))
            if collect is not None:
                collect(*arrays)
            else:
                out.append(arrays)
        tr = np.concatenate(touched_r)
        tv = np.concatenate(touched_v)
        table[tr, tv] = np.inf
        ringtab[tr, tv] = 0
        bent[tr, tv] = False
    if progress is not None:
        progress(1.0, "Geodesic distances")
    if collect is not None:
        return None
    if not out:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z.astype(np.int16), np.zeros(0), np.zeros(0, dtype=bool)
    return tuple(np.concatenate([o[k] for o in out]) for k in range(5))


def _hash_pairs(a, b):
    """A deterministic pseudo-random 64-bit key for each (a, b) (splitmix64 of a * 2^32 + b)."""
    x = (np.asarray(a, dtype=np.uint64) << np.uint64(32)) ^ np.asarray(b, dtype=np.uint64)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _sample_bands(src, dst, dist, bent, *, radius, n_bands, per_band):
    """For each source, up to ``per_band`` of its pairs in each distance band
    ``((k-1) radius/n_bands, k radius/n_bands]``, chosen by :func:`_hash_pairs`. Returns the kept
    ``(src, dst, dist, bent)``."""
    if src.size == 0 or per_band <= 0:
        return src[:0], dst[:0], dist[:0], bent[:0]
    band = np.clip(np.ceil(dist * (n_bands / radius)).astype(np.int64), 1, n_bands)
    key = _hash_pairs(np.minimum(src, dst), np.maximum(src, dst))
    order = np.lexsort((key, band, src))
    grp = src[order] * (n_bands + 1) + band[order]
    start = np.ones(order.size, dtype=bool)
    start[1:] = grp[1:] != grp[:-1]
    first = np.maximum.accumulate(np.where(start, np.arange(order.size), 0))
    keep = order[(np.arange(order.size) - first) < per_band]
    return src[keep], dst[keep], dist[keep], bent[keep]


def mesh_edges(vertices, faces):
    """The unique edges ``(i, j)`` (i < j) of a triangle list and their lengths."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    v = np.asarray(vertices, dtype=float)
    return e[:, 0], e[:, 1], np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)


def pick_sources(candidates, fraction):
    """A deterministic, spatially unbiased subset of about ``fraction`` of ``candidates`` (by a
    hash of the vertex number; at least one)."""
    candidates = np.asarray(candidates, dtype=np.int64)
    if fraction >= 1 or candidates.size == 0:
        return candidates
    key = _hash_pairs(candidates, np.full(candidates.size, 0x5EED, dtype=np.int64))
    keep = key < np.uint64(int(max(fraction, 0.0) * 2.0 ** 64) - 1)
    return candidates[keep] if keep.any() else candidates[:1]


def neighbour_pairs(vertices, faces, *, radius=7.0, n_bands=7, per_band=12,
                    source_fraction=0.25, cancelled=None, progress=None) -> NeighbourPairs:
    """The neighbour pairs of a patch for the metric terms: every mesh edge (its length, exact)
    and, from a hash-chosen ``source_fraction`` of the vertices, up to ``per_band`` geodesic
    neighbours in each of ``n_bands`` distance bands out to ``radius`` mm
    (:func:`geodesic_neighbourhoods`). The defaults mirror mris_flatten's ("-distances 7 12":
    12 neighbours at each distance out to 7, which at FreeSurfer's ~1 mm vertex spacing is
    ~7 mm). A pair found from both ends keeps the mean of the two distances, and is ``bent`` if
    either route was."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    used = np.unique(f.ravel())
    sources = pick_sources(used, source_fraction)
    kept = []

    def collect(s, t, ring, d, b):
        far = ring >= 2
        kept.append(_sample_bands(s[far], t[far], d[far], b[far], radius=radius,
                                  n_bands=n_bands, per_band=per_band))

    geodesic_neighbourhoods(v, f, radius, sources=sources, cancelled=cancelled,
                            progress=progress, collect=collect)
    ei, ej, ed = mesh_edges(v, f)
    s = np.concatenate([ei] + [k[0] for k in kept])
    t = np.concatenate([ej] + [k[1] for k in kept])
    d = np.concatenate([ed] + [k[2] for k in kept])
    b = np.concatenate([np.zeros(ei.size, dtype=bool)] + [k[3] for k in kept])
    lo, hi = np.minimum(s, t), np.maximum(s, t)
    n = v.shape[0]
    uniq, inv = np.unique(lo * n + hi, return_inverse=True)
    inv = np.ravel(inv)
    sums = np.bincount(inv, weights=d, minlength=uniq.size)
    counts = np.bincount(inv, minlength=uniq.size)
    bent = np.bincount(inv, weights=b.astype(float), minlength=uniq.size) > 0
    return NeighbourPairs(i=uniq // n, j=uniq % n, d=sums / counts, bent=bent,
                          radius=float(radius), n_bands=int(n_bands), per_band=int(per_band),
                          source_fraction=float(source_fraction))


def dijkstra_to(g, start, targets):
    """dijkstra.cpp's distances from node ``start`` (:func:`mrpytools.flatmesh.mesh.dijkstra`:
    the start node gets ``mxGetEps()``, every distance is the sum along the edges of the sparse
    matrix ``g``), computed only until every node of ``targets`` is settled. The targets'
    distances are exactly those of the full run (a node's distance is final once it leaves the
    heap); the other entries are upper bounds, or Inf. calcDist asks for a few points on a whole
    hemisphere, where the full run would settle 100k+ nodes per point."""
    import heapq
    import math
    from .mesh import DBL_EPS
    n = g.shape[0]
    want = {int(t) for t in np.ravel(np.asarray(targets, dtype=np.int64))}
    indptr = g.indptr.tolist()
    idx = g.indices.tolist()
    w = g.data.astype(float).tolist()
    dist = [math.inf] * n
    dist[int(start)] = DBL_EPS
    heap = [(DBL_EPS, int(start))]
    done = bytearray(n)
    pop, push = heapq.heappop, heapq.heappush
    while heap and want:
        d, u = pop(heap)
        if done[u]:
            continue
        done[u] = 1
        want.discard(u)
        for k in range(indptr[u], indptr[u + 1]):
            nd = d + w[k]
            v = idx[k]
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    return np.array(dist)
