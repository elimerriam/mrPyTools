"""Conformal flattening: least-squares conformal maps with a free boundary.

Lévy, Petitjean, Ray & Maillot (2002), "Least squares conformal maps for automatic texture atlas
generation", ACM TOG 21(3):362. A map U = u + iv of a triangle, laid out in its own plane with
complex coordinates z, is conformal where it is holomorphic, dU/dz̄ = 0; for a piecewise-linear
map ``dU/dz̄ = i/(4A) * sum_k U_k (z_{k+2} - z_{k+1})`` on a triangle of area A, so the
conformal energy ``sum_T A_T |dU/dz̄|^2`` -- (Dirichlet energy - area)/2 -- is
``sum_T |sum_k U_k W_k|^2 / (16 A_T)``, a Hermitian quadratic form in the vertex values. With two
vertices pinned (two boundary vertices far apart, as Lévy et al. do) the minimiser is unique; the
rest of the boundary is free, so it settles where the map is as conformal as the mesh allows: a
developable patch comes out exactly isometric (up to scale), a curved one with the angles kept
and the areas changed. The system is solved with a sparse Cholesky factorization
(:mod:`.cholesky`) and refined against the matrix; the result is scaled so that the flat area
equals the patch's 3-D area (mm) and centred.
"""

from __future__ import annotations

import numpy as np

from .cholesky import SparseCholesky, csr_matvec
from .patch import place_unused, signed_areas
from .sparse import CSRMatrix, gather_rows

__all__ = ["conformal_energy_matrix", "lscm", "farthest_pair", "mean_value_weights", "untangle",
           "tutte_embedding"]


def conformal_energy_matrix(vertices, faces):
    """The Hermitian matrix H with ``U^H H U = sum_T |sum_k W_k U_k|^2 / (2 * 2A_T)`` -- 8 times
    the conformal energy -- for consistently oriented triangles (degenerate ones, of zero area,
    are left out). Returns ``(H, good)``: H as a complex :class:`CSRMatrix`, ``good`` the mask of
    triangles used."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    l1 = np.linalg.norm(e1, axis=1)
    nrm = np.cross(e1, e2)
    a2 = np.linalg.norm(nrm, axis=1)                    # twice the area
    good = (a2 > 1e-12 * max(float(np.median(a2)) if a2.size else 0.0, 1e-300)) & (l1 > 0)
    f, e1, e2, l1, nrm, a2 = f[good], e1[good], e2[good], l1[good], nrm[good], a2[good]
    xaxis = e1 / l1[:, None]
    yaxis = np.cross(nrm, e1) / (a2 * l1)[:, None]
    z1 = l1.astype(complex)
    z2 = np.sum(e2 * xaxis, axis=1) + 1j * np.sum(e2 * yaxis, axis=1)
    w = np.stack([z2 - z1, -z2, z1], axis=1) / np.sqrt(a2)[:, None]     # W_k / sqrt(2A)
    rows = np.repeat(f, 3, axis=1).ravel()               # j of each (j, k) pair
    cols = np.tile(f, (1, 3)).ravel()                    # k
    vals = (np.conj(np.repeat(w, 3, axis=1)) * np.tile(w, (1, 3))).ravel()
    n = v.shape[0]
    return CSRMatrix.from_coo(rows, cols, vals, (n, n)), good


def mean_value_weights(vertices, faces) -> CSRMatrix:
    """Floater's mean value weights (2003, "Mean value coordinates", CAGD 20:19): ``w_ij =
    (tan(a/2) + tan(b/2)) / |v_i - v_j|`` with a, b the angles at i of the two triangles on edge
    ij. Positive whatever the triangles' shapes, and they reproduce linear functions on a plane,
    so a mesh embedded with them (each vertex the weighted mean of its neighbours, the boundary
    on a convex polygon) has no triangle turned over (Tutte 1963, Floater 2003)."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, l_ = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        e1, e2 = v[j] - v[i], v[l_] - v[i]
        n1, n2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.clip(np.sum(e1 * e2, axis=1) / (n1 * n2), -1.0, 1.0)
            half = np.tan(np.arccos(cos) / 2)
            rows += [i, i]
            cols += [j, l_]
            vals += [half / n1, half / n2]
    vals = np.concatenate(vals)
    vals[~np.isfinite(vals)] = 0.0
    n = v.shape[0]
    return CSRMatrix.from_coo(np.concatenate(rows), np.concatenate(cols), vals, (n, n))


def _harmonic_fill(xy, weights: CSRMatrix, free):
    """``xy`` with the vertices ``free`` moved to the weighted means of their neighbours (all
    others held): the sparse system ``x_i sum_j w_ij - sum_{j free} w_ij x_j = sum_{j held} w_ij
    x_j``, solved by BiCGSTAB (an M-matrix: it converges)."""
    from .sparse import bicgstab
    xy = np.array(xy, dtype=float)
    free = np.asarray(free, dtype=np.int64)
    if not free.size:
        return xy
    n = xy.shape[0]
    index = np.full(n, -1, dtype=np.int64)
    index[free] = np.arange(free.size)
    sub = weights.submatrix(free, np.arange(n))
    rows = sub.row_of_entry()
    held = index[sub.indices] < 0
    diag = sub.row_sums()
    a = CSRMatrix.from_coo(np.r_[rows[~held], np.arange(free.size)],
                           np.r_[index[sub.indices[~held]], np.arange(free.size)],
                           np.r_[-sub.data[~held], diag], (free.size, free.size))
    for k in range(2):
        b = np.bincount(rows[held], weights=sub.data[held] * xy[sub.indices[held], k],
                        minlength=free.size)
        x, _ = bicgstab(a.matvec, b, xy[free, k], rtol=1e-12)
        xy[free, k] = x
    return xy


def untangle(xy, vertices, faces, *, held=None, max_rings=25, weights=None):
    """Repair triangles of a flat layout that turned over: the vertices of the folded triangles,
    grown ring by ring, are re-embedded with mean value weights (:func:`mean_value_weights`)
    inside the ring around them, which stays where it is -- a local Tutte embedding, without
    folds once that ring is (nearly) convex, as it becomes a few rings out in a smooth map. The
    region grows until no triangle is turned over (at most ``max_rings`` rings). ``held``: a
    mask of vertices never moved (the patch boundary). Returns ``(xy, n_folds_before,
    n_folds_after, n_moved)``."""
    from .geodesic import mesh_adjacency
    from .patch import fold_count
    f = np.asarray(faces, dtype=np.int64)
    xy = np.asarray(xy, dtype=float)
    before = fold_count(xy, f)
    if not before:
        return xy, 0, 0, 0
    n = xy.shape[0]
    held = np.zeros(n, dtype=bool) if held is None else np.asarray(held, dtype=bool)
    weights = mean_value_weights(vertices, f) if weights is None else weights
    adj = mesh_adjacency(n, f)
    a2 = signed_areas(xy, f)
    sign = 1.0 if a2.sum() >= 0 else -1.0
    region = np.zeros(n, dtype=bool)
    region[f[sign * a2 <= 0].ravel()] = True
    best = (before, xy, 0)
    for _ in range(max_rings):
        pos, _w = gather_rows(adj.indptr, np.flatnonzero(region))
        region[adj.indices[pos]] = True                     # one ring out
        free = np.flatnonzero(region & ~held)
        out = _harmonic_fill(xy, weights, free)
        folds = fold_count(out, f)
        if folds < best[0]:
            best = (folds, out, free.size)
        if folds == 0:
            break
        # the new folds (if any) join the region
        a2 = signed_areas(out, f)
        region[f[sign * a2 <= 0].ravel()] = True
    return best[1], before, best[0], best[2]


def tutte_embedding(vertices, faces, boundary=None, *, weights=None):
    """A layout without folds: the boundary loop of the triangles (:func:`~.patch.boundary_loop`,
    in order; ``boundary`` is not needed) evenly spaced around a circle, every other vertex at the
    mean-value-weighted mean of its neighbours (Floater 2003) -- mrFlatMesh's construction with
    positive weights and no two boundary vertices at one point. Scaled to the 3-D area. The
    fallback start of the distance-preserving method."""
    from .patch import boundary_loop
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n = v.shape[0]
    boundary = boundary_loop(f)
    ang = 2 * np.pi * np.arange(boundary.size) / boundary.size
    xy = np.zeros((n, 2))
    xy[boundary] = np.column_stack([np.cos(ang), np.sin(ang)])
    used = np.zeros(n, dtype=bool)
    used[f.ravel()] = True
    on_b = np.zeros(n, dtype=bool)
    on_b[boundary] = True
    weights = mean_value_weights(v, f) if weights is None else weights
    xy = _harmonic_fill(xy, weights, np.flatnonzero(used & ~on_b))
    a2 = signed_areas(xy, f)
    if a2.sum() < 0:
        xy[:, 1] = -xy[:, 1]
        a2 = -a2
    a3 = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]),
                              axis=1).sum()
    return xy * np.sqrt(a3 / a2.sum())


def farthest_pair(points, candidates, max_candidates=2000):
    """The two of ``candidates`` farthest apart (Euclidean), searched among at most
    ``max_candidates`` of them evenly spaced."""
    c = np.asarray(candidates, dtype=np.int64)
    if c.size > max_candidates:
        c = c[np.linspace(0, c.size - 1, max_candidates).round().astype(np.int64)]
    p = np.asarray(points, dtype=float)[c]
    d2 = np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=2)
    k = int(np.argmax(d2))
    return int(c[k // c.size]), int(c[k % c.size])


def lscm(vertices, faces, *, boundary=None, conn=None, ordering_coords=None, refine=2):
    """The least-squares conformal map of a patch: ``vertices`` (n x 3, mm), ``faces``
    consistently oriented. Pins the two ``boundary`` vertices farthest apart (default: those of
    the edges used once), solves for the others, scales the layout to the 3-D area and centres
    it on the origin. Vertices no triangle uses are placed by :func:`~.patch.place_unused`
    (``conn``). Returns ``(xy, info)``: the n x 2 layout (mm) and a dict (pins, solver
    residual)."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n = v.shape[0]
    used = np.zeros(n, dtype=bool)
    used[f.ravel()] = True
    if boundary is None:
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1)
        u, c = np.unique(e, axis=0, return_counts=True)
        boundary = np.unique(u[c == 1].ravel())
    boundary = np.asarray(boundary, dtype=np.int64)
    boundary = boundary[used[boundary]]
    if boundary.size < 2:
        boundary = np.flatnonzero(used)
    p, q = farthest_pair(v, boundary)
    h, good = conformal_energy_matrix(v, f)
    free = np.flatnonzero(used)
    free = free[(free != p) & (free != q)]
    index = np.full(n, -1, dtype=np.int64)
    index[free] = np.arange(free.size)
    uq = float(np.linalg.norm(v[q] - v[p]))                # U_p = 0, U_q = |pq|
    hff = h.submatrix(free, free)
    # right-hand side -H[free, q] U_q, with H[free, q] = conj(H[q, free])
    k0, k1 = h.indptr[q], h.indptr[q + 1]
    cols, vals = h.indices[k0:k1], h.data[k0:k1]
    rhs = np.zeros(free.size, dtype=complex)
    sel = index[cols] >= 0
    rhs[index[cols[sel]]] = -np.conj(vals[sel]) * uq
    coords = v if ordering_coords is None else np.asarray(ordering_coords, dtype=float)
    chol = SparseCholesky(hff, coords[free], leaf_size=128)
    sol = chol.solve(rhs, refine=refine)
    relres = float(np.linalg.norm(rhs - csr_matvec(hff, sol)) / max(np.linalg.norm(rhs), 1e-300))
    z = np.zeros(n, dtype=complex)
    z[free] = sol
    z[q] = uq
    xy = np.column_stack([z.real, z.imag])
    area2 = signed_areas(xy, f).sum()
    a3 = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]),
                              axis=1).sum()
    if area2 < 0:                       # (never seen: the map preserves the faces' orientation)
        xy[:, 1] = -xy[:, 1]
        area2 = -area2
    xy *= np.sqrt(a3 / area2) if area2 > 0 else 1.0
    w = np.zeros(n)
    np.add.at(w, f.ravel(), np.repeat(np.abs(signed_areas(xy, f)), 3))
    xy -= (w @ xy) / max(w.sum(), 1e-300)
    xy = place_unused(xy, used, conn)
    return xy, {"pins": (p, q), "relres": relres, "degenerate": int(np.sum(~good))}
