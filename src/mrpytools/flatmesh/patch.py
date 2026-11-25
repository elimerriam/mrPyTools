"""The cut patch that every flattening method receives, and geometry shared by the methods.

makeFlat cuts a patch out of the mid-depth surface -- the vertices within a geodesic radius of the
clicked point, mrFlatMesh's cut (flatten.py :func:`~.flatten.cut_patch_mfm`) -- and hands it, as
a :class:`Patch`, to the flattening method the user chose (:mod:`.methods`). Helpers here:

* :func:`orient_faces`: mrFlatMesh lists each triangle's vertices sorted (findUniqueFaceIndexList),
  so their winding is mixed; the methods and the distortion measures need one orientation, which
  is propagated from triangle to triangle across shared edges;
* :func:`signed_areas`, :func:`face_areas`, :func:`flip_time` (the step at which a triangle
  would turn over, Smith & Schaefer 2015, "Bijective parameterization with free boundaries", ACM
  TOG 34(4):70), :func:`fold_count`;
* :func:`align_rotation`: the rotation (no scaling, no reflection) and translation that best
  match one layout to another (two-dimensional Procrustes / Kabsch);
* :func:`place_unused`: positions for patch vertices that no triangle uses (mrFlatMesh's cut
  sometimes keeps a perimeter vertex whose triangles all reach outside the patch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .sparse import CSRMatrix

__all__ = ["Patch", "orient_faces", "signed_areas", "face_areas", "fold_count", "flip_time",
           "align_rotation", "place_unused", "boundary_loop"]


def orient_faces(faces):
    """The triangles with their vertices reordered so that every two triangles sharing an edge
    traverse it in opposite directions (each connected piece keeps the orientation of its first
    triangle). Returns ``(faces, conflicts)``: ``conflicts`` counts edges whose two triangles
    could not be made consistent (non-orientable or non-manifold pieces; 0 for a patch)."""
    f = np.asarray(faces, dtype=np.int64)
    nf = f.shape[0]
    if nf == 0:
        return f.copy(), 0
    a = f.ravel()
    b = f[:, [1, 2, 0]].ravel()
    face_of = np.repeat(np.arange(nf, dtype=np.int64), 3)
    n = int(f.max()) + 1
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    forward = a < b
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = ks[1:] == ks[:-1]
    h1, h2 = order[:-1][same], order[1:][same]
    f1, f2 = face_of[h1], face_of[h2]
    # +1: the two triangles are consistent as listed (opposite directions), -1: one must flip
    rel = np.where(forward[h1] != forward[h2], 1, -1).astype(np.int8)
    nb = CSRMatrix.from_coo(np.r_[f1, f2], np.r_[f2, f1], np.r_[rel, rel].astype(float),
                            (nf, nf), drop_zeros=False)
    sign = np.zeros(nf, dtype=np.int8)
    for seed in range(nf):
        if sign[seed]:
            continue
        sign[seed] = 1
        frontier = np.array([seed], dtype=np.int64)
        while frontier.size:
            starts, ends = nb.indptr[frontier], nb.indptr[frontier + 1]
            cnt = ends - starts
            if not cnt.sum():
                break
            pos = np.repeat(starts - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())
            src = np.repeat(frontier, cnt)
            dst = nb.indices[pos]
            want = (sign[src] * nb.data[pos]).astype(np.int8)
            new = sign[dst] == 0
            dst, want = dst[new], want[new]
            if not dst.size:
                break
            uniq, first = np.unique(dst, return_index=True)
            sign[uniq] = want[first]
            frontier = uniq
    out = f.copy()
    flip = sign < 0
    out[flip] = out[flip][:, [0, 2, 1]]
    conflicts = int(np.sum(sign[f1] * sign[f2] * rel < 0))
    return out, conflicts


def signed_areas(xy, faces):
    """The signed area of each triangle of a 2-D layout (positive counterclockwise)."""
    p = np.asarray(xy, dtype=float)[np.asarray(faces, dtype=np.int64)]
    d1 = p[:, 1] - p[:, 0]
    d2 = p[:, 2] - p[:, 0]
    return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def face_areas(vertices, faces):
    """The area of each triangle of a 3-D mesh."""
    p = np.asarray(vertices, dtype=float)[np.asarray(faces, dtype=np.int64)]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def fold_count(xy, faces) -> int:
    """Triangles of a layout turned over: signed area <= 0 against the orientation of most of
    the area (faces consistently oriented)."""
    a = signed_areas(xy, faces)
    total = a.sum()
    return int(np.sum(a <= 0)) if total >= 0 else int(np.sum(a >= 0))


def flip_time(xy, step, faces):
    """The smallest t > 0 at which a triangle of ``xy + t * step`` has zero area (inf if none),
    for a layout whose triangles all have positive area: the first positive root of each
    triangle's area, a quadratic in t."""
    f = np.asarray(faces, dtype=np.int64)
    p = np.asarray(xy, dtype=float)[f]
    q = np.asarray(step, dtype=float)[f]
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]

    def cross(u, w):
        return u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]

    c = cross(d1, d2)                         # twice the area now (> 0)
    b = cross(d1, e2) + cross(e1, d2)
    a = cross(e1, e2)
    t = np.full(f.shape[0], np.inf)
    small = np.abs(a) <= 1e-14 * (np.abs(b) + np.abs(c))
    lin = small & (b < 0)
    t[lin] = -c[lin] / b[lin]
    quad = ~small
    disc = b * b - 4 * a * c
    ok = quad & (disc >= 0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    qq = -0.5 * (b + np.where(b >= 0, sq, -sq))
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(ok, qq / a, np.inf)
        r2 = np.where(ok & (qq != 0), c / qq, np.inf)
    r1 = np.where(r1 > 0, r1, np.inf)
    r2 = np.where(r2 > 0, r2, np.inf)
    t[quad] = np.minimum(r1, r2)[quad]
    return float(t.min()) if t.size else np.inf


def boundary_loop(faces):
    """The longest boundary loop of a triangle mesh -- the vertices on edges used by one
    triangle, in order along the loop. Empty for a closed mesh."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    if not b.size:
        return np.zeros(0, dtype=np.int64)
    nbrs = {}
    for a_, b_ in b.tolist():
        nbrs.setdefault(a_, []).append(b_)
        nbrs.setdefault(b_, []).append(a_)
    seen, best = set(), []
    for start in sorted(nbrs):
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [x for x in nbrs[cur] if x != prev and x not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        if len(loop) > len(best):
            best = loop
    return np.asarray(best, dtype=np.int64)


def align_rotation(xy, ref, weights=None):
    """``xy`` rotated (a proper rotation: no scaling, no reflection) and translated to best match
    ``ref`` in the (weighted) least-squares sense. Returns ``(aligned, angle)``, angle in
    radians."""
    xy = np.asarray(xy, dtype=float)
    ref = np.asarray(ref, dtype=float)
    w = np.ones(xy.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    cx, cr = w @ xy, w @ ref
    x0, r0 = xy - cx, ref - cr
    dot = np.sum(w * (x0[:, 0] * r0[:, 0] + x0[:, 1] * r0[:, 1]))
    crs = np.sum(w * (x0[:, 0] * r0[:, 1] - x0[:, 1] * r0[:, 0]))
    angle = float(np.arctan2(crs, dot))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return x0 @ rot.T + cr, angle


def place_unused(xy, used, conn: CSRMatrix | None):
    """Positions for the vertices no triangle uses (``~used``): the mean of their neighbours in
    the connection matrix that have one, repeatedly; any left over go to the centroid."""
    xy = np.array(xy, dtype=float)
    todo = np.flatnonzero(~np.asarray(used, dtype=bool))
    if not todo.size:
        return xy
    placed = np.asarray(used, dtype=bool).copy()
    while todo.size and conn is not None:
        progress = False
        for k in todo:
            nb = conn.indices[conn.indptr[k]:conn.indptr[k + 1]]
            nb = nb[placed[nb]]
            if nb.size:
                xy[k] = xy[nb].mean(axis=0)
                placed[k] = True
                progress = True
        todo = np.flatnonzero(~placed)
        if not progress:
            break
    if todo.size:
        xy[todo] = xy[placed].mean(axis=0) if placed.any() else 0.0
    return xy


@dataclass(eq=False)
class Patch:
    """The cut patch, as every flattening method receives it.

    * ``vertices`` (n x 3, mm): the mid-depth surface's vertices of the patch (mrFlatMesh's
      ``uniqueVertices`` times the voxel size);
    * ``faces`` (F x 3, 0-based): its triangles, consistently oriented (:func:`orient_faces`);
    * ``boundary``: the perimeter vertices in order (mrFlatMesh's orderedUniquePerimeterPoints);
    * ``conn``: mrFlatMesh's connection matrix of the patch (or None);
    * ``cut``: mrFlatMesh's cut (:class:`~.flatten.CutPatch`), which its own solve needs;
    * ``reference``: mrFlatMesh's flat coordinates of the patch, once computed (the methods
      use them to order their sparse factorizations; makeFlat to orient their results);
    * ``cache``: what a method computes that another may reuse (the conformal map, the
      geodesic neighbour pairs)."""
    vertices: np.ndarray
    faces: np.ndarray
    boundary: np.ndarray
    conn: CSRMatrix | None = None
    cut: Any = None
    reference: np.ndarray | None = None
    cache: dict = field(default_factory=dict)

    @classmethod
    def from_mesh(cls, vertices, faces, *, boundary=None, conn=None, cut=None, reference=None):
        """A patch from a 3-D triangle mesh (any winding; the vertices in mm). ``boundary``:
        default the boundary loop, in order (:func:`boundary_loop`)."""
        v = np.asarray(vertices, dtype=float)
        f, _ = orient_faces(faces)
        if reference is not None and signed_areas(reference, f).sum() < 0:
            f = f[:, [0, 2, 1]]
        if boundary is None:
            boundary = boundary_loop(f)
        return cls(vertices=v, faces=f, boundary=np.asarray(boundary, dtype=np.int64), conn=conn,
                   cut=cut, reference=reference)

    @property
    def n(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def used(self) -> np.ndarray:
        """Vertices in at least one triangle."""
        u = np.zeros(self.n, dtype=bool)
        u[self.faces.ravel()] = True
        return u

    @property
    def areas(self) -> np.ndarray:
        """The 3-D area of each triangle (mm^2)."""
        if "areas" not in self.cache:
            self.cache["areas"] = face_areas(self.vertices, self.faces)
        return self.cache["areas"]

    def ordering_coords(self):
        """Coordinates for the nested-dissection orderings: the mrFlatMesh layout if known (a
        planar layout gives the smallest separators), else the 3-D vertices."""
        return self.reference if self.reference is not None else self.vertices

    def neighbour_pairs(self, *, cancelled=None, progress=None, **options):
        """The geodesic neighbour pairs (:func:`.geodesic.neighbour_pairs`), computed once per
        set of options."""
        from .geodesic import neighbour_pairs
        key = ("pairs",) + tuple(sorted(options.items()))
        if key not in self.cache:
            self.cache[key] = neighbour_pairs(self.vertices, self.faces, cancelled=cancelled,
                                              progress=progress, **options)
        return self.cache[key]
