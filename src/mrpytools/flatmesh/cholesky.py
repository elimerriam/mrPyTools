"""A sparse Cholesky factorization for the flattening methods (no scipy).

The conformal map (least-squares conformal maps, :mod:`.methods`) is one sparse Hermitian
positive definite system on the mesh of the patch, and the distance-preserving method
preconditions every step with a sparse symmetric positive definite matrix of the same pattern.
Conjugate gradients alone converge slowly on these systems -- the condition number grows with the
number of vertices, and skinny triangles make the cotangent weights of the conformal energy large
-- so they are factored instead: a direct solve of the conformal system costs about a second for
a 40k-vertex patch, and each preconditioning step a few tens of milliseconds.

The factorization is multifrontal with a nested-dissection ordering (George 1973; Duff & Reid
1983; Liu 1992, "The multifrontal method for sparse matrix solution: theory and practice", SIAM
Review 34:82-109):

* :func:`nested_dissection`: the vertices are split recursively by their coordinates -- at the
  median along the principal axis -- and the vertices on one side that touch the other side form
  the separator, eliminated after both halves. A planar mesh (the patch laid out flat by
  mrFlatMesh, or its 3-D coordinates) gives separators of about sqrt(n) vertices, so the factor
  has about n log n entries.
* :class:`SparseCholesky`: each node of the dissection tree assembles a dense frontal matrix --
  its own rows of the matrix, plus the update matrices its children pass up --, factors the block
  of the vertices it eliminates with LAPACK (numpy.linalg.cholesky) and passes the Schur
  complement on the remaining (boundary) vertices to its parent. The inverse of each diagonal
  block is kept (numpy has no triangular solve), so a solve is a sequence of dense matrix
  products; :meth:`SparseCholesky.solve` refines once against the matrix when asked.

Works for real symmetric and complex Hermitian matrices (:class:`~.sparse.CSRMatrix` with both
triangles stored).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sparse import CSRMatrix, gather_rows

__all__ = ["nested_dissection", "SparseCholesky", "pcg", "csr_matvec"]


@dataclass
class _Node:
    """A node of the dissection tree: the vertices it eliminates (``elim``) and its children."""
    elim: np.ndarray
    children: list


def _principal_projection(c):
    """The coordinates projected on their principal axis (largest variance)."""
    c = c - c.mean(axis=0)
    if c.shape[1] == 1:
        return c[:, 0]
    cov = c.T @ c
    w, v = np.linalg.eigh(cov)
    return c @ v[:, -1]


def nested_dissection(adj: CSRMatrix, coords, *, leaf_size=256):
    """A nested-dissection ordering of the graph ``adj`` (a symmetric pattern) whose vertices are
    at ``coords`` (n x d). Returns ``(order, nodes)``: ``order`` the vertices in elimination
    order and ``nodes`` the dissection tree in post-order (children before parents; the last is
    the root), each node eliminating ``order[start:end]`` for consecutive ranges.

    Each domain larger than ``leaf_size`` is split at the median of the projection on its
    principal axis; of the two one-sided separators (the vertices of either half adjacent to the
    other half) the smaller is taken: removing it disconnects the halves. A domain that falls
    apart into pieces is still split by coordinates, which keeps the separators small."""
    n = adj.shape[0]
    coords = np.asarray(coords, dtype=float).reshape(n, -1)
    indptr, indices = adj.indptr, adj.indices
    side = np.zeros(n, dtype=np.int8)
    nodes: list[_Node] = []

    def separator(members, mark):
        """The vertices of ``members`` with a neighbour marked ``mark``."""
        pos, which = gather_rows(indptr, members)
        hit = side[indices[pos]] == mark
        return np.unique(members[which[hit]])

    def build(idx):
        # returns the index (into nodes) of the subtree's root, appending in post-order
        if idx.size <= leaf_size:
            nodes.append(_Node(elim=idx, children=[]))
            return len(nodes) - 1
        proj = _principal_projection(coords[idx])
        order = np.argsort(proj, kind="stable")
        half = idx.size // 2
        left, right = idx[order[:half]], idx[order[half:]]
        side[left] = 1
        side[right] = 2
        sep_l = separator(left, 2)
        sep_r = separator(right, 1)
        if sep_l.size <= sep_r.size:
            sep, a, b = sep_l, np.setdiff1d(left, sep_l, assume_unique=True), right
        else:
            sep, a, b = sep_r, left, np.setdiff1d(right, sep_r, assume_unique=True)
        side[idx] = 0
        children = [build(np.sort(part)) for part in (a, b) if part.size]
        nodes.append(_Node(elim=np.sort(sep), children=children))
        return len(nodes) - 1

    build(np.arange(n, dtype=np.int64))
    order = np.concatenate([nd.elim for nd in nodes]) if nodes else np.zeros(0, np.int64)
    if order.size != n or np.unique(order).size != n:
        raise RuntimeError("(nested_dissection) the ordering does not cover each vertex once")
    return order, nodes


class SparseCholesky:
    """``A = L L^H`` for a sparse symmetric (or Hermitian) positive definite :class:`CSRMatrix`
    ``a`` (both triangles stored), in a nested-dissection order built from ``coords`` (n x d,
    the vertices' positions; default: the vertex numbers, i.e. no geometry). ``ordering``: an
    ``(order, nodes)`` pair from :func:`nested_dissection` to reuse (same pattern). Raises
    numpy.linalg.LinAlgError if the matrix is not positive definite."""

    def __init__(self, a: CSRMatrix, coords=None, *, leaf_size=256, ordering=None):
        n = a.shape[0]
        if a.shape[0] != a.shape[1]:
            raise ValueError("(SparseCholesky) the matrix must be square")
        self.n = n
        self.a = a
        self.dtype = np.result_type(a.data.dtype, np.float64)
        if ordering is None:
            if coords is None:
                coords = np.arange(n, dtype=float)[:, None]
            ordering = nested_dissection(a, coords, leaf_size=leaf_size)
        self.ordering = ordering
        order, nodes = ordering
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n, dtype=np.int64)
        pos = np.full(n, -1, dtype=np.int64)
        indptr, indices, data = a.indptr, a.indices, a.data.astype(self.dtype)
        pending = {}
        self.factors = []                   # per node: (elim, bound, inv(L11), L21)
        start = 0
        for k_node, node in enumerate(nodes):
            elim = node.elim
            k = elim.size
            end = start + k
            # the boundary: later-eliminated neighbours of this node and of its subtree
            p, which = gather_rows(indptr, elim)
            cols = indices[p]
            cand = [cols[rank[cols] >= end]]
            for ch in node.children:
                cand.append(pending[ch][0])
            bound = np.unique(np.concatenate(cand)) if cand else np.zeros(0, np.int64)
            bound = bound[rank[bound] >= end]
            bound = bound[np.argsort(rank[bound], kind="stable")]
            front = np.concatenate([elim, bound])
            m = front.size
            pos[front] = np.arange(m)
            f = np.zeros((m, m), dtype=self.dtype)
            keep = rank[cols] >= start
            r_loc = which[keep]
            c_loc = pos[cols[keep]]
            vals = data[p[keep]]
            f[r_loc, c_loc] = vals
            later = c_loc >= k
            f[c_loc[later], r_loc[later]] = np.conj(vals[later])
            for ch in node.children:
                cb, upd = pending.pop(ch)
                li = pos[cb]
                f[np.ix_(li, li)] += upd
            l11 = np.linalg.cholesky(f[:k, :k])
            w = np.linalg.inv(l11)
            if m > k:
                l21 = f[k:, :k] @ w.conj().T
                pending[k_node] = (bound, f[k:, k:] - l21 @ l21.conj().T)
            else:
                l21 = np.zeros((0, k), dtype=self.dtype)
            self.factors.append((elim, bound, w, l21))
            pos[front] = -1
            start = end
        if pending:
            raise RuntimeError("(SparseCholesky) the dissection tree has more than one root")

    @property
    def nnz(self) -> int:
        """Entries stored in the factor (inverse diagonal blocks and off-diagonal blocks)."""
        return int(sum(w.size + l21.size for _, _, w, l21 in self.factors))

    def solve(self, b, *, refine=0):
        """``A \\ b`` for a vector or an n x k block. ``refine``: steps of iterative refinement
        against the matrix (each costs a matrix-vector product and a solve)."""
        b = np.asarray(b)
        vec = b.ndim == 1
        rhs = b.reshape(self.n, -1)
        x = self._solve(rhs)
        for _ in range(int(refine)):
            r = rhs - _matmat(self.a, x)
            x = x + self._solve(r)
        return x[:, 0] if vec else x

    def _solve(self, b):
        x = np.array(b, dtype=np.result_type(self.dtype, b.dtype), copy=True)
        for elim, bound, w, l21 in self.factors:            # L y = b
            y = w @ x[elim]
            x[elim] = y
            if bound.size:
                x[bound] -= l21 @ y
        for elim, bound, w, l21 in reversed(self.factors):  # L^H x = y
            r = x[elim]
            if bound.size:
                r = r - l21.conj().T @ x[bound]
            x[elim] = w.conj().T @ r
        return x


def _matmat(a: CSRMatrix, x):
    """``a @ x`` for an n x k block, real or complex (CSRMatrix.matvec keeps real data only)."""
    x = np.asarray(x)
    if not (np.iscomplexobj(a.data) or np.iscomplexobj(x)):
        return a.matvec(x)
    rows = a.row_of_entry()
    out = np.zeros((a.shape[0], x.shape[1]), dtype=np.result_type(a.data, x))
    for j in range(x.shape[1]):
        prod = a.data * x[a.indices, j]
        out[:, j] = np.bincount(rows, weights=prod.real, minlength=a.shape[0])
        out[:, j] += 1j * np.bincount(rows, weights=prod.imag, minlength=a.shape[0])
    return out


def csr_matvec(a: CSRMatrix, x):
    """``a @ x`` for a vector or an n x k block, real or complex."""
    x = np.asarray(x)
    if x.ndim == 1:
        return _matmat(a, x[:, None])[:, 0]
    return _matmat(a, x)


def pcg(matvec, b, precond, x0=None, *, rtol=1e-10, maxiter=200):
    """Preconditioned conjugate gradients for a Hermitian positive definite ``A``
    (``matvec(x) = A x``, ``precond(r) ~ A^-1 r``), one right-hand side or a block solved
    column by column. Returns ``(x, iterations, relres)`` (the worst column's)."""
    b = np.asarray(b)
    if b.ndim == 2:
        cols = [pcg(lambda v: matvec(v[:, None])[:, 0], b[:, j],
                    lambda r: precond(r[:, None])[:, 0],
                    None if x0 is None else x0[:, j], rtol=rtol, maxiter=maxiter)
                for j in range(b.shape[1])]
        return (np.stack([c[0] for c in cols], axis=1), max(c[1] for c in cols),
                max(c[2] for c in cols))
    bnorm = float(np.linalg.norm(b))
    x = np.zeros_like(b, dtype=np.result_type(b, np.float64)) if x0 is None else np.array(x0)
    if bnorm == 0:
        return x * 0, 0, 0.0
    r = b - matvec(x)
    z = precond(r)
    p = z.copy()
    rz = np.vdot(r, z)
    it = 0
    relres = float(np.linalg.norm(r)) / bnorm
    while relres > rtol and it < maxiter:
        q = matvec(p)
        alpha = rz / np.vdot(p, q)
        x = x + alpha * p
        r = r - alpha * q
        relres = float(np.linalg.norm(r)) / bnorm
        it += 1
        if relres <= rtol:
            break
        z = precond(r)
        rz_new = np.vdot(r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, it, relres
