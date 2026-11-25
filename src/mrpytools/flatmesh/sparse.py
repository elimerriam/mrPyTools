"""A small compressed-sparse-row matrix and the iterative solver mrFlatMesh needs (no scipy).

mrFlatMesh keeps its meshes in MATLAB sparse matrices: the connection matrix, the edge lengths
(find3DNeighbourDists.m) and the weighted connection matrix whose internal block gives the
flattening equation ``X = (speye(size(N)) - N) \\ (P * X_zero)`` (flattenSurfaceMFM.m). The port
keeps them as :class:`CSRMatrix` -- numpy index arrays, rows in order, column indices sorted
within each row, no explicit zeros (MATLAB's sparse drops them too) -- and replaces MATLAB's
backslash (UMFPACK's sparse LU) by :func:`bicgstab`: the system is not symmetric (each row of N
is normalised by its own node's weights, so no diagonal scaling symmetrises it), which rules out
conjugate gradients. The solution therefore agrees with MATLAB's to the solver's tolerance, not
bit for bit (tests/test_flatmesh.py compares it with a dense direct solve).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CSRMatrix", "SolveInfo", "bicgstab", "gather_rows"]


def gather_rows(indptr, rows):
    """The positions (into ``indices``/``data``) of every entry of ``rows`` of a CSR matrix, row
    after row, and the row number of each: ``(positions, which_row)`` -- MATLAB's
    ``find(M(rows,:))`` without the column-major reordering."""
    rows = np.asarray(rows, dtype=np.int64)
    starts = indptr[rows]
    lengths = indptr[rows + 1] - starts
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    which = np.repeat(np.arange(len(rows), dtype=np.int64), lengths)
    first = np.cumsum(lengths) - lengths
    positions = np.arange(total, dtype=np.int64) - np.repeat(first, lengths) + np.repeat(starts,
                                                                                          lengths)
    return positions, which


class CSRMatrix:
    """An ``n_rows x n_cols`` sparse matrix: ``indptr`` (n_rows+1), ``indices`` (column of each
    entry, sorted within a row) and ``data``. Built with :meth:`from_coo`, which sums duplicate
    entries and drops zeros as MATLAB's ``sparse(i,j,s,m,n)`` does."""

    __slots__ = ("indptr", "indices", "data", "shape", "_rows", "_ell")

    def __init__(self, indptr, indices, data, shape):
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.data = np.asarray(data)
        self.shape = (int(shape[0]), int(shape[1]))
        self._rows = None
        self._ell = None

    def __repr__(self):
        return f"<CSRMatrix {self.shape[0]}x{self.shape[1]}, {self.nnz} entries>"

    @property
    def nnz(self) -> int:
        return int(self.indices.size)

    @classmethod
    def from_coo(cls, rows, cols, vals, shape, *, drop_zeros=True):
        """``sparse(rows, cols, vals, m, n)`` with 0-based indices: duplicates are summed (in
        the order given), then zeros dropped (``drop_zeros``)."""
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        vals = np.broadcast_to(np.asarray(vals), rows.shape).ravel()
        m, n = int(shape[0]), int(shape[1])
        key = rows * n + cols
        order = np.argsort(key, kind="stable")
        key = key[order]
        vals = vals[order]
        if key.size:
            first = np.ones(key.size, dtype=bool)
            first[1:] = key[1:] != key[:-1]
            if not first.all():
                starts = np.flatnonzero(first)
                vals = np.add.reduceat(vals, starts)
                key = key[first]
        if drop_zeros and key.size:
            keep = vals != 0
            key, vals = key[keep], vals[keep]
        r = key // n
        c = key - r * n
        indptr = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(np.bincount(r, minlength=m), out=indptr[1:])
        return cls(indptr, c, vals, (m, n))

    def row_of_entry(self) -> np.ndarray:
        """The row number of each stored entry (cached)."""
        if self._rows is None:
            self._rows = np.repeat(np.arange(self.shape[0], dtype=np.int64),
                                   np.diff(self.indptr))
        return self._rows

    def with_data(self, data):
        """The same pattern with other values (no zeros are dropped)."""
        out = CSRMatrix(self.indptr, self.indices, data, self.shape)
        out._rows = self._rows
        return out

    def row_counts(self) -> np.ndarray:
        """Number of stored entries in each row."""
        return np.diff(self.indptr)

    def row_sums(self) -> np.ndarray:
        """``sum(M, 2)``, each row summed in increasing column order (as MATLAB walks a sparse
        matrix column by column) -- one pass per position in the row, vectorised over rows."""
        counts = self.row_counts()
        out = np.zeros(self.shape[0], dtype=float)
        if not counts.size or counts.max() == 0:
            return out
        k_of_entry = np.arange(self.nnz, dtype=np.int64) - np.repeat(self.indptr[:-1], counts)
        rows = self.row_of_entry()
        for k in range(int(counts.max())):
            sel = k_of_entry == k
            out[rows[sel]] += self.data[sel]
        return out

    def submatrix(self, rows, cols):
        """``M(rows, cols)`` for index lists without repeats: rows and columns renumbered in the
        order given (columns sorted again within each row)."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        lookup = np.full(self.shape[1], -1, dtype=np.int64)
        lookup[cols] = np.arange(cols.size, dtype=np.int64)
        pos, which = gather_rows(self.indptr, rows)
        new_col = lookup[self.indices[pos]]
        keep = new_col >= 0
        pos, which, new_col = pos[keep], which[keep], new_col[keep]
        order = np.lexsort((new_col, which))
        which, new_col, vals = which[order], new_col[order], self.data[pos][order]
        indptr = np.zeros(rows.size + 1, dtype=np.int64)
        np.cumsum(np.bincount(which, minlength=rows.size), out=indptr[1:])
        return CSRMatrix(indptr, new_col, vals, (rows.size, cols.size))

    def _ell_arrays(self):
        """The entries as k-th-entry-of-each-row slabs (ELLPACK, padded with zero weights):
        ``(data, indices)``, each (max row length) x n_rows. Built once."""
        if self._ell is None:
            counts = self.row_counts()
            width = int(counts.max()) if counts.size else 0
            k = np.arange(self.nnz, dtype=np.int64) - np.repeat(self.indptr[:-1], counts)
            data = np.zeros((width, self.shape[0]))
            idx = np.zeros((width, self.shape[0]), dtype=np.int64)
            data[k, self.row_of_entry()] = self.data
            idx[k, self.row_of_entry()] = self.indices
            self._ell = (data, idx)
        return self._ell

    def matvec(self, x):
        """``M * x`` for a vector or an n x k block. Each row is accumulated entry by entry in
        column order (one vectorised pass per position in the row: the solver's inner loop)."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 2:
            return np.stack([self.matvec(x[:, j]) for j in range(x.shape[1])], axis=1)
        data, idx = self._ell_arrays()
        if not data.shape[0]:
            return np.zeros(self.shape[0])
        y = data[0] * x[idx[0]]
        for k in range(1, data.shape[0]):
            y += data[k] * x[idx[k]]
        return y

    def toarray(self):
        """The dense matrix (for tests and small direct solves)."""
        out = np.zeros(self.shape, dtype=float)
        out[self.row_of_entry(), self.indices] = self.data
        return out


@dataclass
class SolveInfo:
    """What :func:`bicgstab` did: ``iterations`` (each costs two matrix-vector products),
    ``relres`` the final relative residual ``||b - A x|| / ||b||`` computed from the solution
    (not the recursion), ``converged`` whether it reached the tolerance, ``restarts`` the passes
    after the first (restarts after a breakdown or a drifted residual, and polishing passes)."""
    iterations: int
    relres: float
    converged: bool
    restarts: int


def _bicgstab_pass(matvec, b, x, bnorm, target, budget, cancelled, check_every, counter):
    """One BiCGSTAB pass from ``x``, until the recursion's residual is below ``target`` (relative),
    a breakdown, or ``budget`` iterations. ``counter`` is a one-element list counting iterations
    over all passes (for the cancel polling). Returns the new x."""
    r = b - matvec(x)
    rhat = r.copy()
    rho = alpha = omega = 1.0
    n = b.size
    v = np.zeros(n)
    p = np.zeros(n)
    for _ in range(budget):
        counter[0] += 1
        if cancelled is not None and counter[0] % check_every == 0 and cancelled():
            from ..core.jobs import Cancelled
            raise Cancelled()
        rho_new = float(rhat @ r)
        if rho_new == 0.0 or omega == 0.0:
            break                               # breakdown: the caller restarts from x
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matvec(p)
        denom = float(rhat @ v)
        if denom == 0.0:
            break
        alpha = rho_new / denom
        s = r - alpha * v
        if float(np.linalg.norm(s)) / bnorm <= target:
            return x + alpha * p
        t = matvec(s)
        tt = float(t @ t)
        if tt == 0.0:
            return x + alpha * p
        omega = float(t @ s) / tt
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho = rho_new
        if float(np.linalg.norm(r)) / bnorm <= target:
            break
    return x


def bicgstab(matvec, b, x0=None, *, rtol=1e-14, maxiter=None, max_restarts=20, polish=3,
             cancelled=None, check_every=50):
    """Solve ``A x = b`` (one right-hand side) by van der Vorst's BiCGSTAB, ``matvec(x) = A x``.

    The recursion's residual drifts from the true one, so when it reports convergence the true
    residual is computed; if that is above ``rtol`` (relative to ``||b||``) the iteration restarts
    from the current solution (also after a breakdown: rho or a denominator exactly zero), at
    most ``max_restarts`` times. Once at ``rtol``, up to ``polish`` steps of iterative refinement
    (the correction ``A d = b - A x`` solved to 1e-3 of its right-hand side, then ``x + d``)
    take the residual down to the floor rounding allows -- the first step usually does it, so
    refinement stops when a step does not halve the residual -- where the solution agrees with a
    direct solve (MATLAB's backslash) to its last digits. ``cancelled()`` is polled every
    ``check_every`` iterations; when it returns True this raises
    :class:`mrpytools.core.jobs.Cancelled`. Returns ``(x, SolveInfo)``."""
    b = np.asarray(b, dtype=float)
    n = b.size
    if maxiter is None:
        maxiter = max(1000, 20 * n)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0:
        return np.zeros(n), SolveInfo(0, 0.0, True, 0)

    def true_relres(x):
        return float(np.linalg.norm(b - matvec(x))) / bnorm

    counter = [0]
    passes = 0
    relres = true_relres(x)
    while relres > rtol and counter[0] < maxiter and passes <= max_restarts:
        x = _bicgstab_pass(matvec, b, x, bnorm, rtol, maxiter - counter[0], cancelled,
                           check_every, counter)
        passes += 1
        relres = true_relres(x)
    converged = relres <= rtol
    if converged and polish:
        budget = max(50, counter[0] // 2)
        for _ in range(polish):
            r = b - matvec(x)
            rnorm = float(np.linalg.norm(r))
            if rnorm == 0.0:
                break
            d = _bicgstab_pass(matvec, r, np.zeros(n), rnorm, 1e-3, budget, cancelled,
                               check_every, counter)
            passes += 1
            x_new = x + d
            new = true_relres(x_new)
            if new >= relres:
                break
            x, halved, relres = x_new, new < relres / 2, new
            if not halved:
                break
    return x, SolveInfo(counter[0], relres, converged, max(passes - 1, 0))
