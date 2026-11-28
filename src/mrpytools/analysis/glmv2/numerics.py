"""MATLAB arithmetic GLM_v2 relies on: mrTools' ``mrDownsample`` (Analysis/SignalProc) and the
built-ins ``rem``, ``rank``, ``pinv``, ``inv``, ``mldivide`` / ``mrdivide`` with MATLAB's choices
(tolerances, the Cholesky factorization for a symmetric positive definite matrix), ``ismember``
and ``kron`` on GLM_v2's arrays.

These are MATLAB-behaviour helpers of the kind mrpytools.mlab collects; they live here while
GLM_v2 is their only user (numpy only, nothing from mrpytools: no import cycle either way).
"""

from __future__ import annotations

import numpy as np

__all__ = ["mr_downsample", "mrem", "mrank", "mpinv", "minv", "mldivide", "mrdivide",
           "ismember_names", "as_index_list", "row"]

_EPS = np.finfo(float).eps


# ----------------------------------------------------------------------------- mrDownsample.m
def mr_downsample(s, factor, sample_number=None):
    """``ds = mrDownsample(s, factor, sampleNumber)``: downsample a signal by ``factor``, keeping
    its integral (sums of ``factor`` samples, not means). ``sampleNumber`` is the old sample at
    which the new value is estimated (1 <= sampleNumber <= factor; default and out-of-range:
    ``floor(factor/2)+1``). Columns are signals; a row vector is treated as one signal and
    returned as a row, as MATLAB does.

    MATLAB's arithmetic exactly: the cumulative sum padded with ``floor(factor/2)+1`` zero rows,
    sampled at ``sampleNumber:factor:end`` and differenced -- also for ``factor == 1``, where the
    cumsum/diff round trip still rounds (``fl(fl(a+b)-a) != b``)."""
    s = np.asarray(s, dtype=float)
    transpose_vector = s.ndim == 2 and s.shape[0] == 1
    if s.ndim == 1:
        s = s.reshape(-1, 1)
        transpose_vector = True
    elif transpose_vector:
        s = s.T
    factor = float(factor)
    if sample_number is None or np.size(sample_number) == 0 or sample_number < 1 \
            or sample_number > factor:
        sample_number = np.floor(factor / 2) + 1
    pad = int(np.floor(factor / 2)) + 1
    a = np.vstack([np.zeros((pad, s.shape[1])), np.cumsum(s, axis=0)])
    # a(sampleNumber:factor:end,:) -- MATLAB errors on a non-integer subscript; so does this
    first, step = float(sample_number), factor
    if first != int(first) or step != int(step):
        raise ValueError(f"(mrDownsample) Subscript indices must be real positive integers "
                         f"(sampleNumber {first:g}, factor {step:g})")
    ds = np.diff(a[int(first) - 1::int(step), :], axis=0)
    return ds.T if transpose_vector else ds


# ------------------------------------------------------------------------------------- rem
from ...mlab import mrem  # noqa: E402,F401  (MATLAB's rem: one implementation, in mlab)


# ------------------------------------------------------------------------- linear algebra
def mrank(a) -> int:
    """MATLAB ``rank(A)``: the number of singular values above ``max(size(A))*eps(max(s))``
    (numpy's matrix_rank uses ``max(s)*eps``, up to twice as large)."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return 0
    s = np.linalg.svd(a, compute_uv=False)
    tol = max(a.shape) * np.spacing(np.max(s))
    return int(np.sum(s > tol))


def mpinv(a):
    """MATLAB ``pinv(A)``: from the economy SVD, singular values above
    ``max(size(A))*eps(norm(s,inf))`` inverted (numpy's default cutoff is ``1e-15*max(s)``)."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return np.zeros(a.shape[::-1])
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    tol = max(a.shape) * np.spacing(np.max(s))
    r = int(np.sum(s > tol))
    if r == 0:
        return np.zeros(a.shape[::-1])
    return (vt[:r].T * (1.0 / s[:r])) @ u[:, :r].T


def minv(a):
    """MATLAB ``inv(A)`` / ``A^-1`` (LU with partial pivoting); a singular matrix gives Inf
    entries as MATLAB's does (with its warning) instead of raising."""
    a = np.asarray(a, dtype=float)
    try:
        return np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return np.full(a.shape, np.inf)


def _is_spd_candidate(a) -> bool:
    """mldivide's test before trying a Cholesky factorization: square, exactly symmetric, with a
    real positive diagonal."""
    return (a.ndim == 2 and a.shape[0] == a.shape[1] and a.shape[0] > 0
            and bool(np.all(np.diag(a) > 0)) and bool(np.array_equal(a, a.T)))


def _forward(l_mat, b):
    """Solve L y = b for lower-triangular L, row by row (columns of b at once)."""
    n = l_mat.shape[0]
    y = np.empty_like(b)
    for i in range(n):
        acc = b[i] - l_mat[i, :i] @ y[:i] if i else b[i].copy()
        y[i] = acc / l_mat[i, i]
    return y


def _backward(u_mat, b):
    """Solve U x = b for upper-triangular U, from the last row up."""
    n = u_mat.shape[0]
    x = np.empty_like(b)
    for i in range(n - 1, -1, -1):
        acc = b[i] - u_mat[i, i + 1:] @ x[i + 1:] if i < n - 1 else b[i].copy()
        x[i] = acc / u_mat[i, i]
    return x


def mldivide(a, b):
    """MATLAB ``A\\B`` for a square A: a symmetric matrix with a positive diagonal is factorized
    by Cholesky (MATLAB's choice for ``X'*X``) and solved with two triangular solves; anything
    else (or a Cholesky that fails) by LU, as mldivide falls back. A non-square A is solved in the
    least-squares sense (MATLAB uses QR; lstsq gives the same solution for a full-rank A)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    vec = b.ndim == 1
    bb = b.reshape(-1, 1) if vec else b
    if a.shape == (1, 1):
        # a scalar divisor: MATLAB divides element by element (no factorization)
        out = bb / a[0, 0]
    elif a.ndim == 2 and a.shape[0] == a.shape[1]:
        out = None
        if _is_spd_candidate(a):
            try:
                l_mat = np.linalg.cholesky(a)
            except np.linalg.LinAlgError:
                l_mat = None
            if l_mat is not None:
                out = _backward(l_mat.T, _forward(l_mat, bb))
        if out is None:
            try:
                out = np.linalg.solve(a, bb)
            except np.linalg.LinAlgError:
                out = np.full((a.shape[1], bb.shape[1]), np.inf)
    else:
        out = np.linalg.lstsq(a, bb, rcond=None)[0]
    return out.ravel() if vec else out


def mrdivide(b, a):
    """MATLAB ``B/A`` = ``(A'\\B')'``."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    if b.ndim == 1:
        return mldivide(a.T, b)
    return mldivide(a.T, b.T).T


# ------------------------------------------------------------------------------ containers
def ismember_names(a, b):
    """MATLAB ``[tf, loc] = ismember(A, B)`` for cell arrays of strings: ``tf`` a boolean array,
    ``loc`` the 0-based index of each name's lowest match in B (-1 where none)."""
    a = [str(x) for x in a]
    first = {}
    for k, name in enumerate(str(x) for x in b):
        first.setdefault(name, k)
    loc = np.array([first.get(name, -1) for name in a], dtype=np.int64)
    return loc >= 0, loc


def as_index_list(x) -> list:
    """MATLAB 1-based indices (a number, a vector, ``[]``/None) as a list of 0-based ints."""
    if x is None:
        return []
    a = np.asarray(x, dtype=float).ravel(order="F")
    return [int(v) - 1 for v in a]


def row(x) -> np.ndarray:
    """A numeric vector as a MATLAB row: a (1, n) float array."""
    return np.asarray(x, dtype=float).reshape(1, -1)
