"""MATLAB's 'cubic' and 'spline' interpolation of gridded data (``interpn``, ``interp3``, ``interp2``)
on the default grid 1..n of every dimension, with MATLAB R2025b's semantics.

* ``'cubic'`` is **cubic convolution** (Keys 1981, a = -0.5; since R2014 or so MATLAB's 'cubic' in
  interp1/interp2/interp3/interpn and griddedInterpolant, no longer pchip). In a cell [i, i+1] the
  value is a combination of the four samples i-1 .. i+2 with weights that are cubic in
  t = q - i. At the edges the missing sample is the one the parabola through the three outermost
  samples gives: ``f(0) = 3 f(1) - 3 f(2) + f(3)`` (Keys' boundary condition, which is what
  interp2's cubic always did), so quadratics are reproduced right up to the edge. N-D is the
  tensor product.
* ``'spline'`` is the **not-a-knot cubic spline** along every dimension (a tensor product): in
  each dimension the slopes at the samples solve the tridiagonal not-a-knot system, then every
  cell is a cubic Hermite piece of values and slopes. With three samples it is the parabola
  through them, with two the line. Without an ``extrapval`` MATLAB extrapolates a spline with the
  end cells' cubics; 'cubic' (like 'nearest' and 'linear') gives NaN outside [1, n].
* One-dimensional 'cubic' is MATLAB's pchip (interp1), not cubic convolution: it is not
  ported and raises NotImplementedError (no caller interpolates a 1-D array; 'spline' in 1-D is
  the same not-a-knot spline and is allowed).
* A dimension needs at least two samples (``griddedInterpolant`` errors otherwise).

Queries outside [1, n] in any dimension get ``extrap``; NaN queries give ``extrap`` too (what
the port's linear interp3 does -- docs/differences.md). A weight that is exactly 0 contributes
nothing, so a query on a grid node does not take a NaN from a neighbour (the rule measured for
interp2/interp3 'linear'; for 'cubic' and 'spline' it is the port's assumption -- see
validation/interp_check.m, which records MATLAB's answer). Spline slopes are global along a line:
a NaN sample makes every slope on its line NaN, in MATLAB too.

Everything is numpy. :class:`Gridded` prepares one array once (a cubic: the array with its two
edge samples added in every dimension; a spline: values and slopes along every dimension, 2**N
times the data) and answers any number of queries; :func:`interpn` is the one-shot call, and
with a :class:`LazyLast` (a time series read a frame at a time) it reads only what the queries
need of the last dimension -- nothing but a few frames' worth of memory for a 4-D series.
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = ["Gridded", "LazyLast", "interpn", "spline_slope_matrix", "cubic_weights",
           "hermite_weights", "normalize_method", "INTERP_BLOCK"]

#: queries interpolated at a time
INTERP_BLOCK = 1 << 16
#: a slope coefficient below this does not change a double (the lazy last dimension drops it)
_TINY = 1e-17

_NOT_PORTED = ("pchip", "makima", "v5cubic", "natural")


def normalize_method(method) -> str:
    """The method name as interp3/interpn see it: lower case, a leading '*' (the 'uniform grid'
    marker of the old interpolation functions) removed. 'pchip', 'makima' and 'v5cubic' raise
    NotImplementedError; anything else unknown ValueError."""
    m = str(method).lower().lstrip("*")
    if m in ("bilinear", "trilinear"):
        m = "linear"
    if m in _NOT_PORTED:
        raise NotImplementedError(f"interpolation method {method!r} is not ported ('nearest', "
                                  "'linear', 'cubic' and 'spline' are)")
    if m not in ("nearest", "linear", "cubic", "spline"):
        raise ValueError(f"Invalid interpolation method {method!r}")
    return m


# ----------------------------------------------------------------------------------------------
# one-dimensional pieces
# ----------------------------------------------------------------------------------------------
def cubic_weights(t) -> np.ndarray:
    """Keys' cubic convolution weights (a = -0.5) of the samples i-1, i, i+1, i+2 at
    ``t = q - i``: a (4, len(t)) array; at t = 0 they are (0, 1, 0, 0) and at t = 1 (0, 0, 1, 0)
    exactly."""
    t = np.asarray(t, dtype=float)
    t2 = t * t
    t3 = t2 * t
    return np.stack([(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2,
                     (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2])


def hermite_weights(t) -> np.ndarray:
    """Cubic Hermite weights of (value i, slope i, value i+1, slope i+1) at ``t = q - i`` (unit
    spacing): a (4, len(t)) array."""
    t = np.asarray(t, dtype=float)
    t2 = t * t
    t3 = t2 * t
    return np.stack([2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2])


_SLOPES: dict = {}


def spline_slope_matrix(n: int) -> np.ndarray:
    """The (n x n) matrix S with ``s = S @ f``: the slopes at the samples of the not-a-knot cubic
    spline through f (unit spacing; MATLAB's spline.m system: the first and last rows are
    ``[1 2] s = (-5 f1 + 4 f2 + f3)/2`` and ``[2 1] s = (5 fn - 4 fn-1 - fn-2)/2``, the rows between
    ``s(i-1) + 4 s(i) + s(i+1) = 3 (f(i+1) - f(i-1))``). n = 3: the parabola's slopes; n = 2: the
    line's."""
    n = int(n)
    S = _SLOPES.get(n)
    if S is not None:
        return S
    if n < 2:
        raise ValueError("Interpolation requires at least two sample points for each grid dimension")
    if n == 2:
        S = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    elif n == 3:
        S = np.array([[-3.0, 4.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -4.0, 3.0]]) / 2
    else:
        A = np.zeros((n, n))
        B = np.zeros((n, n))
        A[0, 0], A[0, 1] = 1.0, 2.0
        B[0, 0], B[0, 1], B[0, 2] = -2.5, 2.0, 0.5
        for i in range(1, n - 1):
            A[i, i - 1], A[i, i], A[i, i + 1] = 1.0, 4.0, 1.0
            B[i, i - 1], B[i, i + 1] = -3.0, 3.0
        A[n - 1, n - 2], A[n - 1, n - 1] = 2.0, 1.0
        B[n - 1, n - 1], B[n - 1, n - 2], B[n - 1, n - 3] = 2.5, -2.0, -0.5
        S = np.linalg.solve(A, B)
    S.setflags(write=False)
    _SLOPES[n] = S
    return S


def _refuse_1d_cubic(method, ndim):
    if method == "cubic" and ndim == 1:
        raise NotImplementedError("1-D 'cubic' is pchip in MATLAB (interp1), which is not ported; "
                                  "use 'spline' or 'linear'")


def _cell(q, n):
    """The cell (1..n-1) a query lies in and its position t in it (outside [1, n]: the end cell,
    t beyond [0, 1] -- what a spline extrapolates with)."""
    i = np.clip(np.floor(q).astype(np.int64), 1, n - 1)
    return i, q - i


def _stencil(method, q, n):
    """Rows (4, m) into the axis' prepared data and weights (4, m) of the queries ``q``."""
    i, t = _cell(q, n)
    if method == "cubic":                       # extended samples 0..n+1: i-1 .. i+2
        rows = i[None, :] + np.arange(-1, 3)[:, None]
        return rows, cubic_weights(t)
    rows = np.stack([i - 1, n + i - 1, i, n + i])   # values 0..n-1, then slopes n..2n-1
    return rows, hermite_weights(t)


def _dense_axis(X, axis, method):
    """The array prepared along one axis: a cubic gets its two edge samples (``3a - 3b + c`` of
    the outermost three; two samples: the line's), a spline its n slopes after its n values."""
    n = X.shape[axis]
    if method == "cubic":
        def tk(k):
            return np.take(X, [k], axis=axis)
        if n >= 3:
            g0 = 3 * tk(0) - 3 * tk(1) + tk(2)
            g1 = 3 * tk(n - 1) - 3 * tk(n - 2) + tk(n - 3)
        else:
            g0 = 2 * tk(0) - tk(1)
            g1 = 2 * tk(1) - tk(0)
        return np.concatenate([g0, X, g1], axis=axis)
    slopes = np.moveaxis(np.tensordot(spline_slope_matrix(n), X, axes=(1, axis)), 0, axis)
    return np.concatenate([X, slopes], axis=axis)


def _row_spec(method, n, r):
    """[(frame, coefficient)] (0-based frames) of prepared row r of the last axis."""
    if method == "cubic":
        if r == 0:
            return [(0, 3.0), (1, -3.0), (2, 1.0)] if n >= 3 else [(0, 2.0), (1, -1.0)]
        if r == n + 1:
            return ([(n - 1, 3.0), (n - 2, -3.0), (n - 3, 1.0)] if n >= 3
                    else [(1, 2.0), (0, -1.0)])
        return [(r - 1, 1.0)]
    if r < n:
        return [(r, 1.0)]
    row = spline_slope_matrix(n)[r - n]
    return [(j, float(c)) for j, c in enumerate(row) if abs(c) >= _TINY]


# ----------------------------------------------------------------------------------------------
# a time series read a frame at a time
# ----------------------------------------------------------------------------------------------
class LazyLast:
    """An N-D array whose last dimension is read frame by frame: ``frame(j)`` (0-based) returns
    the sub-array ``V[..., j]``. ``shape`` is the full shape. :meth:`of` wraps an array (or any
    object indexed ``a[..., j]``, e.g. a memory map), optionally through ``index_map`` -- the
    source frame of each frame, how warpAffineInterp3 repeats the first and last frame without
    copying the series."""

    def __init__(self, get_frame, shape, dtype=None):
        self._get = get_frame
        self.shape = tuple(int(s) for s in shape)
        self.ndim = len(self.shape)
        self._dtype = None if dtype is None else np.dtype(dtype)

    @property
    def dtype(self):
        """The frames' dtype: the source's when it has one, else that of frame 0 (one read)."""
        if self._dtype is None:
            self._dtype = self.frame(0).dtype
        return self._dtype

    @classmethod
    def of(cls, a, index_map=None):
        shp = tuple(a.shape)
        dt = getattr(a, "dtype", None)
        if index_map is None:
            return cls(lambda j: a[..., j], shp, dt)
        m = [int(k) for k in index_map]
        return cls(lambda j: a[..., m[j]], shp[:-1] + (len(m),), dt)

    def frame(self, j):
        return np.asarray(self._get(int(j)))


def _lazy_last_array(src: LazyLast, method, needed_rows):
    """The prepared last axis of a lazy series, only for the rows ``needed_rows`` (sorted):
    an array (spatial..., len(needed_rows)), read one frame at a time."""
    n = src.shape[-1]
    specs = [_row_spec(method, n, int(r)) for r in needed_rows]
    by_frame: dict = {}
    for k, spec in enumerate(specs):
        for j, c in spec:
            by_frame.setdefault(j, []).append((k, c))
    out = None
    for j in sorted(by_frame):
        f = src.frame(j)
        dt = np.result_type(f.dtype, np.float64)
        f = f.astype(dt, copy=False)
        if np.iscomplexobj(f) and not np.issubdtype(src.dtype, np.complexfloating):
            raise ValueError("LazyLast: a frame is complex but the series' dtype is not")
        if out is None:
            out = np.zeros(f.shape + (len(needed_rows),), dtype=dt)
        for k, c in by_frame[j]:
            if c == 1.0:
                out[..., k] += f
            else:
                out[..., k] += c * f
    return out


# ----------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------
def _evaluate(X, rows, wts, dtype):
    """sum over the 4**N stencil corners of weight * X[rows]; exact-zero weights skipped."""
    N = len(rows)
    m = rows[0].shape[1]
    acc = np.zeros(m, dtype=dtype)
    for combo in itertools.product(range(4), repeat=N):
        w = wts[0][combo[0]]
        for d in range(1, N):
            w = w * wts[d][combo[d]]
        nz = w != 0
        if not nz.any():
            continue
        if nz.all():
            acc += w * X[tuple(rows[d][combo[d]] for d in range(N))]
        else:
            acc[nz] += w[nz] * X[tuple(rows[d][combo[d]][nz] for d in range(N))]
    return acc


def _query(dims, method, q, extrap, prepare, cplx):
    """The shared query logic: ``q`` the flat coordinate arrays, ``prepare(rows_last)`` gives
    ``(X, rows_last_mapped)``."""
    N = len(dims)
    m = q[0].size
    finite = np.ones(m, dtype=bool)
    inside = np.ones(m, dtype=bool)
    for d, c in enumerate(q):
        finite &= np.isfinite(c)
        with np.errstate(invalid="ignore"):
            inside &= (c >= 1) & (c <= dims[d])
    if extrap is None:
        fill = np.nan
        active = finite if method == "spline" else inside
    else:
        fill = extrap
        active = inside
    out = np.full(m, fill, dtype=complex if cplx else float)
    if not active.any():
        return out
    qa = [c[active] for c in q]
    result = np.empty(qa[0].size, dtype=out.dtype)
    for b0 in range(0, qa[0].size, INTERP_BLOCK):
        sl = slice(b0, b0 + INTERP_BLOCK)
        stencils = [_stencil(method, c[sl], dims[d]) for d, c in enumerate(qa)]
        rows = [s[0] for s in stencils]
        wts = [s[1] for s in stencils]
        X, rows_last = prepare(rows[-1])
        if rows_last is not None:
            rows[-1] = rows_last
        result[sl] = _evaluate(X, rows, wts, out.dtype)
    out[active] = result
    return out


class Gridded:
    """``griddedInterpolant(V, method)`` of an N-D array V (MATLAB's default grid 1..n per
    dimension) for ``method`` 'cubic' or 'spline': the array is prepared once; call the object
    with the query coordinates, one array per dimension (all one shape), and optionally an
    ``extrap`` value (None: MATLAB's default -- NaN, but the end cubics for a spline)."""

    def __init__(self, V, method="cubic"):
        self.method = normalize_method(method)
        if self.method not in ("cubic", "spline"):
            raise ValueError("Gridded: 'cubic' or 'spline' only")
        V = np.asarray(V)
        _refuse_1d_cubic(self.method, V.ndim)
        self.dims = tuple(int(s) for s in V.shape)
        for n in self.dims:
            if n < 2:
                raise ValueError("Interpolation requires at least two sample points for each "
                                 "grid dimension")
        self.cplx = np.iscomplexobj(V)
        X = V.astype(complex if self.cplx else float)
        for axis in range(X.ndim):
            X = _dense_axis(X, axis, self.method)
        self.X = X

    def __call__(self, coords, extrap=None):
        q = [np.asarray(c, dtype=float) for c in coords]
        if len(q) != len(self.dims):
            raise ValueError(f"Gridded: {len(self.dims)} coordinate arrays expected")
        shape = q[0].shape
        q = [c.ravel() for c in q]
        X = self.X
        out = _query(self.dims, self.method, q, extrap, lambda rows: (X, None), self.cplx)
        return out.reshape(shape)


def interpn(V, coords, method="cubic", extrap=None):
    """``interpn(V, q1, q2, ..., method, extrap)`` on the default grid for 'cubic' and 'spline':
    V an N-D array -- or a :class:`LazyLast`, whose last dimension is read a frame at a time --
    ``coords`` one array of query positions per dimension (1-based, all of one shape); the result
    has that shape. Positions outside [1, n] (and NaN) give ``extrap`` (None: NaN; a spline
    extrapolates)."""
    method = normalize_method(method)
    if method not in ("cubic", "spline"):
        raise ValueError("interpn here is for 'cubic' and 'spline'")
    q = [np.asarray(c, dtype=float) for c in coords]
    shape = q[0].shape
    q = [c.ravel() for c in q]
    if isinstance(V, LazyLast):
        dims = V.shape
        _refuse_1d_cubic(method, len(dims))
        if len(q) != len(dims):
            raise ValueError(f"interpn: {len(dims)} coordinate arrays expected")
        for n in dims:
            if n < 2:
                raise ValueError("Interpolation requires at least two sample points for each "
                                 "grid dimension")
        cache: dict = {}

        def prepare(rows_last):
            # the rows of the last axis this block needs; the other axes are prepared densely
            needed = np.unique(rows_last)
            key = tuple(needed.tolist())
            if key not in cache:
                cache.clear()
                X = _lazy_last_array(V, method, needed)
                for axis in range(X.ndim - 1):
                    X = _dense_axis(X, axis, method)
                cache[key] = X
            return cache[key], np.searchsorted(needed, rows_last)
        cplx = np.issubdtype(V.dtype, np.complexfloating)
        out = _query(dims, method, q, extrap, prepare, cplx)
        return out.reshape(shape)
    return Gridded(V, method)(q, extrap).reshape(shape)
