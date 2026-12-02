"""MATLAB's 'cubic' and 'spline' interpolation of gridded data (``interpn``, ``interp3``, ``interp2``)
on the default grid 1..n of every dimension, with MATLAB R2025b's semantics. Every rule below was
measured in MATLAB R2025b (validation/interp_check.m, compared by tests/test_interp_reference.py)
but those marked inferred, which its part F2f probes until the user re-runs it
(docs/differences.md says which parts still wait for a re-run of its probes).

* ``'cubic'`` is **cubic convolution** (Keys 1981, a = -0.5; MATLAB's 'cubic' in interp2/interp3/
  interpn and griddedInterpolant). In a cell [i, i+1] the value is a combination of the four samples
  i-1 .. i+2 with weights that are cubic in t = q - i; at the edges the missing sample is the one
  the parabola through the three outermost samples gives, ``f(0) = 3 f(1) - 3 f(2) + f(3)``, so
  quadratics are reproduced right up to the edge. N-D is the tensor product. **With fewer than
  three samples in any dimension MATLAB's 'cubic' is 'linear' in every dimension** (measured on
  (2, 4, 4) and (7, 6, 2) volumes: trilinear to 1e-14; three samples: cubic convolution).
* ``'spline'`` is the **not-a-knot cubic spline** along every dimension, built as MATLAB's spline.m
  builds a tensor-product spline: the dimensions one after the other, the last (in
  griddedInterpolant's order) first, each a vector-valued spline over all the other dimensions.
  With three samples it is the parabola through them, with two the line. Without an ``extrap``
  MATLAB extrapolates a spline with the end cells' cubics; 'cubic' (like 'nearest' and 'linear')
  gives NaN outside [1, n].
* **NaN in the data, 'spline'.** MATLAB's spline.m drops a data site at which any of the values is
  NaN (chckxy), for every line at once -- so every slice across the last dimension
  (griddedInterpolant order) that holds a NaN anywhere is left out, and the spline along that
  dimension goes through the remaining slices (unevenly spaced): one NaN voxel changes a whole
  slice, and data with NaN in many slices are extrapolated from the few left (the example
  session's Averages corAnal amp/ph: slices 1-33 from slices 34-53, off by orders of magnitude).
  **Here, by default, a spline of data that hold a NaN -- or an Inf, next point -- is 'linear'
  instead** (the user's decision of 2026-12-01; docs/differences.md): exactly what the same
  function gives for 'linear' -- interp3's or interp2's (render/imgproc.py), interpn's
  :func:`interpn_linear`, warpAffine3's own (analysis/registration.py) -- and the function says
  so once per call through ``mlr.warn`` (or the ``warn`` it is given: a compute stage's
  ``job.messages.warn``), e.g. "(interp3) Data with NaN interpolated with 'linear' instead of
  'spline' (MATLAB's spline would drop every slice holding a NaN; matlab=True reproduces it)"
  (:func:`spline_nan_message`). Being linear, it gives NaN outside [1, n] where a spline without
  ``extrap`` would extrapolate (the ``extrap`` value when one is given), and NaN where a NaN
  sample has a weight. Data without NaN or Inf: the spline, unchanged. **A time series is
  decided once, for all its frames** (2026-12-02; a main-session call, open to the user's veto):
  a series read frame by frame (:class:`LazyLast`) whose frames hold a NaN or an Inf anywhere is
  'linear' at every query time. Each frame is checked once -- the frames a spline reads as it
  reads them, the others in one more pass -- and the LazyLast remembers what it found, so a series
  interpolated frame after frame (sliceTimeCorrect keeps one per scan) is checked once; the
  frame-by-frame warps of a whole series (motion compensation, Apply MotionComp Transforms:
  analysis/registration.py ``warp_series_method``, :func:`series_fallback`) decide before their
  loop and say it once. A scan is never part spline, part linear (until 2026-12-02 only the frames
  within ~30 of the query times were looked at: a NaN or Inf frame made the output frames near it
  'linear', the others stayed spline -- for an Inf neither MATLAB's result nor this rule).
  ``matlab=True`` -- or :data:`MATLAB_SPLINE_NAN` -- gives MATLAB's rule as measured: finite
  everywhere, even at the NaN's own node, at the nodes of a dropped slice not the data, MATLAB's
  "Columns of data containing NaN values have been ignored during interpolation." printed, and
  with fewer than two slices left MATLAB's error "Insufficient finite values to interpolate."
  (both texts as part F recorded them; a 7x8x6 volume with one NaN equals this rule to 4e-15); of
  a LazyLast every frame holding a NaN is dropped (each frame checked once, as above).
* **+-Inf in the data, 'spline'.** In MATLAB one Inf makes every value of the spline NaN: its NaN
  slopes reach every coefficient (measured, interp_check.m part F2e, the user's run of
  2026-12-01: one +Inf in a 5x6x5 volume, interp3 without an ``extrap``, all 152 queries -- every
  one inside -- NaN). **Inferred from F2e, not measured yet** (interp_check.m part F2f probes
  each; its tests skip until the user re-runs it): a -Inf does the same; an ``extrap`` given
  stays outside; interp2 and 4-D interpn do the same; with NaN too, the slices holding a NaN are
  dropped first and an Inf left in the slices kept does the same -- inside the kept sites' range,
  beyond which the ``extrap`` value stays (part F2c's measured rule) --, while an Inf only in a
  dropped slice changes nothing more. **Here, by default, data that hold an Inf are 'linear' as
  data with a NaN are** (the user's decision of 2026-12-02): the same rule -- a time series
  decided once, for all its frames --, bit for bit the same function's 'linear' (which is +-Inf
  where an Inf sample has a weight, NaN where an Inf and a -Inf both have one), the same warning
  machinery -- "(interp3) Data with Inf interpolated with 'linear' instead of 'spline' (MATLAB's
  spline would be NaN everywhere; matlab=True reproduces it)", for data with both one text:
  "(interp3) Data with NaN and Inf interpolated with 'linear' instead of 'spline' (MATLAB's spline
  would drop every slice holding a NaN and be NaN everywhere if a slice it keeps holds an Inf;
  matlab=True reproduces it)" (:func:`nonfinite_kind` says which; for a series, what its frames
  hold). ``matlab=True`` gives MATLAB's NaN everywhere inside (the ``extrap`` value beyond the
  kept range when one is given): an array, and a series read frame by frame -- every frame
  checked once, as above (until 2026-12-02 a series was not checked for Inf under MATLAB's rule:
  its spline was evaluated through the Inf). The names :data:`MATLAB_SPLINE_NAN`,
  :func:`spline_nan_fallback`, :func:`spline_nan_message`, :func:`warn_spline_nan` and
  :data:`SPLINE_NAN_REPEAT_SECONDS` say NaN because the rule began with it: they cover Inf too.
* **Complex data with an Inf in one part.** numpy multiplies a complex value by a real weight as by
  ``w + 0j``, so an infinite part gives ``Inf * 0`` -- NaN -- in the other part (``7 + Inf j``
  came out ``NaN + Inf j``, at its own node too). MATLAB keeps the parts apart where it
  multiplies by a real number, and its ``j * Inf`` is ``0 + Inf j`` (it does not multiply the zero
  real part of a pure imaginary number -- its mtimes documentation: warpAffine3's ``resultReal +
  j*resultImag`` relies on it); its griddedInterpolant's complex 'linear' is presumed to do the same
  (not measured). **'linear'**
  -- interp3's, interp2's, :func:`interpn_linear`, warpAffine3's, so also a spline's linear
  fallback -- leaves that NaN out (2026-12-02): an infinite part leaves the other part its value.
  Finite and NaN values keep numpy's arithmetic bit for bit (signed zeros included; a NaN part
  still makes the other part NaN, which isnan, abs and angle treat alike). 'cubic', and
  MATLAB's-rule 'spline', of complex data with an Inf keep numpy's products (their preparation
  multiplies complex data by real coefficients through BLAS: computing the parts apart would
  change finite complex results at the rounding level).
* **NaN in the data, 'cubic'.** MATLAB multiplies every one of the 4**N stencil samples, also one
  of weight 0, so a query on a node beside a NaN (up to two nodes before it, one after it, in the
  NaN's lines) is NaN. **Here, by default, a weight that is exactly 0 contributes nothing** (the rule
  of MATLAB's own 'linear', and of the port's warpAffine3): a node next to a NaN keeps its value;
  ``matlab=True`` -- or :data:`MATLAB_CUBIC_NAN` -- gives MATLAB's NaN (docs/differences.md).
* **Query points.** A point outside [1, n] in any dimension (a comparison, so +-Inf too) gets the
  ``extrap`` value; otherwise a NaN coordinate gives NaN -- with an ``extrap`` given too (measured
  for every method in 2-, 3- and 4-D). Without an ``extrap`` a spline is extrapolated; at an
  infinite coordinate it is what MATLAB's evaluation of the end piece gives: the nested Horner
  form, the last griddedInterpolant dimension innermost -- +-Inf when only the outermost
  dimension's coordinate is infinite, NaN when an inner one is (interp3's order is x, y, z).
* One-dimensional 'cubic' is MATLAB's pchip (interp1), not cubic convolution: it is not ported and
  raises NotImplementedError (no caller interpolates a 1-D array; 'spline' in 1-D is allowed).
* A dimension needs at least two samples (MATLAB's error otherwise).

Everything is numpy. :class:`Gridded` prepares one array once (a cubic: the array with its two
edge samples added in every dimension; a spline: values and slopes along every dimension, 2**N
times the data; a spline of data with NaN or Inf: the data, for the linear fallback) and answers
any number of queries; :func:`interpn` is the one-shot call, and with a :class:`LazyLast` (a time
series read a frame at a time) it reads only what the queries need of the last dimension --
nothing but a few frames' worth of memory for a 4-D series (a spline reads the frames whose slope
coefficients matter, and checks every frame of the series for NaN and Inf once -- the frames it
reads as it reads them, the others in one more pass -- remembered by the LazyLast; when a frame
holds a NaN or an Inf the linear fallback reads the two frames around each query time, MATLAB's
rule the frames it keeps).
MATLAB's interpn 'linear' and 'nearest' are here too (:func:`interpn_linear`,
:func:`interpn_nearest`; analysis/registration.py, where they were first, re-exports them).
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = ["Gridded", "LazyLast", "interpn", "interpn_linear", "interpn_nearest",
           "spline_slope_matrix", "spline_slope_matrix_sites", "cubic_weights", "hermite_weights",
           "normalize_method", "INTERP_BLOCK", "MATLAB_CUBIC_NAN", "MATLAB_SPLINE_NAN",
           "spline_nan_fallback", "spline_nan_message", "warn_spline_nan", "nonfinite_kind",
           "series_fallback"]

#: queries interpolated at a time
INTERP_BLOCK = 1 << 16
#: a slope coefficient below this does not change a double (the lazy last dimension drops it)
_TINY = 1e-17
#: MATLAB's 'cubic' NaN rule for every call that does not say (``matlab=None``): True -- a NaN
#: sample of weight 0 makes the value NaN, as in MATLAB; False (the default) -- weights that are
#: exactly 0 are skipped (docs/differences.md)
MATLAB_CUBIC_NAN = False
#: MATLAB's 'spline' NaN and Inf rule for every call that does not say (``matlab=None``): True --
#: every slice across the last griddedInterpolant dimension that holds a NaN is dropped, as
#: MATLAB's spline.m does, and an Inf in the data (the slices kept) makes every value NaN inside;
#: False (the default, the user's decisions of 2026-12-01 and 2026-12-02) -- data that hold a NaN
#: or an Inf are interpolated 'linear', with a warning (:func:`spline_nan_fallback`; a time
#: series: :func:`series_fallback`, docs/differences.md)
MATLAB_SPLINE_NAN = False

_NOT_PORTED = ("pchip", "makima", "v5cubic", "natural")
_TOO_FEW_GRID = "Interpolation requires at least two sample points for each grid dimension"
#: MATLAB R2025b's error when fewer than two slices are left after those with a NaN are dropped
#: (interp_check.m part F2c, the user's run of 2026-12-01; spline.m alone would say "There should
#: be at least two data points.")
_TOO_FEW_SITES = "Insufficient finite values to interpolate."
#: MATLAB R2025b's warning when a spline drops slices holding a NaN (interp_check.m part F, the
#: user's run of 2026-12-01: MATLAB:interp3:NaNstrip, interp2's and interpn's the same text)
_NAN_STRIP_WARNING = "Columns of data containing NaN values have been ignored during interpolation."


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
        raise ValueError(_TOO_FEW_GRID)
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


_SLOPES_SITES: dict = {}


def spline_slope_matrix_sites(sites) -> np.ndarray:
    """:func:`spline_slope_matrix` for data sites that are not evenly spaced (the slices a spline
    keeps after dropping those with a NaN): the (k x k) matrix S, ``s = S @ f``, of spline.m's
    not-a-knot system with spacings h -- interior rows ``h(i) s(i-1) + 2 (h(i-1) + h(i)) s(i) +
    h(i-1) s(i+1) = 3 (h(i) d(i-1) + h(i-1) d(i))`` (d the divided differences), the end rows
    ``h(2) s(1) + (x3 - x1) s(2) = ((h1 + 2 (x3 - x1)) h2 d1 + h1^2 d2) / (x3 - x1)`` and its mirror;
    three sites: the parabola's slopes, two: the line's."""
    x = np.asarray(sites, dtype=float).ravel()
    k = x.size
    if k < 2:
        raise ValueError(_TOO_FEW_SITES)
    h = np.diff(x)
    if np.all(h == 1.0):
        return spline_slope_matrix(k)
    key = tuple(x.tolist())
    S = _SLOPES_SITES.get(key)
    if S is not None:
        return S
    # divided differences as linear maps of f: D[i] @ f = (f[i+1] - f[i]) / h[i]
    D = np.zeros((k - 1, k))
    D[np.arange(k - 1), np.arange(k - 1)] = -1.0 / h
    D[np.arange(k - 1), np.arange(1, k)] = 1.0 / h
    if k == 2:
        S = np.vstack([D[0], D[0]])
    elif k == 3:
        c2 = (D[1] - D[0]) / (x[2] - x[0])
        S = np.vstack([D[0] - c2 * h[0], D[0] + c2 * h[0], D[1] + c2 * h[1]])
    else:
        A = np.zeros((k, k))
        B = np.zeros((k, k))
        for i in range(1, k - 1):
            A[i, i - 1], A[i, i], A[i, i + 1] = h[i], 2 * (h[i - 1] + h[i]), h[i - 1]
            B[i] = 3 * (h[i] * D[i - 1] + h[i - 1] * D[i])
        x31, xn = x[2] - x[0], x[k - 1] - x[k - 3]
        A[0, 0], A[0, 1] = h[1], x31
        B[0] = ((h[0] + 2 * x31) * h[1] * D[0] + h[0] ** 2 * D[1]) / x31
        A[k - 1, k - 2], A[k - 1, k - 1] = xn, h[k - 3]
        B[k - 1] = (h[k - 2] ** 2 * D[k - 3] + (2 * xn + h[k - 2]) * h[k - 3] * D[k - 2]) / xn
        S = np.linalg.solve(A, B)
    S.setflags(write=False)
    if len(_SLOPES_SITES) > 64:
        _SLOPES_SITES.clear()
    _SLOPES_SITES[key] = S
    return S


def _refuse_1d_cubic(method, ndim):
    if method == "cubic" and ndim == 1:
        raise NotImplementedError("1-D 'cubic' is pchip in MATLAB (interp1), which is not ported; "
                                  "use 'spline' or 'linear'")


def _kind(method, dims):
    """What MATLAB evaluates: 'cubic' with fewer than three samples in any dimension is 'linear'
    (in every dimension)."""
    if method == "cubic" and min(dims) < 3:
        return "linear"
    return method


def _cell(q, n):
    """The cell (1..n-1) a query lies in and its position t in it (outside [1, n]: the end cell,
    t beyond [0, 1] -- what a spline extrapolates with; +-Inf: the end cell at that side)."""
    with np.errstate(invalid="ignore"):
        f = np.floor(q)
    if not np.all(np.isfinite(f)):
        f = np.where(np.isfinite(f), f, np.where(q > 0, n - 1, 1))
    i = np.clip(f, 1, n - 1).astype(np.int64)
    return i, q - i


def _has_nan(a) -> bool:
    a = np.asarray(a)
    return bool(np.issubdtype(a.dtype, np.inexact) and np.isnan(a).any())


def _has_nonfinite(a) -> bool:
    """Whether ``a`` holds a NaN, an Inf or a -Inf (complex: in either part) -- one pass."""
    a = np.asarray(a)
    return bool(np.issubdtype(a.dtype, np.inexact) and not np.isfinite(a).all())


def _kind_text(nan, inf) -> str:
    """The words of the fallback warning for data holding a NaN (``nan``) and/or an Inf."""
    return "NaN and Inf" if nan and inf else ("NaN" if nan else ("Inf" if inf else ""))


def _nonfinite_flags(a) -> tuple:
    """(NaN?, Inf?): whether ``a`` holds a NaN, and whether a +Inf or -Inf (complex: either part)
    -- one pass when ``a`` is finite."""
    a = np.asarray(a)
    if not _has_nonfinite(a):
        return (False, False)
    return (bool(np.isnan(a).any()), bool(np.isinf(a).any()))


def nonfinite_kind(a) -> str:
    """Which non-finite values ``a`` holds, in the words of a spline's linear fallback warning
    (:func:`spline_nan_message`): '' (none: only finite values, or an integer array), 'NaN',
    'Inf' (+Inf, -Inf or both) or 'NaN and Inf'. A complex value counts by either part."""
    return _kind_text(*_nonfinite_flags(a))


def _cmul_real(a, w, w_first=False):
    """numpy's ``a * w`` (``w * a`` with ``w_first``) for a complex array ``a`` and real weights
    ``w`` of its shape (or a scalar) -- numpy takes w as ``w + 0j``: the real part ``ar*w - ai*0``,
    the imaginary ``ar*0 + ai*w`` -- except where a part of ``a`` is infinite: there ``Inf * 0``
    would make the other part NaN, and that NaN is left out (each part ``part * w`` plus the other
    part's ``0`` product unless that part is the Inf): an Inf in one part leaves the other part its
    value, as MATLAB keeps the parts apart (render/interpn.py, "Complex data"). Every other value
    is numpy's product itself, bit for bit (a NaN part still makes the other part NaN)."""
    with np.errstate(invalid="ignore", over="ignore"):
        prod = w * a if w_first else a * w
    ar = np.broadcast_to(a.real, prod.shape)
    ai = np.broadcast_to(a.imag, prod.shape)
    inf_r, inf_i = np.isinf(ar), np.isinf(ai)
    inf = inf_r | inf_i
    if not inf.any():
        return prod
    r, i, ir, ii = ar[inf], ai[inf], inf_r[inf], inf_i[inf]
    wv = np.broadcast_to(np.asarray(w, dtype=float), prod.shape)[inf]
    with np.errstate(invalid="ignore", over="ignore"):
        fixed = np.empty(r.shape, dtype=prod.dtype)
        fixed.real = r * wv - np.where(ii, 0.0, i * 0.0)
        fixed.imag = np.where(ir, 0.0, r * 0.0) + i * wv
    prod[inf] = fixed
    return prod


def _warn_dropped():
    """MATLAB's command-window warning when a spline drops the slices holding a NaN -- recorded by
    interp_check.m part F (the user's run of 2026-12-01): "Columns of data containing NaN values
    have been ignored during interpolation." (MATLAB:interp3:NaNstrip; interp2's and interpn's the
    same text), not spline.m's chckxy line the port printed before 2026-12-02. The port's channel
    for MATLAB's printed warnings is ``mlr.disp``."""
    try:
        from ..core.mlr import mlr
    except ImportError:                                              # (the module used on its own)
        return
    mlr.disp("Warning: " + _NAN_STRIP_WARNING)


# ----------------------------------------------------------------------------------------------
# 'spline' of data with NaN or Inf: 'linear' instead (the port's rule; MATLAB's behind matlab=True)
# ----------------------------------------------------------------------------------------------
_SPLINE_NAN_TEXT = {
    "NaN": ("({caller}) Data with NaN interpolated with 'linear' instead of 'spline' (MATLAB's "
            "spline would drop every {unit} holding a NaN; matlab=True reproduces it)"),
    "Inf": ("({caller}) Data with Inf interpolated with 'linear' instead of 'spline' (MATLAB's "
            "spline would be NaN everywhere; matlab=True reproduces it)"),
    "NaN and Inf": ("({caller}) Data with NaN and Inf interpolated with 'linear' instead of "
                    "'spline' (MATLAB's spline would drop every {unit} holding a NaN and be NaN "
                    "everywhere if a {unit} it keeps holds an Inf; matlab=True reproduces it)"),
}


def spline_nan_message(caller="interp3", unit="slice", what="NaN") -> str:
    """The warning of a 'spline' that is 'linear' because its data hold a NaN or an Inf
    (:func:`spline_nan_fallback`): ``caller`` the function named, ``unit`` what MATLAB's spline
    would drop for a NaN ('slice', 'row', 'frame', ...), ``what`` what the data hold: 'NaN',
    'Inf' (+Inf or -Inf) or 'NaN and Inf' (:func:`nonfinite_kind`)."""
    try:
        text = _SPLINE_NAN_TEXT[what]
    except KeyError:
        raise ValueError(f"spline_nan_message: what={what!r} is none of "
                         f"{', '.join(map(repr, _SPLINE_NAN_TEXT))}") from None
    return text.format(caller=caller, unit=unit)


#: seconds within which the same spline-with-NaN (or Inf) warning is said once: the display
#: redraws an overlay at every slider step and motion compensation warps frame by frame, each a
#: call of its own (each text has its own minute: NaN, Inf, both, and each caller)
SPLINE_NAN_REPEAT_SECONDS = 60.0
_spline_nan_said: dict = {}


def warn_spline_nan(caller="interp3", unit="slice", warn=None, what="NaN"):
    """Say :func:`spline_nan_message` (``what`` the data hold: 'NaN', 'Inf' or 'NaN and Inf') once:
    through ``warn`` (a callable taking the text, e.g. a compute stage's ``job.messages.warn`` --
    compute may run off the GUI thread) or else the port's channel, ``mlr.warn``. The same text
    said within :data:`SPLINE_NAN_REPEAT_SECONDS` is not said again (a redraw or a frame of a
    series each calls this)."""
    import time
    msg = spline_nan_message(caller, unit, what)
    now = time.monotonic()
    last = _spline_nan_said.get(msg)
    if last is not None and now - last < SPLINE_NAN_REPEAT_SECONDS:
        return
    _spline_nan_said[msg] = now
    if warn is None:
        try:
            from ..core.mlr import mlr
        except ImportError:                                          # (the module used on its own)
            import warnings
            warnings.warn(msg, stacklevel=3)
            return
        warn = mlr.warn
    warn(msg)


def spline_nan_fallback(method, V, matlab=None, grid=None) -> bool:
    """Whether a 'spline' of ``V`` is interpolated 'linear' instead -- the port's rule for
    non-finite values in a spline's data (the user's decisions of 2026-12-01 for NaN and of
    2026-12-02 for +-Inf): ``method`` is 'spline', ``V`` holds a NaN, an Inf or a -Inf, MATLAB's
    rule is not asked for (``matlab``; None: :data:`MATLAB_SPLINE_NAN`) and the grid the spline
    would be made on -- ``grid``, a shape; by default ``V``'s -- has two samples at least in every
    dimension (with fewer the spline's error stands, with NaN or Inf as without). Finite data:
    False, one pass over ``V``. Which values: :func:`nonfinite_kind` (for the warning)."""
    if normalize_method(method) != "spline":
        return False
    if MATLAB_SPLINE_NAN if matlab is None else bool(matlab):
        return False
    shape = tuple(np.shape(V)) if grid is None else tuple(int(s) for s in grid)
    if not shape or min(shape) < 2:
        return False
    return _has_nonfinite(V)


def series_fallback(method, series, matlab=None, grid=None) -> str:
    """The rule for a time series (2026-12-02; render/interpn.py "A time series is decided once"):
    what makes a 'spline' of ``series`` -- a :class:`LazyLast`, or an array whose last dimension
    is its frames -- 'linear' at every query time, for all its frames at once: 'NaN', 'Inf' or
    'NaN and Inf' (:func:`nonfinite_kind`) when ``method`` is 'spline', MATLAB's rule is not asked
    for (``matlab``; None: :data:`MATLAB_SPLINE_NAN`), the grid the spline is made on -- ``grid``,
    a shape; by default the series' -- has two samples at least in every dimension (with fewer
    the spline's error stands) and some frame holds a NaN or an Inf; else ''. Each frame is read
    once, and a LazyLast remembers the answers (:meth:`LazyLast.check`): a spline of it afterwards
    -- interpn, or warp_affine_interp3 given the same LazyLast -- reads nothing more to decide. A
    caller that interpolates or warps a whole series frame by frame asks this once, before its
    loop, and passes 'linear' with one warning (analysis/registration.py ``warp_series_method``)."""
    if normalize_method(method) != "spline":
        return ""
    if MATLAB_SPLINE_NAN if matlab is None else bool(matlab):
        return ""
    shape = tuple(int(s) for s in (series.shape if grid is None else grid))
    if not shape or min(shape) < 2:
        return ""
    lazy = series if isinstance(series, LazyLast) else LazyLast.of(series)
    return lazy.nonfinite_kind()


def _dropped_unit(axis, ndim) -> str:
    """What MATLAB's spline drops for a NaN -- the slices across ``axis`` (0-based) of an
    ``ndim``-D array -- in the warning's words."""
    if ndim == 1:
        return "sample"
    return {0: "row", 1: "column", 2: "slice", 3: "frame"}.get(
        axis, f"slice across dimension {axis + 1}")


def _caller_of(gi_order) -> str:
    """The function whose griddedInterpolant order ``gi_order`` is (named in Gridded's warning;
    its 'linear' is the fallback: :func:`_linear_fallback`)."""
    return {(1, 0, 2): "interp3", (1, 0): "interp2"}.get(tuple(gi_order), "interpn")


def _linear_fallback(X, q, extrap, gi_order):
    """The 'linear' a spline of data with NaN or Inf is given: that of the function whose order
    ``gi_order`` is -- interp3's (render/imgproc.py) for (1, 0, 2), interp2's for (1, 0), else
    interpn's (:func:`interpn_linear`) -- at the flat queries ``q`` (in ``X``'s dimension
    order); ``extrap`` None: NaN outside, as those functions' default."""
    order = tuple(gi_order)
    if X.ndim == 3 and order == (1, 0, 2):
        from .imgproc import _interp3_grid
        return _interp3_grid(X, q[1], q[0], q[2], "linear", extrap)
    if X.ndim == 2 and order == (1, 0):
        from .imgproc import _interp2_grid
        return _interp2_grid(X, q[1], q[0], "linear", extrap)
    return interpn_linear(X, q, np.nan if extrap is None else extrap)


class _Axis:
    """One dimension of an interpolant: its kind ('cubic', 'linear' -- a 'cubic' of a grid with a
    dimension of two -- or 'spline'), its n samples and, for a spline whose slices with a NaN were
    dropped, the (1-based) sites left. The prepared data along it: a cubic's n + 2 samples (the two
    edge samples added), a linear's n, a spline's k values then k slopes (k = n, or the sites
    left)."""

    __slots__ = ("kind", "n", "sites", "k", "S")

    def __init__(self, kind, n, sites=None):
        self.kind, self.n = kind, int(n)
        self.sites = None
        self.k = self.n
        self.S = None
        if kind == "spline":
            if sites is not None and len(sites) != self.n:
                self.sites = np.asarray(sites, dtype=float).ravel()
                self.k = self.sites.size
                self.S = spline_slope_matrix_sites(self.sites)
            else:
                self.S = spline_slope_matrix(self.n)

    def prepare(self, X, axis):
        """X prepared along ``axis`` (for a spline with dropped slices X holds only the k kept)."""
        if self.kind == "linear":
            return X
        if self.kind == "cubic":
            n = self.n

            def tk(j):
                return np.take(X, [j], axis=axis)
            g0 = 3 * tk(0) - 3 * tk(1) + tk(2)
            g1 = 3 * tk(n - 1) - 3 * tk(n - 2) + tk(n - 3)
            return np.concatenate([g0, X, g1], axis=axis)
        slopes = np.moveaxis(np.tensordot(self.S, X, axes=(1, axis)), 0, axis)
        return np.concatenate([X, slopes], axis=axis)

    def stencil(self, q):
        """Rows (r, m) into the prepared data and weights (r, m) of the queries ``q``."""
        if self.kind == "spline" and self.sites is not None:
            rows, s, h = self.local(q)
            t = s / h
            w = hermite_weights(t)
            w[1] *= h
            w[3] *= h
            return rows, w
        i, t = _cell(q, self.n)
        if self.kind == "cubic":                       # extended samples 0..n+1: i-1 .. i+2
            return i[None, :] + np.arange(-1, 3)[:, None], cubic_weights(t)
        if self.kind == "linear":                      # samples i, i+1
            return np.stack([i - 1, i]), np.stack([1 - t, t])
        n = self.n                                     # values 0..n-1, then slopes n..2n-1
        return np.stack([i - 1, n + i - 1, i, n + i]), hermite_weights(t)

    def local(self, q):
        """A spline's rows (4, m), local coordinate s = q - left site and spacing h of its cells."""
        if self.sites is None:
            i, t = _cell(q, self.n)
            n = self.n
            return np.stack([i - 1, n + i - 1, i, n + i]), t, np.ones(t.shape)
        k = self.k
        j = np.clip(np.searchsorted(self.sites, q, side="right") - 1, 0, k - 2)
        return (np.stack([j, k + j, j + 1, k + j + 1]), q - self.sites[j],
                self.sites[j + 1] - self.sites[j])

    def row_spec(self, r):
        """[(frame, coefficient)] (0-based frames) of prepared row r (a lazy last dimension)."""
        n = self.n
        if self.kind == "cubic":
            if r == 0:
                return [(0, 3.0), (1, -3.0), (2, 1.0)]
            if r == n + 1:
                return [(n - 1, 3.0), (n - 2, -3.0), (n - 3, 1.0)]
            return [(r - 1, 1.0)]
        if self.kind == "linear":
            return [(r, 1.0)]
        k = self.k
        frames = (np.arange(n) if self.sites is None else self.sites.astype(np.int64) - 1)
        if r < k:
            return [(int(frames[r]), 1.0)]
        row = self.S[r - k]
        return [(int(frames[j]), float(c)) for j, c in enumerate(row) if abs(c) >= _TINY]


def _power_matrices(h):
    """(m, 4, 4): the coefficients c0..c3 of c0 + c1 s + c2 s^2 + c3 s^3 (s = q - left site) from
    a cell's Hermite data (value, slope, value, slope) at spacing h -- spline.m's pp form."""
    h = np.asarray(h, dtype=float)
    P = np.zeros((h.size, 4, 4))
    P[:, 0, 0] = 1.0
    P[:, 1, 1] = 1.0
    P[:, 2] = np.stack([-3 / h ** 2, -2 / h, 3 / h ** 2, -1 / h], axis=1)
    P[:, 3] = np.stack([2 / h ** 3, 1 / h ** 2, -2 / h ** 3, 1 / h ** 2], axis=1)
    return P


# ----------------------------------------------------------------------------------------------
# a time series read a frame at a time
# ----------------------------------------------------------------------------------------------
class LazyLast:
    """An N-D array whose last dimension is read frame by frame: ``frame(j)`` (0-based) returns
    the sub-array ``V[..., j]`` (so does ``V[..., j]``). ``shape`` is the full shape. :meth:`of`
    wraps an array (or any object indexed ``a[..., j]``, e.g. a memory map, or another LazyLast),
    optionally through ``index_map`` -- the source frame of each frame, how warpAffineInterp3
    repeats the first and last frame without copying the series. A LazyLast's frames are taken
    not to change: what each frame holds -- a NaN, an Inf -- is remembered once checked
    (:meth:`check`; a spline decides on the whole series, render/interpn.py), and a LazyLast made
    from another by :meth:`of` shares those answers (warp_affine_interp3 makes one per call from
    the series it is given: given the same LazyLast frame after frame, nothing is checked twice)."""

    def __init__(self, get_frame, shape, dtype=None):
        self._get = get_frame
        self.shape = tuple(int(s) for s in shape)
        self.ndim = len(self.shape)
        self._dtype = None if dtype is None else np.dtype(dtype)
        # what each frame holds once checked, {source frame: (NaN?, Inf?)}; shared with the
        # LazyLast objects made from this one by of() (_keys: their frame -> the source frame)
        self._flags: dict = {}
        self._keys = None

    @property
    def dtype(self):
        """The frames' dtype: the source's when it has one, else that of frame 0 (one read)."""
        if self._dtype is None:
            self._dtype = self.frame(0).dtype
        return self._dtype

    @classmethod
    def of(cls, a, index_map=None):
        m = None if index_map is None else [int(k) for k in index_map]
        if isinstance(a, LazyLast):
            # frame j is a's frame m[j]: a's answers about its frames are this one's too
            n = a.shape[-1] if m is None else len(m)
            obj = cls((lambda j: a.frame(j)) if m is None else (lambda j: a.frame(m[j])),
                      a.shape[:-1] + (n,), a._dtype)
            obj._flags = a._flags
            obj._keys = [a._key(j if m is None else m[j]) for j in range(n)]
            return obj
        shp = tuple(a.shape)
        dt = getattr(a, "dtype", None)
        if m is None:
            return cls(lambda j: a[..., j], shp, dt)
        obj = cls(lambda j: a[..., m[j]], shp[:-1] + (len(m),), dt)
        obj._keys = m                                   # (a repeated frame is checked once)
        return obj

    def __getitem__(self, key):
        """``V[..., j]``: frame j (how :meth:`of`, or anything that indexes an array so, reads it)."""
        if not (isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis):
            raise IndexError("a LazyLast is indexed [..., frame]")
        return self.frame(key[1])

    def frame(self, j):
        return np.asarray(self._get(int(j)))

    def _key(self, j):
        return j if self._keys is None else self._keys[j]

    def _note(self, j, f) -> tuple:
        """(NaN?, Inf?) of frame j, whose data ``f`` are at hand -- remembered."""
        k = self._key(j)
        got = self._flags.get(k)
        if got is None:
            got = self._flags[k] = _nonfinite_flags(f)
        return got

    def checked(self) -> bool:
        """Whether every frame's NaN / Inf answer is known (:meth:`check` reads nothing then)."""
        flags = self._flags
        return all(self._key(j) in flags for j in range(self.shape[-1]))

    def check(self) -> tuple:
        """``(nan_frames, inf_frames)``: the (0-based) frames that hold a NaN, and those that hold
        an Inf or a -Inf -- every frame not checked yet read once, in order, and the answers
        remembered (a spline of this series, or of a LazyLast made from it by :meth:`of`, reads
        nothing more to decide)."""
        nan, inf = [], []
        for j in range(self.shape[-1]):
            got = self._flags.get(self._key(j))
            if got is None:
                got = self._note(j, self.frame(j))
            if got[0]:
                nan.append(j)
            if got[1]:
                inf.append(j)
        return tuple(nan), tuple(inf)

    def nan_frames(self):
        """The (0-based) frames that hold a NaN: every frame read once, the answer remembered
        (:meth:`check`)."""
        return self.check()[0]

    def nonfinite_kind(self) -> str:
        """What the series' frames hold, in the fallback warning's words (:func:`nonfinite_kind`):
        '', 'NaN', 'Inf' or 'NaN and Inf' -- :meth:`check`."""
        nan, inf = self.check()
        return _kind_text(bool(nan), bool(inf))


class _NonFiniteFrame(Exception):
    """A frame read for a spline's last dimension holds a NaN or an Inf (the spline of a series
    is then decided on the whole series: render/interpn.py :func:`interpn`): ``frame`` (0-based)
    and ``what`` it holds (:func:`nonfinite_kind`)."""

    def __init__(self, frame, what):
        super().__init__(frame, what)
        self.frame, self.what = int(frame), what


def _lazy_last_array(src: LazyLast, ax: _Axis, needed_rows, check=False):
    """The prepared last axis of a lazy series, only for the rows ``needed_rows`` (sorted):
    an array (spatial..., len(needed_rows)), read one frame at a time. ``check``: each frame read
    is checked for NaN and Inf (remembered by ``src``, :meth:`LazyLast.check`) and the first that
    holds either raises :class:`_NonFiniteFrame`; False reads without checking."""
    specs = [ax.row_spec(int(r)) for r in needed_rows]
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
        if check:
            nan, inf = src._note(j, f)
            if nan or inf:
                raise _NonFiniteFrame(j, _kind_text(nan, inf))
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
def _evaluate(X, rows, wts, dtype, skip_zero=True):
    """sum over the stencil corners of weight * X[rows]; with ``skip_zero`` a corner whose weight
    is exactly 0 is left out (a NaN there does not count), else every corner is added."""
    N = len(rows)
    m = rows[0].shape[1]
    acc = np.zeros(m, dtype=dtype)
    for combo in itertools.product(*(range(w.shape[0]) for w in wts)):
        w = wts[0][combo[0]]
        for d in range(1, N):
            w = w * wts[d][combo[d]]
        idx = tuple(rows[d][combo[d]] for d in range(N))
        if not skip_zero:
            with np.errstate(invalid="ignore"):          # (MATLAB's rule: a 0 times Inf is NaN)
                acc += w * X[idx]
            continue
        nz = w != 0
        if not nz.any():
            continue
        if nz.all():
            acc += w * X[idx]
        else:
            acc[nz] += w[nz] * X[tuple(r[nz] for r in idx)]
    return acc


def _horner(axes, q, prepare, gi_order, dtype):
    """A spline at queries with an infinite coordinate (no ``extrap``): the cell's tensor-product
    polynomial in spline.m's pp form, evaluated in nested Horner form -- the last of the
    griddedInterpolant dimensions ``gi_order`` innermost -- with IEEE arithmetic, as MATLAB does:
    +-Inf where only the outermost coordinate is infinite, NaN (an Inf times 0, or Inf - Inf)
    where an inner one is. Every dimension is evaluated as a cubic from its cubic coefficient: a
    dimension of three sites (the parabola) or two (the line) has an exact 0 there, so an
    infinite coordinate along it gives NaN (0 * Inf), also for the outermost one
    (interp_check.m part F4, the user's run of 2026-12-01: a 3x2x4 volume, x = +-Inf and
    y = +Inf all NaN)."""
    N = len(axes)
    m = q[0].size
    loc = [ax.local(c) for ax, c in zip(axes, q)]
    rows = [lc[0] for lc in loc]
    X, rows_last, _ = prepare(rows[-1])
    if rows_last is not None:
        rows[-1] = rows_last
    U = np.empty((m,) + (4,) * N, dtype=dtype)
    for combo in itertools.product(range(4), repeat=N):
        U[(slice(None),) + combo] = X[tuple(rows[d][combo[d]] for d in range(N))]
    with np.errstate(invalid="ignore", over="ignore"):
        for d in range(N):                              # Hermite data -> power coefficients
            P = _power_matrices(loc[d][2])
            U = np.moveaxis(np.einsum("qab,qb...->qa...", P, np.moveaxis(U, 1 + d, 1)), 1, 1 + d)
        U = np.transpose(U, (0,) + tuple(1 + g for g in gi_order))
        for k in reversed(range(N)):
            s = loc[gi_order[k]][1].reshape((m,) + (1,) * k)
            short = axes[gi_order[k]].k < 4             # a parabola or a line: exact zeros above
            v = np.zeros_like(U[..., 3]) if short else U[..., 3]
            for a in range(2, -1, -1):
                c = np.zeros_like(U[..., a]) if (short and a > axes[gi_order[k]].k - 2) else U[..., a]
                v = v * s + c
            U = v
    return U


def _outside(axes, q):
    """The flat queries ``q`` outside the interpolant's range in any dimension -- [1, n], or for a
    spline whose slices with a NaN were dropped (MATLAB's rule) the kept sites' range: a query
    beyond the last kept site gets the extrap value (interp_check.m part F2c, the user's run of
    2026-12-01: NaN in slice 5 of 5 -- z 4.5, 4.75, 5 give the extrap value) -- by comparison:
    +-Inf is outside, a NaN coordinate is not."""
    outside = np.zeros(q[0].size, dtype=bool)
    for ax, c in zip(axes, q):
        lo, hi = (1, ax.n) if ax.sites is None else (ax.sites[0], ax.sites[-1])
        with np.errstate(invalid="ignore"):
            outside |= (c < lo) | (c > hi)
    return outside


def _poisoned_values(axes, q, extrap, cplx):
    """MATLAB's spline of data that hold an Inf in the slices it keeps (interp_check.m part F2e):
    NaN at every query -- inside, its NaN slopes reach every coefficient --, the ``extrap`` value
    outside the range when one is given (:func:`_outside`: after dropped slices, the kept sites'
    range; part F2f probes the two together). Nothing is evaluated (its Inf - Inf is noise)."""
    out = np.full(q[0].size, np.nan, dtype=complex if cplx else float)
    if extrap is not None:
        out[_outside(axes, q)] = extrap
    return out


def _query(axes, kind, q, extrap, prepare, cplx, gi_order):
    """The shared query logic: ``q`` the flat coordinate arrays; ``prepare(rows_last)`` gives
    ``(X, rows_last_mapped or None, skip_zero)``."""
    m = q[0].size
    nanq = np.zeros(m, dtype=bool)
    for c in q:
        nanq |= np.isnan(c)
    outside = _outside(axes, q)
    extrapolates = extrap is None and kind == "spline"
    if extrapolates:
        fill, active = np.nan, ~nanq
    else:
        fill = np.nan if extrap is None else extrap
        active = ~(nanq | outside)
    out = np.full(m, fill, dtype=complex if cplx else float)
    out[nanq & ~outside] = np.nan               # a NaN coordinate: NaN, also with an extrap given
    if not active.any():
        return out
    inf = np.zeros(m, dtype=bool)
    if extrapolates:
        for c in q:
            inf |= np.isinf(c)
        inf &= active
    fin = active & ~inf
    if fin.any():
        qa = [c[fin] for c in q]
        result = np.empty(qa[0].size, dtype=out.dtype)
        for b0 in range(0, qa[0].size, INTERP_BLOCK):
            sl = slice(b0, b0 + INTERP_BLOCK)
            stencils = [ax.stencil(c[sl]) for ax, c in zip(axes, qa)]
            rows = [s[0] for s in stencils]
            wts = [s[1] for s in stencils]
            X, rows_last, skip = prepare(rows[-1])
            if rows_last is not None:
                rows[-1] = rows_last
            result[sl] = _evaluate(X, rows, wts, out.dtype, skip)
        out[fin] = result
    if inf.any():
        out[inf] = _horner(axes, [c[inf] for c in q], prepare, gi_order, out.dtype)
    return out


def _gi_order(gi_order, ndim):
    if gi_order is None:
        return tuple(range(ndim))
    g = tuple(int(a) for a in gi_order)
    if sorted(g) != list(range(ndim)):
        raise ValueError(f"gi_order {gi_order!r} is not an order of the {ndim} dimensions")
    return g


def _check_dims(dims):
    for n in dims:
        if n < 2:
            raise ValueError(_TOO_FEW_GRID)


class Gridded:
    """``griddedInterpolant(V, method)`` of an N-D array V (MATLAB's default grid 1..n per
    dimension) for ``method`` 'cubic' or 'spline': the array is prepared once; call the object
    with the query coordinates, one array per dimension (all one shape), and optionally an
    ``extrap`` value (None: MATLAB's default -- NaN, but the end cubics for a spline).

    ``matlab``: MATLAB's NaN rules -- 'cubic' counts a NaN of weight 0, 'spline' drops the slices
    that hold a NaN and is NaN everywhere inside when the data it keeps hold an Inf (inside the
    kept sites' range after dropped slices; an ``extrap`` given beyond it) -- None: the
    module's :data:`MATLAB_CUBIC_NAN` and :data:`MATLAB_SPLINE_NAN`. Without MATLAB's spline rule,
    a 'spline' of data that hold a NaN or an Inf is the 'linear' of the function ``gi_order``
    stands for -- interp3's, interp2's or interpn's, NaN outside without an ``extrap``
    (:func:`spline_nan_fallback`) --: ``fallback`` is then True, ``fallback_kind`` what the data
    hold ('NaN', 'Inf' or 'NaN and Inf'; else '') and ``kind`` 'linear', and making the
    interpolant says so once, naming ``caller`` (None: that function), through ``warn`` (None:
    ``mlr.warn``). ``gi_order``: the order in which MATLAB's griddedInterpolant sees V's dimensions
    (interp3 and interp2 hand it V with x, the columns, first: (1, 0, 2) and (1, 0); interpn V's
    own order, the default): a spline drops the slices with a NaN across the last of them, and
    evaluates an infinite coordinate in that nesting."""

    def __init__(self, V, method="cubic", *, matlab=None, gi_order=None, warn=None, caller=None):
        self.method = normalize_method(method)
        if self.method not in ("cubic", "spline"):
            raise ValueError("Gridded: 'cubic' or 'spline' only")
        V = np.asarray(V)
        _refuse_1d_cubic(self.method, V.ndim)
        self.dims = tuple(int(s) for s in V.shape)
        _check_dims(self.dims)
        self.gi_order = _gi_order(gi_order, V.ndim)
        self.matlab = MATLAB_CUBIC_NAN if matlab is None else bool(matlab)
        self.matlab_spline = MATLAB_SPLINE_NAN if matlab is None else bool(matlab)
        self.kind = _kind(self.method, self.dims)
        self.cplx = np.iscomplexobj(V)
        X = V.astype(complex if self.cplx else float)
        nan_axis = self.gi_order[-1]
        self.fallback = spline_nan_fallback(self.method, X, self.matlab_spline)
        self.fallback_kind = nonfinite_kind(X) if self.fallback else ""
        self.inf_poisoned = False
        if self.fallback:
            # the port's rule: the same function's 'linear' (kept: the data), said once
            warn_spline_nan(caller or _caller_of(self.gi_order), _dropped_unit(nan_axis, X.ndim),
                            warn, self.fallback_kind)
            self.kind = "linear"
            self.axes = [_Axis("linear", n) for n in self.dims]
            self.X = X
            self.skip_zero = True
            return
        # (without MATLAB's spline rule a spline's data are finite here: the checks below are its)
        sites = None
        if self.kind == "spline" and self.matlab_spline and _has_nan(X):
            # MATLAB's rule (matlab=True): spline.m drops a site with a NaN in any of the values,
            # for every line at once
            other = tuple(a for a in range(X.ndim) if a != nan_axis)
            keep = ~np.isnan(X).any(axis=other) if other else ~np.isnan(X)
            sites = np.flatnonzero(keep) + 1
            _warn_dropped()
            if sites.size < 2:
                raise ValueError(_TOO_FEW_SITES)
            X = np.take(X, sites - 1, axis=nan_axis)
        self.axes = [_Axis(self.kind, n, sites if a == nan_axis else None)
                     for a, n in enumerate(self.dims)]
        # MATLAB's spline of data that hold +-Inf: the Inf's NaN slopes reach every coefficient,
        # so every value inside is NaN (interp_check.m part F2e, the user's run of 2026-12-01: one
        # Inf in a 5x6x5 volume, all 152 queries NaN); outside -- after dropped slices, beyond the
        # kept sites (part F2c) -- an extrap value given stays (inferred; part F2f probes it).
        # Only MATLAB's rule gets here with an Inf (the port's falls back to 'linear' above), and
        # nothing needs preparing then
        self.inf_poisoned = (self.kind == "spline" and self.matlab_spline
                             and bool(np.isinf(X).any()))
        if not self.inf_poisoned:
            for axis, ax in enumerate(self.axes):
                X = ax.prepare(X, axis)
        self.X = X
        # a weight of 0 changes nothing unless the data hold NaN or Inf
        self.skip_zero = not (self.kind == "cubic" and self.matlab) or bool(np.isfinite(X).all())

    def __call__(self, coords, extrap=None):
        q = [np.asarray(c, dtype=float) for c in coords]
        if len(q) != len(self.dims):
            raise ValueError(f"Gridded: {len(self.dims)} coordinate arrays expected")
        shape = q[0].shape
        q = [c.ravel() for c in q]
        if self.fallback:
            return _linear_fallback(self.X, q, extrap, self.gi_order).reshape(shape)
        if self.inf_poisoned:
            return _poisoned_values(self.axes, q, extrap, self.cplx).reshape(shape)
        X, skip = self.X, self.skip_zero
        out = _query(self.axes, self.kind, q, extrap, lambda rows: (X, None, skip), self.cplx,
                     self.gi_order)
        return out.reshape(shape)


def interpn(V, coords, method="cubic", extrap=None, *, matlab=None, warn=None, caller="interpn"):
    """``interpn(V, q1, q2, ..., method, extrap)`` on the default grid for 'cubic' and 'spline':
    V an N-D array -- or a :class:`LazyLast`, whose last dimension is read a frame at a time --
    ``coords`` one array of query positions per dimension (1-based, all of one shape); the result
    has that shape. Positions outside [1, n] give ``extrap`` (None: NaN; a spline extrapolates),
    a NaN coordinate NaN. ``matlab``: MATLAB's NaN rules (:class:`Gridded`). Without MATLAB's
    spline rule a 'spline' of data that hold a NaN or an Inf is :func:`interpn_linear` (NaN
    outside without an ``extrap``), said once naming ``caller`` through ``warn`` (None:
    ``mlr.warn``). A LazyLast is decided on the whole series (:func:`series_fallback`): when any
    of its frames holds a NaN or an Inf, every query is :func:`interpn_linear`'s, the warning
    naming what the frames hold; each frame is checked once -- those the spline reads as it reads
    them, the others in one more pass -- and the LazyLast remembers the answers. MATLAB's rule on
    a LazyLast drops every frame that holds a NaN and is NaN everywhere inside when a frame it
    keeps holds an Inf (the same check), as on an array."""
    method = normalize_method(method)
    if method not in ("cubic", "spline"):
        raise ValueError("interpn here is for 'cubic' and 'spline'")
    q = [np.asarray(c, dtype=float) for c in coords]
    shape = q[0].shape
    q = [c.ravel() for c in q]
    if not isinstance(V, LazyLast):
        return Gridded(V, method, matlab=matlab, warn=warn, caller=caller)(q, extrap).reshape(shape)
    dims = V.shape
    _refuse_1d_cubic(method, len(dims))
    if len(q) != len(dims):
        raise ValueError(f"interpn: {len(dims)} coordinate arrays expected")
    _check_dims(dims)
    kind = _kind(method, dims)
    use_matlab = MATLAB_CUBIC_NAN if matlab is None else bool(matlab)
    matlab_spline = MATLAB_SPLINE_NAN if matlab is None else bool(matlab)
    axes = [_Axis(kind, n) for n in dims]
    cplx = np.issubdtype(V.dtype, np.complexfloating)
    gi = tuple(range(len(dims)))
    cache: dict = {}
    state = {"check": False}

    def prepare(rows_last):
        # the rows of the last axis this block needs; the other axes are prepared densely
        needed = np.unique(rows_last)
        key = tuple(needed.tolist())
        if key not in cache:
            cache.clear()
            X = _lazy_last_array(V, axes[-1], needed, state["check"])
            for axis in range(X.ndim - 1):
                X = axes[axis].prepare(X, axis)
            skip = not (kind == "cubic" and use_matlab) or bool(np.isfinite(X).all())
            cache[key] = (X, skip)
        X, skip = cache[key]
        return X, np.searchsorted(needed, rows_last), skip

    if kind != "spline":
        return _query(axes, kind, q, extrap, prepare, cplx, gi).reshape(shape)
    # A spline is decided on the whole series. Frames not checked yet: the spline checks each
    # frame it reads and stops at the first that holds a NaN or an Inf; then the frames it did not
    # read are checked (one read each). The LazyLast remembers every answer.
    out = None
    if not V.checked():
        state["check"] = True
        try:
            out = _query(axes, kind, q, extrap, prepare, cplx, gi)
        except _NonFiniteFrame:
            out = None
        state["check"] = False
        cache.clear()
    nan_f, inf_f = V.check()
    if not (nan_f or inf_f):
        if out is None:
            out = _query(axes, kind, q, extrap, prepare, cplx, gi)
        return out.reshape(shape)
    if not matlab_spline:
        # the port's rule: a frame of the series holds a NaN or an Inf -- the series' 'linear',
        # which reads the two frames around each query time, said once
        warn_spline_nan(caller, _dropped_unit(len(dims) - 1, len(dims)), warn,
                        _kind_text(bool(nan_f), bool(inf_f)))
        return interpn_linear(V, q, np.nan if extrap is None else extrap).reshape(shape)
    # MATLAB's rule (matlab=True): as spline.m, drop every frame with a NaN and interpolate along
    # the last axis through the others; an Inf in a frame kept makes every value inside NaN
    if nan_f:
        bad = set(nan_f)
        sites = np.array([j + 1 for j in range(dims[-1]) if j not in bad])
        _warn_dropped()
        if sites.size < 2:
            raise ValueError(_TOO_FEW_SITES)
        axes[-1] = _Axis(kind, dims[-1], sites)
    if set(inf_f) - set(nan_f):
        return _poisoned_values(axes, q, extrap, cplx).reshape(shape)
    return _query(axes, kind, q, extrap, prepare, cplx, gi).reshape(shape)


# ----------------------------------------------------------------------------------------------
# interpn 'linear' and 'nearest' (moved here from analysis/registration.py, which re-exports them)
# ----------------------------------------------------------------------------------------------
def _nan_query_points(out, q, shape, inside):
    """MATLAB's rule for NaN query points (interpn, every method; measured in R2025b,
    validation/interp_check.m -- a NaN beside an outside coordinate is inferred, its part F
    probes it): a point with a NaN coordinate is NaN -- also with an extrap value -- unless
    another coordinate is outside [1, size], which gives the extrap. In place."""
    if inside.all():
        return
    nanq = np.zeros(inside.shape, dtype=bool)
    outside = np.zeros(inside.shape, dtype=bool)
    for d, c in enumerate(q):
        nanq |= np.isnan(c)
        with np.errstate(invalid="ignore"):
            outside |= (c < 1) | (c > shape[d])
    out[nanq & ~outside] = np.nan


def interpn_linear(V, coords, extrap=np.nan):
    """``interpn(V, y, x, z, t, 'linear', extrap)`` on the default grid (1-based): multilinear
    interpolation of the n-D array ``V`` at ``coords`` (one array of query positions per
    dimension); points outside [1, size] in any dimension get ``extrap``, a NaN coordinate NaN
    (MATLAB's rule). ``V`` may be a :class:`LazyLast` (a time series read a frame at a time): only
    the frames the queries reach are read, as floats, and the arithmetic is the same. Complex data
    give a complex result (real data: float64, as always); an Inf in one part of a complex sample
    leaves the other part its value (numpy's product would make it NaN: render/interpn.py,
    "Complex data"). The 'linear' that an interpn 'spline' of data with NaN or Inf is given
    (:func:`interpn`)."""
    lazy = isinstance(V, LazyLast)
    dt = np.dtype(np.float64)
    if not lazy:
        V = np.asarray(V)
        if np.issubdtype(V.dtype, np.complexfloating):
            dt = np.dtype(np.complex128)
        V = np.asarray(V, dtype=dt)
    q = [np.asarray(c, dtype=float).ravel() for c in coords]
    out = np.full(q[0].shape, extrap, dtype=float)
    inside = np.ones(q[0].shape, dtype=bool)
    for d, c in enumerate(q):
        inside &= (c >= 1) & (c <= V.shape[d])
    _nan_query_points(out, q, V.shape, inside)
    if not inside.any():
        return out.astype(dt) if dt != out.dtype else out
    lo, w = [], []
    for d, c in enumerate(q):
        c = c[inside]
        n = V.shape[d]
        i0 = np.minimum(np.floor(c).astype(np.int64), max(n - 1, 1))
        i0 = np.maximum(i0, 1)
        lo.append(i0)
        w.append(c - i0)
    nd = len(q)
    if lazy:
        need = np.unique(np.concatenate([lo[-1], np.minimum(lo[-1] + 1, V.shape[-1])])) - 1
        frames = [V.frame(j) for j in need]
        if any(np.issubdtype(f.dtype, np.complexfloating) for f in frames):
            dt = np.dtype(np.complex128)
        block = np.stack([f.astype(dt) for f in frames], axis=-1)
        del frames
    if dt != out.dtype:
        out = out.astype(dt)
    acc = np.zeros(inside.sum(), dtype=dt)
    for corner in range(2 ** nd):
        weight = np.ones(acc.shape)
        idx = []
        for d in range(nd):
            bit = (corner >> d) & 1
            weight = weight * (w[d] if bit else 1 - w[d])
            idx.append(np.minimum(lo[d] + bit, V.shape[d]) - 1)
        nz = weight != 0
        if nz.any():
            if lazy:
                vals = block[tuple(i[nz] for i in idx[:-1]) + (np.searchsorted(need, idx[-1][nz]),)]
            else:
                vals = V[tuple(i[nz] for i in idx)]
            # (complex data: an Inf in one part leaves the other part its value, _cmul_real;
            # an Inf and a -Inf in one cell make NaN, as IEEE and MATLAB do)
            with np.errstate(invalid="ignore"):
                acc[nz] += (_cmul_real(vals, weight[nz], w_first=True) if np.iscomplexobj(vals)
                            else weight[nz] * vals)
    out[inside] = acc
    return out


def interpn_nearest(V, coords, extrap=np.nan):
    """``interpn(V, y, x, z, t, 'nearest', extrap)`` on the default grid: each query takes the
    sample nearest to it in every dimension (``floor(q + 0.5)``: ties go up, as interp3's
    nearest); points outside [1, size] get ``extrap``, a NaN coordinate NaN (MATLAB's rule).
    ``V`` may be a :class:`LazyLast`."""
    lazy = isinstance(V, LazyLast)
    if not lazy:
        V = np.asarray(V)
    q = [np.asarray(c, dtype=float).ravel() for c in coords]
    out = np.full(q[0].shape, extrap, dtype=float)
    inside = np.ones(q[0].shape, dtype=bool)
    for d, c in enumerate(q):
        inside &= (c >= 1) & (c <= V.shape[d])
    _nan_query_points(out, q, V.shape, inside)
    if not inside.any():
        return out
    idx = [np.clip(np.floor(c[inside] + 0.5).astype(np.int64), 1, V.shape[d]) - 1
           for d, c in enumerate(q)]
    if lazy:
        need = np.unique(idx[-1])
        block = np.stack([V.frame(j) for j in need], axis=-1)
        out[inside] = block[tuple(idx[:-1]) + (np.searchsorted(need, idx[-1]),)]
    else:
        out[inside] = V[tuple(idx)]
    return out
