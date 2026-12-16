"""MATLAB behaviour that more than one module needs, in one place.

Each function reproduces a MATLAB built-in, or a MATLAB idiom on mrTools' data, quirks included,
so that results can be compared with MATLAB bit for bit. Several of these used to be copied
into the modules that needed them, and the copies had drifted apart (six of the seven ``round``
copies were wrong for 0.49999999999999994). A new MATLAB-behaviour helper belongs here, not in
the module that happens to need it first.

Layering: this module imports only the standard library and numpy, never anything from
mrpytools (tests/test_mlab.py checks), so every module can use it without an import cycle.

Values use the representation of :mod:`mrpytools.io.matfile`: ``None`` is MATLAB ``[]``; a
cell is an object ndarray (or a Python list or tuple); a numeric row vector is a ``(1, n)``
float array. Struct values (MatStruct, MatStructArray) are recognised by their ``shape`` and
``size`` attributes, so this module does not need to import them.

numbers     mround (round), mcolon (a:d:b), mlength (length)
text        num2str, str2double, sprintf_g (sprintf('%.<n>g', x)), sprintf_i (sprintf('%i', x)),
            sprintf_f (sprintf('%.<n>f', x))
statistics  hist ([counts, centers] = hist(y, n)), nanmean, prctile, iqr
optimization fminsearch (MATLAB's Nelder-Mead, fminsearch.m), eps_of (eps(x))
arrays      as_row, as_floats, drop_trailing_singletons (MATLAB size)
cells       iscell, cell_items (c{:}), as_cell_items, cell_row ({a, b, c})
colormaps   gray, hot, hsv, jet, cool, pink, bone, copper, flag, hsv2rgb, rgb2hsv, brighten
            (mrTools' own colormapFunctions are in core/colormaps.py)
colours     COLOR_ORDER (MATLAB's default colour order, R2025a and later: the user's MATLAB),
            COLOR_ORDER_R2014B (R2014b to R2024b's), series_color (the colour of a series)
"""

from __future__ import annotations

import numpy as np

__all__ = ["mround", "mrem", "mcolon", "mlength", "num2str", "sprintf_g", "sprintf_i", "sprintf_f", "hist", "hist_edges", "nanmean",
           "prctile", "iqr", "as_row", "as_floats", "drop_trailing_singletons", "iscell",
           "cell_items", "as_cell_items", "cell_row", "gray", "hot", "hsv", "jet", "cool", "pink",
           "bone", "copper", "flag", "hsv2rgb", "rgb2hsv", "brighten", "COLOR_ORDER",
           "COLOR_ORDER_R2014B", "series_color"]

_EPS = np.finfo(float).eps


# ----------------------------------------------------------------------------------------------
# numbers
# ----------------------------------------------------------------------------------------------
def mround(x):
    """MATLAB ``round``: halves away from zero; NaN and +-Inf unchanged; the real and imaginary
    parts of a complex value rounded separately.

    Returns a float (or complex) ndarray, or a numpy scalar for a scalar argument; wrap it in
    ``int()`` or ``float()`` where a Python number is needed.

    Not ``sign(x)*floor(abs(x)+0.5)``: that addition rounds, which takes 0.49999999999999994
    to 1 and each odd integer between 2^52 and 2^53 to the next even one (2^52+1 -> 2^52+2),
    where MATLAB returns 0 and the integer itself. ``a - floor(a)`` is exact, so comparing the
    fraction with 0.5 is exact too.
    """
    x = np.asarray(x)
    if np.iscomplexobj(x):
        out = np.empty(x.shape, dtype=complex)
        out.real = mround(x.real)
        out.imag = mround(x.imag)
        return out if out.ndim else out[()]
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    r = np.floor(a)
    with np.errstate(invalid="ignore"):   # +-Inf: Inf - Inf is NaN, and NaN >= 0.5 is false
        return np.sign(x) * (r + ((a - r) >= 0.5))


def mrem(x, y):
    """MATLAB ``rem(x, y)`` of real scalars: ``x - fix(x/y)*y`` computed exactly (C's fmod), with
    MATLAB's rule that when y is not an integer and the quotient ``x/y`` is within roundoff error
    of an integer, the result is 0 (``rem(0.3, 0.1)`` is 0, where fmod gives 0.09999999999999998;
    the tolerance taken here is one spacing of the quotient). ``rem(x, 0)`` is NaN."""
    x, y = float(x), float(y)
    if y == 0 or np.isnan(x) or np.isnan(y) or np.isinf(x):
        return float("nan")
    if np.isinf(y):
        return x
    r = float(np.fmod(x, y))
    if y != np.trunc(y):
        q = x / y
        if abs(q - np.round(q)) <= np.spacing(abs(q)):
            r = 0.0
    return r


def mcolon(a, d, b) -> np.ndarray:
    """MATLAB ``a:d:b`` for doubles, bit-identical (Moler's colonop algorithm). Returns (1, n).

    The first half is ``a + k*d`` and the second half ``c - k*d``, counted back from the end
    point ``c = a + n*d`` (which is snapped to ``b`` when within 2*eps*max(|a|,|b|)); the middle
    of an even number of intervals is ``(a+c)/2``. The number of elements is not
    ``floor((b-a)/d) + 1``: ``0:0.1:0.3`` has 4 although (0.3-0)/0.1 is 2.9999999999999996.
    """
    a, d, b = float(a), float(d), float(b)
    if (np.isnan(a) or np.isnan(d) or np.isnan(b) or d == 0 or (d > 0 and a > b)
            or (d < 0 and a < b)):
        return np.zeros((1, 0))
    if np.isinf(d):
        return np.array([[a]])  # e.g. 0:1/0:1 -> 0
    tol = 2.0 * _EPS * max(abs(a), abs(b))
    sig = np.sign(d)
    if a == np.floor(a) and d == 1:
        n = np.floor(b) - a
    elif a == np.floor(a) and d == np.floor(d):
        q = np.floor(a / d)
        r = a - q * d
        n = np.floor((b - r) / d) - q
    else:
        n = float(mround((b - a) / d))
        if sig * (a + n * d - b) > tol:
            n = n - 1
    n = int(n)
    c = a + n * d
    if sig * (c - b) > -tol:
        c = b
    out = np.zeros(n + 1)
    k = np.arange(0, n // 2 + 1)
    out[k] = a + k * d
    out[n - k] = c - k * d
    if n % 2 == 0:
        out[n // 2] = (a + c) / 2
    return out.reshape(1, -1)


def mlength(x) -> int:
    """MATLAB ``length``: 0 for an empty value, otherwise the largest dimension.

    ``None`` -> 0; str, list, tuple -> ``len``; anything with ``shape`` and ``size`` (ndarray,
    MatStruct, MatStructArray) -> its largest dimension, 0 if empty; numbers and numpy scalars
    -> 1.
    """
    if x is None:
        return 0
    if isinstance(x, (str, list, tuple)):
        return len(x)
    if not isinstance(x, np.generic) and hasattr(x, "shape") and hasattr(x, "size"):
        # (default=1: a 0-d array is a scalar)
        return 0 if x.size == 0 else int(max(x.shape, default=1))
    return 1


# ----------------------------------------------------------------------------------------------
# text
# ----------------------------------------------------------------------------------------------
def sprintf_g(x, digits: int) -> str:
    """MATLAB ``sprintf('%.<digits>g', x)`` of a real scalar: C's %g, an exponent of at least
    two digits ('1e-07', as MATLAB prints it on macOS and Linux), and MATLAB's 'NaN', 'Inf',
    '-Inf'."""
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    s = f"{x:.{digits}g}"
    if "e" in s:
        mant, exp = s.split("e")
        s = f"{mant}e{exp[0]}{exp[1:].lstrip('0').rjust(2, '0')}"
    return s


#: num2str's most significant digits for a value that is not an integer: MATLAB R2025b gives
#: num2str(1e15/3) = '333333333333333.3' (validation/anatomy_check.m section E), 16 digits where
#: floor(log10)+5 would give 19 -- num2str.m's min(maxFieldWidth=12, ...) + floatWidthOffset=4
NUM2STR_MAX_DIGITS = 16


def _num2str_rows(a) -> list:
    """num2str's input as rows: a scalar or 1-D array is one row; a 2-D array its rows; more
    dimensions MATLAB's ``size(x)`` with two outputs -- the trailing dimensions run along the row
    (column-major)."""
    a = np.asarray(a, dtype=float) + 0.0                 # 0+x: no negative zero (num2str.m)
    if a.ndim <= 1:
        return [a.reshape(-1)]
    a = a.reshape(a.shape[0], -1, order="F")
    return [a[i] for i in range(a.shape[0])]


def _trim_columns(rows: list) -> str:
    """The rows of a char matrix with the blank columns common to all rows removed on the left
    and right (strtrim of a char array; one row: its leading and trailing blanks); several rows
    joined with newlines."""
    if len(rows) == 1:
        return rows[0].strip(" ")
    width = max(len(r) for r in rows)
    rows = [r.rjust(width) for r in rows]                 # (every field right-aligned)
    used = [j for j in range(width) if any(r[j] != " " for r in rows)]
    if not used:
        return "\n".join("" for _ in rows)
    return "\n".join(r[used[0]:used[-1] + 1] for r in rows)


def num2str(x) -> str:
    """MATLAB ``num2str(x)`` of a real number, vector or matrix in num2str.m's default format
    (no precision or format argument):

    * an array of several elements, every one an integer (NaN and +-Inf count, ``isequaln(x,
      fix(x))``): num2str returns ``int2str(x)`` -- every element right-aligned in a field of
      ``floor(log10(m)) + 3`` characters, m the largest magnitude with NaN and +-Inf counted as
      314 (int2str.m; 3 when m is 0), so the digits of the largest magnitude plus two, **no column
      for a minus sign**: ``[-24 -121 -77]`` gives '-24 -121  -77' (MATLAB R2025b,
      validation/glmv2plots_check.m), ``1:16`` '1   2 ...   9  10 ...  16';
    * a scalar, and any other array: every element ``sprintf('%<d+7>.<d>g')`` -- a field of
      d + 7 characters, the longest a ``%.<d>g`` number can be -- with d = min(12, max(1,
      floor(log10(m)) + 1)) + 4 significant digits (1 when m is 0), m the largest magnitude with
      NaN and +-Inf counted as 314 here too: '0.33333', '123.456', '1e-07', '333333333333333.3';
      ``[0.5 0.25]`` '0.5        0.25'; ``[1.5 NaN -Inf]`` '1.5           NaN          -Inf' and
      ``[0.123456789 NaN]`` '0.1234568           NaN' (d = 7: NaN as 314); a whole-number scalar
      prints exactly up to 16 digits and ``num2str(1e20)`` is '1e+20' (all MATLAB R2025b,
      glmv2plots_check.m section N -- which also probes large whole numbers in arrays, where this
      keeps int2str's exact digits);
    * then the blank columns common to all rows go (a scalar or a row: its leading blanks).

    NaN, Inf, -Inf as MATLAB writes them; -0 as '0'; '' for an empty value (``None`` -- MATLAB's
    ``[]`` -- too). A matrix of several
    rows -- MATLAB's char matrix -- comes back as its rows joined with newlines. How numbers are
    written into MATLAB's names, titles and printouts (findMaxRoi's coordinates, Combine/Transform
    Overlays' expressions and names: combine/mexpr.py, glmPlot's contrast names, ...). (A
    uicontrol given a number as its String writes it with '%g' instead: core/panels.py,
    measured.) Not covered: num2str's precision and format arguments, complex values."""
    if x is None:                                         # (asarray would make None a NaN)
        return ""
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return ""
    rows = _num2str_rows(a)
    flat = np.concatenate(rows)
    finite = np.isfinite(flat)
    # the largest magnitude, NaN and +-Inf counted as 314 (int2str.m's rule; R2025b's num2str
    # gives a non-integer array with NaN or Inf the same d: [0.123456789 NaN] '0.1234568 ...')
    m = float(np.max(np.abs(np.where(finite, flat, 314.0))))
    if flat.size > 1 and np.all(np.isnan(flat) | (flat == np.trunc(flat))):     # int2str
        def text(v):
            return sprintf_g(v, 5) if not np.isfinite(v) else "%.0f" % v
        width = 3 if m == 0 else int(np.floor(np.log10(m))) + 3
        return _trim_columns(["".join(text(v).rjust(width) for v in r) for r in rows])
    if m == 0:
        d = 1
    else:
        d = min(NUM2STR_MAX_DIGITS - 4, max(1, int(np.floor(np.log10(m))) + 1)) + 4
    width = d + 7
    return _trim_columns(["".join(sprintf_g(v, d).rjust(width) for v in r) for r in rows])


def sprintf_i(x) -> str:
    """MATLAB ``sprintf('%i', x)`` of a real scalar: the integer for an integer value; any other
    value is printed with %e, as MATLAB overrides a conversion that does not fit the data
    (``sprintf('%i', 12.5)`` = '1.250000e+01'); NaN, Inf, -Inf."""
    x = float(np.ravel(np.asarray(x, dtype=float))[0])
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == np.trunc(x):
        return "%d" % x
    return "%e" % x


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def hist_edges(miny, maxy, nbins):
    """hist.m's bins for ``nbins`` equal bins between ``miny`` and ``maxy`` (the non-NaN
    values' minimum and maximum; equal: bins of width 1 around the value, ``miny -
    floor(nbins/2) - 0.5`` ...). Returns ``(xx, binwidth, centers)``: the ``nbins + 1`` edges,
    ``binwidth = (maxy - miny)/nbins`` and the centres ``xx(1:end-1) + binwidth/2``.

    The edges are linspace's, ``miny + ((0:nbins)*(maxy - miny))/nbins`` -- the product before
    the division -- with the last edge ``maxy``. MATLAB R2025b's hist computes them so: its clip
    of validation/mralign_check.m's three test images (the user's run of 2026-12-01) is these
    centres bit for bit, while ``miny + binwidth*(0:nbins)`` (the older hist.m's, used here
    until then) misses one of them by an ulp."""
    nbins = int(nbins)
    if miny == maxy:
        miny = miny - np.floor(nbins / 2) - 0.5
        maxy = maxy + np.ceil(nbins / 2) - 0.5
    with np.errstate(invalid="ignore", over="ignore"):
        binwidth = (maxy - miny) / nbins
        xx = miny + (np.arange(nbins + 1, dtype=float) * (maxy - miny)) / nbins
        xx[0] = miny
        xx[-1] = maxy
        centers = xx[:-1] + binwidth / 2
    return xx, binwidth, centers


def hist(y, nbins: int = 10):
    """MATLAB's ``[counts, centers] = hist(y, nbins)`` for the values of ``y`` (any shape, taken
    as a vector; NaNs are not counted), as hist.m computes it:

    * ``nbins`` equal bins between the minimum and maximum of the non-NaN values -- edges
      ``xx = miny + ((0:nbins)*(maxy - miny))/nbins`` (linspace's: :func:`hist_edges`) with the
      last edge set to ``maxy``; a constant ``y`` gets bins of width 1 around its value
      (``miny - floor(nbins/2) - 0.5`` ...);
    * the counts are histc's on the edges shifted by ``eps(xx)`` ("Shift bins so the interval
      is ( ] instead of [ )"), with histc's first and last bins merged into their neighbours: a
      value on an interior edge counts in the bin *below* -- as MathWorks documents it, "hist
      includes values falling on the right edge of each bin (the first bin includes both
      edges)" -- the minimum in the first bin, the maximum in the last.

    Returns ``(counts, centers)``: an int64 array of ``nbins`` counts (all 0 when there is no
    value) and the bin centres ``xx(1:end-1) + binwidth/2``. Used by mrLoadRet's display clip of
    a base anatomy (isbase.m defaultClip) and mlrDisplayEPI's image clip."""
    nbins = int(nbins)
    y = np.ravel(np.asarray(y, dtype=float), order="F")
    vals = y[~np.isnan(y)]
    miny, maxy = (float(vals.min()), float(vals.max())) if vals.size else (np.nan, np.nan)
    xx, _binwidth, centers = hist_edges(miny, maxy, nbins)
    with np.errstate(invalid="ignore", over="ignore"):
        edges = xx + np.spacing(np.abs(xx))          # bins = xx + eps(xx)
    if vals.size == 0 or not np.all(np.isfinite(edges)):
        return np.zeros(nbins, dtype=np.int64), centers
    # histc(y, [-inf bins]): bin k holds edges(k) <= y < edges(k+1); then the first two and the
    # last two of histc's bins are merged -- each value's bin is the number of shifted edges at
    # or below it, clamped to 1 ... nbins
    k = np.clip(np.searchsorted(edges, vals, side="right"), 1, nbins)
    return np.bincount(k - 1, minlength=nbins).astype(np.int64), centers


def nanmean(x, axis=None):
    """The Statistics Toolbox's ``nanmean(x, dim)``: the sum of the non-NaN values divided by
    their number (NaN where there is none), without warnings."""
    x = np.asarray(x, dtype=float)
    nans = np.isnan(x)
    n = np.sum(~nans, axis=axis)
    s = np.sum(np.where(nans, 0.0, x), axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / np.where(n == 0, np.nan, n)


def prctile(x, p, axis=0):
    """MATLAB's ``prctile(x, p, dim)`` (the 'exact' method): the sorted non-NaN values of each
    column stand for the percentiles 100*(0.5:1:n-0.5)/n; ``p`` is interpolated linearly between
    them and clamped to the smallest and largest value outside that range; a column without
    values gives NaN. ``p`` a scalar or a sequence; the result has ``len(p)`` (or no) entries along
    ``axis``."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, 0)
    ps = np.atleast_1d(np.asarray(p, dtype=float))
    xs = np.sort(x, axis=0)                          # NaNs sort last
    n = np.sum(~np.isnan(x), axis=0)                 # values per column
    out = np.full((ps.size,) + x.shape[1:], np.nan)
    for i, pv in enumerate(ps):
        r = (pv / 100.0) * n                         # prctile.m: r = (p/100)*n
        k = np.floor(r + 0.5)                        # the value just before r
        kp1 = k + 1
        r = r - k
        k = np.where((k < 1) | np.isnan(k), 1, k)
        kp1 = np.minimum(kp1, n)
        ok = n > 0
        kk = (np.where(ok, k, 1) - 1).astype(np.int64)
        kkp1 = (np.where(ok, kp1, 1) - 1).astype(np.int64)
        xk = np.take_along_axis(xs, kk[None], axis=0)[0]
        xkp1 = np.take_along_axis(xs, kkp1[None], axis=0)[0]
        y = (0.5 + r) * xkp1 + (0.5 - r) * xk
        y = np.where(r == -0.5, xk, y)               # values hit exactly are copied
        y = np.where(xk == xkp1, xk, y)              # identical values are copied
        out[i] = np.where(ok, y, np.nan)
    out = np.moveaxis(out, 0, axis)
    return out if np.ndim(p) else np.take(out, 0, axis=axis)


def iqr(x, axis=0):
    """MATLAB's ``iqr(x, dim)`` (in MATLAB itself since R2022a, the Statistics Toolbox's
    before): ``diff(prctile(x, [25; 75], dim))``."""
    q = prctile(x, [25.0, 75.0], axis=axis)
    return np.take(q, 1, axis=axis) - np.take(q, 0, axis=axis)


# ----------------------------------------------------------------------------------------------
# numeric arrays
# ----------------------------------------------------------------------------------------------
def as_row(x) -> np.ndarray:
    """A numeric value (number, list, tuple, range or array) as a MATLAB double row vector:
    a ``(1, n)`` float array, ``(1, 0)`` if empty -- ``None`` (MATLAB's ``[]``) too (until
    2026-12-16 ``np.asarray(None, dtype=float)`` made it ``[[NaN]]``).

    Elements are taken in C order, which is MATLAB's linear order for the scalars and vectors
    this is meant for. As with ``np.asarray``, a float64 array is reshaped, not copied.
    """
    if x is None:
        return np.zeros((1, 0))
    return np.asarray(x, dtype=float).reshape(1, -1)


def as_floats(x) -> list[float]:
    """A numeric value as a list of Python floats in MATLAB linear (column-major) order;
    ``None`` (``[]``) gives ``[]``."""
    if x is None:
        return []
    return [float(v) for v in np.ravel(np.asarray(x, dtype=float), order="F")]


def drop_trailing_singletons(a: np.ndarray) -> np.ndarray:
    """``a`` reshaped to its MATLAB size: trailing singleton dimensions beyond the second dropped
    (MATLAB's 2x3x1 array is 2x3). Returns ``a`` itself when there are none."""
    shape = list(a.shape)
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    return a.reshape(shape, order="F") if tuple(shape) != a.shape else a


# ----------------------------------------------------------------------------------------------
# cells
# ----------------------------------------------------------------------------------------------
def iscell(x) -> bool:
    """MATLAB ``iscell``: an object ndarray, or a Python list or tuple."""
    return isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object)


def cell_items(c) -> list:
    """MATLAB ``c{:}``: the elements of a cell as a list, in linear (column-major) order.

    ``[]`` (``None`` or an empty numeric array) and ``''`` count as an empty cell, which is how
    mrTools often stores one. Any other non-cell raises TypeError, as MATLAB's brace indexing
    does.
    """
    if c is None:
        return []
    if isinstance(c, (list, tuple)):
        return list(c)
    if isinstance(c, np.ndarray):
        if c.dtype == object:
            return list(c.ravel(order="F"))
        if c.size == 0:
            return []
    if isinstance(c, str) and c == "":
        return []
    raise TypeError("Cell contents reference from a non-cell array object.")


def as_cell_items(x) -> list:
    """The elements of a cell (in linear order), or a lone value as a one-element list;
    ``None`` gives ``[]``. Unlike :func:`cell_items` this never raises: a string, a numeric
    array or a struct is a single element."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def cell_row(items, empty=(1, 0)) -> np.ndarray:
    """MATLAB ``{a, b, c}``: a 1 x N cell (object ndarray) holding ``items``. ``empty`` is the
    shape returned when there are none (``(0, 0)`` for MATLAB's ``{}``)."""
    if len(items) == 0:
        return np.empty(empty, dtype=object)
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


# ----------------------------------------------------------------------------------------------
# MATLAB colormaps (MATLAB's exact formulas; matplotlib's versions differ slightly)
# ----------------------------------------------------------------------------------------------
def gray(m: int = 256) -> np.ndarray:
    """MATLAB ``gray(m)``."""
    g = np.arange(m) / max(m - 1, 1)
    return np.column_stack([g, g, g])


def hot(m: int = 256) -> np.ndarray:
    """MATLAB ``hot(m)``."""
    n = int(np.trunc(3 / 8 * m))   # MATLAB fix() (np.fix is deprecated in numpy 2.5)
    r = np.concatenate([np.arange(1, n + 1) / n, np.ones(m - n)])
    g = np.concatenate([np.zeros(n), np.arange(1, n + 1) / n, np.ones(m - 2 * n)])
    b = np.concatenate([np.zeros(2 * n), np.arange(1, m - 2 * n + 1) / (m - 2 * n)])
    return np.column_stack([r, g, b])


def jet(m: int = 256) -> np.ndarray:
    """MATLAB ``jet(m)`` (R2014b+ definition)."""
    n = int(np.ceil(m / 4))
    u = np.concatenate([np.arange(1, n + 1) / n, np.ones(n - 1), np.arange(n, 0, -1) / n])
    g = int(np.ceil(n / 2)) - (1 if (m % 4) == 1 else 0) + np.arange(1, len(u) + 1)
    r = g + n
    b = g - n
    J = np.zeros((m, 3))
    ok = r <= m
    J[r[ok] - 1, 0] = u[ok]
    ok = g <= m
    J[g[ok] - 1, 1] = u[ok]
    ok = b >= 1
    J[b[ok] - 1, 2] = u[len(u) - ok.sum():]
    return J


def hsv(m: int = 256) -> np.ndarray:
    """MATLAB ``hsv(m)``: hsv2rgb with h = (0:m-1)/m, s = v = 1."""
    h = np.arange(m) / m
    return hsv2rgb(h, np.ones(m), np.ones(m))


def cool(m: int = 256) -> np.ndarray:
    """MATLAB ``cool(m)``."""
    r = np.arange(m) / max(m - 1, 1)
    return np.column_stack([r, 1 - r, np.ones(m)])


def copper(m: int = 256) -> np.ndarray:
    """MATLAB ``copper(m)``."""
    r = np.arange(m) / max(m - 1, 1)
    return np.minimum(np.column_stack([1.25 * r, 0.7812 * r, 0.4975 * r]), 1.0)


def bone(m: int = 256) -> np.ndarray:
    """MATLAB ``bone(m)``."""
    return (7 * gray(m) + hot(m)[:, ::-1]) / 8


def pink(m: int = 256) -> np.ndarray:
    """MATLAB ``pink(m)``."""
    return np.sqrt((2 * gray(m) + hot(m)) / 3)


def flag(m: int = 256) -> np.ndarray:
    """MATLAB ``flag(m)``: red, white, blue, black, repeated."""
    f = np.array([[1.0, 0, 0], [1, 1, 1], [0, 0, 1], [0, 0, 0]])
    return np.tile(f, (int(np.ceil(m / 4)), 1))[:m]


def hsv2rgb(h, s, v) -> np.ndarray:
    """MATLAB ``hsv2rgb`` (its algorithm) for hue, saturation and value vectors -- the columns
    of MATLAB's n x 3 argument. Returns n x 3."""
    h = np.asarray(h, float)
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    h6 = 6 * h
    k = np.floor(h6)
    p = h6 - k
    t = 1 - s
    n = 1 - s * p
    p = 1 - (s * (1 - p))
    kc = (k == 0) | (k == 6)
    r = kc * 1.0
    g = kc * p
    b = kc * t
    for kk, (rr, gg, bb) in {1: ("n", 1, "t"), 2: ("t", 1, "p"), 3: ("t", "n", 1),
                             4: ("p", "t", 1), 5: (1, "t", "n")}.items():
        mask = k == kk
        vals = {"n": n, "t": t, "p": p}
        r = r + mask * (vals[rr] if isinstance(rr, str) else rr)
        g = g + mask * (vals[gg] if isinstance(gg, str) else gg)
        b = b + mask * (vals[bb] if isinstance(bb, str) else bb)
    out = np.column_stack([r, g, b]) * v[:, None]
    return out


def rgb2hsv(rgb) -> np.ndarray:
    """MATLAB ``rgb2hsv`` for an n x 3 (or 1 x 3) array. Returns n x 3."""
    c = np.atleast_2d(np.asarray(rgb, dtype=float))
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    v = np.max(c, axis=1)
    s = v - np.min(c, axis=1)
    z = s == 0
    s = s + z
    h = np.zeros_like(v)
    k = r == v
    h[k] = (g[k] - b[k]) / s[k]
    k = g == v
    h[k] = 2 + (b[k] - r[k]) / s[k]
    k = b == v
    h[k] = 4 + (r[k] - g[k]) / s[k]
    h = h / 6
    h[h < 0] += 1
    h = (~z) * h
    k = v != 0
    s[k] = (~z[k]) * s[k] / v[k]
    s[~k] = 0
    return np.column_stack([h, s, v])


def brighten(cmap, beta) -> np.ndarray:
    """MATLAB's ``brighten(map, beta)`` for a colormap (MATLAB's other forms, which change the
    current figure's colormap, are the caller's: ``colormap(gray); brighten(0.6)`` is
    ``brighten(gray(m), 0.6)``): ``map.^gamma`` with ``gamma = 1 - min(1-sqrt(eps), beta)`` for
    ``beta > 0`` (brighter) and ``1/(1 + max(-1+sqrt(eps), beta))`` otherwise (darker). Returns a
    float array of the map's shape. ``brighten(gray(256), 0.6)`` is ``gray(256)**0.4`` bit for bit
    (``1 - 0.6 == 0.4``)."""
    beta = float(beta)
    seps = float(np.sqrt(_EPS))
    gamma = 1 - min(1 - seps, beta) if beta > 0 else 1 / (1 + max(-1 + seps, beta))
    return np.asarray(cmap, dtype=float) ** gamma


# ----------------------------------------------------------------------------------------------
# MATLAB's default colour order
# ----------------------------------------------------------------------------------------------
#: MATLAB's default axes colour order since R2025a -- the light theme's 'gem' palette
#: (``orderedcolors('gem')``, MathWorks' "Graphics and App Themes"): the colours MATLAB gives
#: what is drawn without a colour of its own -- ``plot`` / ``plot3`` lines, ``scatter``, ``bar``
#: (since R2017b; ``hist``'s bars taken to follow it), ``errorbar`` -- the k-th series of an axes
#: taking row ``mod(k-1, 7)+1`` (its SeriesIndex). The user's MATLAB (R2025b) draws with these: his
#: references recorded the first (editStimfile's car trigger channel, getMaxRoiHrf's first line)
#: and the second (getMaxRoiHrf's second line) exactly; the other five are MathWorks'. Every port
#: of a MATLAB plot without a colour takes its colour from here (by the rule "what the user sees
#: matches his MATLAB as it runs"); code that sets its own order on purpose keeps it (glmPlot's and
#: plotConfidenceIntervals' color2RGB orders, jgMatlab's getcolor).
COLOR_ORDER = ((0.0660, 0.4430, 0.7450), (0.8660, 0.3290, 0.0), (0.9290, 0.6940, 0.1250),
               (0.5210, 0.0860, 0.8190), (0.2310, 0.6660, 0.1960), (0.1840, 0.7450, 0.9370),
               (0.8190, 0.0150, 0.5450))
#: The default colour order of R2014b to R2024b (``lines(7)`` there, ``get(groot,
#: 'factoryAxesColorOrder')``) -- for comparing with figures made by an older MATLAB; nothing in
#: mrPyTools draws with it.
COLOR_ORDER_R2014B = ((0.0, 0.4470, 0.7410), (0.8500, 0.3250, 0.0980),
                      (0.9290, 0.6940, 0.1250), (0.4940, 0.1840, 0.5560),
                      (0.4660, 0.6740, 0.1880), (0.3010, 0.7450, 0.9330),
                      (0.6350, 0.0780, 0.1840))


def series_color(k: int, order=COLOR_ORDER) -> tuple:
    """The colour MATLAB gives the ``k``-th (1-based) series drawn without a colour in an axes:
    ``ColorOrder(mod(k-1, n)+1, :)`` of the default colour order (:data:`COLOR_ORDER`, or the
    ``order`` given)."""
    return tuple(float(c) for c in order[(int(k) - 1) % len(order)])


# ----------------------------------------------------------------------------------------------
# optimization: fminsearch (MATLAB's Nelder-Mead simplex search)
# ----------------------------------------------------------------------------------------------
__all__ += ["fminsearch", "eps_of"]

# R2025b's header (validation/mralign_check.m, the user's run of 2026-12-01: "f(x)"; older
# releases printed "min f(x)")
_FMINSEARCH_HEADER = " Iteration   Func-count         f(x)         Procedure"
_FMINSEARCH_PRINT = {"notify": 1, "notify-detailed": 1, "none": 0, "off": 0, "iter": 3,
                     "iter-detailed": 3, "final": 2, "final-detailed": 2, "simplex": 4}


def eps_of(x) -> float:
    """MATLAB's ``eps(x)`` of a real double scalar: the distance from ``abs(x)`` to the next
    larger double, ``2^(floor(log2(abs(x)))-52)``; ``eps(0)`` and the subnormals' are
    ``2^-1074``; NaN for NaN and +-Inf."""
    x = abs(float(x))
    if not np.isfinite(x):
        return float("nan")
    if x == 0.0:
        return 5e-324
    import math
    _m, e = math.frexp(x)                       # x = m * 2^e, 0.5 <= m < 1
    return max(math.ldexp(1.0, e - 53), 5e-324)


def _max_omitnan(a) -> float:
    """MATLAB's ``max(a(:))`` of a real array: NaN values left out; NaN when all are NaN."""
    a = np.asarray(a, dtype=float).ravel()
    a = a[~np.isnan(a)]
    return float(a.max()) if a.size else float("nan")


def _max2(a: float, b: float) -> float:
    """MATLAB's ``max(a, b)`` of two real scalars: a NaN loses to a number."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a >= b else b


def _sprintf_spec(x: float, spec: str) -> str:
    """``sprintf(spec, x)`` for '%f' / '%e' / '%12.6g' with MATLAB's NaN / Inf spelling (no
    width for them: the caller pads)."""
    if x != x:
        return "NaN"
    if x in (float("inf"), float("-inf")):
        return "Inf" if x > 0 else "-Inf"
    return spec % x


def sprintf_f(x, precision: int = 6) -> str:
    """MATLAB's ``sprintf('%.<precision>f', x)`` of a real number: C's %f with ``precision``
    decimals (6 for MATLAB's '%f'), and 'NaN', 'Inf' and '-Inf' as MATLAB writes them (Python's
    '%f' gives 'nan' and 'inf'): ``sprintf_f(2/3, 4)`` '0.6667', ``sprintf_f(-np.inf, 2)``
    '-Inf'. The one copy: plot/plots.py (plotMeanFourierAmp's title), io/mlrimage.py
    (mlrnum2str), the GLM_v2 interrogators' printouts had their own (tests/test_mlab_rule.py)."""
    x = float(x)
    if x != x:
        return "NaN"
    if x in (float("inf"), float("-inf")):
        return "Inf" if x > 0 else "-Inf"
    return "%.*f" % (int(precision), x)


def fminsearch(fun, x0, options=None, *args, disp=None):
    """MATLAB's ``[x, fval, exitflag, output] = fminsearch(fun, x0, options, varargin{:})``: the
    Nelder-Mead simplex search of fminsearch.m (Lagarias, Reeds, Wright & Wright 1998), step by
    step as MathWorks' file does it, so that the sequence of points -- and so the result -- is
    MATLAB's:

    * the initial simplex: ``x0`` and ``n`` points with one coordinate changed -- by 5 %
      (``(1 + 0.05)*x(j)``) where it is not 0, set to 0.00025 where it is 0;
    * each iteration, after MATLAB's stable ``sort`` of the n+1 values (ties keep their order,
      NaN last): the convergence test ``max(abs(fv(1)-fv(2:n+1))) <= max(TolFun,
      10*eps(fv(1)))`` and ``max(max(abs(v(:,2:n+1)-v(:,1)))) <= max(TolX,
      10*eps(max(v(:,1))))`` (MATLAB's max, which leaves NaN out); then reflect (rho 1),
      expand (chi 2) if the reflection beats the best point, keep the reflection if it beats
      the n-th, else contract outside (psi 0.5, kept if not worse than the reflection) or
      inside (kept if better than the worst point), else shrink every point but the best
      towards it (sigma 0.5, n evaluations in order);
    * the centroid ``xbar = sum(v(:,1:n), 2)/n`` summed left to right; the loop runs while
      ``func_evals < MaxFunEvals && itercount < MaxIter``.

    ``fun(x, *args)`` gets ``x`` in the shape of ``x0`` (a fresh array each call, filled in
    column-major order as MATLAB's ``x(:) = ...``) and returns a real scalar. ``options``: a dict
    with optimset's names (case-insensitive; a missing or None / empty value takes the default):
    'TolX' and 'TolFun' (1e-4), 'MaxFunEvals' and 'MaxIter' (``200*numel(x0)``; the string
    '200*numberofvariables' too), 'Display' ('notify' -- the default: a message only when a
    limit stops the search --, 'off'/'none', 'iter', 'final', 'simplex', and their '-detailed'
    forms), 'FunValCheck' ('on': an error when ``fun`` returns NaN). 'OutputFcn' and 'PlotFcns'
    are not ported (NotImplementedError). What MATLAB prints goes to ``disp`` (one call per line
    MATLAB's disp / fprintf writes; default ``print``).

    Returns ``(x, fval, exitflag, output)``: ``x`` in the shape of ``x0``, ``fval`` a float,
    ``exitflag`` 1 (converged) or 0 (MaxFunEvals or MaxIter reached), ``output`` a dict with
    'iterations', 'funcCount', 'algorithm' ('Nelder-Mead simplex direct search') and 'message'
    (MATLAB's text). Differences: ``x0`` of any real type is taken as double (MATLAB refuses a
    non-double x0); a complex function value raises ValueError (MATLAB would compare real parts
    and sort by modulus); the 'simplex' display prints numpy's text of v and fv, not MATLAB's
    'format short e'."""
    opts = {} if options is None else {str(k).lower(): val for k, val in dict(options).items()}

    def option(name, default):
        val = opts.get(name.lower())
        if val is None or (not isinstance(val, str) and np.size(val) == 0):
            return default
        return val

    if disp is None:
        disp = print
    x0 = np.array(x0, dtype=float)
    shape = x0.shape
    n = int(x0.size)
    tolx = float(np.asarray(option("TolX", 1e-4)).item())
    tolf = float(np.asarray(option("TolFun", 1e-4)).item())
    maxfun = option("MaxFunEvals", 200 * n)
    maxiter = option("MaxIter", 200 * n)
    if isinstance(maxfun, str):
        if maxfun.lower() != "200*numberofvariables":
            raise ValueError("Option 'MaxFunEvals' must be an integer value if not the default.")
        maxfun = 200 * n
    if isinstance(maxiter, str):
        if maxiter.lower() != "200*numberofvariables":
            raise ValueError("Option 'MaxIter' must be an integer value if not the default.")
        maxiter = 200 * n
    maxfun = np.asarray(maxfun).item()
    maxiter = np.asarray(maxiter).item()
    prnt = _FMINSEARCH_PRINT.get(str(option("Display", "notify")).lower(), 1)
    fun_val_check = str(option("FunValCheck", "off")).lower() == "on"
    if option("OutputFcn", None) is not None or option("PlotFcns", None) is not None:
        raise NotImplementedError("fminsearch: OutputFcn and PlotFcns are not ported")
    fname = getattr(fun, "__name__", repr(fun))

    def evaluate(column):
        x = np.array(column, dtype=float).reshape(shape, order="F")
        f = np.asarray(fun(x, *args))
        if f.size != 1:
            raise ValueError("fminsearch: the function must return a scalar")
        f = f.reshape(()).item()
        if isinstance(f, complex):
            if fun_val_check:
                raise ValueError(f"User function '{fname}' returned a complex value when "
                                 "evaluated;\n FMINSEARCH cannot continue.")
            raise ValueError("fminsearch: complex function values are not supported")
        f = float(f)
        if fun_val_check and f != f:
            raise ValueError(f"User function '{fname}' returned NaN when evaluated;\n "
                             "FMINSEARCH cannot continue.")
        return f

    def iter_line(itercount, func_evals, f, how):
        disp(" %5.0f        %5.0f     %s         %s" % (itercount, func_evals,
                                                         _sprintf_spec(f, "%12.6g").rjust(12), how))

    def simplex_display(how, v, fv, func_evals):
        disp(" ")
        disp(how)
        disp("v = ")
        disp(str(v))
        disp("fv = ")
        disp(str(fv))
        disp("func_evals = ")
        disp(str(func_evals))

    rho, chi, psi, sigma = 1, 2, 0.5, 0.5
    xin = x0.ravel(order="F").copy()
    v = np.zeros((n, n + 1))
    fv = np.zeros(n + 1)
    v[:, 0] = xin
    fv[0] = evaluate(xin)
    func_evals = 1
    itercount = 0
    how = ""
    if prnt == 3:
        disp(" ")
        disp(_FMINSEARCH_HEADER)
        iter_line(itercount, func_evals, fv[0], how)
    elif prnt == 4:
        simplex_display(how, v, fv, func_evals)

    # the rest of the initial simplex (L. Pfeffer's suggestion)
    usual_delta = 0.05
    zero_term_delta = 0.00025
    for j in range(n):
        y = xin.copy()
        if y[j] != 0:
            y[j] = (1 + usual_delta) * y[j]
        else:
            y[j] = zero_term_delta
        v[:, j + 1] = y
        fv[j + 1] = evaluate(y)
    order = np.argsort(fv, kind="stable")
    fv = fv[order]
    v = v[:, order]
    how = "initial simplex"
    itercount += 1
    func_evals = n + 1
    if prnt == 3:
        iter_line(itercount, func_evals, fv[0], how)
    elif prnt == 4:
        simplex_display(how, v, fv, func_evals)

    while func_evals < maxfun and itercount < maxiter:
        if (_max_omitnan(np.abs(fv[0] - fv[1:])) <= _max2(tolf, 10 * eps_of(fv[0]))
                and _max_omitnan(np.abs(v[:, 1:] - v[:, :1]))
                <= _max2(tolx, 10 * eps_of(_max_omitnan(v[:, 0])))):
            break
        # xbar = the average of the n (not n+1) best points: sum(v(:,1:n), 2)/n, left to right
        total = np.zeros(n)
        for k in range(n):
            total = total + v[:, k]
        xbar = total / n
        xr = (1 + rho) * xbar - rho * v[:, -1]
        fxr = evaluate(xr)
        func_evals += 1
        if fxr < fv[0]:
            xe = (1 + rho * chi) * xbar - rho * chi * v[:, -1]
            fxe = evaluate(xe)
            func_evals += 1
            if fxe < fxr:
                v[:, -1] = xe
                fv[-1] = fxe
                how = "expand"
            else:
                v[:, -1] = xr
                fv[-1] = fxr
                how = "reflect"
        else:                                   # fv(1) <= fxr
            if fxr < fv[n - 1]:
                v[:, -1] = xr
                fv[-1] = fxr
                how = "reflect"
            else:                               # fxr >= fv(n): contract
                if fxr < fv[-1]:                # outside
                    xc = (1 + psi * rho) * xbar - psi * rho * v[:, -1]
                    fxc = evaluate(xc)
                    func_evals += 1
                    if fxc <= fxr:
                        v[:, -1] = xc
                        fv[-1] = fxc
                        how = "contract outside"
                    else:
                        how = "shrink"
                else:                           # inside
                    xcc = (1 - psi) * xbar + psi * v[:, -1]
                    fxcc = evaluate(xcc)
                    func_evals += 1
                    if fxcc < fv[-1]:
                        v[:, -1] = xcc
                        fv[-1] = fxcc
                        how = "contract inside"
                    else:
                        how = "shrink"
                if how == "shrink":
                    for j in range(1, n + 1):
                        v[:, j] = v[:, 0] + sigma * (v[:, j] - v[:, 0])
                        fv[j] = evaluate(v[:, j])
                    func_evals += n
        order = np.argsort(fv, kind="stable")
        fv = fv[order]
        v = v[:, order]
        itercount += 1
        if prnt == 3:
            iter_line(itercount, func_evals, fv[0], how)
        elif prnt == 4:
            simplex_display(how, v, fv, func_evals)

    x = v[:, 0].reshape(shape, order="F").copy()
    fval = float(fv[0])
    if func_evals >= maxfun:
        msg = ("Exiting: Maximum number of function evaluations has been exceeded\n"
               "         - increase MaxFunEvals option.\n"
               f"         Current function value: {_sprintf_spec(fval, '%f')} \n")
        if prnt > 0:
            disp(" ")
            disp(msg)
        exitflag = 0
    elif itercount >= maxiter:
        msg = ("Exiting: Maximum number of iterations has been exceeded\n"
               "         - increase MaxIter option.\n"
               f"         Current function value: {_sprintf_spec(fval, '%f')} \n")
        if prnt > 0:
            disp(" ")
            disp(msg)
        exitflag = 0
    else:
        msg = ("Optimization terminated:\n"
               f" the current x satisfies the termination criteria using OPTIONS.TolX of "
               f"{_sprintf_spec(tolx, '%e')} \n"
               f" and F(X) satisfies the convergence criteria using OPTIONS.TolFun of "
               f"{_sprintf_spec(tolf, '%e')} \n")
        if prnt > 1:
            disp(" ")
            disp(msg)
        exitflag = 1
    output = {"iterations": itercount, "funcCount": func_evals,
              "algorithm": "Nelder-Mead simplex direct search", "message": msg}
    return x, fval, exitflag, output


# ----------------------------------------------------------------------------------------------
# str2double
# ----------------------------------------------------------------------------------------------
__all__ += ["str2double"]

import re as _re  # noqa: E402  (this section's own helper)

#: what MATLAB's sscanf '%f' reads: an optional sign, then digits with an optional decimal point
#: (or a decimal point and digits) and an optional exponent e / E -- not d / D: str2double('1d3')
#: is NaN although 1d3 is a MATLAB literal --, or Inf / NaN in any case, or hexadecimal as C's
#: strtod reads it: 0x / 0X, hexadecimal digits with an optional point and an optional binary
#: exponent p / P ('0x1.8' is 1.5, '0x1p3' is 8 in R2025b), except that without a p exponent the
#: last digit must not be e / E (str2double('0x10') is 16; text ending in e / E is NaN, its e
#: taken for an exponent without digits -- see str2double; all recorded by mralignfile_check)
_SCAN_FLOAT = _re.compile(r"[+-]?(?:0[xX](?:(?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)"
                          r"[pP][+-]?\d+"
                          r"|(?:[0-9a-fA-F]*\.)?[0-9a-fA-F]*[0-9a-dfA-DF](?![0-9a-fA-F.pP]))"
                          r"|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF]|[nN][aA][nN])")
_WHITE = " \t\n\v\f\r"


def _scan_value(t: str) -> float:
    """The value of a number :data:`_SCAN_FLOAT` matched (a hexadecimal one as strtod reads it,
    rounded to the nearest double; Inf beyond the largest double, as strtod)."""
    body = t.lstrip("+-")
    if body[:2] not in ("0x", "0X"):
        return float(t)
    try:
        v = float.fromhex(body)
    except OverflowError:
        v = float("inf")
    return -v if t.startswith("-") else v


def _sscanf(s: str, fmt):
    """MATLAB's ``[a,count,errmsg,nextindex] = sscanf(s, fmt, numel(fmt))`` for the formats
    str2double uses -- a list of 'f' (``%f``: leading white space skipped, then a number),
    ' ' (white space in the format: any amount, also none) and a string of characters
    (``%1[...]``: one of them, white space not skipped) -- as ``(values, complete)``: the
    values read (a character as itself), and whether the whole text was read without a
    matching failure (``isempty(errmsg) && nextindex > numel(s)``; running out of text before
    the format is not a failure)."""
    p, n, out = 0, len(s), []
    for tok in fmt:
        if tok == " ":
            while p < n and s[p] in _WHITE:
                p += 1
            continue
        if tok == "f":
            q = p
            while q < n and s[q] in _WHITE:
                q += 1
            if q >= n:
                return out, True                    # (the text ran out: no failure)
            m = _SCAN_FLOAT.match(s, q)
            if m is None:
                return out, False
            out.append(_scan_value(m.group(0)))
            p = m.end()
            continue
        if p >= n:
            return out, True
        if s[p] not in tok:
            return out, False
        out.append(s[p])
        p += 1
    return out, p >= n


def _sign(c: str) -> float:
    """``-(c - 44)`` of a '+' (43) or a '-' (45): str2double.m's sign of a character read."""
    return 1.0 if c == "+" else -1.0


def _imag(x: float) -> complex:
    """``x * i`` as MATLAB computes it (a real times the imaginary unit: ``x*0 + x*1 i``)."""
    return complex(x * 0.0, x)


def _str2double_one(s):
    if not isinstance(s, str):
        return float("nan")                       # (str2double of a number, [] or {} is NaN)
    # the simple case, something like 5.75: one number and nothing else
    a, complete = _sscanf(s, ["f"])
    if complete and len(a) == 1:
        return a[0]
    s = s.rstrip(_WHITE + "\x00")                 # deblank
    if not s:
        return float("nan")
    s = s.replace(",", "")                        # commas -- thousands separators -- go
    # 123, 123i, 123i + 45, or 123i - 45
    a, complete = _sscanf(s, ["f", " ", "ij", " ", "+-", " ", "f"])
    if complete:
        if len(a) == 1:
            return a[0]
        if len(a) == 2:
            return _imag(a[0])
        if len(a) == 4:
            return complex(_sign(a[2]) * a[3], a[0])
        return float("nan")
    # 123 + 23i or 123 - 23i
    a, complete = _sscanf(s, ["f", " ", "+-", " ", "f", " ", "ij"])
    if complete:
        return complex(a[0], _sign(a[1]) * a[2]) if len(a) == 4 else float("nan")
    # i, i + 45, or i - 45
    a, complete = _sscanf(s, [" ", "ij", " ", "+-", " ", "f"])
    if complete:
        if len(a) == 1:
            return complex(0.0, 1.0)
        if len(a) == 3:
            return complex(_sign(a[1]) * a[2], 1.0)
        return float("nan")
    # 123 + i or 123 - i
    a, complete = _sscanf(s, ["f", " ", "+-", " ", "ij"])
    if complete:
        if len(a) == 1:
            return a[0]
        if len(a) == 3:
            return complex(a[0], _sign(a[1]))
        return float("nan")
    # -i, -i + 45, or -i - 45
    a, complete = _sscanf(s, [" ", "+-", " ", "ij", " ", "+-", " ", "f"])
    if complete:
        if len(a) == 2:
            return _imag(_sign(a[0]))
        if len(a) == 4:
            return complex(_sign(a[2]) * a[3], _sign(a[0]))
        return float("nan")
    # 123 + 23*i or 123 - 23*i
    a, complete = _sscanf(s, ["f", " ", "+-", " ", "f", " ", "*", " ", "ij"])
    if complete:
        return complex(a[0], _sign(a[1]) * a[2]) if len(a) == 5 else float("nan")
    return float("nan")


def str2double(s):
    """MATLAB's ``str2double``: the number a text holds -- a ``float``, or a ``complex`` for
    text that holds a complex number --, NaN when it holds none.

    MATLAB's documented rules, by the steps of its str2double.m (the M-file it was before it
    became built in): text that reads as one number as sscanf's ``%f`` reads it (white space
    before it) is that number; otherwise trailing white space is dropped, every comma is taken
    out (thousands separators -- also misplaced ones: '4,01' gives 401) and the forms ``a``,
    ``bi``, ``bi+a``, ``a+bi``, ``i``, ``i+a``, ``a+i``, ``-i``, ``-i+a`` and ``a+b*i`` are tried
    (white space allowed around the sign and before the unit, ``i`` or ``j``). A number has an
    optional sign, digits with an optional decimal point ('5.', '.5') and an optional exponent
    with e or E -- not d or D ('1d3' is NaN, though 1d3 is a MATLAB literal) --, or is Inf or NaN
    in any case, or is hexadecimal: '0x' or '0X' and hexadecimal digits ('0x10' is 16, '-0X1f'
    -31). Underscores ('1_0') or anything else make it NaN. Text that is not a str (a number,
    None) is NaN. A list, tuple or object array of texts gives a float array of their values
    (complex when one is), the input's shape.

    Hexadecimal text: R2025b reads it (recorded by validation/mralignfile_check.m: '0x10' is 16),
    undocumented, and not as MATLAB's 0x / 0b literals (R2019b) are read: MATLAB users report NaN
    for hexadecimal text whose last digit is e or E ('0x0E', '0x123e' -- the e taken for an
    exponent without digits; MATLAB Answers 1450524 and 2162895), as here, while an e elsewhere
    is a digit ('0x1e2' is 482). A hexadecimal point and a binary p exponent are read as C's
    strtod reads them ('0x1.8' is 1.5, '0x1p3' is 8); binary ('0b101'), the literals'
    integer-type suffixes ('0x10u8', '0x2As32'), '0x' alone and '00x10' are NaN -- all recorded
    by mralignfile_check, the user's run of 2026-12-01 21:12."""
    if isinstance(s, (list, tuple)) or (isinstance(s, np.ndarray) and s.dtype == object):
        arr = np.asarray(s, dtype=object)
        vals = [_str2double_one(x) for x in arr.ravel(order="F")]
        dtype = complex if any(isinstance(v, complex) for v in vals) else float
        return np.array(vals, dtype=dtype).reshape(arr.shape, order="F")
    return _str2double_one(s)
