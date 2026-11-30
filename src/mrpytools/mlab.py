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
text        num2str, sprintf_g (sprintf('%.<n>g', x)), sprintf_i (sprintf('%i', x))
statistics  hist ([counts, centers] = hist(y, n)), nanmean, prctile, iqr
arrays      as_row, as_floats, drop_trailing_singletons (MATLAB size)
cells       iscell, cell_items (c{:}), as_cell_items, cell_row ({a, b, c})
colormaps   gray, hot, hsv, jet, cool, pink, bone, copper, flag, hsv2rgb, rgb2hsv
            (mrTools' own colormapFunctions are in core/colormaps.py)
colours     COLOR_ORDER (MATLAB's default colour order, R2025a and later: the user's MATLAB),
            COLOR_ORDER_R2014B (R2014b to R2024b's), series_color (the colour of a series)
"""

from __future__ import annotations

import numpy as np

__all__ = ["mround", "mrem", "mcolon", "mlength", "num2str", "sprintf_g", "sprintf_i", "hist", "nanmean",
           "prctile", "iqr", "as_row", "as_floats", "drop_trailing_singletons", "iscell",
           "cell_items", "as_cell_items", "cell_row", "gray", "hot", "hsv", "jet", "cool", "pink",
           "bone", "copper", "flag", "hsv2rgb", "rgb2hsv", "COLOR_ORDER", "COLOR_ORDER_R2014B",
           "series_color"]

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

    NaN, Inf, -Inf as MATLAB writes them; -0 as '0'; '' for an empty value. A matrix of several
    rows -- MATLAB's char matrix -- comes back as its rows joined with newlines. How numbers are
    written into MATLAB's names, titles and printouts (findMaxRoi's coordinates, Combine/Transform
    Overlays' expressions and names: combine/mexpr.py, glmPlot's contrast names, ...). (A
    uicontrol given a number as its String writes it with '%g' instead: core/panels.py,
    measured.) Not covered: num2str's precision and format arguments, complex values."""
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
def hist(y, nbins: int = 10):
    """MATLAB's ``[counts, centers] = hist(y, nbins)`` for the values of ``y`` (any shape, taken
    as a vector; NaNs are not counted), as hist.m computes it:

    * ``nbins`` equal bins between the minimum and maximum of the non-NaN values -- edges
      ``xx = miny + binwidth*(0:nbins)`` with the last edge set to ``maxy``; a constant ``y``
      gets bins of width 1 around its value (``miny - floor(nbins/2) - 0.5`` ...);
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
    if miny == maxy:
        miny = miny - np.floor(nbins / 2) - 0.5
        maxy = maxy + np.ceil(nbins / 2) - 0.5
    with np.errstate(invalid="ignore", over="ignore"):
        binwidth = (maxy - miny) / nbins
        xx = miny + binwidth * np.arange(nbins + 1, dtype=float)
        xx[-1] = maxy
        centers = xx[:-1] + binwidth / 2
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
    a ``(1, n)`` float array, ``(1, 0)`` if empty.

    Elements are taken in C order, which is MATLAB's linear order for the scalars and vectors
    this is meant for. As with ``np.asarray``, a float64 array is reshaped, not copied.
    """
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
