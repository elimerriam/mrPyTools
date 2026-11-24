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
arrays      as_row, as_floats, drop_trailing_singletons (MATLAB size)
cells       iscell, cell_items (c{:}), as_cell_items, cell_row ({a, b, c})
colormaps   gray, hot, hsv, jet, cool, pink, bone, copper, flag, hsv2rgb, rgb2hsv
            (mrTools' own colormapFunctions are in core/colormaps.py)
"""

from __future__ import annotations

import numpy as np

__all__ = ["mround", "mcolon", "mlength", "as_row", "as_floats", "drop_trailing_singletons",
           "iscell", "cell_items", "as_cell_items", "cell_row", "gray", "hot", "hsv", "jet", "cool",
           "pink", "bone", "copper", "flag", "hsv2rgb", "rgb2hsv"]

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
