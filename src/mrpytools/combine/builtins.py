"""MATLAB built-in functions for Combine/Transform Overlays, with MATLAB's semantics, numpy only.

The functions people use as a combine function ('max' applied recursively to overlay pairs,
'mean' on a '4D Array' with the additional argument 4, ...) or inside an anonymous function
(``@(x)-log10(x)``, ``@(x,y)max(x,y)``), each reproducing MATLAB on real double arrays:

* NaN: max/min (and their two-array forms) ignore NaN ('omitnan' is MATLAB's default for them);
  sum, mean, median, prod, std, var propagate it unless 'omitnan' is given; the nan* functions
  of the Statistics Toolbox omit it; any ignores NaN, all counts it as non-zero; logical, ~, &, |
  and xor raise MATLAB's "NaN's cannot be converted to logicals".
* dimensions: MATLAB's numbers (1-based); without one a reduction works along the first
  non-singleton dimension, keeps it as a singleton, and a dimension beyond the array's is a
  singleton (``sum(x,4)`` of a 3-D x is x); 'all' reduces everything.
* arithmetic: double precision; logical values count as 0 and 1; division by zero gives Inf or
  NaN (no integer division anywhere: every value is a double); ``mod(x,0)`` is x and ``rem(x,0)``
  NaN; ``round`` takes halves away from zero (mlab.mround).
* complex results (sqrt, log, power, asin, ... outside their real domain) are complex in MATLAB:
  not supported -- they raise (mexpr.NotSupported) instead of returning NaN.
* std/var: w = 0 (default) normalizes by N-1, w = 1 by N, N = 1 gives 0; weight vectors are not
  supported.

A function that is not in :data:`BUILTINS` (nor a combine function) cannot be called: MATLAB code
does not run in mrPyTools. ``BUILTIN_HELP`` lists them with one line each (the dialog's 'Print
combineFunction Help' button shows it).
"""

from __future__ import annotations

import math

import numpy as np

from .. import specfun
from ..mlab import mround
from .mexpr import (MatlabExprError, NotEnoughInputs, NotSupported, _binary, _num, align, msize,
                    power, to_logical, _outputs)

__all__ = ["Builtin", "BUILTINS", "BUILTIN_HELP", "register_builtin", "reduce_dim",
           "matlab_max", "matlab_min"]


class Builtin:
    """One MATLAB function: ``fn(*args)`` (or ``fn(*args, nargout=n)`` when it has several
    outputs), its argument counts, and whether a call with n arguments is element-wise
    (``pointwise(n)``: Scalar mode then evaluates it on whole arrays)."""

    def __init__(self, name, fn, help, *, nargin=(1, 1), nargout=1, pointwise=False):
        self.name = name
        self.fn = fn
        self.help = help
        self.min_args, self.max_args = nargin
        self.max_nargout = nargout
        self._pointwise = pointwise

    def pointwise(self, nargs):
        p = self._pointwise
        return p(nargs) if callable(p) else bool(p)

    def mcall(self, args, nargout):
        if len(args) < self.min_args:
            raise NotEnoughInputs()
        if self.max_args is not None and len(args) > self.max_args:
            raise MatlabExprError("Too many input arguments.")
        if nargout > self.max_nargout:
            raise MatlabExprError("Too many output arguments.")
        if self.max_nargout > 1:
            out = self.fn(*args, nargout=max(nargout, 1))
        else:
            out = self.fn(*args)
        return _outputs(out, nargout)

    def __call__(self, *args):
        return self.mcall(list(args), 1)[0]

    def __repr__(self):
        return f"<MATLAB built-in {self.name}>"


BUILTINS: dict = {}
BUILTIN_HELP: dict = {}


def register_builtin(name, fn, help, **kw):
    b = Builtin(name, fn, help, **kw)
    BUILTINS[name] = b
    BUILTIN_HELP[name] = help
    return b


# ==============================================================================================
# helpers
# ==============================================================================================
def _flag(args, allowed):
    """Split trailing option strings (case-insensitive) from the arguments."""
    flags, rest = [], []
    for a in args:
        if isinstance(a, str):
            f = a.lower()
            if f not in allowed:
                raise MatlabExprError(f"Invalid option '{a}'.")
            flags.append(f)
        else:
            rest.append(a)
    return rest, flags


def _dim(d):
    a = _num(d)
    if a.size != 1 or not float(a.ravel()[0]).is_integer() or a.ravel()[0] < 1:
        raise MatlabExprError("Dimension argument must be a positive integer scalar.")
    return int(a.ravel()[0])


def first_nonsingleton(a) -> int:
    for k, s in enumerate(msize(a), start=1):
        if s != 1:
            return k
    return 1


def _with_dim(a, d):
    """``a`` with at least ``d`` axes (trailing singletons added), as MATLAB's size(a, d) = 1."""
    a = np.asarray(a)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim < d:
        a = a.reshape(a.shape + (1,) * (d - a.ndim))
    return a


def reduce_dim(a, dim):
    """(array with the reduced axis available, numpy axis) for MATLAB's dim (None: the first
    non-singleton dimension; 'all': everything in MATLAB's column-major order, axis None). A 0x0
    array without a dimension reduces like 'all', as MATLAB's: sum([]) = 0, prod([]) = 1,
    mean([]) = median([]) = std([]) = var([]) = NaN, any([]) false, all([]) true (max([]) and
    min([]) are []), where the first-dimension rule would give 1x0."""
    if isinstance(dim, str) or (dim is None and msize(a) == (0, 0)):
        return np.asarray(a).ravel(order="F"), None
    d = first_nonsingleton(a) if dim is None else dim
    return _with_dim(a, d), d - 1


def _trim(out, a):
    """A reduction's result without the singleton axes added for a dimension beyond the input's
    (MATLAB's size has none either: sum(x,4) of a 3-D x is 3-D)."""
    out = np.asarray(out)
    keep = max(np.ndim(a), 2)
    while out.ndim > keep and out.shape[-1] == 1:
        out = out.reshape(out.shape[:-1])
    return out


def _quiet(f):
    def g(*a, **k):
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return f(*a, **k)
    return g


def _parse_reduction(args, extra_flags=()):
    """(array, dim or None or 'all', nanflag) from MATLAB's reduction arguments."""
    rest, flags = _flag(args, {"omitnan", "includenan", "all", "double", "native", "default"}
                        | set(extra_flags))
    if not rest:
        raise NotEnoughInputs()
    a = _num(rest[0])
    dim = None
    if "all" in flags:
        dim = "all"
    if len(rest) > 1:
        if dim == "all":
            raise MatlabExprError("Invalid combination of the dimension and 'all'.")
        dim = _dim(rest[1])
    if len(rest) > 2:
        raise MatlabExprError("Too many input arguments.")
    omit = "omitnan" in flags
    return a, dim, omit


@_quiet
def m_sum(*args):
    a, dim, omit = _parse_reduction(args)
    x, ax = reduce_dim(a, dim)
    f = np.nansum if omit else np.sum
    return f(x) if ax is None else _trim(f(x, axis=ax, keepdims=True), a)


@_quiet
def m_prod(*args):
    a, dim, omit = _parse_reduction(args)
    x, ax = reduce_dim(a, dim)
    f = np.nanprod if omit else np.prod
    return f(x) if ax is None else _trim(f(x, axis=ax, keepdims=True), a)


@_quiet
def m_mean(*args):
    a, dim, omit = _parse_reduction(args)
    x, ax = reduce_dim(a, dim)
    if x.size == 0 and ax is None:
        return np.array(np.nan)
    f = np.nanmean if omit else np.mean
    return f(x) if ax is None else _trim(f(x, axis=ax, keepdims=True), a)


@_quiet
def m_median(*args):
    a, dim, omit = _parse_reduction(args)
    x, ax = reduce_dim(a, dim)
    if omit:
        return np.nanmedian(x) if ax is None else \
            _trim(np.nanmedian(x, axis=ax, keepdims=True), a)
    if ax is None:
        return np.array(np.nan) if (x.size == 0 or np.isnan(x).any()) else np.median(x)
    med = np.median(x, axis=ax, keepdims=True)
    return _trim(np.where(np.isnan(x).any(axis=ax, keepdims=True), np.nan, med), a)


def _var_args(args):
    rest, flags = _flag(args, {"omitnan", "includenan", "all"})
    if not rest:
        raise NotEnoughInputs()
    a = _num(rest[0])
    w = 0
    if len(rest) > 1 and np.size(rest[1]):
        wa = _num(rest[1])
        if wa.size != 1 or wa.ravel()[0] not in (0.0, 1.0):
            raise NotSupported("std/var with a weight vector")
        w = int(wa.ravel()[0])
    dim = "all" if "all" in flags else None
    if len(rest) > 2:
        if dim == "all":
            raise MatlabExprError("Invalid combination of the dimension and 'all'.")
        dim = _dim(rest[2])
    if len(rest) > 3:
        raise MatlabExprError("Too many input arguments.")
    return a, w, dim, "omitnan" in flags


@_quiet
def _variance(a, w, dim, omit):
    x, ax = reduce_dim(a, dim)
    kd = ax is not None
    if omit:
        n = np.sum(~np.isnan(x), axis=ax, keepdims=kd)
        mu = np.nanmean(x, axis=ax, keepdims=True)
        ss = np.nansum((x - mu) ** 2, axis=ax, keepdims=kd)
    else:
        n = np.full(np.sum(x, axis=ax, keepdims=kd).shape, x.size if ax is None else x.shape[ax])
        mu = np.mean(x, axis=ax, keepdims=True)
        ss = np.sum((x - mu) ** 2, axis=ax, keepdims=kd)
    den = np.where(n == 1, 1, n - 1) if w == 0 else n
    v = np.where(n == 0, np.nan, ss / np.where(den == 0, np.nan, den))
    return _trim(v, a) if kd else np.asarray(v)


def m_var(*args):
    return _variance(*_var_args(args))


def m_std(*args):
    return np.sqrt(_variance(*_var_args(args)))


def _nan_reduction(f, flag="omitnan"):
    def g(*args):
        return f(*args, flag)
    return g


def _nan_var(*args):
    a = list(args)
    return _variance(*_var_args(a + ["omitnan"]))


def _nan_std(*args):
    return np.sqrt(_nan_var(*args))


def _maxmin(args, nargout, largest):
    """MATLAB max/min: max(A), max(A,[],dim), max(A,[],'all'), max(A,B); NaN omitted unless
    'includenan'; [M, I] for the reductions (first occurrence, 1-based; all-NaN: NaN and 1)."""
    rest, flags = _flag(args, {"omitnan", "includenan", "all"})
    include = "includenan" in flags
    if not rest:
        raise NotEnoughInputs()
    if len(rest) >= 2 and np.size(rest[1]) != 0:
        if len(rest) > 2:
            raise MatlabExprError("Too many input arguments.")
        if nargout > 1:
            raise MatlabExprError(("MAX" if largest else "MIN") + " with two matrices to compare "
                                  "and two output arguments is not supported.")
        a, b = align(_num(rest[0]), _num(rest[1]))
        if include:
            f = np.maximum if largest else np.minimum
        else:
            f = np.fmax if largest else np.fmin
        with np.errstate(invalid="ignore"):
            return f(a, b)
    a = _num(rest[0])
    dim = "all" if "all" in flags else None
    if len(rest) >= 3:
        if dim == "all":
            raise MatlabExprError("Invalid combination of the dimension and 'all'.")
        dim = _dim(rest[2])
    x, ax = reduce_dim(a, dim)
    if x.size == 0:
        e = np.zeros((0, 0))
        return (e, e) if nargout > 1 else e
    nan = np.isnan(x)
    fill = -np.inf if largest else np.inf
    with np.errstate(invalid="ignore"):
        filled = np.where(nan, fill, x)
        if ax is None:
            m = filled.max() if largest else filled.min()
            allnan = nan.all()
            hit = (x == m) & ~nan
            idx = float(np.argmax(hit) + 1) if hit.any() else 1.0
            if allnan:
                m = np.nan
            if include and nan.any():
                m = np.nan
                idx = float(np.argmax(nan) + 1)
            m = np.array(m)
            idx = np.array(idx)
        else:
            m = (filled.max(axis=ax, keepdims=True) if largest
                 else filled.min(axis=ax, keepdims=True))
            allnan = nan.all(axis=ax, keepdims=True)
            hit = (x == m) & ~nan
            idx = (np.argmax(hit, axis=ax) + 1).astype(float)
            idx = np.expand_dims(idx, ax)
            idx = np.where(hit.any(axis=ax, keepdims=True), idx, 1.0)
            m = np.where(allnan, np.nan, m)
            if include:
                anynan = nan.any(axis=ax, keepdims=True)
                m = np.where(anynan, np.nan, m)
                first_nan = np.expand_dims((np.argmax(nan, axis=ax) + 1).astype(float), ax)
                idx = np.where(anynan, first_nan, idx)
            m, idx = _trim(m, a), _trim(idx, a)
    return (m, idx) if nargout > 1 else m


def matlab_max(*args, nargout=1):
    """MATLAB ``max``."""
    return _maxmin(args, nargout, True)


def matlab_min(*args, nargout=1):
    """MATLAB ``min``."""
    return _maxmin(args, nargout, False)


def _anyall(args, is_any):
    rest, flags = _flag(args, {"all"})
    if not rest:
        raise NotEnoughInputs()
    a = np.asarray(rest[0])
    a = a if a.dtype == bool else _num(a)
    if a.dtype == bool:
        nz = a
    else:
        nz = (a != 0) & ~np.isnan(a) if is_any else (a != 0)      # any ignores NaN; NaN ~= 0
    dim = "all" if "all" in flags else (None if len(rest) < 2 else _dim(rest[1]))
    x, ax = reduce_dim(nz, dim)
    f = np.any if is_any else np.all
    return np.asarray(f(x)) if ax is None else _trim(f(x, axis=ax, keepdims=True), nz)


def _domain(name, test):
    """An element-wise function that is complex outside its real domain in MATLAB."""
    def deco(f):
        def g(x):
            a = _num(x)
            with np.errstate(invalid="ignore"):
                if np.any(test(a)):
                    raise NotSupported(f"a complex result ({name} outside its real domain)")
            with np.errstate(all="ignore"):
                return f(a)
        return g
    return deco


def _unary(f):
    def g(x):
        with np.errstate(all="ignore"):
            return f(_num(x))
    return g


def _binop(op):
    def g(a, b):
        return _binary(op, a, b)
    return g


def m_mod(x, y):
    a, b = align(_num(x), _num(y))
    with np.errstate(all="ignore"):
        r = np.mod(a, b)
        return np.where(b == 0, a, r)


def m_rem(x, y):
    a, b = align(_num(x), _num(y))
    with np.errstate(all="ignore"):
        return np.fmod(a, b)


def m_round(x, *rest):
    if rest:
        raise NotSupported("round with a number of digits")
    return mround(_num(x))


def m_nthroot(x, n):
    a, nn = align(_num(x), _num(n))
    if np.any(nn != np.round(nn)):
        raise MatlabExprError("N must be a real integer.")
    odd = np.mod(nn, 2) == 1
    if np.any((a < 0) & ~odd):
        raise MatlabExprError("If X is negative, N must be an odd integer.")
    with np.errstate(all="ignore"):
        y = np.sign(a) * np.abs(a) ** (1.0 / nn)
        m = (y != 0) & (np.abs(a) < 1 / np.finfo(float).eps) & np.isfinite(a)
        yc = y - (y ** nn - a) / (nn * y ** (nn - 1))
        return np.where(m, yc, y)


def m_not(x):
    return ~to_logical(x)


def m_xor(a, b):
    x, y = align(to_logical(a), to_logical(b))
    return x ^ y


def m_logical(x):
    return to_logical(x)


def m_double(x):
    if isinstance(x, str):
        return np.array([[float(ord(c)) for c in x]])
    return _num(x)


def m_isnan(x):
    return np.isnan(_num(x))


def m_isinf(x):
    return np.isinf(_num(x))


def m_isfinite(x):
    return np.isfinite(_num(x))


def m_size(*args, nargout=1):
    if not args:
        raise NotEnoughInputs()
    s = msize(args[0]) if not isinstance(args[0], str) else (1, len(args[0]))
    if len(args) > 1:
        d = _dim(args[1])
        return np.array(float(s[d - 1] if d <= len(s) else 1))
    if nargout <= 1:
        return np.array([s], dtype=float)
    outs = [float(v) for v in s[:nargout - 1]] + [float(np.prod(s[nargout - 1:]))]
    outs += [1.0] * (nargout - len(outs))
    return tuple(np.array(v) for v in outs)


def m_numel(x):
    return np.array(float(np.size(x) if not isinstance(x, str) else len(x)))


def m_length(x):
    s = msize(x) if not isinstance(x, str) else (1, len(x))
    return np.array(0.0 if 0 in s else float(max(s)))


def m_ndims(x):
    return np.array(float(len(msize(x))))


def m_isempty(x):
    return np.array((np.size(x) if not isinstance(x, str) else len(x)) == 0)


def m_squeeze(x):
    """squeeze.m: for N-D arrays, the singleton dimensions removed (at least two kept, a lone
    dimension as a column); 2-D arrays unchanged."""
    a = np.asarray(x)
    s = list(msize(a))
    if len(s) <= 2:
        return a.reshape(s)
    s = [d for d in s if d != 1]
    s = s + [1] * (2 - len(s))
    return a.reshape(s, order="F")


def _filled(value):
    def f(*args):
        if not args:
            return np.array(value)
        if len(args) == 1:
            dims = [int(v) for v in _num(args[0]).ravel()]
            if len(dims) == 1:
                dims = dims * 2
        else:
            dims = [int(_num(a).ravel()[0]) for a in args]
        return np.full(dims, float(value))
    return f


def _dist(f, nmin, nmax):
    def g(*args):
        rest, flags = _flag(args, {"upper"})
        if len(rest) < nmin:
            raise NotEnoughInputs()
        vals = align(*[_num(a) for a in rest])
        kw = {"tail": "upper"} if flags else {}
        return np.asarray(f(*vals, **kw), dtype=float)
    return g


_betainc_values = _dist(specfun.betainc, 3, 3)


def _betainc(*args):
    """MATLAB's betainc refuses an X outside [0, 1] -- NaN included (R2025b: betainc(y,2,3) of an
    overlay with one NaN voxel is the error 'X must be in the interval [0,1].'), so a betainc of
    an overlay with NaN fails in MATLAB and here alike."""
    rest, _ = _flag(args, {"upper"})
    if rest:
        x = np.asarray(_num(rest[0]), dtype=float)
        if not np.all((x >= 0) & (x <= 1)):
            raise MatlabExprError("X must be in the interval [0,1].")
    return _betainc_values(*args)


def _plain(f):
    def g(*args):
        vals = align(*[_num(a) for a in args])
        return np.asarray(f(*vals), dtype=float)
    return g


R = register_builtin

# --- arithmetic, comparison and logical operators as functions
for _name, _op, _help in (("plus", "+", "plus(a,b): a + b"), ("minus", "-", "minus(a,b): a - b"),
                          ("times", ".*", "times(a,b): a .* b"),
                          ("rdivide", "./", "rdivide(a,b): a ./ b"),
                          ("ldivide", ".\\", "ldivide(a,b): a .\\ b = b ./ a"),
                          ("eq", "==", "eq(a,b): a == b"), ("ne", "~=", "ne(a,b): a ~= b"),
                          ("lt", "<", "lt(a,b): a < b"), ("le", "<=", "le(a,b): a <= b"),
                          ("gt", ">", "gt(a,b): a > b"), ("ge", ">=", "ge(a,b): a >= b"),
                          ("and", "&", "and(a,b): a & b (NaN is an error)"),
                          ("or", "|", "or(a,b): a | b (NaN is an error)"),
                          ("mtimes", "*", "mtimes(a,b): a * b, element-wise when one is a scalar"),
                          ("mrdivide", "/", "mrdivide(a,b): a / b, b a scalar"),
                          ("mpower", "^", "mpower(a,b): a ^ b, both scalars")):
    R(_name, _binop(_op), _help, nargin=(2, 2), pointwise=_name not in ("mtimes", "mrdivide",
                                                                         "mpower"))
R("power", power, "power(a,b): a .^ b (a negative base to a non-integer power is complex: an "
  "error)", nargin=(2, 2), pointwise=True)
R("uminus", _unary(lambda a: -a), "uminus(a): -a", pointwise=True)
R("uplus", _unary(lambda a: +a), "uplus(a): +a", pointwise=True)
R("not", m_not, "not(a): ~a (NaN is an error)", pointwise=True)
R("xor", m_xor, "xor(a,b): exclusive or (NaN is an error)", nargin=(2, 2), pointwise=True)
R("logical", m_logical, "logical(a): a ~= 0 (NaN is an error)", pointwise=True)
R("double", m_double, "double(a): a as double", pointwise=True)

# --- element-wise functions
R("abs", _unary(np.abs), "abs(x)", pointwise=True)
R("sign", _unary(np.sign), "sign(x)", pointwise=True)
R("sqrt", _domain("sqrt", lambda a: a < 0)(np.sqrt), "sqrt(x) (x < 0: complex, an error)",
  pointwise=True)
R("exp", _unary(np.exp), "exp(x)", pointwise=True)
R("expm1", _unary(np.expm1), "expm1(x) = exp(x)-1, accurate for small x", pointwise=True)
R("log", _domain("log", lambda a: a < 0)(np.log), "log(x) (x < 0: complex, an error; log(0) = "
  "-Inf)", pointwise=True)
R("log2", _domain("log2", lambda a: a < 0)(np.log2), "log2(x) (one output)", pointwise=True)
R("log10", _domain("log10", lambda a: a < 0)(np.log10), "log10(x)", pointwise=True)
R("log1p", _domain("log1p", lambda a: a < -1)(np.log1p), "log1p(x) = log(1+x)", pointwise=True)
R("sin", _unary(np.sin), "sin(x)", pointwise=True)
R("cos", _unary(np.cos), "cos(x)", pointwise=True)
R("tan", _unary(np.tan), "tan(x)", pointwise=True)
R("asin", _domain("asin", lambda a: np.abs(a) > 1)(np.arcsin), "asin(x)", pointwise=True)
R("acos", _domain("acos", lambda a: np.abs(a) > 1)(np.arccos), "acos(x)", pointwise=True)
R("atan", _unary(np.arctan), "atan(x)", pointwise=True)
R("sinh", _unary(np.sinh), "sinh(x)", pointwise=True)
R("cosh", _unary(np.cosh), "cosh(x)", pointwise=True)
R("tanh", _unary(np.tanh), "tanh(x)", pointwise=True)
R("asinh", _unary(np.arcsinh), "asinh(x)", pointwise=True)
R("acosh", _domain("acosh", lambda a: a < 1)(np.arccosh), "acosh(x)", pointwise=True)
R("atanh", _domain("atanh", lambda a: np.abs(a) > 1)(np.arctanh), "atanh(x)", pointwise=True)
R("atan2", _plain(np.arctan2), "atan2(y,x)", nargin=(2, 2), pointwise=True)
R("hypot", _plain(np.hypot), "hypot(a,b)", nargin=(2, 2), pointwise=True)
R("floor", _unary(np.floor), "floor(x)", pointwise=True)
R("ceil", _unary(np.ceil), "ceil(x)", pointwise=True)
R("fix", _unary(np.trunc), "fix(x): round toward zero", pointwise=True)
R("round", m_round, "round(x): halves away from zero (round(x,n) is not supported)",
  nargin=(1, 2), pointwise=True)
R("mod", m_mod, "mod(x,y): x - floor(x./y).*y, the sign of y; mod(x,0) = x", nargin=(2, 2),
  pointwise=True)
R("rem", m_rem, "rem(x,y): x - fix(x./y).*y, the sign of x; rem(x,0) = NaN", nargin=(2, 2),
  pointwise=True)
R("nthroot", m_nthroot, "nthroot(x,n): the real n-th root", nargin=(2, 2), pointwise=True)
R("real", _unary(lambda a: a), "real(x) (values are real)", pointwise=True)
R("imag", _unary(np.zeros_like), "imag(x) (values are real: 0)", pointwise=True)
R("conj", _unary(lambda a: a), "conj(x) (values are real)", pointwise=True)
R("angle", _unary(lambda a: np.arctan2(np.zeros_like(a), a)), "angle(x): 0, or pi for x < 0",
  pointwise=True)
R("isnan", m_isnan, "isnan(x)", pointwise=True)
R("isinf", m_isinf, "isinf(x)", pointwise=True)
R("isfinite", m_isfinite, "isfinite(x)", pointwise=True)
R("gamma", _unary(lambda a: np.vectorize(_gamma, otypes=[float])(a) if a.size else a),
  "gamma(x)", pointwise=True)
R("gammaln", _domain("gammaln", lambda a: a < 0)(
    lambda a: np.vectorize(_lgamma1, otypes=[float])(a) if a.size else a), "gammaln(x), x >= 0",
  pointwise=True)

# --- reductions
R("max", matlab_max, "max(A), max(A,[],dim), max(A,[],'all'), max(A,B): NaN ignored; [M,I] = "
  "max(...) for the reductions", nargin=(1, 4), nargout=2,
  pointwise=lambda n: n == 2)
R("min", matlab_min, "min(A), min(A,[],dim), min(A,[],'all'), min(A,B): NaN ignored; [M,I] = "
  "min(...) for the reductions", nargin=(1, 4), nargout=2,
  pointwise=lambda n: n == 2)
R("sum", m_sum, "sum(A), sum(A,dim), sum(A,'all'), ...,'omitnan': NaN propagates by default",
  nargin=(1, 4))
R("prod", m_prod, "prod(A), prod(A,dim), ...,'omitnan'", nargin=(1, 4))
R("mean", m_mean, "mean(A), mean(A,dim), mean(A,'all'), ...,'omitnan': NaN propagates by default",
  nargin=(1, 4))
R("median", m_median, "median(A), median(A,dim), ...,'omitnan': NaN propagates by default",
  nargin=(1, 4))
R("std", m_std, "std(A), std(A,w,dim): w = 0 (default) divides by N-1, w = 1 by N; "
  "...,'omitnan'", nargin=(1, 4))
R("var", m_var, "var(A), var(A,w,dim): as std", nargin=(1, 4))
R("any", lambda *a: _anyall(a, True), "any(A), any(A,dim): NaN ignored", nargin=(1, 2))
R("all", lambda *a: _anyall(a, False), "all(A), all(A,dim): NaN counts as non-zero", nargin=(1, 2))
R("nansum", lambda *a: m_sum(*a, "omitnan"), "nansum(A,dim): sum ignoring NaN (all NaN: 0)",
  nargin=(1, 2))
R("nanmean", lambda *a: m_mean(*a, "omitnan"), "nanmean(A,dim): mean ignoring NaN",
  nargin=(1, 2))
R("nanmedian", lambda *a: m_median(*a, "omitnan"), "nanmedian(A,dim)", nargin=(1, 2))
R("nanstd", _nan_std, "nanstd(A,w,dim): std ignoring NaN", nargin=(1, 3))
R("nanvar", _nan_var, "nanvar(A,w,dim): var ignoring NaN", nargin=(1, 3))
R("nanmax", matlab_max, "nanmax: max (which ignores NaN)", nargin=(1, 3), nargout=2,
  pointwise=lambda n: n == 2)
R("nanmin", matlab_min, "nanmin: min (which ignores NaN)", nargin=(1, 3), nargout=2,
  pointwise=lambda n: n == 2)

# --- sizes and arrays
R("size", m_size, "size(A), size(A,dim)", nargin=(1, 2), nargout=4)
R("numel", m_numel, "numel(A)")
R("length", m_length, "length(A)")
R("ndims", m_ndims, "ndims(A)")
R("isempty", m_isempty, "isempty(A)")
R("squeeze", m_squeeze, "squeeze(A): singleton dimensions removed")
R("zeros", _filled(0.0), "zeros(n), zeros(m,n,...), zeros([m n ...])", nargin=(0, None))
R("ones", _filled(1.0), "ones(n), ones(m,n,...), ones([m n ...])", nargin=(0, None))

# --- probability distributions and special functions (mrpytools.specfun)
R("normcdf", _dist(specfun.normcdf, 1, 3), "normcdf(x,mu,sigma), ...,'upper'", nargin=(1, 4),
  pointwise=True)
R("normpdf", _dist(specfun.normpdf, 1, 3), "normpdf(x,mu,sigma)", nargin=(1, 3), pointwise=True)
R("norminv", _dist(specfun.norminv, 1, 3), "norminv(p,mu,sigma)", nargin=(1, 3), pointwise=True)
R("tcdf", _dist(specfun.tcdf, 2, 2), "tcdf(x,nu), tcdf(x,nu,'upper')", nargin=(2, 3),
  pointwise=True)
R("fcdf", _dist(specfun.fcdf, 3, 3), "fcdf(x,v1,v2), ...,'upper'", nargin=(3, 4), pointwise=True)
R("chi2cdf", _dist(specfun.chi2cdf, 2, 2), "chi2cdf(x,nu), ...,'upper'", nargin=(2, 3),
  pointwise=True)
R("betainc", _betainc, "betainc(x,a,b), ...,'upper' (x in [0,1]: NaN is an error, as in "
  "MATLAB)", nargin=(3, 4), pointwise=True)
R("gammainc", _dist(specfun.gammainc, 2, 2), "gammainc(x,a), ...,'upper' (MATLAB's argument "
  "order)", nargin=(2, 3), pointwise=True)
R("erf", _plain(specfun.erf), "erf(x)", pointwise=True)
R("erfc", _plain(specfun.erfc), "erfc(x)", pointwise=True)


def _gamma(x):
    if np.isnan(x):
        return np.nan
    if x == np.floor(x) and x <= 0:
        return np.inf if x == 0 else np.nan
    try:
        return math.gamma(x)
    except OverflowError:
        return np.inf


def _lgamma1(x):
    if np.isnan(x):
        return np.nan
    if x == 0:
        return np.inf
    if np.isinf(x):
        return np.inf
    return math.lgamma(x)


del _name, _op, _help
