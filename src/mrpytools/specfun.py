"""MATLAB's special functions and probability distributions, numpy only.

The Statistics Toolbox functions that the ported combine/transform functions and the MATLAB
expressions of Combine/Transform Overlays use (combine/builtins.py), without scipy (the package
uses numpy only: HANDOFF.md, "How we work"). Each has MATLAB's argument order, MATLAB's
treatment of NaN and of out-of-range arguments, and a documented accuracy; tests/test_combine.py
checks them against exact or high-precision references computed independently (closed forms,
rational arithmetic with :mod:`fractions`, 50-digit :mod:`decimal` series), and against scipy
when it is installed.

=============  ==========================================================================  =========
function       method                                                                      accuracy
=============  ==========================================================================  =========
norminv        Wichura's algorithm AS 241 (PPND16), with the tails in sqrt(-log p): p      5e-16
               down to the smallest subnormal (norminv(1e-300) = -37.047...,               relative
               norminv(4.9e-324) = -38.467..., 2.5e-16)
normcdf        0.5*erfc(-z/sqrt(2)) with the standard library's ``math.erfc``, as          see below
               MATLAB's normcdf
betainc        regularized incomplete beta: continued fraction (modified Lentz), the       see below
               complement through I_x(a,b) = 1 - I_{1-x}(b,a); prefactor from ``lgamma``
gammainc       regularized incomplete gamma: series below x = a+1, continued fraction      see below
               above
tcdf, fcdf,    through betainc / gammainc as MATLAB's own tcdf, fcdf, chi2cdf (same        as above
chi2cdf        branches, so ``1 - tcdf(...)`` rounds as MATLAB's does)
=============  ==========================================================================  =========

normcdf: rounding z/sqrt(2) (as MATLAB's normcdf does) changes erfc's argument w by up to eps
relative, and erfc(w) by about 2 w^2 = z^2 times that, so the relative error grows as z^2 eps
in the lower tail (measured against 60-digit references: 1.4e-16 at z = -1, 8.4e-16 at -3,
5.7e-15 at -8, 8.8e-15 at -10, 3.6e-14 at -20, 1.4e-13 at -37.5); below z = -37.5 the result is
subnormal (under 2.2e-308) and has fewer significant digits (3e-9 relative at z = -38).

betainc and gammainc: the continued fractions and series converge to machine precision; the
prefactor ``exp(lgamma(a+b) - lgamma(a) - lgamma(b) + a*log(x) + b*log(1-x))`` carries a relative
error of up to about 2*eps times the sum of the magnitudes of its exponent's terms, which grows
with the degrees of freedom: ~1e-14 for a+b ~ 50 and moderate tails, 1e-13 for a = 80, b = 0.5
(tcdf with 160 degrees of freedom), 4e-13 for a+b = 330 (measured against exact rational
values; tests/test_combine.py); tcdf(-3, nu) is off by 3e-14 at nu = 100, 1.4e-13 at 1e3, 6e-12
at 1e4, 2.5e-11 at 1e5 and 7.2e-10 at 1e6 (against the exact finite series for even nu; above
1e7 tcdf is normcdf, as MATLAB's), gammainc(x, a) near its centre by 4e-13 at a = 1e3, 4e-12 at
1e4, 4e-10 at 1e5 and 6e-10 at 1e6 (against the exact finite sums for integer a). Values below
the smallest double underflow to 0.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["norminv", "normcdf", "normpdf", "erf", "erfc", "betainc", "gammainc", "tcdf",
           "fcdf", "chi2cdf", "t_upper_tail"]

_EPS = np.finfo(float).eps
_FPMIN = 1e-300

# --- AS 241 (Wichura 1988, Applied Statistics 37:477-484), PPND16 ----------------------------
_A = (3.3871328727963666080e0, 1.3314166789178437745e+2, 1.9715909503065514427e+3,
      1.3731693765509461125e+4, 4.5921953931549871457e+4, 6.7265770927008700853e+4,
      3.3430575583588128105e+4, 2.5090809287301226727e+3)
_B = (1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2, 5.3941960214247511077e+3,
      2.1213794301586595867e+4, 3.9307895800092710610e+4, 2.8729085735721942674e+4,
      5.2264952788528545610e+3)
_C = (1.42343711074968357734e0, 4.63033784615654529590e0, 5.76949722146069140550e0,
      3.64784832476320460504e0, 1.27045825245236838258e0, 2.41780725177450611770e-1,
      2.27238449892691845833e-2, 7.74545014278341407640e-4)
_D = (1.0, 2.05319162663775882187e0, 1.67638483018380384940e0, 6.89767334985100004550e-1,
      1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4,
      1.05075007164441684324e-9)
_E = (6.65790464350110377720e0, 5.46378491116411436990e0, 1.78482653991729133580e0,
      2.96560571828504891230e-1, 2.65321895265761230930e-2, 1.24266094738807843860e-3,
      2.71155556874348757815e-5, 2.01033439929228813265e-7)
_F = (1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
      7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7,
      2.04426310338993978564e-15)


def _poly(coef, x):
    """coef[0] + coef[1]*x + ... (Horner, highest degree first as AS 241 evaluates it)."""
    out = np.full(np.shape(x), coef[-1], dtype=float)
    for c in coef[-2::-1]:
        out = out * x + c
    return out


def _f(x):
    return np.asarray(x, dtype=float)


def norminv(p, mu=0.0, sigma=1.0):
    """MATLAB ``norminv(p, mu, sigma)``: the inverse of the normal cdf.

    p = 0 gives -Inf, p = 1 gives Inf; p outside [0, 1], NaN, or sigma <= 0 give NaN.
    AS 241: rational approximations in q = p - 0.5 for |q| <= 0.425 and in r = sqrt(-log(min(p,
    1-p))) otherwise (two ranges), "accurate to about 1 part in 10**16". 1 - p is exact for
    p >= 0.5, so the upper tail is as accurate as the doubles near 1 allow."""
    p, mu, sigma = np.broadcast_arrays(_f(p), _f(mu), _f(sigma))
    z = np.full(p.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = p - 0.5
        ok = (p > 0) & (p < 1)
        central = ok & (np.abs(q) <= 0.425)
        if central.any():
            qc = q[central]
            r = 0.180625 - qc * qc
            z[central] = qc * _poly(_A, r) / _poly(_B, r)
        tail = ok & ~central
        if tail.any():
            qt = q[tail]
            pt = p[tail]
            r = np.sqrt(-np.log(np.where(qt < 0, pt, 1.0 - pt)))
            val = np.empty(r.shape)
            near = r <= 5.0
            rn = r[near] - 1.6
            val[near] = _poly(_C, rn) / _poly(_D, rn)
            rf = r[~near] - 5.0
            val[~near] = _poly(_E, rf) / _poly(_F, rf)
            z[tail] = np.where(qt < 0, -val, val)
        z[p == 0] = -np.inf
        z[p == 1] = np.inf
        x = np.where(sigma > 0, mu + sigma * z, np.nan)
    return x if x.ndim else float(x)


_erfc_u = np.frompyfunc(math.erfc, 1, 1)
_erf_u = np.frompyfunc(math.erf, 1, 1)


def erfc(x):
    """MATLAB ``erfc`` (the standard library's ``math.erfc`` element by element)."""
    x = _f(x)
    out = np.asarray(_erfc_u(x), dtype=float) if x.size else np.zeros(x.shape)
    return out if out.ndim else float(out)


def erf(x):
    """MATLAB ``erf`` (``math.erf`` element by element)."""
    x = _f(x)
    out = np.asarray(_erf_u(x), dtype=float) if x.size else np.zeros(x.shape)
    return out if out.ndim else float(out)


def normcdf(x, mu=0.0, sigma=1.0, tail="lower"):
    """MATLAB ``normcdf(x, mu, sigma)`` (``'upper'`` for the upper tail), as MATLAB computes it:
    ``0.5*erfc(-z/sqrt(2))``. sigma <= 0 gives NaN."""
    x, mu, sigma = np.broadcast_arrays(_f(x), _f(mu), _f(sigma))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - mu) / sigma
        p = 0.5 * np.asarray(erfc((z if tail == "upper" else -z) / math.sqrt(2.0)), dtype=float)
        p = np.where(sigma > 0, p, np.nan)
    return p if p.ndim else float(p)


def normpdf(x, mu=0.0, sigma=1.0):
    """MATLAB ``normpdf(x, mu, sigma)``; sigma <= 0 gives NaN."""
    x, mu, sigma = np.broadcast_arrays(_f(x), _f(mu), _f(sigma))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - mu) / sigma
        y = np.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * sigma)
        y = np.where(sigma > 0, y, np.nan)
    return y if y.ndim else float(y)


_lgamma_u = np.frompyfunc(math.lgamma, 1, 1)


def _lgamma(x):
    x = _f(x)
    return np.asarray(_lgamma_u(x), dtype=float) if x.size else np.zeros(x.shape)


def _betacf(a, b, x):
    """The continued fraction of the incomplete beta function (Numerical Recipes' betacf, modified
    Lentz), element by element over the broadcast arrays; converges fast for x < (a+1)/(a+b+2)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones(x.shape)
    d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < _FPMIN, _FPMIN, d)
    d = 1.0 / d
    h = d.copy()
    active = np.ones(x.shape, dtype=bool)
    for m in range(1, 10001):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < _FPMIN, _FPMIN, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < _FPMIN, _FPMIN, c)
        d = 1.0 / d
        h = np.where(active, h * d * c, h)
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < _FPMIN, _FPMIN, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < _FPMIN, _FPMIN, c)
        d = 1.0 / d
        de = d * c
        h = np.where(active, h * de, h)
        active &= ~(np.abs(de - 1.0) <= _EPS)
        if not active.any():
            break
    return h


def betainc(x, a, b, tail="lower"):
    """MATLAB ``betainc(x, a, b)`` (``tail='upper'``: ``betainc(x, a, b, 'upper')``, computed
    without cancellation): the regularized incomplete beta function I_x(a, b).

    x outside [0, 1], a or b negative, or NaN give NaN; a = 0 or b = 0 are the limits (I = 1 for
    a = 0 < x, I = 0 for b = 0 and x < 1). Continued fraction for x < (a+1)/(a+b+2), the
    complement through the symmetry otherwise."""
    x, a, b = np.broadcast_arrays(_f(x), _f(a), _f(b))
    upper = tail == "upper"
    out = np.full(x.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        ok = (x >= 0) & (x <= 1) & (a >= 0) & (b >= 0)
        # limits and edges
        e0 = ok & (x == 0)
        e1 = ok & (x == 1) & ~e0
        out[e0] = 1.0 if upper else 0.0
        out[e1] = 0.0 if upper else 1.0
        za = ok & ~e0 & ~e1 & (a == 0)
        zb = ok & ~e0 & ~e1 & (b == 0) & ~za
        out[za] = 0.0 if upper else 1.0
        out[zb] = 1.0 if upper else 0.0
        m = ok & ~e0 & ~e1 & ~za & ~zb
        if m.any():
            xm, am, bm = x[m], a[m], b[m]
            lfront = (_lgamma(am + bm) - _lgamma(am) - _lgamma(bm)
                      + am * np.log(xm) + bm * np.log1p(-xm))
            front = np.exp(lfront)
            direct = xm < (am + 1.0) / (am + bm + 2.0)
            low = np.empty(xm.shape)
            high = np.empty(xm.shape)
            if direct.any():
                xd, ad, bd = xm[direct], am[direct], bm[direct]
                low[direct] = front[direct] * _betacf(ad, bd, xd) / ad
                high[direct] = 1.0 - low[direct]
            if (~direct).any():
                xs, as_, bs = xm[~direct], am[~direct], bm[~direct]
                high[~direct] = front[~direct] * _betacf(bs, as_, 1.0 - xs) / bs
                low[~direct] = 1.0 - high[~direct]
            out[m] = high if upper else low
    return out if out.ndim else float(out)


def gammainc(x, a, tail="lower"):
    """MATLAB ``gammainc(x, a)`` (``tail='upper'``: ``gammainc(x, a, 'upper')``, computed without
    cancellation): the regularized incomplete gamma function P(a, x) (MATLAB's argument order).

    x < 0, a < 0 or NaN give NaN; a = 0 gives 1 (0 for 'upper'); x = Inf gives 1. Series for
    x < a + 1, continued fraction (modified Lentz) above."""
    x, a = np.broadcast_arrays(_f(x), _f(a))
    upper = tail == "upper"
    out = np.full(x.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        ok = (x >= 0) & (a >= 0)
        a0 = ok & (a == 0)
        out[a0] = 0.0 if upper else 1.0
        x0 = ok & (x == 0) & ~a0
        out[x0] = 1.0 if upper else 0.0
        xi = ok & np.isinf(x) & ~a0
        out[xi] = 0.0 if upper else 1.0
        m = ok & ~a0 & ~x0 & ~xi
        if m.any():
            xm, am = x[m], a[m]
            lfront = -xm + am * np.log(xm) - _lgamma(am)
            low = np.empty(xm.shape)
            high = np.empty(xm.shape)
            ser = xm < am + 1.0
            if ser.any():
                xs, as_ = xm[ser], am[ser]
                ap = as_.copy()
                total = 1.0 / as_
                de = total.copy()
                active = np.ones(xs.shape, dtype=bool)
                for _ in range(100000):
                    ap = ap + 1.0
                    de = np.where(active, de * xs / ap, de)
                    total = np.where(active, total + de, total)
                    active &= ~(np.abs(de) < np.abs(total) * _EPS)
                    if not active.any():
                        break
                low[ser] = total * np.exp(lfront[ser])
                high[ser] = 1.0 - low[ser]
            if (~ser).any():
                xc, ac = xm[~ser], am[~ser]
                bb = xc + 1.0 - ac
                c = np.full(xc.shape, 1.0 / _FPMIN)
                d = 1.0 / bb
                h = d.copy()
                active = np.ones(xc.shape, dtype=bool)
                for i in range(1, 100001):
                    an = -i * (i - ac)
                    bb = bb + 2.0
                    d = an * d + bb
                    d = np.where(np.abs(d) < _FPMIN, _FPMIN, d)
                    c = bb + an / c
                    c = np.where(np.abs(c) < _FPMIN, _FPMIN, c)
                    d = 1.0 / d
                    de = d * c
                    h = np.where(active, h * de, h)
                    active &= ~(np.abs(de - 1.0) <= _EPS)
                    if not active.any():
                        break
                high[~ser] = np.exp(lfront[~ser]) * h
                low[~ser] = 1.0 - high[~ser]
            out[m] = high if upper else low
    return out if out.ndim else float(out)


def t_upper_tail(x, nu):
    """P(T > |x|) for Student's t with nu degrees of freedom, computed without cancellation (the
    p-value of a one-sided test at |x|): 0.5*I_{nu/(nu+x^2)}(nu/2, 1/2). nu <= 0 or NaN give NaN."""
    x, nu = np.broadcast_arrays(_f(x), _f(nu))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        xsq = x * x
        small_nu = nu < xsq
        p = np.where(small_nu,
                     0.5 * np.asarray(betainc(nu / (nu + xsq), nu / 2.0, 0.5), dtype=float),
                     0.5 * np.asarray(betainc(xsq / (nu + xsq), 0.5, nu / 2.0, "upper"),
                                      dtype=float))
        p = np.where(np.isinf(x), 0.0, p)
        p = np.where(nu > 0, p, np.nan)
    return p if p.ndim else float(p)


def tcdf(x, nu, tail="lower"):
    """MATLAB ``tcdf(x, nu)`` (``'upper'``: ``tcdf(x, nu, 'upper')``), with MATLAB's branches: the
    tail below -|x| through betainc (``nu/(nu+x^2)`` when nu < x^2, ``x^2/(nu+x^2)`` and the upper
    incomplete beta otherwise), reflected for x > 0 by ``p = 1 - p``; Cauchy (nu = 1) as
    ``0.5 + atan(x)/pi``; nu > 1e7 through normcdf. So ``1 - tcdf(x, nu)`` rounds as in MATLAB.
    nu <= 0 or NaN give NaN."""
    x, nu = np.broadcast_arrays(_f(x), _f(nu))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        low = np.asarray(t_upper_tail(x, nu), dtype=float)       # P(T < -|x|)
        reflect = x > 0 if tail != "upper" else x < 0
        p = np.where(reflect, 1.0 - low, low)
        cauchy = nu == 1
        if cauchy.any():
            xs = x if tail != "upper" else -x
            p = np.where(cauchy, 0.5 + np.arctan(xs) / math.pi, p)
        big = nu > 1e7
        if big.any():
            p = np.where(big, np.asarray(normcdf(x, 0.0, 1.0, tail), dtype=float), p)
        p = np.where(np.isnan(x) | ~(nu > 0), np.nan, p)
    return p if p.ndim else float(p)


def fcdf(x, v1, v2, tail="lower"):
    """MATLAB ``fcdf(x, v1, v2)`` (``'upper'`` for the upper tail, computed without cancellation):
    ``betainc(v1*x/(v1*x + v2), v1/2, v2/2)``; x <= 0 gives 0 (1 upper); v1 or v2 <= 0 or NaN give
    NaN."""
    x, v1, v2 = np.broadcast_arrays(_f(x), _f(v1), _f(v2))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        xx = np.maximum(x, 0.0)
        z = v1 * xx / (v1 * xx + v2)
        z = np.where(np.isinf(x), 1.0, z)
        p = np.asarray(betainc(z, v1 / 2.0, v2 / 2.0, tail), dtype=float)
        p = np.where(x <= 0, 1.0 if tail == "upper" else 0.0, p)
        p = np.where(np.isnan(x) | ~(v1 > 0) | ~(v2 > 0), np.nan, p)
    return p if p.ndim else float(p)


def chi2cdf(x, nu, tail="lower"):
    """MATLAB ``chi2cdf(x, nu)`` (``'upper'`` for the upper tail, without cancellation):
    ``gammainc(x/2, nu/2)``; x <= 0 gives 0 (1 upper); nu <= 0 or NaN give NaN."""
    x, nu = np.broadcast_arrays(_f(x), _f(nu))
    with np.errstate(invalid="ignore"):
        p = np.asarray(gammainc(np.maximum(x, 0.0) / 2.0, nu / 2.0, tail), dtype=float)
        p = np.where(x <= 0, 1.0 if tail == "upper" else 0.0, p)
        p = np.where(np.isnan(x) | ~(nu > 0), np.nan, p)
    return p if p.ndim else float(p)
