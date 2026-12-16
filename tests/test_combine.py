"""Combine/Transform Overlays (edit/combine.py), the ported combine functions (combine/functions.py),
the MATLAB expressions and built-ins (combine/mexpr.py, combine/builtins.py) and the special
functions (specfun.py), on synthetic data with independent references, and on the example
session's corAnal overlays (read-only). The comparison with MATLAB is test_combine_reference.py."""

import math
import os
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest

from mrpytools import specfun as S
from mrpytools.combine import builtins as B
from mrpytools.combine import functions as F
from mrpytools.combine import mexpr as M
from mrpytools.core import prefs
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import to_cell, view_get, view_set
from mrpytools.edit import combine as C
from mrpytools.io.matfile import MatOpaque, MatStruct, MatStructArray, as_list

from _session_factory import make_session


@pytest.fixture(autouse=True)
def _isolated_combine_functions():
    """Combine functions a test registers end with it."""
    saved = dict(F.COMBINE_FUNCTIONS)
    yield
    F.COMBINE_FUNCTIONS.clear()
    F.COMBINE_FUNCTIONS.update(saved)


# ==============================================================================================
# special functions
# ==============================================================================================
getcontext().prec = 60
_PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


def _erfc_dec(z):
    z = Decimal(z)
    if z <= 3:
        s, term, n = Decimal(0), z, 0
        while True:
            t = term / (2 * n + 1)
            s += t
            if abs(t) < Decimal(10) ** -58:
                break
            n += 1
            term = -term * z * z / n
        return 1 - 2 / _PI.sqrt() * s
    f = z
    for k in range(500, 0, -1):
        f = z + (Decimal(k) / 2) / f
    return (-z * z).exp() / _PI.sqrt() / f


def _phi_dec(x):
    x = Decimal(x)
    if x <= 0:
        return _erfc_dec(-x / Decimal(2).sqrt()) / 2
    return 1 - _erfc_dec(x / Decimal(2).sqrt()) / 2


def _norminv_exact(p, x0):
    """The x with Phi(x) = p (the double p taken exactly), by Newton's method in 60 digits."""
    x, pd = Decimal(x0), Decimal(p)
    for _ in range(60):
        dens = (-x * x / 2).exp() / (2 * _PI).sqrt()
        dx = (_phi_dec(x) - pd) / dens
        x -= dx
        if abs(dx) < Decimal(10) ** -40:
            break
    return x


def test_norminv_against_high_precision_references():
    """AS 241 against 60-digit inversions of Phi, from p = 3e-311 (subnormal) to the doubles
    nearest 1: within 5e-16 relative (two ulp)."""
    worst = 0.0
    for x in list(np.linspace(-37.7, 8.1, 41)) + [-1e-3, 0.3, -0.4374, 2.7, -5.0]:
        p = float(_phi_dec(x))
        if p in (0.0, 1.0):
            continue
        ref = _norminv_exact(p, x)
        rel = float(abs((Decimal(S.norminv(p)) - ref) / ref))
        worst = max(worst, rel)
    assert worst < 5e-16, worst


def test_norminv_edges_and_parameters():
    z = S.norminv(np.array([0.0, 1.0, -0.1, 1.1, np.nan, 0.5]))
    assert z[0] == -np.inf and z[1] == np.inf and np.isnan(z[2:5]).all() and z[5] == 0
    assert S.norminv(0.975, 1.0, 2.0) == pytest.approx(1 + 2 * 1.959963984540054, rel=1e-15)
    assert np.isnan(S.norminv(0.5, 0.0, 0.0)) and np.isnan(S.norminv(0.5, 0.0, -1.0))
    assert S.norminv(1e-300) == pytest.approx(float(_norminv_exact(1e-300, -37.0)), rel=5e-16)


def _ibeta_exact(x, a, b):
    """I_x(a, b) for integer a, b: the binomial tail sum, in rational arithmetic."""
    x, n = Fraction(x), a + b - 1
    return sum(Fraction(math.comb(n, j)) * x ** j * (1 - x) ** (n - j) for j in range(a, n + 1))


def test_betainc_against_exact_rationals():
    """I_x(a,b) and its complement against exact rational values, within eps times the magnitudes
    of the prefactor's exponent terms (the lgammas, a*log(x), b*log(1-x)); values below the
    smallest double are 0."""
    cases = [(a, b, x) for a in (1, 2, 5, 30, 80) for b in (1, 4, 20, 50)
             for x in (1e-6, 0.1, 0.5, 0.9, 0.99)] + [(30, 300, 0.7), (200, 7, 0.97)]
    for a, b, x in cases:
        tol = 4.5e-16 * (math.lgamma(a + b) + abs(math.lgamma(a)) + abs(math.lgamma(b))
                         + abs(a * math.log(x)) + abs(b * math.log1p(-x))) + 1e-15
        ex = _ibeta_exact(x, a, b)
        for got, ref in ((S.betainc(x, a, b), ex), (S.betainc(x, a, b, "upper"), 1 - ex)):
            if ref < Fraction(1, 10 ** 290):
                assert got < 1e-280
                continue
            assert float(abs(Fraction(got) - ref) / ref) < tol, (a, b, x)
    assert S.betainc(0.0, 2, 3) == 0 and S.betainc(1.0, 2, 3) == 1
    assert np.isnan(S.betainc(1.5, 2, 3)) and np.isnan(S.betainc(0.5, -1, 3))


def test_gammainc_against_exact_series():
    """P(a,x) for integer a: exp(-x) * sum_{k>=a} x^k/k! (lower) and exp(-x) * sum_{k<a} (upper),
    in 60 digits."""
    for a in (1, 2, 3, 5, 10, 25, 100):
        for x in (0.01, 0.5, 1, 3, 7, 15, 40, 90, 150):
            X = Decimal(x)
            up = (-X).exp() * sum(X ** k / math.factorial(k) for k in range(a))
            lo = (-X).exp() * sum(X ** k / math.factorial(k) for k in range(a, a + 400))
            for got, ref in ((S.gammainc(x, a), lo), (S.gammainc(x, a, "upper"), up)):
                if ref < Decimal(10) ** -290:
                    continue
                assert float(abs((Decimal(got) - ref) / ref)) < 1e-13, (a, x)


def test_distributions_closed_forms():
    t = np.array([-30, -5, -2, -0.5, 0, 0.3, 1, 2.5, 7, 40.0])
    np.testing.assert_allclose(S.tcdf(t, 1), 0.5 + np.arctan(t) / np.pi, rtol=0, atol=3e-16)
    np.testing.assert_allclose(S.tcdf(t, 2), 0.5 + t / (2 * np.sqrt(2 + t * t)), atol=3e-16)
    np.testing.assert_allclose(S.tcdf(t, 3), 0.5 + (t / (np.sqrt(3) * (1 + t * t / 3))
                                                   + np.arctan(t / np.sqrt(3))) / np.pi, atol=4e-16)
    # the upper tail without cancellation: P(T > 40) for nu = 2
    assert S.t_upper_tail(40.0, 2) == pytest.approx(0.5 - 40 / (2 * np.sqrt(1602)), rel=1e-11)
    f = np.array([0.0, 0.1, 1.0, 2.5, 10.0, 100.0])
    for v2 in (3.0, 10.0, 158.0):
        np.testing.assert_allclose(S.fcdf(f, 2, v2, "upper"), (1 + 2 * f / v2) ** (-v2 / 2),
                                   rtol=1e-13)
    x = np.array([0.0, 0.01, 0.5, 2.0, 5.0, 20.0, 80.0])
    np.testing.assert_allclose(S.chi2cdf(x, 2, "upper"), np.exp(-x / 2), rtol=1e-13)
    np.testing.assert_allclose(S.chi2cdf(x, 4, "upper"), np.exp(-x / 2) * (1 + x / 2), rtol=1e-13)
    assert S.normcdf(-40.0) == 0.0                          # 3.7e-350 underflows
    np.testing.assert_allclose(S.normcdf(S.norminv(np.array([1e-10, 0.3, 0.9]))),
                               [1e-10, 0.3, 0.9], rtol=1e-14)


def _t_tail_even(t, nu):
    """P(T < -|t|) for an even nu, exactly: the finite series of Student's t cdf, 150 digits."""
    getcontext().prec = 150
    try:
        t, n, k = Decimal(t), Decimal(nu), nu // 2
        y = n / (n + t * t)
        s, c, yj = Decimal(0), Decimal(1), Decimal(1)
        for j in range(k):
            s += c * yj
            c = c * (2 * j + 1) / (2 * j + 2)
            yj *= y
        return Decimal(1) / 2 - abs(t) / (2 * (n + t * t).sqrt()) * s
    finally:
        getcontext().prec = 60


def _tcdf_error_bound(t, nu):
    """specfun's documented accuracy of tcdf (its module docstring): a few eps from the
    continued fraction, plus up to about 2*eps times the magnitudes of the prefactor's exponent
    terms -- lgamma(a+b), lgamma(a), lgamma(b), a*log(x), b*log(1-x) with a = nu/2, b = 1/2,
    x = nu/(nu+t^2). The lgamma terms dominate at many degrees of freedom (~265 at nu = 158), and
    how they round depends on the platform's libm: the sandbox (Linux) measured 1.6e-14 at
    nu = 158, t = -7, and the Mac's first run exceeded the earlier fixed 3e-14."""
    a, b, x = nu / 2, 0.5, nu / (nu + t * t)
    terms = (abs(math.lgamma(a + b)) + abs(math.lgamma(a)) + abs(math.lgamma(b))
             + abs(a * math.log(x)) + abs(b * math.log1p(-x)))
    return 3e-14 + 2 * np.finfo(float).eps * terms


def test_tcdf_against_the_exact_series():
    """tcdf (the MATLAB-mode coherenceToP's distribution) for 2, 10 and 158 degrees of freedom,
    tails down to 1e-44: within the documented accuracy of the exact value (3e-14 for few degrees
    of freedom; 2.7e-13 at nu = 158, t = -7, where lgamma's rounding dominates)."""
    for nu in (2, 10, 158):
        for t in (-50.0, -19.5, -7.0, -2.0, -0.3):
            ref = _t_tail_even(t, nu)
            if ref < Decimal(10) ** -50:
                continue
            tol = _tcdf_error_bound(t, nu)
            for name, value in (("tcdf", S.tcdf(t, nu)), ("t_upper_tail", S.t_upper_tail(-t, nu))):
                err = float(abs((Decimal(value) - ref) / ref))
                assert err < tol, f"{name}: nu={nu}, t={t}: relative error {err:.2e} > {tol:.2e}"


def test_accuracy_statements_of_specfun():
    """specfun's documented accuracies: normcdf within z^2 eps in the lower tail (rounding
    z/sqrt(2), as MATLAB), 5.7e-15 at z = -8 and 1.4e-13 at -37.5; tcdf at 1e4 and 1e5 degrees
    of freedom within 1e-11 and 5e-11 (the lgamma prefactor's error grows with them)."""
    for z, documented in ((-1.0, 2e-16), (-8.0, 6e-15), (-20.0, 4e-14), (-37.5, 1.5e-13)):
        ref = _phi_dec(z)
        err = float(abs((Decimal(S.normcdf(z)) - ref) / ref))
        assert err < documented and err < z * z * np.finfo(float).eps, z
    for nu, documented in ((10_000, 1e-11), (100_000, 5e-11)):
        ref = _t_tail_even(-3.0, nu)
        assert float(abs((Decimal(S.tcdf(-3.0, nu)) - ref) / ref)) < documented, nu


def test_special_functions_against_scipy():
    sp = pytest.importorskip("scipy.special")
    st = pytest.importorskip("scipy.stats")
    p = np.array([1e-300, 1e-20, 1e-5, 0.3, 0.5, 0.9, 1 - 1e-12])
    np.testing.assert_allclose(S.norminv(p), st.norm.ppf(p), rtol=1e-14)
    x, a, b = np.array([0.01, 0.4, 0.9]), np.array([0.5, 3.0, 40.0]), np.array([0.5, 7.0, 2.0])
    np.testing.assert_allclose(S.betainc(x, a, b), sp.betainc(a, b, x), rtol=1e-12)
    np.testing.assert_allclose(S.gammainc(np.array([0.1, 3.0, 40.0]), np.array([0.5, 2.5, 30.0])),
                               sp.gammainc([0.5, 2.5, 30.0], [0.1, 3.0, 40.0]), rtol=1e-12)
    np.testing.assert_allclose(S.tcdf(np.array([-3.0, 0.5, 4.0]), 5.5), st.t.cdf([-3, 0.5, 4], 5.5),
                               rtol=1e-12)


# ==============================================================================================
# MATLAB expressions
# ==============================================================================================
ev = M.evaluate


def test_parser_precedence_and_literals():
    assert float(ev("1+2*3")) == 7 and float(ev("-2^2")) == -4 and float(ev("2^-2")) == 0.25
    assert float(ev("2^3^2")) == 64                              # left associative
    np.testing.assert_array_equal(ev("[1 -2]"), [[1, -2]])
    np.testing.assert_array_equal(ev("[1 - 2]"), [[-1]])
    np.testing.assert_array_equal(ev("[1, 2; 3 4]'"), [[1, 3], [2, 4]])
    from mrpytools.mlab import mcolon
    np.testing.assert_array_equal(ev("0:0.1:0.3"), mcolon(0, 0.1, 0.3))   # MATLAB's colon
    assert ev("0:0.1:0.3").shape == (1, 4) and ev("0:0.1:0.3")[0, 3] == 0.3
    assert ev("'it''s'") == "it's" and ev('"a"') == "a" and ev("['ab' 'cd']") == "abcd"
    assert ev("[]").shape == (0, 0) and ev("1e-3") == 0.001 and float(ev(".5")) == 0.5
    assert bool(ev("~(1 > 2) && 3 >= 3")) and not bool(ev("1 > 2 || 0"))
    assert np.isnan(ev("NaN")) and float(ev("Inf")) == np.inf and float(ev("pi")) == np.pi
    assert ev("true").dtype == bool and float(ev("true + true")) == 2.0   # logicals are numbers


def test_element_wise_operators_after_a_number():
    """The '.' of ./ .^ .\\ .* .' after a number is the operator's, not a decimal point (the lexer
    took '1.' as the number and refused 1./x as a matrix division); 1.e3, 5.d2 and 3. are
    numbers."""
    x = np.array([[1.0, 2.0], [4.0, 8.0]])
    np.testing.assert_array_equal(ev("1./x", {"x": x}), 1 / x)
    np.testing.assert_array_equal(ev("2.^x", {"x": x}), 2.0 ** x)
    np.testing.assert_array_equal(ev("10.^(-x)", {"x": x}), 10.0 ** -x)
    np.testing.assert_array_equal(ev("1./(x+1)", {"x": x}), 1 / (x + 1))
    np.testing.assert_array_equal(ev("2.\\x", {"x": x}), x / 2)
    np.testing.assert_array_equal(ev("2.*x", {"x": x}), 2 * x)
    assert float(ev("2.'")) == 2 and float(ev("1.e3")) == 1000 and float(ev("5.d2")) == 500
    assert float(ev("3.")) == 3 and float(ev("2.5.^2")) == 6.25 and float(ev("1.5e-3")) == 0.0015


def test_transpose_and_power_are_one_level():
    """MATLAB's level 2 (transposes and powers) evaluates left to right: a.^b' is (a.^b)', a'.^b
    is (a').^b. Signed exponents: 2^-1^-2 is (2^-1)^-2 = 4 and 2^+3^2 is 64 as in MATLAB; longer
    chains with a signed exponent (MATLAB: 2^-1^-2^3 = 0.125) and a transpose after one are
    refused."""
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(ev("a.^[1 2]'", {"a": a}), (a ** np.array([[1, 2]])).T)
    np.testing.assert_array_equal(ev("a'.^[1 2]", {"a": a}), a.T ** np.array([[1, 2]]))
    np.testing.assert_array_equal(ev("a.^2.'", {"a": a}), (a ** 2).T)
    assert float(ev("2^-1^-2")) == 4 and float(ev("2^+3^2")) == 64 and float(ev("2^2^2^2")) == 256
    assert float(ev("2^3^-1")) == 0.125 and float(ev("2^--1")) == 2
    assert M.func2str(M.str2func("@(a,b)a.^b'")) == "@(a,b)a.^b'"
    for text in ("2^-1^-2^3", "2^3^2^-1", "2^-1^2^3", "2^-a'"):
        with pytest.raises(M.NotSupported, match="signed exponent"):
            ev(text, {"a": a})


def test_implicit_expansion_is_matlabs():
    """MATLAB aligns dimensions on the first: a 1 x n row combines along dimension 2 of a 3-D
    array (numpy would align it with the last)."""
    x = np.zeros((2, 3, 4))
    r = ev("x + [1 2 3]", {"x": x})
    assert r.shape == (2, 3, 4) and r[0, 2, 3] == 3
    col = ev("[1; 2] + [10 20 30]")
    np.testing.assert_array_equal(col, [[11, 21, 31], [12, 22, 32]])
    with pytest.raises(M.MatlabExprError, match="incompatible sizes"):
        ev("x + [1 2 3 4]", {"x": x})


def test_logical_rules_and_nan_errors():
    x = np.array([[0.2, np.nan, 0.9]])
    np.testing.assert_array_equal(ev("x > 0.5 & ~isnan(x)", {"x": x}), [[False, False, True]])
    with pytest.raises(M.MatlabExprError, match="NaN's cannot be converted to logicals"):
        ev("~x", {"x": x})
    with pytest.raises(M.MatlabExprError, match="logical scalar"):
        ev("x > 0 && 1", {"x": x})


@pytest.mark.parametrize("text, what", [
    ("x(2)", "indexing"), ("x(end)", "end"), ("{1, 2}", "cell"), ("s.data", "structure"),
    ("sqrt(-1)", "complex"), ("(-8).^(1/3)", "complex"), ("1i", "complex"), ("log(-1)", "complex"),
    ("x*x", "matrix multiplication"), ("2/x", "matrix right division"), ("x^2", "matrix power"),
    ("a = 1", "assignment"), ("'a' + 1", "arithmetic on text"), ("round(x, 2)", "digits"),
])
def test_unsupported_matlab_says_so(text, what):
    with pytest.raises(M.MatlabExprError, match=what):
        ev(text, {"x": np.ones((2, 2))})


def test_unknown_function_is_matlabs_error():
    with pytest.raises(M.UndefinedName, match="Unrecognized function or variable 'interp1'"):
        ev("interp1(x)", {"x": np.ones(2)})


def test_parse_arguments_follows_matlab():
    """parseArguments: strtok at commas (leading/doubled commas skipped), each token eval'd; a
    token naming nothing, or a function that needs arguments, stays text -- spaces included."""
    args = M.parse_arguments("@(x)x<=.05, NaN, Linear, [1 2 3], 'a', max")
    assert isinstance(args[0], M.AnonymousFunction) and M.func2str(args[0]) == "@(x)x<=.05"
    assert np.isnan(args[1]) and args[2] == " Linear" and args[5] == " max"
    np.testing.assert_array_equal(args[3], [[1, 2, 3]])
    assert args[4] == "a"
    assert [float(a) for a in M.parse_arguments(",,3,4,")] == [3.0, 4.0]
    assert M.parse_arguments("") == [] and M.parse_arguments(None) == []
    with pytest.raises(M.MatlabExprError, match="could not read argument"):
        M.parse_arguments("@(x)max(x,0)")                  # split at the comma, as MATLAB does


def test_text_forms():
    f = M.str2func("@(x, y) x .* (y > 0.5)")
    assert M.func2str(f) == "@(x,y)x.*(y>0.5)"
    assert M.func2str(M.str2func("@() [1 2 3]")) == "@()[1,2,3]"
    assert M.mat2str(np.array(0.05)) == "0.05" and M.mat2str(np.array([[1.0, 2, 3]])) == "[1 2 3]"
    assert M.mat2str(np.array(True)) == "true" and M.mat2str(np.array([[1.0, 2], [3, 4]])) == \
        "[1 2;3 4]"
    assert M.mat2str(np.array(1 / 3)) == "0.333333333333333"
    assert M.num2str(np.pi) == "3.1416" and M.num2str(0.5) == "0.5" and M.num2str(160.0) == "160"
    assert M.num2str(np.array([1.0, 2.0])) == "1  2" and M.num2str(123.456) == "123.456"


def test_anonymous_functions_pass_nargout_and_check_arguments():
    f = M.str2func("@(x)max(x)")
    m, i = M.call_function(f, [np.array([[1.0, 5, 3]])], 2)
    assert m.item() == 5 and i.item() == 2
    with pytest.raises(M.MatlabExprError, match="Too many input arguments"):
        M.str2func("@(x)x")(1, 2)
    with pytest.raises(M.NotEnoughInputs):
        M.str2func("@(x,y)x+y")(1)
    with pytest.raises(M.MatlabExprError, match="Too many output arguments"):
        M.call_function(M.str2func("@(x)x+1"), [1.0], 2)
    g = M.str2func("@(x)max(0,-norminv(x))")
    assert g.pointwise and not M.str2func("@(x)mean(x)").pointwise
    np.testing.assert_allclose(g(np.array([[0.5, 0.05, 0.9]])), [[0, 1.6448536269514722, 0]],
                               rtol=1e-15)


# ==============================================================================================
# MATLAB built-ins
# ==============================================================================================
def test_reductions_nan_rules_and_dimensions():
    x = np.arange(24.0).reshape(2, 3, 4)
    x[0, 0, 0] = np.nan                                     # x[0, 0, :] = [NaN 1 2 3]
    mx, ix = B.matlab_max(x, np.zeros((0, 0)), np.array(3.0), nargout=2)
    assert mx.shape == (2, 3, 1) and mx[0, 0, 0] == 3 and ix[0, 0, 0] == 4
    assert np.isnan(B.BUILTINS["mean"](x, np.array(3.0))[0, 0, 0])            # propagates
    assert B.BUILTINS["mean"](x, np.array(3.0), "omitnan")[0, 0, 0] == 2      # (1+2+3)/3
    assert B.BUILTINS["mean"](x).shape == (1, 3, 4)                           # first non-singleton
    np.testing.assert_array_equal(B.BUILTINS["sum"](x[:1], np.array(4.0)), x[:1])   # beyond ndims
    assert np.asarray(B.BUILTINS["std"](np.array(5.0))).item() == 0          # N = 1
    np.testing.assert_allclose(B.BUILTINS["std"](np.array([[1.0, 2, 3, 4]])),
                               np.std([1, 2, 3, 4], ddof=1))
    np.testing.assert_allclose(B.BUILTINS["var"](np.array([[1.0, 2, 3, 4]]), np.array(1.0)), 1.25)
    m, i = B.matlab_max(np.array([[np.nan, np.nan], [1.0, np.nan]]), nargout=2)
    assert m[0, 0] == 1 and np.isnan(m[0, 1]) and i[0, 0] == 2 and i[0, 1] == 1
    m, i = B.matlab_max(np.array([[1.0, 4], [4, 2]]), np.zeros((0, 0)), "all", nargout=2)
    assert float(m) == 4 and float(i) == 2                                     # column-major index
    np.testing.assert_array_equal(B.matlab_max(np.array([1.0, np.nan]), np.array([np.nan, np.nan])),
                                  [[1.0, np.nan]])
    with pytest.raises(M.MatlabExprError, match="two output arguments"):
        B.matlab_max(np.ones(2), np.ones(2), nargout=2)


def test_reductions_of_the_empty_matrix_are_matlabs():
    """A 0x0 array without a dimension: sum([]) = 0, prod([]) = 1, mean/median/std/var([]) = NaN,
    any([]) false, all([]) true, max([]) = [] (the first-dimension rule gave 1x0); other empty
    shapes and explicit dimensions follow that rule."""
    for text, want in (("sum([])", 0.0), ("prod([])", 1.0), ("nansum([])", 0.0)):
        got = ev(text)
        assert np.shape(got) == () and float(got) == want, text
    for text in ("mean([])", "median([])", "std([])", "var([])", "nanmean([])", "nanstd([])",
                 "nanvar([])", "nanmedian([])", "mean([],'omitnan')", "std([],1)"):
        got = ev(text)
        assert np.shape(got) == () and np.isnan(got), text
    assert ev("any([])").shape == () and not bool(ev("any([])")) and bool(ev("all([])"))
    assert ev("max([])").shape == (0, 0) and ev("min([])").shape == (0, 0)
    np.testing.assert_array_equal(ev("sum(zeros(0,3))"), [[0, 0, 0]])
    assert np.isnan(ev("mean(zeros(0,3))")).all() and ev("mean(zeros(0,3))").shape == (1, 3)
    assert ev("sum(zeros(3,0))").shape == (1, 0) and ev("sum([],1)").shape == (1, 0)
    assert np.asarray(ev("sum(1:0)")).item() == 0 and np.isnan(ev("mean(1:0)"))


def test_mod_rem_round_any_all():
    y = np.array([[-7.0, -2.5, 0.0, 2.5, 7.0]])
    np.testing.assert_array_equal(B.BUILTINS["mod"](y, np.array(3.0)), [[2, 0.5, 0, 2.5, 1]])
    np.testing.assert_array_equal(B.BUILTINS["rem"](y, np.array(3.0)), [[-1, -2.5, 0, 2.5, 1]])
    np.testing.assert_array_equal(B.BUILTINS["mod"](y, np.array(0.0)), y)
    assert np.isnan(B.BUILTINS["rem"](y, np.array(0.0))).all()
    np.testing.assert_array_equal(B.BUILTINS["round"](y), [[-7, -3, 0, 3, 7]])
    assert not bool(B.BUILTINS["any"](np.array([[np.nan, 0.0]])))          # any ignores NaN
    assert bool(B.BUILTINS["all"](np.array([[np.nan, 1.0]])))              # NaN is non-zero


# ==============================================================================================
# the ported functions
# ==============================================================================================
def _corAnal_coherence(rng, n_frames, n_voxels, detrend="Highpass", n_cycles=10):
    """corAnal's coherence (computeCoranal, the validated port) of white noise."""
    from mrpytools.analysis.signalproc import compute_coranal
    ts = 100 + rng.normal(0, 1, (n_frames, n_voxels))
    co, _, _, _ = compute_coranal(ts, n_cycles, detrend, "Divide by mean", "Cosine")
    return co.astype(float)


def test_coherence_to_p_under_the_null():
    """corAnal's coherence of white noise, 160 frames, 10 cycles. With corAnal's default 'Highpass'
    detrending the p values from the effective n (150.6) are uniform, while n = 160 frames gives
    too many small ones (6.0% below 0.05) and MATLAB's one-regressor t-test about a quarter;
    without detrending the effective n is n+1 = 161. The effective n also matches the simulated
    mean of C^2 (1 + 2/mean(C^2)), an estimate independent of the matrix computation."""
    rng = np.random.default_rng(7)
    co = _corAnal_coherence(rng, 160, 30000, "Highpass")
    n_eff = F.coranal_effective_n(160, 10, "Highpass")

    def bound(a, size):                                  # 4 binomial standard errors
        return 4 * np.sqrt(a * (1 - a) / size)
    for a in (0.05, 0.01):
        assert abs(np.mean(F.coherence_to_p(co, n_eff) < a) - a) < bound(a, co.size), a
    assert np.mean(F.coherence_to_p(co, 160) < 0.05) > 0.05 + bound(0.05, co.size)   # ~0.060
    assert np.mean(F.coherence_to_p(co, 160, matlab=True) < 0.05) > 0.2
    mean_c2 = np.mean(co ** 2)
    se_n = 2 / mean_c2 ** 2 * np.std(co ** 2) / np.sqrt(co.size)
    assert abs(1 + 2 / mean_c2 - n_eff) < 4 * se_n and abs(1 + 2 / mean_c2 - 160) > 4 * se_n
    co0 = _corAnal_coherence(rng, 160, 20000, "None")
    assert F.coranal_effective_n(160, 10, "None") == pytest.approx(161, abs=1e-9)
    for a in (0.05, 0.01):
        assert abs(np.mean(F.coherence_to_p(co0, 161) < a) - a) < bound(a, co0.size), a
    # the audit's numbers (n = 160, C = 0.25), and the F(2, n-3) form through another path
    assert F.coherence_to_p(np.array(0.25), 160) == pytest.approx(6.3e-3, rel=0.01)
    assert F.coherence_to_p(np.array(0.25), 160, matlab=True) == pytest.approx(7.16e-4, rel=0.01)
    c = np.array([0.0, 0.1, 0.3, 0.6, 0.95, 1.0, np.nan])
    f = (c ** 2 / 2) / ((1 - c ** 2) / 157)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.testing.assert_allclose(F.coherence_to_p(c, 160), S.fcdf(f, 2, 157, "upper"),
                                   rtol=1e-12, equal_nan=True)
    assert np.isnan(F.coherence_to_p(np.array([0.5, 1.2]), 3)).all()


def test_coranal_effective_n():
    """The values in coherenceToP's help; exact cases (no detrending: n+1 for an even number of
    frames, n for an odd one); the arguments corAnal could not have used are refused."""
    assert F.coranal_effective_n(161, 10, "None") == pytest.approx(161, abs=1e-9)
    assert F.coranal_effective_n(64, 4, "None") == pytest.approx(65, abs=1e-9)
    for (nf, nc, det), want in {(160, 10, "Linear"): 160.5, (160, 10, "Quadratic"): 159.5,
                                (160, 10, "Highpass"): 150.6, (160, 16, "Highpass"): 141.7,
                                (120, 8, "Highpass"): 113.1, (240, 12, "Highpass"): 228.5}.items():
        assert round(F.coranal_effective_n(nf, nc, det), 1) == want, (nf, nc, det)
    assert F.coranal_effective_n(160, 10) == F.coranal_effective_n(160, 10, "Highpass")
    for args in ((160, 80, "None"), (160, 0, "Highpass"), (3, 1, "None"), (160, 10, "Spline")):
        with pytest.raises(ValueError):
            F.coranal_effective_n(*args)


def test_p_to_z():
    """-norminv(p) to the last bit down to the smallest double; p = 0 is the smallest double (the
    largest Z, 38.47: Z stays monotone). MATLAB: p = 0 is 1e-16 (Z = 8.22, below Z(1e-20) = 9.26),
    and norminv(1-p) is Inf below 5.6e-17."""
    p = np.array([0.5, 0.05, 1e-20, 0.0, 1.0, 1.2, np.nan])
    z = F.p_to_z(p)
    np.testing.assert_allclose(z[:3], [0, 1.6448536269514722, 9.262340089798408], rtol=1e-15)
    tiny = np.nextafter(0.0, 1.0)
    assert z[3] == pytest.approx(-float(_norminv_exact(tiny, -38.4)), rel=5e-16)   # 38.4674...
    assert z[4] == 0 and np.isnan(z[5:]).all() and not np.signbit(z[0])
    ordered = F.p_to_z(np.array([0.0, tiny, 1e-300, 1e-20, 1e-16, 1e-3, 0.4]))
    assert ordered[0] == ordered[1] and np.all(np.diff(ordered[1:]) < 0)
    zm = F.p_to_z(p, matlab=True)
    assert zm[2] == np.inf and zm[3] == pytest.approx(8.209536151601387, rel=1e-12)
    with F.matlab_statistics():
        assert F.p_to_z(np.array([1e-20]))[0] == np.inf


def _bh_reference(p):
    """R's p.adjust(p, 'BH') on the non-NaN values."""
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    v = p[ok]
    n = v.size
    o = np.argsort(-v, kind="stable")
    i = np.arange(n, 0, -1)
    q = np.minimum(1, np.minimum.accumulate(n / i * v[o]))
    res = np.empty(n)
    res[o] = q
    out[ok] = res
    return out


def _hommel_reference(p):
    """R's p.adjust(p, 'hommel') (Wright 1992), on a vector without NaN."""
    n = p.size
    i = np.arange(1, n + 1)
    o = np.argsort(p, kind="stable")
    ps = p[o]
    ro = np.argsort(o, kind="stable")
    q = np.full(n, np.min(n * ps / i))
    pa = q.copy()
    for m in range(n - 1, 1, -1):
        i1 = np.arange(n - m + 1)
        i2 = np.arange(n - m + 1, n)
        q1 = np.min(m * ps[i2] / np.arange(2, m + 1))
        q[i1] = np.minimum(m * ps[i1], q1)
        q[i2] = q[n - m]
        pa = np.maximum(pa, q)
    return np.minimum(np.maximum(pa, ps)[ro], 1.0)


def test_fdr_is_benjamini_hochberg_with_ties_and_nans():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, (6, 5, 4)) ** 3
    p[0, 0, :] = np.nan
    p[1, 1, 1] = p[2, 2, 2] = p[3, 3, 3]                    # ties
    q = F.fdr_adjustment(p)
    np.testing.assert_allclose(q, _bh_reference(p), rtol=1e-15, equal_nan=True)
    assert q[1, 1, 1] == q[2, 2, 2] == q[3, 3, 3]
    p4 = np.stack([p, p[::-1]], axis=3)                     # each volume separately
    q4 = F.fdr_adjustment(p4)
    np.testing.assert_allclose(q4[..., 1], _bh_reference(p[::-1]), rtol=1e-15, equal_nan=True)


def _hommel_quadratic(p):
    """fweAdjust.m's loop (the port's implementation until 2026-11-25): O(n^2) operations."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    data = p.ravel(order="F")[ok.ravel(order="F")]
    n = data.size
    if n:
        order = np.argsort(data, kind="stable")
        s = data[order]
        adj = s.copy()
        for i in range(1, n):                              # MATLAB's i = 1:n-1
            m = n + 1 - i
            cmin = np.min(m * s[i - 1:] / np.arange(1, m + 1))
            np.maximum(adj[i - 1:], cmin, out=adj[i - 1:])
            if i > 1:
                np.maximum(adj[:i - 1], np.minimum(cmin, m * s[:i - 1]), out=adj[:i - 1])
        res = np.empty(n)
        res[order] = np.minimum(adj, 1.0)
        flat = out.ravel(order="F")
        flat[ok.ravel(order="F")] = res
        out = flat.reshape(p.shape, order="F")
    return out


def test_hommel_equals_wrights_algorithm():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 60) ** 2
    p[5] = p[6] = p[7]
    fdr, fwe = F.multiple_tests_adjustment(p.reshape(6, 10, 1), nargout=2)
    np.testing.assert_allclose(fwe.ravel(), _hommel_reference(p), rtol=1e-15)
    np.testing.assert_allclose(fdr.ravel(), _bh_reference(p), rtol=1e-15)


def test_hommel_in_n_log_n_equals_the_quadratic_loop():
    """The O(n log n) Hommel adjustment against fweAdjust's loop, bit for bit, on random sets with
    ties, zeros, ones, tiny values and NaNs, and on patterns with exact ties among the Simes
    terms j*p/k; the Simes p values of the j largest against the direct minimum; and a whole
    volume, which the loop could not do (it was refused above 100,000 p values)."""
    rng = np.random.default_rng(41)
    cases = []
    for trial in range(300):
        n = int(rng.integers(1, 160))
        kind = trial % 5
        if kind == 0:
            p = rng.uniform(0, 1, n) ** rng.uniform(1, 6)
        elif kind == 1:
            p = np.round(rng.uniform(0, 1, n) ** 2, 2)                      # many ties
        elif kind == 2:
            p = rng.choice([0.0, 1e-300, 1e-5, 0.01, 0.02, 0.5, 1.0], n)
        elif kind == 3:
            p = np.concatenate((rng.uniform(0, 1e-6, n // 3), rng.uniform(0, 1, n - n // 3)))
        else:
            p = rng.choice([0.001, 0.01, 0.05, 0.2], n) * rng.integers(1, 5, n) / \
                rng.integers(1, 5, n)
        p = p.copy()
        p[rng.uniform(size=n) < 0.15] = np.nan
        cases.append(p.reshape(-1, 1, 1) if trial % 2 else p)
    for n in (10, 64, 101):
        for c in (0.05, 1.0, 0.1 / 3):
            cases.append(c * np.arange(1, n + 1) / n)                     # Simes-linear: ties
    cases += [np.zeros(5), np.ones(7), np.full(4, 0.3), np.array([0.2]), np.full(3, np.nan)]
    for p in cases:
        np.testing.assert_array_equal(F.hommel_adjust(p), _hommel_quadratic(p))
    for _ in range(50):
        s = np.sort(np.round(rng.uniform(0, 1, int(rng.integers(1, 80))) ** 3, 3))
        direct = [np.min((j * s[s.size - j:]) / np.arange(1, j + 1)) for j in range(1, s.size + 1)]
        np.testing.assert_array_equal(F.simes_of_largest(s), direct)
    vol = rng.uniform(0, 1, (60, 60, 50)) ** 2                              # 180,000 tests
    vol[:5, :5, :5] = rng.uniform(0, 1e-9, (5, 5, 5))
    vol[0, 0, :] = np.nan
    fdr, fwe = F.multiple_tests_adjustment(vol, nargout=2)
    ok = ~np.isnan(vol)
    assert np.array_equal(np.isnan(fwe), ~ok) and np.all(fwe[ok] >= vol[ok]) and \
        np.nanmax(fwe) <= 1
    order = np.argsort(vol[ok], kind="stable")
    assert np.all(np.diff(fwe[ok][order]) >= 0)                            # monotone in p
    m = int(ok.sum())                                                      # Bonferroni bounds it
    assert np.all(fwe[ok] <= np.minimum(m * vol[ok], 1.0)) and np.all(fwe[1:5, :5, :5] < 1e-3)


def test_masks():
    A = np.array([[0.1, 0.6], [np.nan, 0.9]])
    Bm = np.array([[1.0, 2.0], [3.0, 4.0]])
    lt = M.str2func("@(x)x<=.5")
    np.testing.assert_array_equal(F.mask_a_with_b(Bm, A, M.str2func("@(x)x>0.5")),
                                  [[np.nan, 2.0], [np.nan, 4.0]])
    np.testing.assert_array_equal(F.mask_b_with_a(A, Bm, lt, np.array(0.0)), [[1, 0], [0, 0]])
    np.testing.assert_array_equal(F.hard_threshold(Bm, M.str2func("@(x)x>2")),
                                  [[np.nan, np.nan], [3, 4]])
    a, b = F.mask_with_last(Bm, Bm * 10, A, M.str2func("@(x)x>0.5"), np.array(-1.0), nargout=2)
    np.testing.assert_array_equal(a, [[-1, 2], [-1, 4]])
    np.testing.assert_array_equal(b, [[-1, 20], [-1, 40]])
    with pytest.raises(M.MatlabExprError, match="NaN's cannot be converted"):
        F.mask_b_with_a(A, Bm, M.str2func("@(x)x"))                 # a NaN test result
    with pytest.raises(M.MatlabExprError, match="function handle"):
        F.mask_with_last(A, Bm, np.array(1.0))


def test_index_max_min_and_weighted_mean_std():
    x, y, z = np.array([4.0, 5, np.nan]), np.array([6.0, 4, np.nan]), np.array([5.0, 6, np.nan])
    idx, mx = F.index_max(x, y, z, nargout=2)
    np.testing.assert_array_equal(idx, [2, 3, np.nan])
    np.testing.assert_array_equal(mx, [6, 6, np.nan])
    np.testing.assert_array_equal(F.index_min(x, y, z), [1, 2, np.nan])
    np.testing.assert_array_equal(F.index_max(np.array([1.0]), np.array([1.0])), [1])   # first
    with pytest.raises(M.MatlabExprError, match="same size"):
        F.index_max(np.ones(2), np.ones(3))
    w1, w2, w3 = np.array([[1.0]]), np.array([[2.0]]), np.array([[-1.0]])
    avg, sd = F.weighted_mean_std(w1, w2, w3, nargout=2)                  # -1 counts as 0
    assert avg.item() == pytest.approx(5 / 3) and sd.item() == pytest.approx(np.sqrt(2 / 9))
    single = [np.random.default_rng(k).uniform(0, 1, (3, 4)) for k in range(3)]   # one slice
    avg2 = F.weighted_mean_std(*single)
    tot = sum(single)
    np.testing.assert_allclose(avg2, (single[0] + 2 * single[1] + 3 * single[2]) / tot, rtol=1e-15)
    with pytest.raises(M.MatlabExprError, match="meanEstimationBias"):
        F.weighted_mean_std(w1, w2, w3, nargout=4)


def _matlab_kernel(fwhm):
    """gaussianKernel(FWHM) of spatialSmooth.m, built as MATLAB builds it (meshgrid)."""
    f = np.atleast_1d(np.asarray(fwhm, dtype=float))
    w = np.ceil(f).astype(int)
    s = f / 2.35482
    if f.size == 1:
        w, s = np.repeat(w, 3), np.repeat(s, 3)
    kd = 2 * w + 1
    c = np.ceil(kd / 2)
    X, Y, Z = np.meshgrid(np.arange(1, kd[0] + 1), np.arange(1, kd[1] + 1), np.arange(1, kd[2] + 1))
    k = np.exp(-((X - c[0]) ** 2 / (2 * s[0] ** 2) + (Y - c[1]) ** 2 / (2 * s[1] ** 2)
                 + (Z - c[2]) ** 2 / (2 * s[2] ** 2)))
    return k / k.sum()


def _convn_same(a, k):
    """MATLAB convn(a, k, 'same') for odd kernel sizes (direct sum with zero padding)."""
    out = np.zeros(a.shape)
    cs = [(n - 1) // 2 for n in k.shape]
    pad = np.pad(a, [(c, c) for c in cs])
    for idx in np.ndindex(*k.shape):
        sl = tuple(slice(cs[d] * 2 - idx[d], cs[d] * 2 - idx[d] + a.shape[d]) for d in range(3))
        out += pad[sl] * k[idx]
    return out


def test_spatial_smooth_equals_nanconvn_with_matlabs_kernel():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, (7, 6, 5))
    a[1:3, 1:3, 0] = np.nan
    for fwhm, matlab in ((1.5, False), (2.0, False), ([1.0, 2.0, 3.0], True)):
        k = _matlab_kernel(fwhm)
        nan = np.isnan(a)
        ref = _convn_same(np.where(nan, 0, a), k) / _convn_same((~nan).astype(float), np.abs(k))
        ref[nan] = np.nan
        np.testing.assert_allclose(F.spatial_smooth(a, np.array(fwhm), matlab=matlab), ref,
                                   rtol=1e-13, atol=1e-15, equal_nan=True)
    # the fix: [x y z] smooths dimension 1 with x (MATLAB with y)
    k_fixed = _matlab_kernel([2.0, 1.0, 3.0])               # MATLAB's kernel for [2 1 3] ...
    nan = np.isnan(a)
    ref = _convn_same(np.where(nan, 0, a), k_fixed) / _convn_same((~nan).astype(float), k_fixed)
    ref[nan] = np.nan                                       # ... is the fixed kernel for [1 2 3]
    np.testing.assert_allclose(F.spatial_smooth(a, np.array([1.0, 2.0, 3.0])), ref, rtol=1e-13,
                               atol=1e-15, equal_nan=True)
    np.testing.assert_allclose(F.spatial_smooth(np.ones((4, 4, 3)), np.array(2.0)), 1.0, rtol=1e-15)
    assert F.spatial_smooth(a[:, :, 0], np.array(1.5)).shape == (7, 6)    # a single slice


def _bfs_components(mask):
    """6-connected components by breadth-first search, in MATLAB's column-major scan order."""
    m3 = mask.reshape(mask.shape + (1,) * (3 - mask.ndim))
    seen = np.zeros(m3.shape, bool)
    comps = []
    for lin in range(m3.size):
        idx = np.unravel_index(lin, m3.shape, order="F")
        if not m3[idx] or seen[idx]:
            continue
        seen[idx] = True
        queue, members = [idx], []
        while queue:
            cur = queue.pop()
            members.append(np.ravel_multi_index(cur, m3.shape, order="F"))
            for d in range(3):
                for s in (-1, 1):
                    nb = list(cur)
                    nb[d] += s
                    nb = tuple(nb)
                    if 0 <= nb[d] < m3.shape[d] and m3[nb] and not seen[nb]:
                        seen[nb] = True
                        queue.append(nb)
        comps.append(np.sort(np.array(members)))
    return comps


def test_label_components_match_breadth_first_search():
    rng = np.random.default_rng(6)
    for shape, frac in (((9, 8, 7), 0.45), ((20, 15), 0.55), ((6, 6, 6), 0.3)):
        mask = rng.uniform(size=shape) < frac
        got = F.label_components(mask)
        ref = _bfs_components(mask)
        assert len(got) == len(ref)
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(g, r)


def test_cluster_com_max():
    d = np.zeros((5, 5, 3))
    d[0:2, 0:2, 0] = [[2, 3], [4, 5]]                       # a 4-voxel cluster
    d[3, 0, 1] = 2                                          # 1 voxel
    d[4, 3:5, 2] = [9, 9]                                   # 2 voxels, tied maximum
    t = M.str2func("@(x)x>1")
    cl, com, mx = F.cluster_com_max(d, t, np.array(0.0), nargout=3)
    assert np.nansum(cl == 4) == 4 and cl[3, 0, 1] == 1 and cl[4, 4, 2] == 2
    assert com[1, 1, 0] == 4 and com[3, 0, 1] == 1                   # (23/14, 22/14, 1) rounded
    assert mx[1, 1, 0] == 5 and mx[4, 3, 2] == 9 and np.isnan(mx[4, 4, 2])   # the first maximum
    cl2 = F.cluster_com_max(d, t, np.array(2.0))                      # at least 2 voxels
    assert np.isnan(cl2[3, 0, 1]) and cl2[4, 4, 2] == 2
    cl3 = F.cluster_com_max(d, t, np.array(2.0), matlab=True)         # MATLAB: more than 2
    assert np.isnan(cl3[4, 4, 2]) and cl3[0, 0, 0] == 4


def _hotelling_reference(xs, ys):
    """Per voxel with numpy.linalg: complete pairs, T2 = N m' inv(S) m, P from F(2, N-2)."""
    X = np.stack([np.stack([x.ravel(order="F"), y.ravel(order="F")], axis=1)
                  for x, y in zip(xs, ys)], axis=1)
    P, N, T2 = (np.full(X.shape[0], np.nan) for _ in range(3))
    for v in range(X.shape[0]):
        data = X[v][~np.isnan(X[v]).any(axis=1)]
        N[v] = data.shape[0]
        if N[v] > 2:
            m = data.mean(axis=0)
            T2[v] = N[v] * m @ np.linalg.solve(np.cov(data.T), m)
            f = (N[v] - 2) / (2 * (N[v] - 1)) * T2[v]
            P[v] = S.fcdf(f, 2, N[v] - 2, "upper")
    return P, N, T2


def test_rm_hotelling_t2():
    rng = np.random.default_rng(8)
    shape = (4, 3, 2)
    xs = [0.3 + rng.normal(size=shape) for _ in range(5)]
    ys = [-0.2 + rng.normal(size=shape) for _ in range(5)]
    xs[0][0, 0, 0] = np.nan                                 # the variables' NaN masks differ
    ys[1][0, 0, 0] = np.nan
    xs[2][1, 0, 0] = ys[2][1, 0, 0] = np.nan
    xs[3][2, 0, 0] = xs[4][2, 0, 0] = ys[0][2, 0, 0] = np.nan   # N = 2: NaN
    args = [a for pair in zip(xs, ys) for a in pair]
    P, N, T2 = F.rm_hotelling_t2(*args, nargout=3)
    Pr, Nr, T2r = (r.reshape(shape, order="F") for r in _hotelling_reference(xs, ys))
    np.testing.assert_array_equal(N, Nr)
    np.testing.assert_allclose(T2, T2r, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(P, Pr, rtol=1e-12, equal_nan=True)
    assert np.isnan(P[2, 0, 0]) and N[2, 0, 0] == 2
    Pm, Nm, T2m = F.rm_hotelling_t2(*args, nargout=3, matlab=True)
    differs = np.zeros(shape, bool)
    differs[0, 0, 0] = True                                 # only where the NaN masks differ
    assert T2m[0, 0, 0] != T2[0, 0, 0]
    np.testing.assert_allclose(T2m[~differs], T2[~differs], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(Pm[~differs], P[~differs], rtol=1e-12, atol=2e-16, equal_nan=True)
    # 50 or more pairs: MATLAB's chi-square approximation, the port's exact F
    many = [rng.normal(0.2, 1, (2, 2, 1)) for _ in range(100)]
    P50 = F.rm_hotelling_t2(*many)
    P50m, _, T250 = F.rm_hotelling_t2(*many, nargout=3, matlab=True)
    np.testing.assert_allclose(P50m, np.exp(-T250 / 2), rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(P50, (1 + T250 / 49) ** (-24), rtol=1e-12)
    assert np.all(P50 > P50m)                               # the approximation is anticonservative
    with pytest.raises(M.MatlabExprError, match="multiple of the number of variables"):
        F.rm_hotelling_t2(*args[:7])
    with pytest.raises(M.MatlabExprError, match="greater than the number of variables"):
        F.rm_hotelling_t2(*args[:4])


def test_rm_hotelling_t2_collinear_pairs():
    """Collinear pairs (y = 3.1 x): the computed covariance is singular to rounding and T2 comes
    out negative at some voxels. P is then 1 -- the upper tail of F at F <= 0, and MATLAB's
    1 - fcdf / 1 - chi2cdf, which are 0 for a negative argument -- never above 1 or NaN (the
    closed forms gave exp(-T2/2) > 1, or NaN below T2 = -(N-1))."""
    rng = np.random.default_rng(1)
    for n_pairs in (3, 5, 60):                              # 60: MATLAB's chi-square branch
        xs = [rng.uniform(0.5, 2.0, (20, 30, 1)) for _ in range(n_pairs)]
        args = [a for x in xs for a in (x, 3.1 * x)]
        P, N, T2 = F.rm_hotelling_t2(*args, nargout=3)
        Pm = F.rm_hotelling_t2(*args, matlab=True)
        neg = T2 < 0
        assert neg.any(), n_pairs
        assert np.all(P[neg] == 1) and np.all(Pm[neg] == 1)
        assert np.nanmax(P) <= 1 and np.nanmax(Pm) <= 1
        assert np.array_equal(np.isnan(P), np.isnan(T2)) and np.array_equal(np.isnan(Pm),
                                                                             np.isnan(T2))


# ==============================================================================================
# the command, on a small synthetic session
# ==============================================================================================
DIMS = (4, 5, 3)


@pytest.fixture
def ses(tmp_path):
    rng = np.random.default_rng(0)
    v = make_session(str(tmp_path / "s"), [rng.normal(100, 5, DIMS + (8,)).astype(np.float32)
                                           for _ in range(2)])
    data = {"co": [rng.uniform(0, 0.9, DIMS) for _ in range(2)],
            "amp": [rng.uniform(0, 10, DIMS) for _ in range(2)],
            "ph": [rng.uniform(0, 2 * np.pi, DIMS) for _ in range(2)]}
    data["amp"][1][0, 0, 0] = np.nan
    clips = {"co": [0.3, 1.0], "amp": [2.0, 8.0], "ph": [0.0, 2 * np.pi]}
    alpha = {"co": None, "amp": "co", "ph": "co"}
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([clips[n]]),
        clip=np.array([clips[n]]), data=to_cell(data[n]), alphaOverlay=alpha[n]))[1]
        for n in ("co", "amp", "ph")])
    an = isanalysis(MatStruct(name="test", groupName="Raw", type="dummy", overlays=ovs,
                              curOverlay=1.0, params=MatStruct(), clipAcrossOverlays=0.0))[1]
    view_set(v, "newAnalysis", an)
    return v, data


def _params(v, **changes):
    _, p = C.combine_transform_overlays(v, None, just_get_params=True, default_params=True)
    for k, x in changes.items():
        p[k] = x
    return p


def _new(v, n_before=3):
    return [view_get(v, "overlay", k) for k in range(n_before + 1,
                                                     view_get(v, "numberofOverlays") + 1)]


def test_default_params_and_matlab_call_forms(ses):
    v, _ = ses
    v2, p = C.combine_transform_overlays(v, None, "justGetParams=1", "defaultParams=1",
                                         "overlayList=[1 2]")
    assert v2 is v and list(p.keys())[:15] == list(C.PARAM_FIELDS)
    assert list(p.keys())[-2:] == ["paramInfo", "overlayList"]
    assert p.combineFunction == "PtoZ" and p.inputOutputType == "3D Array"
    assert p.combinationMode == "Apply function to all overlays" and p.nOutputOverlays == 1
    assert p.baseSpace == 0 and p.exportToNewGroup == 0 and p.baseSpaceInterp is None
    np.testing.assert_array_equal(p.overlayList, [[1, 2]])
    names = [e[0] for e in p.paramInfo]
    assert names == list(C.PARAM_FIELDS)
    help_entry = p.paramInfo[-1]
    assert any(isinstance(x, MatOpaque) for x in help_entry)          # the callback: a handle
    assert view_get(v, "numberofOverlays") == 3                        # nothing installed
    _, p1 = C.combine_transform_overlays(v, None, just_get_params=True, default_params=True)
    assert p1.overlayList == 1.0                                       # the current overlay


def test_dialog_entries_list_and_help_button(ses, monkeypatch):
    v, _ = ses
    seen = {}

    def dialog(title, info, defaults=None, **kw):
        seen["title"], seen["info"] = title, info
        return None
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert C.combine_transform_overlays_command(v) is None              # cancelled
    assert seen["title"] == "Overlay Combination parameters"
    info = {e[0]: e for e in seen["info"]}
    assert info["combineFunction"][1][:3] == ["User Defined", "PtoZ", "clusterComMax"]
    assert info["combineFunction"][1][1:] == sorted(info["combineFunction"][1][1:])
    assert info["inputOutputType"][1] == C.INPUT_OUTPUT_TYPES
    assert "contingent=baseSpaceAvailable" in info["baseSpace"]        # disabled: not ported
    texts = []
    monkeypatch.setattr(mlr.ui, "text_window", lambda text, title=None: texts.append((title, text)))
    help_fn = info["printHelp"][4]
    help_fn({"combineFunction": "coherenceToP"})
    assert texts[-1][0] == "Help: coherenceToP" and "F(2, n-3)" in texts[-1][1]
    help_fn({"combineFunction": "max"})
    assert texts[-1][1].startswith("max: MATLAB's max(A)")


def test_headless_dialog_gives_up_instead_of_looping(ses, headless_ui):
    """Without a GUI the dialog answers its defaults ('User Defined' with no function): MATLAB's
    warning, asked once more, the same answer and the same warning: cancelled (MATLAB's loop
    would ask forever)."""
    v, _ = ses
    assert C.combine_transform_overlays_command(v) is None
    msg = "(combineTransformOverlays) Please choose a combination/transformation function."
    assert headless_ui.warnings == [msg, msg]
    assert len(headless_ui.calls_to("params_dialog")) == 2


def test_dialog_flow_installs_overlays(ses, monkeypatch, headless_ui):
    v, data = ses
    answers = {"combineFunction": "User Defined", "customCombineFunction": "@(x,y)x-y",
               "inputOutputType": "3D Array", "combinationMode": C.COMBINATION_MODES[0],
               "nOutputOverlays": 1.0, "additionalArrayArgs": "", "additionalArgs": "",
               "passView": 0, "clip": 0, "alphaClip": 0, "baseSpaceAvailable": 0, "baseSpace": 0,
               "baseSpaceInterp": "Same as display", "exportToNewGroup": 0, "outputName": "",
               "printHelp": 0}
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: dict(answers))
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k:
                        [2, 1] if title == "Choose overlays" else None)
    names = C.combine_transform_overlays_command(v)
    assert names == ["@(x,y)x-y(amp,co)"]
    o = view_get(v, "overlay", 4)
    for s in range(2):
        np.testing.assert_array_equal(as_list(o.data)[s], data["amp"][s] - data["co"][s])
    assert o.params.combineFunction == "@(x,y)x-y" and o.params.customCombineFunction == "@(x,y)x-y"
    assert o.params.baseSpaceInterp is None                  # disabled: empty, as mrParamsGet
    np.testing.assert_array_equal(o.params.overlayList, [[2, 1]])
    assert o.type == "combination" and o.function == "combineTransformOverlays"
    assert o.interrogator == "" and view_get(v, "curOverlay") == 4
    finite = np.concatenate([(data["amp"][s] - data["co"][s]).ravel() for s in range(2)])
    finite = finite[np.isfinite(finite)]
    np.testing.assert_array_equal(o.clip, [[finite.min(), finite.max()]])
    np.testing.assert_array_equal(o.range, o.clip)
    assert headless_ui.calls_to("refresh_display")


def _as_coranal(v, data, ncycles):
    """The ses fixture's overlays installed as a corAnal (params as corAnal stores them)."""
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([[0.0, 1.0]]),
        clip=np.array([[0.0, 1.0]]), data=to_cell(data[n])))[1] for n in ("co", "amp", "ph")])
    an = isanalysis(MatStruct(
        name="corAnal", groupName="Raw", type="corAnal", overlays=ovs, curOverlay=1.0,
        params=MatStruct(groupName="Raw", recompute=np.array([[1.0, 1.0]]),
                         ncycles=np.array([ncycles], dtype=float),
                         detrend=np.array([["Highpass", "Highpass"]], dtype=object),
                         spatialnorm=np.array([["Divide by mean"] * 2], dtype=object)),
        clipAcrossOverlays=0.0))[1]
    view_set(v, "newAnalysis", an)


def test_dialog_proposes_the_effective_n_for_coherence_to_p(ses, monkeypatch, headless_ui):
    """On a corAnal, coherenceToP chosen with additionalArgs left empty (MATLAB: an error, n is
    required): the dialog reopens once with the effective number of frames filled in, saying so
    (also in additionalArgs' help and in coherenceToP's help); the overlay is computed with it
    and the params store it, for MATLAB too. Not when the scans' settings differ."""
    v, data = ses
    _as_coranal(v, data, [2, 2])                            # 2 cycles, Highpass
    nf = int(view_get(v, "nFrames", 1))
    n_eff = F.coranal_effective_n(nf, 2, "Highpass")
    text = f"{n_eff:.1f}"
    original = mlr.ui.params_dialog
    seen = []

    def dialog(title, info, defaults=None, **kw):
        seen.append({e[0]: e for e in info})
        if len(seen) == 1:
            return dict(original(title, info, defaults), combineFunction="coherenceToP")
        return original(title, info, defaults)              # OK with what the dialog shows
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    names = C.combine_transform_overlays_command(v)
    assert len(seen) == 2 and seen[1]["additionalArgs"][1] == text
    assert seen[1]["combineFunction"][1][0] == "coherenceToP"
    assert f"n = {text}" in seen[0]["additionalArgs"][2] and f"{nf} frames, 2 cycles" in \
        seen[0]["additionalArgs"][2]
    assert headless_ui.warnings[-1].startswith("(combineTransformOverlays) coherenceToP needs n")
    assert text in headless_ui.warnings[-1]
    assert names == [f"coherenceToP(co,{text})"]
    o = view_get(v, "overlay", 4)
    assert o.params.additionalArgs == text and o.params.mrpytoolsStatistics == "corrected"
    np.testing.assert_allclose(as_list(o.data)[1], (1 - data["co"][1] ** 2) ** ((float(text) - 3)
                                                                                 / 2), rtol=1e-13)
    texts = []
    monkeypatch.setattr(mlr.ui, "text_window", lambda t, title=None: texts.append(t))
    seen[0]["printHelp"][4]({"combineFunction": "coherenceToP"})
    assert texts[-1].endswith(f"For the current analysis: n = {text} ({nf} frames, 2 cycles, "
                              "Highpass detrending), the effective number of frames of this "
                              "corAnal's coherence.")
    # scans analysed with different cycles: no single n -- explained, not proposed
    _as_coranal(v, data, [2, 3])
    n_texts, note = C._coherence_n_suggestion(v)
    assert n_texts is None and "scan 1: " in note and "scan 2: " in note


def test_recursive_anonymous_function_is_refused_and_reasked(ses, monkeypatch, headless_ui):
    v, _ = ses
    answers = [{"combineFunction": "User Defined", "customCombineFunction": "@(x,y)x+y",
                "combinationMode": C.COMBINATION_MODES[2]}, None]
    base = C._defaults_like_mrparamsdefault(C._params_info(
        ["User Defined"], C.INPUT_OUTPUT_TYPES, C.COMBINATION_MODES, C.BASE_SPACE_INTERP,
        {"customCombineFunction": "", "nOutputOverlays": 1.0, "additionalArrayArgs": "",
         "additionalArgs": "", "clip": 0, "alphaClip": 0, "passView": 0, "baseSpace": 0,
         "exportToNewGroup": 0, "outputName": ""}))[0]

    def dialog(*a, **k):
        ans = answers.pop(0)
        return None if ans is None else dict(base, **ans)
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert C.combine_transform_overlays_command(v) is None
    assert headless_ui.warnings == ["(combineTransformOverlays) Anonymous functions cannot be "
                                    "applied recursively."]


def test_names_modes_and_types(ses):
    v, d = ses
    C.combine_transform_overlays(v, _params(v, combineFunction="max",
                                            combinationMode=C.COMBINATION_MODES[2],
                                            overlayList=[1, 2, 3]))
    o = _new(v)[0]
    assert o.name == "max(co,amp,ph)"
    np.testing.assert_array_equal(as_list(o.data)[0],
                                  np.fmax(d["ph"][0], np.fmax(d["amp"][0], d["co"][0])))
    C.combine_transform_overlays(v, _params(v, combineFunction="PtoZ",
                                            combinationMode=C.COMBINATION_MODES[1],
                                            overlayList=[1, 2]))
    assert [o.name for o in _new(v, 4)] == ["PtoZ(co)", "PtoZ(amp)"]
    C.combine_transform_overlays(v, _params(v, combineFunction="indexMax", nOutputOverlays=2.0,
                                            outputName="best", overlayList=[1, 3]))
    a, b = _new(v, 6)
    assert (a.name, b.name) == ("Ouput 1 - best(co,ph)", "Ouput 2 - best(co,ph)")
    np.testing.assert_array_equal(as_list(b.data)[1], np.fmax(d["co"][1], d["ph"][1]))
    C.combine_transform_overlays(v, _params(v, combineFunction="mean", inputOutputType="4D Array",
                                            additionalArgs="4", overlayList=[1, 2]))
    o = _new(v, 8)[0]
    assert o.name == "mean(co,amp,4)"
    np.testing.assert_allclose(as_list(o.data)[1], (d["co"][1] + d["amp"][1]) / 2, rtol=1e-15)
    C.combine_transform_overlays(v, _params(v, combineFunction="maskAwithB",
                                            additionalArgs="@(x)x > 0.5, 0", overlayList=[3, 1]))
    o = _new(v, 9)[0]
    assert o.name == "maskAwithB(ph,co,@(x)x>0.5,0)"
    np.testing.assert_array_equal(as_list(o.data)[0], np.where(d["co"][0] > 0.5, d["ph"][0], 0))
    C.combine_transform_overlays(v, _params(v, combineFunction="plus", overlayList=[1, 2],
                                            combinationMode=C.COMBINATION_MODES[2],
                                            additionalArrayArgs="1"))
    o = _new(v, 10)[0]
    assert o.name == "plus(co,amp,1)"
    np.testing.assert_allclose(as_list(o.data)[0], d["amp"][0] + d["co"][0] + 1, rtol=1e-15)


def test_scalar_mode_vectorized_equals_cellfun(ses):
    """Scalar mode calls an element-wise function once on whole arrays; a function that is not
    element-wise is called voxel by voxel -- the same numbers."""
    v, d = ses
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x*2+1",
                                            inputOutputType="Scalar", overlayList=[2]))
    fast = as_list(_new(v)[0].data)
    calls = []

    def slow(x):
        calls.append(1)
        return x * 2 + 1
    F.register_combine_function("slowDouble", slow)
    C.combine_transform_overlays(v, _params(v, combineFunction="slowDouble",
                                            inputOutputType="Scalar", overlayList=[2]))
    loop = as_list(_new(v, 4)[0].data)
    assert len(calls) == 2 * int(np.prod(DIMS))
    for s in range(2):
        np.testing.assert_array_equal(fast[s], loop[s])
    np.testing.assert_array_equal(fast[1], d["amp"][1] * 2 + 1)
    # numeric additionalArrayArgs with Scalar, non-numeric with 3D Array (forced to Scalar)
    _, p = C.combine_transform_overlays(v, _params(v, combineFunction="maskBwithA",
                                                   additionalArrayArgs="1",
                                                   additionalArgs="@(x)x>0.5",
                                                   overlayList=[1]))
    assert p.inputOutputType == "3D Array"


def test_scalar_mode_with_non_scalar_arguments_goes_voxel_by_voxel(ses, headless_ui):
    """A vector among the other arguments: cellfun's per-voxel calls return vectors and fail
    ('Non-scalar in Uniform output'), so nothing is installed -- the whole-array call would have
    broadcast it along dimension 2 (5 = the overlays' second size) and installed the result.
    max(x,[]) reduces each voxel (itself) per voxel, where on the whole array it reduced
    dimension 1."""
    v, d = ses
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x,y)x+y",
                                            inputOutputType="Scalar",
                                            additionalArgs="[1 2 3 4 5]", overlayList=[2]))
    assert view_get(v, "numberofOverlays") == 3
    assert "Non-scalar in Uniform output" in headless_ui.warnings[-1]
    C.combine_transform_overlays(v, _params(v, combineFunction="max", inputOutputType="Scalar",
                                            additionalArgs="[]", overlayList=[2]))
    o = _new(v)[0]
    assert o.name == "max(amp,[])"
    for s in range(2):
        np.testing.assert_array_equal(as_list(o.data)[s], d["amp"][s])
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x,y)x+y",
                                            inputOutputType="Scalar", additionalArgs="2",
                                            overlayList=[2]))     # a scalar: whole arrays
    np.testing.assert_array_equal(as_list(_new(v, 4)[0].data)[1], d["amp"][1] + 2)


def test_overlays_record_the_statistics_variant(ses, tmp_path):
    """Overlays made by a function whose arithmetic the port fixes record which arithmetic made
    them (params.mrpytoolsStatistics, which MATLAB ignores) -- also inside an anonymous function;
    others do not, and a record carried in with the params of an older overlay is dropped. Saved
    and loaded with the analysis."""
    from mrpytools.io import matfile
    v, _ = ses
    _, params = C.combine_transform_overlays(v, _params(v, combineFunction="coherenceToP",
                                                        additionalArgs="8", overlayList=[1]))
    assert _new(v)[0].params.mrpytoolsStatistics == "corrected"
    assert F.STATISTICS_FIELD not in params                 # a record of the overlay only
    C.combine_transform_overlays(v, _params(v, combineFunction="PtoZ", outputName="zm",
                                            overlayList=[1]), matlab=True)
    assert _new(v, 4)[0].params.mrpytoolsStatistics == "matlab"
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)PtoZ(x)+0",
                                            overlayList=[1]))
    assert _new(v, 5)[0].params.mrpytoolsStatistics == "corrected"
    old = _params(v, combineFunction="@(x)x*2", overlayList=[1])
    old["mrpytoolsStatistics"] = "corrected"
    C.combine_transform_overlays(v, old)
    assert "mrpytoolsStatistics" not in _new(v, 6)[0].params
    path = str(tmp_path / "test.mat")
    matfile.savemat(path, {"test": view_get(v, "analysis")})
    back = as_list(matfile.loadmat(path)["test"].overlays)
    assert back[3].params.mrpytoolsStatistics == "corrected"
    assert back[4].params.mrpytoolsStatistics == "matlab"


def test_single_precision_clip_comes_from_the_stored_values(ses):
    """With defaultPrecision 'single' viewSet newOverlay stores float32: clip and range are the
    float32 extremes, so that the maximum (0.1 rounds up in float32) and the minimum (0.03
    rounds down) pass the clip test (d >= clip(1) & d <= clip(2)) instead of being masked."""
    v, _ = ses
    prefs.set_pref("defaultPrecision", "single")

    def known(x):
        out = np.full(np.shape(x), 0.05)
        out[0, 0, 0], out[1, 1, 1] = 0.03, 0.1
        return out
    F.register_combine_function("knownValues", known)
    C.combine_transform_overlays(v, _params(v, combineFunction="knownValues", overlayList=[1]))
    o = _new(v)[0]
    data = as_list(o.data)[0]
    assert data.dtype == np.float32
    np.testing.assert_array_equal(o.clip, [[float(np.float32(0.03)), float(np.float32(0.1))]])
    np.testing.assert_array_equal(o.range, o.clip)
    mask = C.mask_overlay_volume(v, [4], [1])[0][..., 0]
    assert mask[0, 0, 0] and mask[1, 1, 1] and mask.all()


def _by_name(v, name):
    num = view_get(v, "overlayNum", name)
    assert num is not None, name
    return view_get(v, "overlay", int(np.ravel(num)[0]))


def test_clip_alpha_clip_and_clip_across_overlays(ses):
    """clip masks with the overlay's own clip range, alphaClip with its alpha overlay's (an
    overlay without one is not masked), and clipAcrossOverlays with every overlay's. A new overlay
    with the name of an existing one replaces it (viewSet newOverlay), as in MATLAB."""
    v, d = ses
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x", clip=1.0,
                                            overlayList=[2]))
    amp = as_list(_by_name(v, "@(x)x(amp)").data)[0]
    inside = (d["amp"][0] >= 2) & (d["amp"][0] <= 8)
    np.testing.assert_array_equal(amp, np.where(inside, d["amp"][0], np.nan))
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x", alphaClip=1.0,
                                            combinationMode=C.COMBINATION_MODES[1],
                                            overlayList=[2, 1]))
    assert view_get(v, "overlayNames") == ["co", "amp", "ph", "@(x)x(amp)", "@(x)x(co)"]
    amp_a = as_list(_by_name(v, "@(x)x(amp)").data)[1]
    co_ok = (d["co"][1] >= 0.3) & (d["co"][1] <= 1)                 # amp's alpha is co
    np.testing.assert_array_equal(amp_a, np.where(co_ok, d["amp"][1], np.nan))
    np.testing.assert_array_equal(as_list(_by_name(v, "@(x)x(co)").data)[1], d["co"][1])
    view_set(v, "clipAcrossOverlays", 1.0)
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x", clip=1.0,
                                            overlayList=[3]))
    ph = as_list(_by_name(v, "@(x)x(ph)").data)[0]
    every = (d["co"][0] >= 0.3) & (d["co"][0] <= 1) & inside        # all overlays' clips
    np.testing.assert_array_equal(ph, np.where(every, d["ph"][0], np.nan))


def test_errors_and_size_mismatch_are_warnings(ses, headless_ui):
    v, _ = ses
    _, p = C.combine_transform_overlays(v, _params(v, combineFunction="noSuchFunction"))
    assert p is not None and view_get(v, "numberofOverlays") == 3
    assert headless_ui.warnings[-1].startswith("There was an error evaluating function "
                                               "noSuchFunction:")
    C.combine_transform_overlays(v, _params(v, combineFunction="coherenceToP"))   # no n
    assert "usage: P = coherenceToP(C,n)" in headless_ui.warnings[-1]
    C.combine_transform_overlays(v, _params(v, combineFunction="mean", overlayList=[1]))
    assert any("Dimensions of result are not compatible with overlay ([1  5  3] vs [4  5  3])"
               in w for w in headless_ui.warnings)
    assert view_get(v, "numberofOverlays") == 3                       # rejected by newOverlay
    C.combine_transform_overlays(v, _params(v, combineFunction="sqrt", overlayList=[1],
                                            additionalArgs=""), )
    assert view_get(v, "numberofOverlays") == 4
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)sqrt(x-1)", overlayList=[1]))
    assert "complex result" in headless_ui.warnings[-1]
    C.combine_transform_overlays(v, _params(v, combineFunction="maskAwithB",
                                            additionalArgs="@(x)max(x,0)", overlayList=[1, 2]))
    assert headless_ui.warnings[-1].startswith("(parseArguments) could not read argument")
    assert view_get(v, "numberofOverlays") == 4
    with pytest.raises(NotImplementedError, match="baseSpace"):
        C.combine_transform_overlays(v, _params(v, baseSpace=1.0))


def test_n_output_overlays_zero_and_pass_view(ses):
    v, _ = ses
    seen = []

    def needs_view(x, view):
        seen.append(view)
        return x + 1
    F.register_combine_function("needsView", needs_view)
    C.combine_transform_overlays(v, _params(v, combineFunction="needsView", nOutputOverlays=0.0,
                                            passView=1.0))
    assert view_get(v, "numberofOverlays") == 3 and seen == [v, v]
    C.combine_transform_overlays(v, _params(v, combineFunction="needsView", passView=1.0))
    assert view_get(v, "overlayNames")[-1] == "needsView(co)"


def test_structure_mode_keeps_the_returned_data(ses):
    """'Structure' passes the overlay structs (Python functions only); MATLAB's copyFields then
    overwrites the returned data with [] and installs nothing -- the port keeps it."""
    v, d = ses

    def halve(o):
        out = o.copy(deep=False)
        out["data"] = [None if x is None else x / 2 for x in as_list(o.data)]
        out["colormap"] = np.zeros((4, 3))
        return out
    F.register_combine_function("halveOverlay", halve)
    C.combine_transform_overlays(v, _params(v, combineFunction="halveOverlay",
                                            inputOutputType="Structure", overlayList=[2]))
    o = _new(v)[0]
    assert o.name == "halveOverlay(amp)" and o.type == "combination"
    np.testing.assert_array_equal(as_list(o.data)[1], d["amp"][1] / 2)
    assert o.colormap.shape == (4, 3)


def test_preference_folders_add_functions(ses, tmp_path, headless_ui):
    v, d = ses
    folder = tmp_path / "myCombine"
    folder.mkdir()
    (folder / "plusTen.py").write_text("def plusTen(x):\n    '''x + 10'''\n    return x + 10\n")
    (folder / "matlabOnly.m").write_text("function y = matlabOnly(x)\ny = x;\n")
    prefs.set_pref("overlayCombineTransformPaths", str(folder))
    names = F.combine_function_names()
    assert "plusTen" in names and "matlabOnly" in names
    assert F.combine_function_help("plusTen") == "x + 10"
    C.combine_transform_overlays(v, _params(v, combineFunction="plusTen", overlayList=[1]))
    np.testing.assert_array_equal(as_list(_new(v)[0].data)[0], d["co"][0] + 10)
    C.combine_transform_overlays(v, _params(v, combineFunction="matlabOnly", overlayList=[1]))
    assert "MATLAB code cannot run in mrPyTools" in headless_ui.warnings[-1]


def test_menu_entry_and_registry():
    from mrpytools.plugins.registry import check_registry, menu_entry
    e = menu_entry("transformOverlaysMenuItem")
    assert e.run == "mrpytools.edit.combine:combine_transform_overlays_command"
    assert e.menu == "/Overlays" and e.label == "Combine/Transform Overlays"
    assert e.done_text(["a(co)", "b(co)"]) == "Installed 2 overlays: a(co), b(co)"
    assert e.done_text(None) is None
    assert check_registry() == []


def test_analysis_with_combined_overlays_saves_and_loads(ses, tmp_path):
    from mrpytools.io import matfile
    v, _ = ses
    C.combine_transform_overlays(v, _params(v, combineFunction="coherenceToP",
                                            additionalArgs="160", overlayList=[1]))
    a = view_get(v, "analysis")
    path = str(tmp_path / "test.mat")
    matfile.savemat(path, {"test": a})
    back = matfile.loadmat(path)["test"]
    o = as_list(back.overlays)[3]
    assert o.name == "coherenceToP(co,160)" and o.params.combineFunction == "coherenceToP"
    assert o.params.additionalArgs == "160" and o.params.inputOutputType == "3D Array"
    np.testing.assert_allclose(as_list(o.data)[0], as_list(as_list(a.overlays)[3].data)[0])


# ==============================================================================================
# the example session's corAnal (read-only)
# ==============================================================================================
@pytest.fixture
def coranal_view(session_dir):
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view
    from mrpytools.io.session import load_analysis_file
    open_session(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "newAnalysis", load_analysis_file(
        os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")))
    yield v
    close_session()


@pytest.mark.session
def test_example_session_coranal(coranal_view):
    """The Averages corAnal (160 frames, 10 cycles, Highpass): coherence to p with the effective
    number of frames the dialog proposes (150.6), amplitude masked by coherence, the best of
    co/ph, and clip masks with the analysis' clipAcrossOverlays (1), each against numpy."""
    v = coranal_view
    co = np.asarray(as_list(view_get(v, "overlay", 1).data)[0], dtype=float)
    amp = np.asarray(as_list(view_get(v, "overlay", 2).data)[0], dtype=float)
    ph = np.asarray(as_list(view_get(v, "overlay", 3).data)[0], dtype=float)
    nframes = int(view_get(v, "nFrames", 1))
    assert nframes == 160
    n_text, note = C._coherence_n_suggestion(v)
    assert n_text == "150.6" and "160 frames, 10 cycles, Highpass detrending" in note
    C.combine_transform_overlays(v, _params(v, combineFunction="coherenceToP",
                                            additionalArgs=n_text, overlayList=[1]))
    p = as_list(_new(v)[0].data)[0]
    np.testing.assert_allclose(p, (1 - co ** 2) ** (147.6 / 2), rtol=1e-12)
    threshold = np.sqrt(1 - 0.05 ** (2 / 147.6))                     # p = 0.05 at C = 0.1994
    assert float(np.mean(p < 0.05)) == pytest.approx(float(np.mean(co > threshold)), abs=1e-5)
    C.combine_transform_overlays(v, _params(v, combineFunction="maskAwithB", overlayList=[2, 1],
                                            additionalArgs="@(x)x>0.3"))
    np.testing.assert_array_equal(as_list(_new(v, 4)[0].data)[0], np.where(co > 0.3, amp, np.nan))
    C.combine_transform_overlays(v, _params(v, combineFunction="indexMax", nOutputOverlays=2.0,
                                            overlayList=[1, 3]))
    idx, mx = (as_list(o.data)[0] for o in _new(v, 5))
    np.testing.assert_array_equal(mx, np.fmax(co, ph))
    np.testing.assert_array_equal(idx, np.where(ph > co, 2.0, 1.0))  # ties and NaN ph: co's
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x", clip=1.0, overlayList=[3]))
    masked = as_list(_new(v, 7)[0].data)[0]
    clips = [np.ravel(view_get(v, "overlayClip", k)) for k in (1, 2, 3)]
    ok = np.ones(co.shape, bool)
    for arr, c in zip((co, amp, ph), clips):
        with np.errstate(invalid="ignore"):
            ok &= ((arr >= c[0]) & (arr <= c[1])) | np.isnan(arr)
    np.testing.assert_array_equal(masked, np.where(ok, ph, np.nan))


def test_the_package_re_exports_lazily():
    """combine/__init__.py's names (combine.register_combine_function -- docs/differences/menus.md
    --, combine.evaluate, ...) are the modules' own objects, imported when first asked for (a
    module __getattr__: core's str2num and getArgs import builtins / mexpr without loading
    functions.py -- tests/test_layering.py checks that in a fresh process); a name it does not
    re-export is an AttributeError; ``from mrpytools.combine import *`` gives __all__."""
    import mrpytools.combine as C
    assert C.register_combine_function is F.register_combine_function
    assert C.COMBINE_FUNCTIONS is F.COMBINE_FUNCTIONS and C.evaluate is M.evaluate
    assert C.MatlabExprError is M.MatlabExprError and C.parse_arguments is M.parse_arguments
    assert set(C.__all__) <= set(dir(C))
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        C.nothing
    scope = {}
    exec("from mrpytools.combine import *", scope)
    assert {k for k in scope if not k.startswith("__")} == set(C.__all__)
