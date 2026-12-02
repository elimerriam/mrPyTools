"""Tests of analysis/prf/optim.py: fminsearchbnd (a transcription of John D'Errico's
fminsearchbnd.m on top of mlab.fminsearch) and the lsqnonlin port (MATLAB's default
trust-region-reflective algorithm, which pRFFit's 'levenberg-marquardt' runs). MATLAB's own
results on the same problems: tests/test_prf_fit_reference.py (validation/prffit_check.m A)."""

import math

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.analysis.prf import optim as O


def rosen(x):
    x = np.ravel(x, order="F")
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


def quiet(_):
    pass


# ----------------------------------------------------------------------------------------------
# fminsearchbnd
# ----------------------------------------------------------------------------------------------
def test_fminsearchbnd_unbounded_is_fminsearch():
    a = O.fminsearchbnd(rosen, [-1.2, 1], None, None, None, disp=quiet)
    b = mlab.fminsearch(rosen, np.array([-1.2, 1.0]), None, disp=quiet)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1] and a[2] == b[2]
    assert (a[3]["iterations"], a[3]["funcCount"]) == (b[3]["iterations"], b[3]["funcCount"])


def test_fminsearchbnd_transformation_transcription():
    """The surrogate start and the back-transformation, statement by statement."""
    LB = np.array([0.0, -np.inf, -1.0, 2.0, -np.inf])
    UB = np.array([np.inf, 3.0, 1.0, 2.0, np.inf])
    x0 = np.array([0.25, 1.0, 0.3, 2.0, -4.0])
    seen = []

    def fun(x):
        seen.append(np.array(x, dtype=float))
        return float(np.sum(np.asarray(x) ** 2))

    O.fminsearchbnd(fun, x0, LB, UB, {"MaxFunEvals": 1}, disp=quiet)
    # the first evaluation is at x0 itself (classes 1, 2, 3, 4 fixed, 0)
    want_u = [math.sqrt(0.25 - 0.0), math.sqrt(3.0 - 1.0),
              2 * math.pi + math.asin(2 * (0.3 - (-1.0)) / (1.0 - (-1.0)) - 1), -4.0]
    back = [0.0 + want_u[0] ** 2, 3.0 - want_u[1] ** 2,
            max(-1.0, min(1.0, (math.sin(want_u[2]) + 1) / 2 * 2.0 + -1.0)), 2.0, -4.0]
    np.testing.assert_allclose(seen[0], back, rtol=0, atol=1e-15)
    assert seen[0].shape == (5,)


def test_fminsearchbnd_bounds_and_classes():
    x, fval, flag, out = O.fminsearchbnd(rosen, [3, 3], [2, 2], None, None, disp=quiet)
    np.testing.assert_allclose(x, [2, 4], atol=1e-4)
    assert flag == 1 and x.shape == (2,)
    x, *_ = O.fminsearchbnd(rosen, [-1.2, 1], [-2, -2], [0.5, 2], None, disp=quiet)
    assert np.all(x >= [-2, -2]) and np.all(x <= [0.5, 2])
    assert x[0] == pytest.approx(0.5, abs=1e-4)
    x, *_ = O.fminsearchbnd(rosen, np.array([[-1.2, 1]]), None, [0.5, 0.5], None, disp=quiet)
    assert x.shape == (1, 2) and np.all(x <= 0.5)
    # a fixed variable (equal bounds) is dropped
    q = lambda x: float(np.sum((np.ravel(x) - [3, -2, 0.5]) ** 2))  # noqa: E731
    x, fval, flag, out = O.fminsearchbnd(q, [0, 1, 0], [-1, 1, -1], [1, 1, 1], None, disp=quiet)
    assert x[1] == 1 and x[0] == pytest.approx(1, abs=1e-4) and x[2] == pytest.approx(0.5, abs=1e-3)
    # all fixed: no fminsearch at all
    x, fval, flag, out = O.fminsearchbnd(q, [0, 1, 0], [0, 1, 0], [0, 1, 0], None, disp=quiet)
    assert flag == 0 and out["funcCount"] == 1 and out["iterations"] == 0
    assert out["message"] == "All variables were held fixed by the applied bounds"
    # an infeasible start goes to the bound
    seen = []
    O.fminsearchbnd(lambda x: seen.append(np.array(x)) or 0.0, [5, -5, 5], [-1, -1, -1],
                    [1, 1, 1], {"MaxFunEvals": 1}, disp=quiet)
    np.testing.assert_allclose(seen[0], [1, -1, 1], atol=1e-15)
    with pytest.raises(ValueError):
        O.fminsearchbnd(q, [0, 0, 0], [0, 0], None)


def test_fminsearchbnd_extra_arguments():
    f = lambda x, a, b: float((x[0] - a) ** 2 + (x[1] - b) ** 2)  # noqa: E731
    x, *_ = O.fminsearchbnd(f, [0, 0], [-5, -5], [5, 5], None, 1.5, -2.5, disp=quiet)
    # (TolX applies to the transformed variables: dx/du = 5*cos(u) here)
    np.testing.assert_allclose(x, [1.5, -2.5], atol=1e-3)


# ----------------------------------------------------------------------------------------------
# lsqnonlin (trust-region-reflective)
# ----------------------------------------------------------------------------------------------
T = np.linspace(0, 5, 40)
YEXP = 3 * np.exp(-0.7 * T) + 0.5 + 0.01 * np.sin(7 * T)


def fexp(p):
    p = np.ravel(p)
    return p[0] * np.exp(-p[1] * T) + p[2] - YEXP


def test_lsqnonlin_linear_least_squares():
    A = np.column_stack([np.ones(20), np.arange(20.0), np.arange(20.0) ** 2 / 10])
    b = np.cos(np.arange(20.0))
    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(lambda p: A @ np.ravel(p) - b, [0, 0, 0],
                                                     None, None, {"Display": "off"})
    want = np.linalg.lstsq(A, b, rcond=None)[0]
    np.testing.assert_allclose(x, want, rtol=1e-6, atol=1e-8)
    assert resnorm == pytest.approx(float(np.sum((A @ want - b) ** 2)), rel=1e-9)
    assert flag in (1, 2, 3) and out["algorithm"] == "trust-region-reflective"
    np.testing.assert_allclose(J, A, rtol=1e-5, atol=1e-6)   # forward differences of a linear map


def test_lsqnonlin_nonlinear_unbounded_and_bounded():
    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(fexp, [1, 1, 0], None, None,
                                                     {"MaxIter": np.inf, "Display": "off"})
    assert flag in (1, 2, 3)
    g = J.T @ res
    assert np.max(np.abs(g)) < 1e-5                       # a stationary point
    np.testing.assert_allclose(x, [3, 0.7, 0.5], atol=0.02)
    # bounded: the decay at its upper bound 0.5, the gradient pushing against it
    xb, rb, resb, flagb, outb, lamb, Jb = O.lsqnonlin(fexp, [1, 0.2, 0], [0, 0, 0], [10, 0.5, 1],
                                                      {"Display": "off"})
    assert xb[1] == pytest.approx(0.5, abs=1e-6)
    gb = Jb.T @ resb
    assert gb[1] < 0                                      # would go further up if allowed
    assert abs(gb[0]) < 1e-4 and abs(gb[2]) < 1e-4
    assert lamb["upper"][1] > 0 and rb > resnorm


def test_lsqnonlin_rosenbrock():
    r = lambda p: np.array([10 * (p[1] - p[0] ** 2), 1 - p[0]])  # noqa: E731
    x, resnorm, *_ = O.lsqnonlin(r, [-1.2, 1], None, None, {"Display": "off"})
    np.testing.assert_allclose(x, [1, 1], atol=1e-6)
    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(r, [-1.2, 1], [-2, -2], [0.5, 2],
                                                     {"Display": "off"})
    assert x[0] == pytest.approx(0.5, abs=1e-6) and x[1] == pytest.approx(0.25, abs=1e-4)


def test_lsqnonlin_counts_and_limits():
    calls = []

    def f(p):
        calls.append(np.array(p))
        return fexp(p)

    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(f, [1, 1, 0], None, None, {"Display": "off"})
    assert out["funcCount"] == len(calls)
    calls.clear()
    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(f, [1, 1, 0], None, None,
                                                     {"Display": "off", "MaxFunEvals": 10})
    assert flag == 0 and "function evaluation limit" in out["message"]
    assert out["funcCount"] == len(calls) and out["funcCount"] > 10
    lines = []
    O.lsqnonlin(fexp, [1, 1, 0], None, None, {"Display": "final"}, disp=lines.append)
    assert any("Local minimum" in s for s in lines)
    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(fexp, [1, 1, 0], [0, 2, 0], [1, 1, 1],
                                                     {"Display": "off"})
    assert flag == -2
    with pytest.raises(ValueError):
        O.lsqnonlin(fexp, [1, 1, 0], [0, 1, 0], [1, 1, 1], {"Display": "off"})


def test_lsqnonlin_infeasible_start_and_shape():
    seen = []

    def f(p):
        seen.append(np.array(p))
        return fexp(p)

    x, *_ = O.lsqnonlin(f, np.array([[20.0, 1, 0]]), [0, 0, 0], [10, 2, 1], {"Display": "off"})
    assert x.shape == (1, 3)
    np.testing.assert_allclose(np.ravel(seen[0]), [5, 1, 0.5])     # startx: the box centre


def test_lsqnonlin_against_scipy_trf():
    sp = pytest.importorskip("scipy.optimize")
    for lb, ub, x0 in (([-np.inf] * 3, [np.inf] * 3, [1, 1, 0]), ([0, 0, 0], [10, 0.5, 1], [1, .2, 0])):
        x, resnorm, *_ = O.lsqnonlin(fexp, x0, lb, ub, {"Display": "off"})
        ref = sp.least_squares(fexp, x0, bounds=(lb, ub), method="trf", xtol=1e-12, ftol=1e-12,
                               gtol=1e-12)
        np.testing.assert_allclose(x, ref.x, atol=1e-5)


def test_definev_transcription():
    g = np.array([-1.0, -1.0, 2.0, 2.0, 0.0])
    x = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    l = np.array([0.0, 0.0, 0.0, -np.inf, -np.inf])
    u = np.array([1.0, np.inf, 1.0, 1.0, np.inf])
    v, dv = O._definev(g, x, l, u)
    np.testing.assert_array_equal(v, [0.5 - 1.0, -1, 0.5 - 0.0, 1, 1])
    np.testing.assert_array_equal(dv, [1, 0, 1, 0, 0])


def test_trust_exact_on_the_disk():
    rng = np.random.default_rng(4)
    for _ in range(20):
        A = rng.standard_normal((2, 2))
        H = A @ A.T + (rng.standard_normal() * np.eye(2))
        g = rng.standard_normal(2)
        delta = float(abs(rng.standard_normal())) + 0.1
        s, val, posdef, lam = O._trust(g, H, delta)
        q = lambda z: g @ z + 0.5 * z @ H @ z  # noqa: E731
        # brute force over the disk (boundary and interior grid)
        th = np.linspace(0, 2 * np.pi, 2001)
        best = min(q(delta * np.array([math.cos(a), math.sin(a)])) for a in th)
        rr = np.linspace(0, delta, 60)
        for r_ in rr:
            best = min(best, min(q(r_ * np.array([math.cos(a), math.sin(a)])) for a in th[::20]))
        assert np.linalg.norm(s) <= 1.2 * delta + 1e-12
        assert val <= best + 1e-4 * (1 + abs(best))
        assert val == pytest.approx(q(s), rel=1e-12, abs=1e-14)


def test_quad1d_perturb_startx():
    nx, tau = O._quad1d(np.array([1.0, 0.0]), np.array([0.1, 0.0]), 0.5)
    assert tau == pytest.approx(0.4) and nx[0] + 0.1 == pytest.approx(0.5)
    nx, tau = O._quad1d(np.array([0.1, 0.0]), np.array([0.1, 0.0]), 0.5)
    assert tau == 1.0
    # a zero step to the bound (b = 0: a parameter exactly on its bound, the step pointing out):
    # MATLAB's sign(0) = 0 loses the positive root and errors; here sign(0) is +1, so tau is the
    # step to the trust region's boundary, delta/||x||
    with pytest.raises(ArithmeticError, match="Square root error in trdog/quad1d"):
        O._quad1d(np.array([1.0, 0.0]), np.array([0.0, 0.0]), 0.5, matlab=True)
    nx, tau = O._quad1d(np.array([1.0, 0.0]), np.array([0.0, 0.0]), 0.5)
    assert tau == 0.5 and nx.tolist() == [0.5, 0.0]
    nx, tau = O._quad1d(np.array([3.0, 4.0]), np.array([0.0, 0.0]), 2.0)
    assert tau == pytest.approx(0.4) and np.linalg.norm(nx) == pytest.approx(2.0)
    nx, tau = O._quad1d(np.array([0.1, 0.0]), np.array([0.0, 0.0]), 0.5)
    assert tau == 1.0                                # (the boundary farther than the step: 1)
    # b != 0: the same numbers with and without matlab
    for x, ss, delta in (([1.0, 2.0], [0.3, -0.1], 1.5), ([-1.0, 0.5], [0.2, 0.2], 0.9)):
        a1 = O._quad1d(np.array(x), np.array(ss), delta)
        a2 = O._quad1d(np.array(x), np.array(ss), delta, matlab=True)
        assert a1[1] == a2[1] and np.array_equal(a1[0], a2[0])
    x, moved = O._perturb(np.array([1.0, 0.5]), np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    assert moved and x[0] == 1.0 - 100 * np.finfo(float).eps and x[1] == 0.5
    np.testing.assert_array_equal(O._startx(np.array([10.0, np.inf, 3.0, np.inf]),
                                            np.array([0.0, 2.0, -np.inf, -np.inf])),
                                  [5.0, 2.0 + 1.0, 3.0 - 1.5, 1.0])


# ----------------------------------------------------------------------------------------------
# lsqnonlin: a parameter the residual ignores, MATLAB's counts, undefined trial points
# ----------------------------------------------------------------------------------------------
YCLEAN = 3 * np.exp(-0.7 * T) + 0.5


def fexp_clean(p):
    p = np.ravel(p)
    return p[0] * np.exp(-p[1] * T) + p[2] - YCLEAN


def fexp_unused(p):
    """The same residual with a fourth parameter it does not depend on (a zero Jacobian
    column: the Newton matrix is singular)."""
    return fexp_clean(np.ravel(p)[:3])


def test_newton_direction_min_norm_and_posdef():
    """trdog's scaled Newton direction is the minimum-norm least-squares solution: a zero
    Jacobian column gets no step, the rest is the reduced problem's solution; posdef stays 1
    for the (positive semidefinite) Gauss-Newton matrix."""
    rng = np.random.default_rng(11)
    A3 = rng.standard_normal((30, 3))
    f = rng.standard_normal(30)
    A = np.column_stack([A3[:, :2], np.zeros(30), A3[:, 2]])
    d = np.array([1.0, 0.5, 2.0, 1.5])
    DG = np.array([0.0, 0.3, 0.0, 0.0])
    grad = d * (A.T @ f)
    v1, posdef = O._newton_direction(A, f, d, DG, grad)
    assert posdef == 1 and v1[2] == 0.0
    keep = [0, 1, 3]
    M = (d[keep, None] * (A[:, keep].T @ A[:, keep]) * d[None, keep]) + np.diag(DG[keep])
    np.testing.assert_allclose(v1[keep], np.linalg.solve(M, -grad[keep]), rtol=1e-12)
    # nonsingular: the Newton step itself
    v1, posdef = O._newton_direction(A3, f, d[:3], DG[:3], d[:3] * (A3.T @ f))
    M = (d[:3, None] * (A3.T @ A3) * d[None, :3]) + np.diag(DG[:3])
    np.testing.assert_allclose(v1, np.linalg.solve(M, -d[:3] * (A3.T @ f)), rtol=1e-12)
    assert posdef == 1


def test_lsqnonlin_parameter_the_residual_ignores():
    """A parameter the residual does not depend on (a zero Jacobian column) stays where it
    started, and the fit is the one without it: first-order exit, the same iterations, the sum
    of squares at rounding (until 2026-12-02 the singular Newton matrix switched off the
    first-order exit and the steps went along the null direction: exitflag 3 at resnorm 2.9e-7,
    the unused parameter at 1008)."""
    opts = {"Display": "off", "MaxIter": np.inf}
    x3, r3, *_rest3 = O.lsqnonlin(fexp_clean, [1, 1, 0], None, None, opts)
    out3 = _rest3[2]
    x4, r4, res4, flag4, out4, lam4, J4 = O.lsqnonlin(fexp_unused, [1, 1, 0, 0.25], None, None,
                                                      opts)
    assert flag4 == 1 and out4["iterations"] == out3["iterations"]
    assert x4[3] == 0.25 and np.all(J4[:, 3] == 0)
    np.testing.assert_allclose(x4[:3], [3, 0.7, 0.5], rtol=1e-9)
    assert r4 < 1e-18 and r3 < 1e-18
    # bounded: the same with the unused parameter inside its bounds
    xb, rb, resb, flagb, outb, lamb, Jb = O.lsqnonlin(fexp_unused, [1, 1, 0, 0.5],
                                                      [0, 0, -1, 0], [10, 5, 5, 1], opts)
    assert flagb in (1, 3) and xb[3] == 0.5
    np.testing.assert_allclose(xb[:3], [3, 0.7, 0.5], atol=1e-6)
    assert rb < 1e-12


def test_lsqnonlin_jacobian_at_every_trial_point():
    """MATLAB's snls computes the finite-difference Jacobian at every trial point, accepted or
    rejected (lsqnonlin's documented iterative display: Func-count grows by n+1 per iteration;
    funcCount = (n+1)*(iterations+1)), which also sets when MaxFunEvals stops it."""
    calls = []

    def f(p):
        calls.append(1)
        return np.array([10 * (p[1] - p[0] ** 2), 1 - p[0]])

    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(f, [-1.2, 1], None, None, {"Display": "off"})
    assert out["funcCount"] == len(calls) == 3 * (out["iterations"] + 1)
    calls.clear()
    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(f, [-1.2, 1], None, None,
                                                     {"Display": "off", "MaxFunEvals": 20})
    # (3 + 3*k evaluations at the top of loop k: first above 20 at k = 6)
    assert flag == 0 and out["funcCount"] == 21 and out["iterations"] == 6


def test_lsqnonlin_undefined_trial_point():
    """A trial point where the residual is undefined (Inf or NaN) is rejected and the region
    shrinks to min(norm(step)/20, delta/20) (snls' fault tolerance); the fit goes on."""
    seen = []

    def f(p):
        x = float(np.ravel(p)[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.array([np.log(x) - np.log(3.0), 0.0])
        seen.append(bool(np.all(np.isfinite(r))))
        return r

    x, resnorm, res, flag, out, lam, J = O.lsqnonlin(f, [10.0], None, None, {"Display": "off"})
    assert not all(seen)                          # (the first step reaches x <= 0)
    assert flag in (1, 2, 3) and x[0] == pytest.approx(3.0, rel=1e-6)
    with pytest.raises(ValueError):               # undefined at the start: MATLAB's error
        O.lsqnonlin(f, [-1.0], None, None, {"Display": "off"})
