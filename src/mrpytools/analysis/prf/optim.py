"""The fit algorithms of pRFv2's pRFFit.m besides MATLAB's fminsearch (:func:`mlab.fminsearch`):

* :func:`fminsearchbnd` -- John D'Errico's fminsearchbnd.m (gru/plugins/pRFv2/fminsearch/,
  release 4, 7/23/06), transcribed statement by statement on top of mlab.fminsearch: the
  bounds by transformation (both bounds: ``2*pi + asin(...)`` / ``(sin(x)+1)/2``; one bound:
  ``sqrt`` / a square), fixed variables (equal bounds) dropped. pRFFit's 'nelder-mead-bnd'.
  fminsearchcon.m (in the same folder) is called by nothing in pRFv2 and is not ported.
* :func:`lsqnonlin` -- pRFFit's 'levenberg-marquardt' calls ``lsqnonlin(@getModelResidual,
  initParams, minParams, maxParams, optimset('MaxIter',inf,'Display',...), ...)``: no
  'Algorithm' option, so MATLAB runs lsqnonlin's DEFAULT algorithm, trust-region-reflective
  (Coleman & Li's reflective trust-region method for bounds; MATLAB's private snls.m), not
  Levenberg-Marquardt despite the label (pRFGUI's help text calls it Levenberg-Marquardt and
  says it can set bounds: what sets bounds is the trust-region-reflective default). The port
  runs what MATLAB runs: a numpy reconstruction of
  the trust-region-reflective method as MathWorks documents it and as snls / trdog / trust /
  definev / perturb compute it -- the scaling ``v`` by the distances to the bounds in the
  direction of the gradient (definev), the two-dimensional subspace of the scaled Newton step
  and the scaled gradient solved exactly (trust: eig, secular equation, rfzero), each step
  truncated to stay strictly inside the bounds (``theta = max(.95, 1-optnrm)``) and its
  reflection tried, the best of the three by the quadratic model; ``ratio`` of actual to
  predicted reduction, the radius doubled (ratio >= .75 at the boundary, capped by
  ``max(100*norm(x0),1)``) or quartered (ratio <= .25); a forward finite-difference Jacobian
  with MATLAB's step ``sqrt(eps)*sign(x)*max(abs(x),TypicalX)`` (sign 0 taken as +1; turned
  back at a bound); stops on first-order optimality ``norm(v.*g,inf) < TolFun``, a relative
  change of the sum of squares below TolFun (with a step inside the region and ratio > .25), a
  step below TolX, or MaxFunEvals (default 100*numberOfVariables) / MaxIter. Defaults
  TolFun = TolX = 1e-6. MATLAB's own source is private (p-code free, but not reproducible
  here): iterates cannot be matched exactly, so the comparison with MATLAB is on the final fit,
  with tolerances derived from the objective (tests/test_prf_fit_reference.py); the check
  script records ``output.algorithm``, iterations, funcCount, exitflag and resnorm, so that
  MATLAB settles what it ran.

  Taken from MATLAB itself (2026-12-02; snls.m of R2013a, whose lines a public profiler report
  shows, and the iterative display of lsqnonlin's documentation, Func-count growing by n+1 at
  every iteration, rejected ones too -- funcCount = (n+1)*(iterations+1) in its examples):
  the Jacobian is computed at every trial point, accepted or not (``[newA,findiffevals] =
  sfdnls(...)`` right after the evaluation; ``numFunEvals + 1 + findiffevals``), so MaxFunEvals
  stops MATLAB after about 100*n/(n+1) iterations; a trial residual with an Inf, NaN or
  complex element ("fault tolerance") is rejected and shrinks the region,
  ``delta = min(nrmsx/20,delta/20)``, keeping the last ratio; LAMBDA is the gradient at the
  bounds within ActiveConstrTol (sqrt(eps)) of x (lower ``g``, upper ``-g``). Assumed (not
  visible in what is public): the scaled Newton direction as the minimum-norm least-squares
  solution (:func:`_newton_direction`; MATLAB's 'factorization' subproblem with its
  full-bandwidth preconditioner, and MATLAB's regularised preconditioner when the matrix is
  singular, are both a direct solve on the range); TolX tested on the absolute step (R2025b's
  message says "relative size of the current step": the check script's output.message tells).
"""

from __future__ import annotations

import math

import numpy as np

from ...mlab import fminsearch

__all__ = ["fminsearchbnd", "lsqnonlin", "LSQNONLIN_ALGORITHM", "MATLAB_QUAD1D"]

_EPS = np.finfo(float).eps

#: What lsqnonlin runs with pRFFit's options (no 'Algorithm'): its default.
LSQNONLIN_ALGORITHM = "trust-region-reflective"
#: quad1d's ``sign(0)``: False (default) -- taken as +1, so a reflected step from a parameter
#: sitting exactly on its bound is computed (:func:`_quad1d`); True -- MATLAB's 0, which stops
#: lsqnonlin there with "Square root error in trdog/quad1d." (also lsqnonlin's ``matlab=True``)
MATLAB_QUAD1D = False


# ----------------------------------------------------------------------------------------------
# fminsearchbnd
# ----------------------------------------------------------------------------------------------
def _xtransform(x, params):
    """fminsearchbnd's ``xtrans = xtransform(x,params)``: the unconstrained variables back in
    their bounded domains (filled into an array of the shape of x0, by linear index)."""
    xtrans = np.zeros(params["n"])
    lb, ub, cls = params["LB"], params["UB"], params["BoundClass"]
    x = np.asarray(x, dtype=float).ravel(order="F")
    k = 0
    for i in range(params["n"]):
        c = cls[i]
        if c == 1:
            xtrans[i] = lb[i] + x[k] ** 2
            k += 1
        elif c == 2:
            xtrans[i] = ub[i] - x[k] ** 2
            k += 1
        elif c == 3:
            t = (math.sin(x[k]) + 1) / 2
            t = t * (ub[i] - lb[i]) + lb[i]
            # just in case of any floating point problems (MATLAB's max(LB,min(UB,x)))
            xtrans[i] = _mmax(lb[i], _mmin(ub[i], t))
            k += 1
        elif c == 4:
            xtrans[i] = lb[i]
        else:
            xtrans[i] = x[k]
            k += 1
    return xtrans.reshape(params["xsize"], order="F")


def _mmax(a, b):
    """MATLAB's max of two scalars (NaN loses)."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a >= b else b


def _mmin(a, b):
    if a != a:
        return b
    if b != b:
        return a
    return a if a <= b else b


def fminsearchbnd(fun, x0, LB=None, UB=None, options=None, *args, disp=None):
    """``[x,fval,exitflag,output] = fminsearchbnd(fun,x0,LB,UB,options,p1,p2,...)``.

    ``fun(x, *args)`` gets ``x`` in the shape of ``x0``. ``LB`` / ``UB``: None or empty for no
    bounds; -Inf / Inf for an unbounded variable; equal bounds fix a variable. ``options`` as
    :func:`mlab.fminsearch`'s (TolX applies to the transformed variables, as in MATLAB);
    'OutputFcn' is not ported (MATLAB's wrapper). Returns ``(x, fval, exitflag, output)``."""
    x0 = np.asarray(x0, dtype=float)
    xsize = x0.shape
    x0 = x0.ravel(order="F")
    n = x0.size
    LB = np.full(n, -np.inf) if LB is None or np.size(LB) == 0 else \
        np.asarray(LB, dtype=float).ravel(order="F")
    UB = np.full(n, np.inf) if UB is None or np.size(UB) == 0 else \
        np.asarray(UB, dtype=float).ravel(order="F")
    if n != LB.size or n != UB.size:
        raise ValueError("x0 is incompatible in size with either LB or UB.")
    opts = {} if options is None else {str(k).lower(): v for k, v in dict(options).items()}
    if opts.get("outputfcn") not in (None, [], ()) and np.size(opts.get("outputfcn")) != 0:
        raise NotImplementedError("fminsearchbnd: OutputFcn is not ported")

    # 0 unconstrained, 1 lower bound only, 2 upper bound only, 3 both, 4 fixed
    cls = np.zeros(n, dtype=int)
    for i in range(n):
        k = int(np.isfinite(LB[i])) + 2 * int(np.isfinite(UB[i]))
        cls[i] = k
        if k == 3 and LB[i] == UB[i]:
            cls[i] = 4
    params = {"args": args, "LB": LB, "UB": UB, "fun": fun, "n": n, "xsize": xsize,
              "BoundClass": cls}

    # starting values in their unconstrained surrogates (infeasible ones at the bound)
    x0u = x0.copy()
    k = 0
    for i in range(n):
        c = cls[i]
        if c == 1:
            x0u[k] = 0.0 if x0[i] <= LB[i] else math.sqrt(x0[i] - LB[i])
            k += 1
        elif c == 2:
            x0u[k] = 0.0 if x0[i] >= UB[i] else math.sqrt(UB[i] - x0[i])
            k += 1
        elif c == 3:
            if x0[i] <= LB[i]:
                x0u[k] = -math.pi / 2
            elif x0[i] >= UB[i]:
                x0u[k] = math.pi / 2
            else:
                t = 2 * (x0[i] - LB[i]) / (UB[i] - LB[i]) - 1
                # shift by 2*pi to avoid problems at zero in fminsearch (else the initial
                # simplex is vanishingly small)
                x0u[k] = 2 * math.pi + math.asin(_mmax(-1.0, _mmin(1.0, t)))
            k += 1
        elif c == 0:
            x0u[k] = x0[i]
            k += 1
        # c == 4: fixed, dropped
    x0u = x0u[:k]

    if x0u.size == 0:
        # all variables fixed by the bounds: no call to fminsearch
        x = _xtransform(x0u, params)
        fval = float(np.asarray(fun(x, *args)).item())
        output = {"iterations": 0, "funcCount": 1, "algorithm": "fminsearch",
                  "message": "All variables were held fixed by the applied bounds"}
        return x, fval, 0, output

    def intrafun(xu, params_):
        xtrans = _xtransform(xu, params_)
        return fun(xtrans.reshape(xsize, order="F"), *args)

    intrafun.__name__ = "intrafun"
    xu, fval, exitflag, output = fminsearch(intrafun, x0u, options, params, disp=disp)
    x = _xtransform(xu, params).reshape(xsize, order="F")
    return x, fval, exitflag, output


# ----------------------------------------------------------------------------------------------
# lsqnonlin: trust-region-reflective (snls)
# ----------------------------------------------------------------------------------------------
def _option(opts, name, default):
    v = opts.get(name.lower())
    if v is None or (not isinstance(v, str) and np.size(v) == 0):
        return default
    return v


def _definev(g, x, l, u):
    """definev.m: the scaling vector ``v`` (the distance to the bound the gradient points to,
    or +-1 where that side is unbounded) and its derivative ``dv`` (1 / 0)."""
    n = x.size
    v = np.zeros(n)
    dv = np.zeros(n)
    arg1 = (g < 0) & (u < np.inf)
    arg2 = (g >= 0) & (l > -np.inf)
    arg3 = (g < 0) & (u == np.inf)
    arg4 = (g >= 0) & (l == -np.inf)
    v[arg1] = x[arg1] - u[arg1]
    dv[arg1] = 1
    v[arg2] = x[arg2] - l[arg2]
    dv[arg2] = 1
    v[arg3] = -1
    dv[arg3] = 0
    v[arg4] = 1
    dv[arg4] = 0
    return v, dv


def _perturb(x, l, u, delta=100 * _EPS):
    """perturb.m: move a point closer than ``delta`` to a bound strictly inside."""
    if np.min(np.abs(u - x)) < delta or np.min(np.abs(x - l)) < delta:
        upper = (u - x) < delta
        lower = (x - l) < delta
        x = x.copy()
        x[upper] = x[upper] - delta
        x[lower] = x[lower] + delta
        return x, True
    return x, False


def _startx(u, l):
    """startx.m: the box-centred start point (lsqnonlin's trust-region-reflective replaces an
    infeasible x0 by it)."""
    n = u.size
    u = u.copy()
    l = l.copy()
    u[u > 1e12] = np.inf
    l[l < -1e12] = -np.inf
    x = np.zeros(n)
    arg1 = (u < np.inf) & (l == -np.inf)
    arg2 = (u == np.inf) & (l > -np.inf)
    arg3 = (u < np.inf) & (l > -np.inf)
    arg4 = (u == np.inf) & (l == -np.inf)
    w = np.maximum(np.abs(u), 1)
    x[arg1] = u[arg1] - .5 * w[arg1]
    ww = np.maximum(np.abs(l), 1)
    x[arg2] = l[arg2] + .5 * ww[arg2]
    x[arg3] = (u[arg3] + l[arg3]) / 2
    x[arg4] = 1
    return x


def _seceqn(lam, eigval, alpha, delta):
    """seceqn.m: the secular equation ``1/delta - 1/norm(alpha./(eigval+lambda))``."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    M = eigval[:, None] + lam[None, :]
    MC = M.copy()
    MM = np.broadcast_to(alpha[:, None], M.shape)
    nz = M != 0
    out = np.empty_like(M)
    out[nz] = MM[nz] / M[nz]
    out[MC == 0] = np.inf
    out = out * out
    with np.errstate(divide="ignore"):
        value = np.sqrt(1.0 / out.sum(axis=0))
    value[np.isnan(value)] = 0
    value = (1 / delta) - value
    return value if value.size > 1 else float(value[0])


def _rfzero(x, itbnd, eigval, alpha, delta, tol):
    """rfzero.m: the zero of the secular equation to the right of ``x`` (Dekker / Brent)."""
    itfun = 0
    dx = abs(x) / 2 if x != 0 else .5
    a = x
    c = a
    fa = _seceqn(a, eigval, alpha, delta)
    itfun += 1
    b = x + 1                          # (MATLAB sets b = x + dx, then b = x + 1)
    fb = _seceqn(b, eigval, alpha, delta)
    itfun += 1
    while (fa > 0) == (fb > 0):
        dx = 2 * dx
        if (fa > 0) != (fb > 0):
            break
        b = x + dx
        fb = _seceqn(b, eigval, alpha, delta)
        itfun += 1
        if itfun > itbnd:
            break
    fc = fb
    d = e = b - a
    while fb != 0:
        if (fb > 0) == (fc > 0):
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        if itfun > itbnd:
            break
        m = 0.5 * (c - b)
        toler = 2.0 * tol * max(abs(b), 1.0)
        if abs(m) <= toler or fb == 0.0:
            break
        if abs(e) < toler or abs(fa) <= abs(fb):
            d = m
            e = m
        else:
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0:
                q = -q
            else:
                p = -p
            if (2.0 * p < 3.0 * m * q - abs(toler * q)) and (p < abs(0.5 * e * q)):
                e = d
                d = p / q
            else:
                d = m
                e = m
        a = b
        fa = fb
        if abs(d) > toler:
            b = b + d
        elif b > c:
            b = b - toler
        else:
            b = b + toler
        fb = _seceqn(b, eigval, alpha, delta)
        itfun += 1
    return b, c, itfun


def _trust(g, H, delta):
    """trust.m: the exact solution of ``min g's + s'Hs/2, ||s|| <= delta`` for a small H
    (its eigen-decomposition; the secular equation in the hard and indefinite cases)."""
    tol = 1e-12
    tol2 = 1e-8
    key = 0
    itbnd = 50
    lam = 0.0
    n = g.size
    coeff = np.zeros(n)
    H = 0.5 * (H + H.T)
    eigval, V = np.linalg.eigh(H)
    jmin = int(np.argmin(eigval))
    mineig = eigval[jmin]
    alpha = -V.T @ g
    sig = float(np.sign(alpha[jmin]) + (alpha[jmin] == 0))
    s = np.zeros(n)
    posdef = 0
    laminit = 0.0
    if mineig > 0:
        coeff = alpha / eigval
        lam = 0.0
        s = V @ coeff
        posdef = 1
        nrms = np.linalg.norm(s)
        if nrms <= 1.2 * delta:
            key = 1
        else:
            laminit = 0.0
    else:
        laminit = -mineig
        posdef = 0

    def coeffs(lmb, alph):
        w = eigval + lmb
        cf = np.zeros(n)
        nz = w != 0
        cf[nz] = alph[nz] / w[nz]
        cf[(w == 0) & (alph == 0)] = 0
        cf[(w == 0) & (alph != 0)] = np.inf
        cf[np.isnan(cf)] = 0
        return cf

    if key == 0:
        if _seceqn(laminit, eigval, alpha, delta) > 0:
            b, c, count = _rfzero(laminit, itbnd, eigval, alpha, delta, tol)
            if abs(_seceqn(b, eigval, alpha, delta)) <= tol2:
                lam = b
                key = 2
                coeff = coeffs(lam, alpha)
                s = V @ coeff
                nrms = np.linalg.norm(s)
                if (nrms > 1.2 * delta) or (nrms < .8 * delta):
                    key = 5
                    lam = -mineig
            else:
                lam = -mineig
                key = 3
        else:
            lam = -mineig
            key = 4
        alph = alpha.copy()
        if key > 2:
            arg = np.abs(eigval + lam) < 10 * _EPS * np.maximum(np.abs(eigval), 1)
            alph[arg] = 0
        coeff = coeffs(lam, alph)
        s = V @ coeff
        nrms = np.linalg.norm(s)
        if key > 2 and nrms < .8 * delta:
            beta = math.sqrt(delta ** 2 - nrms ** 2)
            s = s + beta * sig * V[:, jmin]
        if key > 2 and nrms > 1.2 * delta:
            b, c, count = _rfzero(laminit, itbnd, eigval, alpha, delta, tol)
            lam = b
            coeff = coeffs(lam, alph)
            s = V @ coeff
    val = float(g @ s + (.5 * s) @ H @ s)
    return s, val, posdef, lam


def _quad1d(x, ss, delta, matlab=None):
    """quad1d.m: ``tau = min(1, step to the trust-region boundary)`` along ``x`` from ``ss``:
    the positive root of ``||ss + tau*x||^2 = delta^2``, by the stable formula ``-(b +
    sign(b)*sqrt(b^2-4ac))``.

    Not MATLAB's by default: MATLAB's ``sign(0)`` is 0, so when ``b`` is exactly 0 -- a
    parameter sitting exactly on its bound with a step pointing out of it, which makes the step
    to the bound (``ss``) zero -- the formula loses the positive root, tau is 0 and lsqnonlin
    stops with "Square root error in trdog/quad1d." (the whole pRF run with it). Here ``sign(0)``
    is taken as +1, which gives the roots ``-+sqrt(-c/a)`` and so the positive one, ``delta/||x||``
    -- the reflected step to the trust region's boundary the reflection is for (reached by
    'gaussian-DoG-CSS' levenberg-marquardt fits whose surroundWidth sits on its bound 0;
    2026-12-02). ``matlab=True`` (None: :data:`MATLAB_QUAD1D`) keeps MATLAB's error."""
    if matlab is None:
        matlab = MATLAB_QUAD1D
    a = float(x @ x)
    b = 2 * float(ss @ x)
    c = float(ss @ ss) - delta ** 2
    sgn = float(np.sign(b)) if (matlab or b != 0) else 1.0
    numer = -(b + sgn * math.sqrt(max(b * b - 4 * a * c, 0.0)))
    r1 = numer / (2 * a)
    r2 = c / (a * r1) if r1 != 0 else -np.inf
    tau = min(1.0, max(r1, r2))
    if tau <= 0:
        raise ArithmeticError("Square root error in trdog/quad1d.")
    return tau * x, tau


def _newton_direction(A, fvec, d, DG, grad):
    """trdog's scaled Newton direction ``v1`` and ``posdef``: the solution of
    ``(D*A'*A*D + DG) v = -grad`` (``grad = D*A'*f``) as the least-squares problem
    ``min ||[A*D; sqrt(DG)] v + [f; 0]||`` -- what MATLAB's full-bandwidth preconditioner
    factorises (aprecon: the QR of ``[A*DM; DDG]``; lsqnonlin's default PrecondBandWidth Inf,
    SubproblemAlgorithm 'factorization') -- with the minimum-norm solution where the matrix is
    singular: a parameter the residual does not depend on (a zero Jacobian column) gets no step
    (MATLAB's preconditioned CG never leaves the range either: there its gradient component
    and its preconditioned residual are 0). ``posdef`` from the smallest eigenvalue of the
    matrix: 0 only for negative curvature beyond rounding (never for a sum of squares, whose
    matrix is positive semidefinite) -- then MATLAB's pcgr returns that direction. Until
    2026-12-02 a Cholesky failure (any singular matrix) set posdef 0, which also switched off
    the first-order exit, and the step went along the null direction."""
    n = d.size
    K = np.vstack([A * d[None, :], np.diag(np.sqrt(DG))])
    rhs = -np.concatenate([fvec, np.zeros(n)])
    v1 = np.linalg.lstsq(K, rhs, rcond=None)[0]
    M = K.T @ K
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    scale = float(np.max(np.abs(w))) if w.size else 0.0
    if w.size and w.min() < -n * _EPS * scale:
        v1 = V[:, int(np.argmin(w))]                   # a direction of negative curvature
        if v1 @ grad > 0:
            v1 = -v1
        return v1, 0
    return v1, 1


def _trdog(x, g, A, fvec, D, delta, dv, theta, l, u, matlab=None):
    """trdog.m: the trial step -- the best (by the quadratic model) of the 2-D subspace
    solution, its reflection off the first bound it meets and the scaled gradient step, each
    truncated by ``theta`` to stay strictly feasible. ``A`` the Jacobian, ``fvec`` the residual
    at ``x`` (``g = A'*fvec``). Returns (s, snod, qpval, posdef)."""
    n = g.size
    d = np.diag(D)
    grad = d * g
    DG = np.abs(g) * dv
    tol2 = math.sqrt(_EPS)
    JtJ = A.T @ A
    # the scaled Newton direction (MATLAB: PCG with the full-bandwidth preconditioner, which
    # is the matrix itself -- one iteration -- unless it is singular)
    v1, posdef = _newton_direction(A, fvec, d, DG, grad)
    nv1 = np.linalg.norm(v1)
    if nv1 > 0:
        v1 = v1 / nv1
    Z = [v1]
    if n > 1:
        if posdef < 1:
            v2 = d * np.sign(grad)
        else:
            v2 = grad.copy()
        nv2 = np.linalg.norm(v2)
        if nv2 > 0:
            v2 = v2 / nv2
        v2 = v2 - v1 * (v1 @ v2)
        nrmv2 = np.linalg.norm(v2)
        if nrmv2 > tol2:
            Z.append(v2 / nrmv2)
    Z = np.column_stack(Z)

    def reduced(ZZ, rhs_vec):
        W = d[:, None] * ZZ
        W = d[:, None] * (JtJ @ W)
        MM = ZZ.T @ W + ZZ.T @ (DG[:, None] * ZZ)
        return MM, ZZ.T @ rhs_vec

    MM, rhs = reduced(Z, grad)
    st, qpval, _po, _lam = _trust(rhs, MM, delta)
    ss = Z @ st
    s = np.abs(d) * ss
    ssave, sssave, stsave = s.copy(), ss.copy(), st.copy()
    if np.any(np.isnan(s)):
        raise ArithmeticError("Trust region step contains NaN's.")
    arg = np.abs(s) > 0
    ipt = None
    if not np.any(arg):
        alpha = 1.0
        mmdis = 1.0
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            dis = np.maximum((u[arg] - x[arg]) / s[arg], (l[arg] - x[arg]) / s[arg])
        k = int(np.argmin(dis))
        mmdis = float(dis[k])
        ipt = np.flatnonzero(arg)[k]
        alpha = min(1.0, theta * mmdis)
    s = alpha * s
    st = alpha * st
    ss = alpha * ss
    qpval1 = float(rhs @ st + (.5 * st) @ MM @ st)
    qpval2 = qpval3 = np.inf
    ns = nss = r = ssssave = None
    sg = ssg = None
    if n > 1:
        with np.errstate(invalid="ignore"):
            # (no bound ahead: mmdis Inf, Inf*0 NaN where the step is 0 -- the norm is then NaN
            # and the reflection is not tried, as in MATLAB)
            ssssave = mmdis * sssave
        if np.linalg.norm(ssssave) < .9 * delta and ipt is not None:
            r = mmdis * ssave
            nx = x + r
            stsave = mmdis * stsave
            qpval0 = float(rhs @ stsave + (.5 * stsave) @ MM @ stsave)
            ng = JtJ @ r + g
            ngrad = d * ng + DG * ssssave
            nss = sssave.copy()
            nss[ipt] = -nss[ipt]
            ZZ = (nss / np.linalg.norm(nss))[:, None]
            MMr, nrhs = reduced(ZZ, ngrad)
            nss, tau = _quad1d(nss, ssssave, delta, matlab)
            nst = np.array([tau / np.linalg.norm(nss)]) if np.linalg.norm(nss) else np.zeros(1)
            ns = np.abs(d) * nss
            if np.any(np.isnan(ns)):
                raise ArithmeticError("Reflected trust region step contains NaN's.")
            arg = np.abs(ns) > 0
            if not np.any(arg):
                alpha = 1.0
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    dis = np.maximum((u[arg] - nx[arg]) / ns[arg], (l[arg] - nx[arg]) / ns[arg])
                alpha = min(1.0, theta * float(np.min(dis)))
            ns = alpha * ns
            nst = alpha * nst
            nss = alpha * nss
            qpval3 = qpval0 + float(nrhs @ nst + (.5 * nst) @ MMr @ nst)
        # the gradient direction
        ng_ = np.linalg.norm(grad)
        ZZ = (grad / ng_)[:, None] if ng_ > 0 else grad[:, None]
        MMg, rhsg = reduced(ZZ, grad)
        stg, _qp, _po, _lam = _trust(rhsg, MMg, delta)
        ssg = ZZ @ stg
        sg = np.abs(d) * ssg
        if np.any(np.isnan(sg)):
            raise ArithmeticError("Gradient step contains NaN's.")
        arg = np.abs(sg) > 0
        if not np.any(arg):
            alpha = 1.0
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                dis = np.maximum((u[arg] - x[arg]) / sg[arg], (l[arg] - x[arg]) / sg[arg])
            alpha = min(1.0, theta * float(np.min(dis)))
        sg = alpha * sg
        stg = alpha * stg
        ssg = alpha * ssg
        qpval2 = float(rhsg @ stg + (.5 * stg) @ MMg @ stg)
    # the best of the three
    if qpval2 <= min(qpval1, qpval3):
        return sg, ssg, qpval2, posdef
    if qpval1 <= min(qpval2, qpval3):
        return s, ss, qpval1, posdef
    return ns + r, nss + ssssave, qpval3, posdef


def _fd_jacobian(fun, x, f0, l, u, typical_x, args, xshape, rel_step=math.sqrt(_EPS),
                 diff_min=0.0, diff_max=np.inf):
    """Forward finite differences: column j from ``x + delta_j e_j``, ``delta_j =
    sqrt(eps)*sign(x_j)*max(|x_j|, TypicalX_j)`` (sign 0 taken as +1), clipped to
    [DiffMinChange, DiffMaxChange] in size and turned back when it would leave the bounds."""
    n = x.size
    J = np.empty((f0.size, n))
    sgn = np.sign(x)
    sgn[sgn == 0] = 1
    delta = rel_step * sgn * np.maximum(np.abs(x), typical_x)
    delta = sgn * np.minimum(np.maximum(np.abs(delta), diff_min), diff_max)
    for j in range(n):
        dj = delta[j]
        if l[j] != u[j] and l[j] <= x[j] <= u[j]:
            if x[j] + dj > u[j] or x[j] + dj < l[j]:
                dj = -dj
                if x[j] + dj > u[j] or x[j] + dj < l[j]:
                    # neither side fits: the larger room, in its direction
                    dj = (u[j] - x[j]) if (u[j] - x[j]) >= (x[j] - l[j]) else (l[j] - x[j])
        xp = x.copy()
        xp[j] = x[j] + dj
        fp = np.real(np.asarray(fun(xp.reshape(xshape, order="F"), *args))).astype(float).ravel()
        J[:, j] = (fp - f0) / dj
    return J


def lsqnonlin(fun, x0, lb=None, ub=None, options=None, *args, disp=None, matlab=None):
    """``[x,resnorm,residual,exitflag,output,lambda,jacobian] = lsqnonlin(fun,x0,lb,ub,options,
    p1,p2,...)`` with MATLAB's default algorithm, trust-region-reflective (module docstring).

    ``fun(x, *args)`` returns the residual vector; ``x`` has the shape of ``x0``. ``options``: a
    dict with optimset's names -- 'TolFun' (1e-6), 'TolX' (1e-6), 'MaxFunEvals'
    (100*numberOfVariables), 'MaxIter' (400; pRFFit gives Inf), 'TypicalX' (ones),
    'DiffMinChange' (0), 'DiffMaxChange' (Inf), 'FinDiffRelStep' (sqrt(eps)), 'Display' ('off'
    / 'final' / 'iter' print through ``disp``; MATLAB's default is 'final'); 'Algorithm' other
    than 'trust-region-reflective', 'Jacobian' 'on' and the output / plot functions are not
    ported. Returns ``(x, resnorm, residual, exitflag, output, lambda_, jacobian)``: ``output``
    a dict with 'iterations', 'funcCount', 'firstorderopt', 'cgiterations' (0), 'algorithm',
    'message'; ``lambda_`` {'lower', 'upper'} (snls': the gradient ``g`` at the lower bounds and
    ``-g`` at the upper bounds within sqrt(eps) of x, 0 elsewhere); ``funcCount`` counts the
    Jacobian's evaluations at every trial point (MATLAB's);
    exitflag 1 (first-order optimality), 2 (step below TolX), 3 (change of the sum of squares
    below TolFun), 0 (MaxIter / MaxFunEvals), -2 (bounds inconsistent: lb > ub). ``matlab``:
    quad1d's MATLAB ``sign(0)`` (None: :data:`MATLAB_QUAD1D`; :func:`_quad1d`)."""
    opts = {} if options is None else {str(k).lower(): v for k, v in dict(options).items()}
    alg = _option(opts, "Algorithm", LSQNONLIN_ALGORITHM)
    if str(alg).lower() != LSQNONLIN_ALGORITHM:
        raise NotImplementedError(f"lsqnonlin: only {LSQNONLIN_ALGORITHM!r} is ported "
                                  f"(Algorithm {alg!r})")
    if str(_option(opts, "Jacobian", "off")).lower() == "on":
        raise NotImplementedError("lsqnonlin: a user Jacobian is not ported")
    if disp is None:
        disp = print
    x0 = np.asarray(x0, dtype=float)
    xshape = x0.shape
    x = x0.ravel(order="F").copy()
    n = x.size
    l = np.full(n, -np.inf) if lb is None or np.size(lb) == 0 else \
        np.asarray(lb, dtype=float).ravel(order="F").copy()
    u = np.full(n, np.inf) if ub is None or np.size(ub) == 0 else \
        np.asarray(ub, dtype=float).ravel(order="F").copy()
    if l.size != n or u.size != n:
        raise ValueError("lsqnonlin: the bounds must have as many elements as x0")
    display = str(_option(opts, "Display", "final")).lower()
    tolfun = float(np.asarray(_option(opts, "TolFun", 1e-6)).item())
    tolx = float(np.asarray(_option(opts, "TolX", 1e-6)).item())
    maxfun = _option(opts, "MaxFunEvals", 100 * n)
    if isinstance(maxfun, str):
        maxfun = 100 * n
    maxfun = float(np.asarray(maxfun).item())
    maxiter = _option(opts, "MaxIter", 400)
    if isinstance(maxiter, str):
        maxiter = 400
    maxiter = float(np.asarray(maxiter).item())
    typical_x = np.asarray(_option(opts, "TypicalX", np.ones(n)), dtype=float).ravel()
    if typical_x.size == 1:
        typical_x = np.full(n, typical_x[0])
    diff_min = float(np.asarray(_option(opts, "DiffMinChange", 0.0)).item())
    diff_max = float(np.asarray(_option(opts, "DiffMaxChange", np.inf)).item())
    rel_step = float(np.asarray(_option(opts, "FinDiffRelStep", math.sqrt(_EPS))).item())

    if np.any(l > u):
        msg = ("Exiting due to infeasibility: at least one lower bound exceeds the "
               "corresponding upper bound.")
        if display != "off":
            disp(msg)
        return (x.reshape(xshape, order="F"), np.nan, np.zeros(0), -2,
                {"iterations": 0, "funcCount": 0, "firstorderopt": np.nan, "cgiterations": 0,
                 "algorithm": LSQNONLIN_ALGORITHM, "message": msg},
                {"lower": np.zeros(n), "upper": np.zeros(n)}, np.zeros((0, n)))
    if np.any((l == u) & np.isfinite(l)):
        raise ValueError("Equal upper and lower bounds not permitted in trust-region-reflective "
                         "algorithm.")
    u[u >= 1e10] = np.inf
    l[l <= -1e10] = -np.inf
    if min(np.min(u - x), np.min(x - l)) < 0:
        x = _startx(u, l)

    def evaluate(xv):
        """The residual at xv, and whether it is defined (MATLAB's fault tolerance: an Inf, NaN
        or complex element makes the trial point undefined)."""
        out = np.asarray(fun(xv.reshape(xshape, order="F"), *args))
        if np.iscomplexobj(out):
            defined = bool(np.all(np.imag(out) == 0)) and bool(np.all(np.isfinite(out)))
            out = np.real(out)
        else:
            defined = None
        out = np.asarray(out, dtype=float).ravel()
        if defined is None:
            defined = bool(np.all(np.isfinite(out)))
        return out, defined

    fvec, defined = evaluate(x)
    if not defined:
        raise ValueError("Objective function is returning undefined values at initial point. "
                         "lsqnonlin cannot continue.")
    num_fun_evals = 1
    A = _fd_jacobian(fun, x, fvec, l, u, typical_x, args, xshape, rel_step, diff_min, diff_max)
    num_fun_evals += n
    val = float(fvec @ fvec)
    delta = 10.0
    nrmsx = 1.0
    ratio = 0.0
    delbnd = max(100 * np.linalg.norm(x), 1.0)
    oval = np.inf
    posdef = 1
    it = 0
    exitflag = None
    msg = ""
    optnrm = np.nan
    if display == "iter":
        disp("                                         Norm of      First-order ")
        disp(" Iteration  Func-count     f(x)          step          optimality")
    while exitflag is None:
        g = A.T @ fvec
        v, dv = _definev(g, x, l, u)
        optnrm = float(np.max(np.abs(v * g))) if n else 0.0
        diff = abs(oval - val)
        oval = val
        if display == "iter":
            if it:
                disp("%5.0f      %5.0f   %13.6g    %13.6g   %12.3g" % (it, num_fun_evals, val,
                                                                   nrmsx, optnrm))
            else:
                disp("%5.0f      %5.0f   %13.6g    %13s   %12.3g" % (it, num_fun_evals, val, "",
                                                                 optnrm))
        if optnrm < tolfun and posdef == 1:
            exitflag = 1
            msg = ("Local minimum found.\n\nOptimization completed because the size of the "
                   "gradient is less than\nthe value of the optimality tolerance.")
        elif nrmsx < .9 * delta and ratio > .25 and diff < tolfun * (1 + abs(oval)):
            exitflag = 3
            msg = ("Local minimum possible.\n\nlsqnonlin stopped because the final change in "
                   "the sum of squares relative to \nits initial value is less than the value "
                   "of the function tolerance.")
        elif it > 1 and nrmsx < tolx:
            exitflag = 2
            msg = ("Local minimum possible.\n\nlsqnonlin stopped because the size of the "
                   "current step is less than\nthe value of the step size tolerance.")
        elif it > maxiter:
            exitflag = 0
            msg = ("Solver stopped prematurely.\n\nlsqnonlin stopped because it exceeded the "
                   "iteration limit,\noptions.MaxIterations = %e." % maxiter)
        elif num_fun_evals > maxfun:
            exitflag = 0
            msg = ("Solver stopped prematurely.\n\nlsqnonlin stopped because it exceeded the "
                   "function evaluation limit,\noptions.MaxFunctionEvaluations = %e." % maxfun)
        if exitflag is not None:
            break
        D = np.diag(np.sqrt(np.abs(v)))
        theta = max(.95, 1 - optnrm)
        sx, snod, qp, posdef_new = _trdog(x, g, A, fvec, D, delta, dv, theta, l, u, matlab)
        posdef = posdef_new
        nrmsx = float(np.linalg.norm(snod))
        xcurr = x + sx
        xcurr, _pert = _perturb(xcurr, l, u)
        newfvec, defined = evaluate(xcurr)
        # the Jacobian at the trial point, accepted or not (snls: sfdnls right after the
        # evaluation, numFunEvals + 1 + findiffevals per iteration)
        newA = _fd_jacobian(fun, xcurr, newfvec, l, u, typical_x, args, xshape, rel_step,
                            diff_min, diff_max)
        num_fun_evals += 1 + n
        if not defined:
            # (snls: an Inf, NaN or complex residual shrinks the region; ratio is kept)
            nval = np.nan
            delta = min(nrmsx / 20, delta / 20)
        else:
            nval = float(newfvec @ newfvec)
            aug = .5 * float(snod @ ((dv * np.abs(g)) * snod))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = float(np.float64(0.5 * (nval - val) + aug) / np.float64(qp))
            if ratio >= .75 and nrmsx >= .9 * delta:
                delta = min(delbnd, 2 * delta)
            elif ratio <= .25:
                delta = min(nrmsx / 4, delta / 4)
        if defined and nval < val:
            x = xcurr
            val = nval
            fvec = newfvec
            A = newA
        it += 1

    shows = display in ("final", "iter", "final-detailed", "iter-detailed") or (
        display.startswith("notify") and exitflag <= 0)
    if shows:
        disp("")
        disp(msg)
    # LAMBDA as snls: the gradient at the bounds within ActiveConstrTol (sqrt(eps)) of x
    active = math.sqrt(_EPS)
    lam_lower = np.zeros(n)
    lam_upper = np.zeros(n)
    g = A.T @ fvec
    at_l = np.abs(x - l) < active
    at_u = np.abs(x - u) < active
    lam_lower[at_l] = g[at_l]
    lam_upper[at_u] = -g[at_u]
    output = {"iterations": it, "funcCount": num_fun_evals, "firstorderopt": optnrm,
              "cgiterations": 0, "algorithm": LSQNONLIN_ALGORITHM, "message": msg}
    return (x.reshape(xshape, order="F"), val, fvec, exitflag, output,
            {"lower": lam_lower, "upper": lam_upper}, A)
