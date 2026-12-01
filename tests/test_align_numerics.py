"""align/numerics.py and mlab.fminsearch: mrAlign's numerical functions against literal
transcriptions of the MATLAB code (written out here line by line, whole-array as MATLAB runs them)
and MATLAB's documented results. The comparisons with MATLAB's own output are in
tests/test_align_reference.py (validation/mralign_check.m)."""

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.align import numerics as nm
from mrpytools.analysis import registration as reg


# ----------------------------------------------------------------------------------------------
# literal transcriptions of the MATLAB code
# ----------------------------------------------------------------------------------------------
def conv2_full(a, k, axis):
    """conv2's full convolution along one axis, accumulated kernel tap by kernel tap."""
    k = np.asarray(k, float).ravel()
    m, n = k.size, a.shape[axis]
    shp = list(a.shape)
    shp[axis] = n + m - 1
    out = np.zeros(shp)
    for j in range(m):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(j, j + n)
        out[tuple(sl)] += k[j] * a
    return out


def conv2(a, k, axis, shape):
    full = conv2_full(a, k, axis)
    m, n = len(k), a.shape[axis]
    sl = [slice(None)] * a.ndim
    sl[axis] = slice((m - 1) // 2, (m - 1) // 2 + n) if shape == "same" else slice(m - 1, n)
    return full[tuple(sl)]


def convZ(inp, f):
    """convZ.m, loop for loop."""
    f = np.asarray(f, float)[::-1]
    m = f.size
    res = np.zeros(inp.shape[:2] + (inp.shape[2] - m + 1,))
    for oz in range(res.shape[2]):
        for tap in range(m):
            res[:, :, oz] = res[:, :, oz] + f[tap] * inp[:, :, oz + tap]
    return res


def convXYZsep(vol, xf, yf, zf, zb, shape):
    """convXYZsep.m with convXYsep / conv2sep."""
    Ny, Nx, Nz = vol.shape
    Bz = (len(zf) - 1) // 2
    xy = np.stack([conv2(conv2(vol[:, :, k], xf, 1, shape), yf, 0, shape) for k in range(Nz)], 2)
    tmp = np.zeros(xy.shape[:2] + (Nz + 2 * Bz,))
    tmp[:, :, Bz:Bz + Nz] = xy
    if zb == "repeat":
        tmp[:, :, :Bz] = xy[:, :, :1]
        tmp[:, :, Nz + Bz:] = xy[:, :, -1:]
    return convZ(tmp, zf)


def addBorder2(im, Nx, Ny):
    """addBorder.m, method 2, assignment for assignment (1-based ranges written 0-based)."""
    sy, sx = im.shape
    imb = np.zeros((sy + 2 * Ny, sx + 2 * Nx))
    imb[Ny:sy + Ny, Nx:sx + Nx] = im
    imb[Ny - 1::-1, Nx:sx + Nx] = im[1:Ny + 1, :]
    imb[sy + 2 * Ny - 1:sy + Ny - 1:-1, Nx:sx + Nx] = im[sy - Ny - 1:sy - 1, :]
    imb[Ny:sy + Ny, Nx - 1::-1] = im[:, 1:Nx + 1]
    imb[Ny:sy + Ny, sx + 2 * Nx - 1:sx + Nx - 1:-1] = im[:, sx - Nx - 1:sx - 1]
    imb[Ny - 1::-1, Nx - 1::-1] = im[1:Ny + 1, 1:Nx + 1]
    imb[Ny - 1::-1, sx + 2 * Nx - 1:sx + Nx - 1:-1] = im[1:Ny + 1, sx - Nx - 1:sx - 1]
    imb[sy + 2 * Ny - 1:sy + Ny - 1:-1, Nx - 1::-1] = im[sy - Ny - 1:sy - 1, 1:Nx + 1]
    imb[sy + 2 * Ny - 1:sy + Ny - 1:-1, sx + 2 * Nx - 1:sx + Nx - 1:-1] = \
        im[sy - Ny - 1:sy - 1, sx - Nx - 1:sx - 1]
    return imb


def estFilIntGrad(vol):
    lpf = np.convolve(np.array([1, 4, 6, 4, 1]) / 16, np.array([1, 4, 6, 4, 1]) / 16)
    B = (len(lpf) - 1) // 2
    volB = np.stack([addBorder2(vol[:, :, k], B, B) for k in range(vol.shape[2])], 2)
    Int = convXYZsep(volB, lpf, lpf, lpf, "repeat", "valid")
    IntB = np.stack([addBorder2(Int[:, :, k], B, B) for k in range(Int.shape[2])], 2)
    Noise = convXYZsep((volB - IntB) ** 2, lpf, lpf, lpf, "repeat", "valid")
    return Int, Noise


def icc_literal(vol, crop=None, fit=None):
    """intensityContrastCorrection.m for a 3-D volume, whole arrays (fminsearch: mlab's)."""
    vol = np.asarray(vol, float)
    volIC = vol.copy()
    if crop is not None:
        crop = np.array(crop, float)
        crop[0] = np.maximum(crop[0], [2, 2, 2])
        crop[1] = np.minimum(crop[1], np.array(vol.shape) - 2)
        sl = tuple(slice(int(crop[0, d]) - 1, int(crop[1, d])) for d in range(3))
    else:
        sl = (slice(None),) * 3
    Int, noise = estFilIntGrad(vol)
    noiseCrop = noise[sl]
    sigma2 = np.mean(noiseCrop[~np.isnan(noiseCrop)])
    denominator = Int ** 2 + sigma2
    volI = vol * Int / denominator
    volIC = (volIC * Int) / denominator
    volCrop = volI[sl]
    vals = volCrop[~np.isnan(volCrop)]
    h, x = mlab.hist(vals, 256)
    h = h.astype(float)
    h = h / (np.sum(h) * np.mean(np.diff(x)))
    pinit = np.array([np.mean(vals), np.var(vals, ddof=1), 1, np.var(vals, ddof=1) / 10, .5, .5])
    if fit is None:
        p = mlab.fminsearch(nm.err_gauss_rob, pinit, {"MaxFunEvals": 10000, "MaxIter": 10000},
                            x, h)[0]
    else:
        p = np.asarray(fit, float)
    if abs(p[0] - 1) > abs(p[2] - 1):
        mu, s2 = p[2], p[3]
    else:
        mu, s2 = p[0], p[1]
    frame = (volIC - mu) / np.sqrt(s2)
    frame[frame < -4] = -4
    frame[frame > 4] = 4
    return frame, dict(p=p, pinit=pinit, h=h, x=x, sigma2=sigma2)


def brain(shape, seed=0, noise=4.0):
    """two tissue classes in a head-shaped region, a dark background, noise everywhere"""
    rng = np.random.default_rng(seed)
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    pattern = rng.random(shape)
    for _ in range(3):
        pattern = nm.conv_xyz_sep(pattern, k, k, k, "repeat", "same")
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    head = (X ** 2 + Y ** 2 / 1.1 + Z ** 2 / 0.9) < 0.8
    v = np.where(head, np.where(pattern > np.median(pattern[head]), 140.0, 100.0), 15.0)
    v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same") + noise * rng.normal(size=shape)
    return np.abs(v)


# ----------------------------------------------------------------------------------------------
# fminsearch
# ----------------------------------------------------------------------------------------------
def rosen(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


def test_fminsearch_rosenbrock_as_matlab_documents():
    """MATLAB's documentation: fminsearch on Rosenbrock's function from [-1.2 1] gives x =
    [1.0000 1.0000], fval = 8.1777e-10 after 85 iterations and 159 function evaluations."""
    x, fval, exitflag, out = mlab.fminsearch(rosen, [-1.2, 1])
    assert out["iterations"] == 85 and out["funcCount"] == 159
    assert exitflag == 1
    assert abs(fval - 8.1777e-10) < 5e-15
    np.testing.assert_allclose(x, [1.0, 1.0], atol=5e-5)
    assert x.shape == (2,)
    assert out["algorithm"] == "Nelder-Mead simplex direct search"
    assert out["message"].startswith("Optimization terminated:")
    assert "OPTIONS.TolX of 1.000000e-04" in out["message"]


def test_fminsearch_iterative_display():
    """Display 'iter': MATLAB R2025b's header (the user's run of 2026-12-01: "f(x)", where
    older releases wrote "min f(x)") and lines (the first ones of the documented Rosenbrock
    run: 24.2, 20.05 initial simplex, 5.1618 expand, 4.4978 reflect, ...)."""
    lines = []
    mlab.fminsearch(rosen, [-1.2, 1], {"Display": "iter"}, disp=lines.append)
    assert lines[0] == " "
    assert lines[1] == " Iteration   Func-count         f(x)         Procedure"
    want = [(0, 1, "24.2", ""), (1, 3, "20.05", "initial simplex"), (2, 5, "5.1618", "expand"),
            (3, 7, "4.4978", "reflect"), (4, 9, "4.4978", "contract outside"),
            (5, 11, "4.38136", "contract inside")]
    for line, (it, fc, f, how) in zip(lines[2:], want):
        assert line == " %5.0f        %5.0f     %12s         %s" % (it, fc, f, how)
    assert lines[-1].startswith("Optimization terminated:")


def test_fminsearch_limits_and_messages():
    msgs = []
    x, fval, flag, out = mlab.fminsearch(rosen, [-1.2, 1], {"MaxIter": 10}, disp=msgs.append)
    assert flag == 0 and out["iterations"] == 10
    assert out["message"].startswith("Exiting: Maximum number of iterations has been exceeded")
    assert "Current function value: %f" % fval in out["message"]
    assert msgs == [" ", out["message"]]                     # 'notify' prints it
    x, fval, flag, out = mlab.fminsearch(rosen, [-1.2, 1], {"maxfunevals": 20, "Display": "off"},
                                         disp=msgs.append)
    assert flag == 0 and out["funcCount"] >= 20 and out["message"].startswith(
        "Exiting: Maximum number of function evaluations")
    assert len(msgs) == 2                                   # 'off': nothing more
    # the default limits are 200*numel(x0); the string form is accepted
    x, fval, flag, out = mlab.fminsearch(lambda v: float(np.sum((v - 3) ** 2)), np.zeros(3),
                                         {"MaxIter": "200*numberofvariables"})
    assert flag == 1
    np.testing.assert_allclose(x, 3, atol=1e-3)


def test_fminsearch_initial_simplex_and_arguments():
    """The initial simplex: 5 % of a non-zero component, 0.00025 for a zero one; x keeps x0's
    shape (filled column-major); extra arguments follow x."""
    seen = []

    def f(x, a, b):
        seen.append(np.array(x))
        return float(np.sum((np.ravel(x, order="F") - a) ** 2)) + b

    x0 = np.array([[2.0, 0.0], [-4.0, 1.0]])
    x, fval, flag, out = mlab.fminsearch(f, x0, {"MaxIter": 1}, np.array([1, 2, 3, 4.]), 7)
    assert all(s.shape == (2, 2) for s in seen)
    np.testing.assert_array_equal(seen[0], x0)
    col = x0.ravel(order="F")
    for j in range(4):
        want = col.copy()
        want[j] = (1 + 0.05) * col[j] if col[j] != 0 else 0.00025
        np.testing.assert_array_equal(seen[j + 1].ravel(order="F"), want)
    assert x.shape == (2, 2)


def test_fminsearch_ties_and_nan():
    """MATLAB's sort is stable (equal values keep their order) and puts NaN last; a NaN value
    is never accepted. fminsearch.m by hand from [1 1] (NaN where x(1) > 1.02, else 1): the
    initial simplex [1 1], [1.05 1] (NaN), [1 1.05] sorts as [1 1], [1 1.05], [1.05 1]; then
    xbar = [1 1.025], reflect [0.95 1.05] (1: not better than the n-th, and 1 < NaN is false),
    contract inside [1.025 1.0125] (NaN: not better), shrink towards [1 1]: [1 1.025] and
    [1.025 1] (NaN); again: xbar [1 1.0125], reflect [0.975 1.025], contract inside [1.0125
    1.00625] (1, but 1 < NaN is false: shrink), [1 1.0125] and [1.0125 1]. A sort that put a
    tie first, or NaN anywhere but last, shrinks towards another point."""
    calls = []

    def f(x):
        calls.append(x.copy())
        return float("nan") if x[0] > 1.02 else 1.0     # every other point ties at 1
    x, fval, flag, out = mlab.fminsearch(f, [1.0, 1.0], {"MaxIter": 3}, disp=lambda t: None)
    want = [[1, 1], [1.05, 1], [1, 1.05],                   # x0, the initial simplex
            [0.95, 1.05], [1.025, 1.0125], [1, 1.025], [1.025, 1],          # iteration 2
            [0.975, 1.025], [1.0125, 1.00625], [1, 1.0125], [1.0125, 1]]    # iteration 3
    np.testing.assert_allclose(np.array(calls), want, rtol=0, atol=1e-12)
    assert (out["iterations"], out["funcCount"], flag) == (3, 11, 0)
    assert fval == 1.0
    np.testing.assert_array_equal(x, [1, 1])
    with pytest.raises(ValueError, match="returned NaN"):
        mlab.fminsearch(f, [1.0, 1.0], {"FunValCheck": "on", "MaxIter": 3})


def _procedures(lines):
    """The 'Procedure' column of fminsearch's 'iter' display, one per iteration after the 0th."""
    out = []
    for line in lines:
        parts = line.split(None, 3)
        if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit() and parts[0] != "0":
            out.append(parts[3].strip() if len(parts) == 4 else "")
    return out


# fminsearch.m's evaluations per iteration of each kind (n = 1): reflect-and-expand, contract
# (the reflection and the contraction point), shrink (those two and the n shrunk points)
_EVALS_1D = {"expand": 2, "contract inside": 2, "contract outside": 2, "shrink": 3}


def fm_ties_1e6(x):
    """1 + 1e-20*(x-1e6)^2, exactly 1 within ~100 of 1e6 (the square written as a product, so
    that MATLAB's and numpy's power cannot differ)."""
    v = np.ravel(x, order="F")[0]
    return 1 + 1e-20 * ((v - 1e6) * (v - 1e6))


def fm_tolfun(x):
    """1 + (x-1)^2 (the square as a product)."""
    v = np.ravel(x, order="F")[0]
    return 1 + (v - 1) * (v - 1)


def test_fminsearch_convergence_test_terms():
    """The convergence test's 10*eps terms, max(TolX, 10*eps(max(v(:,1)))) and max(TolFun,
    10*eps(fv(1))), decide when the tolerances are 0 (mralign_check.m records both cases).

    All ties, TolX = TolFun = 0: from 1e6+3 the second vertex 1.05*x0 contracts towards x0
    until every value is exactly 1, then each iteration shrinks the simplex by half (the
    reflection and the inside contraction tie, so neither is taken). The function differences
    are 0, so only the width decides: the run stops at the first simplex at most 10*eps(1e6+3)
    wide -- one wider than that one iteration before, one still wider than 0 (TolX alone would
    shrink it four more times, to 0: 51 iterations, 143 evaluations). 47 iterations: the
    initial simplex, 9 contractions and 37 shrinks; 2 + 2*9 + 3*37 = 131 evaluations."""
    calls = []

    def ties(x):
        calls.append(float(np.ravel(x)[0]))
        return fm_ties_1e6(x)
    lines = []
    x0 = 1e6 + 3
    x, fval, flag, out = mlab.fminsearch(ties, [x0], {"TolX": 0, "TolFun": 0, "Display": "iter"},
                                         disp=lines.append)
    assert flag == 1 and x[0] == x0 and fval == 1.0
    how = _procedures(lines)
    assert how[0] == "initial simplex" and set(how[1:]) <= set(_EVALS_1D)
    first_shrink = how.index("shrink")
    assert "shrink" not in how[1:first_shrink] and set(how[first_shrink:]) == {"shrink"}
    assert out["iterations"] == len(how) == 47
    assert out["funcCount"] == 2 + sum(_EVALS_1D[h] for h in how[1:]) == 131
    tol = 10 * mlab.eps_of(x0)
    assert tol == 10 * np.spacing(x0)
    width, previous = abs(calls[-1] - x0), abs(calls[-4] - x0)   # the last two shrunk vertices
    assert 0 < width <= tol < previous
    assert all(fm_ties_1e6([c]) == 1.0 for c in calls[-6:])

    # TolX 1 (met early), TolFun 0: the values' spread decides -- the run stops at the first
    # simplex whose two values are at most 10*eps(fv(1)) apart, and they are not equal (TolFun
    # alone: 31 iterations, 62 evaluations). 3 expansions, then contractions: 28 iterations,
    # 2 + 2*27 = 56 evaluations.
    calls.clear()
    vals = []

    def bowl(x):
        calls.append(float(np.ravel(x)[0]))
        vals.append(fm_tolfun(x))
        return vals[-1]
    lines = []
    x, fval, flag, out = mlab.fminsearch(bowl, [3.0], {"TolX": 1, "TolFun": 0, "Display": "iter"},
                                         disp=lines.append)
    how = _procedures(lines)
    assert flag == 1 and how[0] == "initial simplex" and set(how[1:]) <= set(_EVALS_1D)
    assert out["iterations"] == len(how) == 28
    assert out["funcCount"] == 2 + sum(_EVALS_1D[h] for h in how[1:]) == 56
    # the last iteration contracted inside (the reflection, then the contraction point, which
    # became the best): the final simplex is that point and the best one before it (the best
    # vertex is always the first point of the lowest value evaluated so far)
    assert how[-1] == "contract inside" and x[0] == calls[-1] and fval == vals[-1] == min(vals)
    before = vals[:-2]
    other = before.index(min(before))
    spread = abs(vals[other] - fval)
    assert 0 < spread <= 10 * mlab.eps_of(fval) and abs(calls[other] - x[0]) <= 1

    assert mlab.eps_of(1.0) == np.finfo(float).eps
    assert mlab.eps_of(0) == 5e-324 and mlab.eps_of(-2.0) == 2 * np.finfo(float).eps
    assert np.isnan(mlab.eps_of(np.inf))


# ----------------------------------------------------------------------------------------------
# errGaussRob
# ----------------------------------------------------------------------------------------------
def test_err_gauss_rob_formula():
    x = np.linspace(-2, 3, 256)
    hx = np.exp(-x ** 2) / 2
    P = np.array([0.3, 0.8, 1.1, 0.05, 0.7, 0.4])

    def pg(x, mu, s2):
        return 1 / np.sqrt(2 * np.pi * s2) * np.exp(-(1 / 2) * (x - mu) ** 2 / s2)
    p = (P[4] * pg(x, P[0], P[1]) + P[5] * pg(x, P[2], P[3])) / (P[4] + P[5])
    terms = -1. / (1 + (p - hx) ** 2)
    want = 0.0
    for t in terms:                                         # summed left to right
        want = want + t
    assert nm.err_gauss_rob(P, x, hx) == want
    np.testing.assert_allclose(nm.err_gauss_rob(P, x, hx), np.sum(terms), rtol=1e-14)
    assert np.isnan(nm.err_gauss_rob([0, -1, 1, 1, .5, .5], x, hx))   # a negative variance


# ----------------------------------------------------------------------------------------------
# convolutions, addBorder, estFilIntGrad
# ----------------------------------------------------------------------------------------------
def test_conv_xyz_sep_matches_matlab_code():
    rng = np.random.default_rng(0)
    v = rng.random((23, 19, 11)) * 100
    lpf = nm.LPF_REDUCE
    want = convXYZsep(v, lpf, lpf, lpf, "repeat", "same")
    np.testing.assert_array_equal(nm.conv_xyz_sep(v, lpf, lpf, lpf, "repeat", "same"), want)
    # a subset of the outputs is that part of the whole result
    got = nm.conv_xyz_sep(v, lpf, lpf, lpf, "repeat", "same", rows=(0, 23, 3), cols=(1, 19, 2),
                          slices=(0, 11, 4))
    np.testing.assert_array_equal(got, want[::3, 1::2, ::4])
    L = nm.LPF_INTENSITY
    np.testing.assert_array_equal(nm.conv_xyz_sep(v, L, L, L, "repeat", "valid"),
                                  convXYZsep(v, L, L, L, "repeat", "valid"))
    np.testing.assert_array_equal(nm.conv_xyz_sep(v, lpf, lpf, lpf, "zeros", "same"),
                                  convXYZsep(v, lpf, lpf, lpf, "zeros", "same"))
    # a different filter in each direction, and a volume of one slice
    xf, yf, zf = np.array([1., 2, 1]) / 4, np.array([1., 0, -1]), lpf
    np.testing.assert_array_equal(nm.conv_xyz_sep(v, xf, yf, zf, "repeat", "same"),
                                  convXYZsep(v, xf, yf, zf, "repeat", "same"))
    one = v[:, :, :1]
    np.testing.assert_array_equal(nm.conv_xyz_sep(one, lpf, lpf, lpf, "repeat", "same"),
                                  convXYZsep(one, lpf, lpf, lpf, "repeat", "same"))
    with pytest.raises(NotImplementedError):
        nm.conv_xyz_sep(v, lpf, lpf, lpf, "interpol", "same")


def test_add_border_mirror_is_addborder_method_2():
    rng = np.random.default_rng(1)
    im = rng.random((9, 7))
    np.testing.assert_array_equal(nm.add_border_mirror(im, 4), addBorder2(im, 4, 4))
    np.testing.assert_array_equal(nm.add_border_mirror(im, 2), addBorder2(im, 2, 2))
    with pytest.raises(ValueError):
        nm.add_border_mirror(np.ones((4, 9)), 4)            # MATLAB's im(2:5,:) fails


def test_est_fil_int_grad_matches_matlab_code():
    rng = np.random.default_rng(2)
    v = rng.random((17, 14, 12)) * 50
    v[3, 4, 5] = np.nan
    I, N = nm.est_fil_int_grad(v)
    Iw, Nw = estFilIntGrad(v)
    np.testing.assert_array_equal(I, Iw)
    np.testing.assert_array_equal(N, Nw)
    # analysis/registration.py's port adds convZ's taps in the other order: an ulp apart
    I2, N2 = reg.est_fil_int_grad(np.nan_to_num(v))
    I3, N3 = nm.est_fil_int_grad(np.nan_to_num(v))
    np.testing.assert_allclose(I3, I2, rtol=1e-14)
    np.testing.assert_allclose(N3, N2, rtol=1e-13, atol=1e-13 * np.abs(N2).max())


# ----------------------------------------------------------------------------------------------
# intensityContrastCorrection
# ----------------------------------------------------------------------------------------------
def test_icc_matches_matlab_code():
    v = brain((30, 34, 22), seed=3)
    out, prm = nm.intensity_contrast_correction(v, None, True, disp=lambda t: None)
    want, wp = icc_literal(v, None, fit=prm["p"])
    np.testing.assert_allclose(out, want, rtol=0, atol=1e-12)
    # the histogram's counts and centres exactly, the sums to rounding
    np.testing.assert_array_equal(prm["x"], wp["x"])
    np.testing.assert_allclose(prm["h"], wp["h"], rtol=1e-15)
    np.testing.assert_allclose(prm["pinit"], wp["pinit"], rtol=1e-12)
    np.testing.assert_allclose(prm["noise_sigma2"], wp["sigma2"], rtol=1e-12)
    # the fit itself, from the literal pinit: the same search
    p_lit = mlab.fminsearch(nm.err_gauss_rob, wp["pinit"], nm.ICC_FMINSEARCH_OPTIONS, wp["x"],
                            wp["h"])[0]
    p_ours = mlab.fminsearch(nm.err_gauss_rob, prm["pinit"], nm.ICC_FMINSEARCH_OPTIONS,
                             prm["x"], prm["h"])[0]
    np.testing.assert_array_equal(p_ours, prm["p"])
    np.testing.assert_allclose(p_lit, p_ours, rtol=1e-6, atol=1e-8)
    assert np.nanmax(out) <= 4 and np.nanmin(out) >= -4
    assert prm["output"]["funcCount"] <= 10000


def test_icc_crop_clamp_selection_and_empty():
    v = brain((24, 26, 20), seed=4)
    crop = np.array([[0, 5, 1], [30, 20, 25]])               # clamped to [2 2 2] .. size-2
    out, prm = nm.intensity_contrast_correction(v, crop, True, disp=lambda t: None)
    np.testing.assert_array_equal(prm["crop"], [[2, 5, 2], [22, 20, 18]])
    want, wp = icc_literal(v, crop, fit=prm["p"])
    np.testing.assert_allclose(out, want, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(prm["x"], wp["x"])
    # the Gaussian whose mean is closer to 1
    out2, p2 = nm.intensity_contrast_correction(v, None, True, fit=[5, 2, 1.2, 0.25, 1, 1],
                                                disp=lambda t: None)
    assert (p2["mu"], p2["sigma2"]) == (1.2, 0.25)
    out3, p3 = nm.intensity_contrast_correction(v, None, True, fit=[0.9, 2, 1.2, 0.25, 1, 1],
                                                disp=lambda t: None)
    assert (p3["mu"], p3["sigma2"]) == (0.9, 2)
    # the crop indexes as MATLAB's colon: a non-integer end stops at floor(end) (a script's crop;
    # mrAlign's are whole numbers), a non-integer start is an invalid index
    frac, pf = nm.intensity_contrast_correction(v, [[3, 4, 2], [20.7, 21.2, 15.5]], True,
                                                disp=lambda t: None)
    whole, pw = nm.intensity_contrast_correction(v, [[3, 4, 2], [20, 21, 15]], True,
                                                 disp=lambda t: None)
    np.testing.assert_array_equal(frac, whole)
    np.testing.assert_array_equal(pf["counts"], pw["counts"])
    assert pf["noise_sigma2"] == pw["noise_sigma2"]
    np.testing.assert_array_equal(pf["crop"], [[3, 4, 2], [20.7, 21.2, 15.5]])
    with pytest.raises(ValueError, match="Subscript indices"):
        nm.intensity_contrast_correction(v, [[3.5, 4, 2], [20, 21, 15]], disp=lambda t: None)
    assert nm._crop_slices(np.array([[4.5, 2, 2], [3, 5, 5.9]])) == \
        (slice(0, 0), slice(1, 5), slice(1, 5))         # 4.5:3 is empty: no index, no error
    # no value in the crop: MATLAB disp(crop) then error('The cropped volume is empty')
    nanv = v.copy()
    nanv[:, :, :] = np.nan
    said = []
    with pytest.raises(ValueError, match="The cropped volume is empty"):
        nm.intensity_contrast_correction(nanv, [[3, 3, 3], [6, 6, 6]], disp=said.append)
    assert said == ["     3     3     3\n     6     6     6"]


def test_icc_4d_and_overwrite():
    v = brain((20, 22, 18), seed=5)
    v4 = np.stack([v * 0.9, v, v * 1.1], axis=3)
    out4, p4 = nm.intensity_contrast_correction(v4, None, True, disp=lambda t: None)
    assert out4.shape == v4.shape
    # every estimate comes from the mean over time, summed frame after frame: the 3-D run on it
    # finds the same histogram, start and fit
    mean = ((np.zeros(v.shape) + v4[..., 0]) + v4[..., 1] + v4[..., 2]) / 3
    out3, p3 = nm.intensity_contrast_correction(mean, None, True, disp=lambda t: None)
    for key in ("x", "h", "pinit", "p"):
        np.testing.assert_array_equal(p4[key], p3[key])
    assert p4["noise_sigma2"] == p3["noise_sigma2"]
    I, N = estFilIntGrad(mean)
    sigma2 = p4["noise_sigma2"]
    for f in range(3):
        fr = (v4[..., f] * I) / (I ** 2 + sigma2)
        fr = (fr - p4["mu"]) / np.sqrt(p4["sigma2"])
        fr = np.clip(fr, -4, 4)
        np.testing.assert_allclose(out4[..., f], fr, rtol=0, atol=1e-12)
    # overwrite_input writes into the array given
    w = v.copy()
    res = nm.intensity_contrast_correction(w, None, disp=lambda t: None, overwrite_input=True)
    assert res is w
    np.testing.assert_array_equal(res, nm.intensity_contrast_correction(v, None,
                                                                        disp=lambda t: None))


def test_icc_nan_region_stays_nan():
    v = brain((24, 24, 20), seed=6)
    v[:, :5, :] = np.nan
    out = nm.intensity_contrast_correction(v, None, disp=lambda t: None)
    assert np.all(np.isnan(out[:, :5, :]))
    assert np.isfinite(out[:, 12:, :]).all()


# ----------------------------------------------------------------------------------------------
# mrReduceVolume
# ----------------------------------------------------------------------------------------------
def test_mr_reduce_volume():
    rng = np.random.default_rng(7)
    v = rng.random((31, 26, 17))
    said = []
    vs = np.array([0.699999988079071, 0.699999988079071, 1.0])
    red, rm = nm.mr_reduce_volume(v, vs, 3, "Inplanes", disp=said.append)
    f = np.ceil(np.maximum(1, 3 / vs))                       # [5 5 3]
    np.testing.assert_array_equal(np.diag(rm), np.r_[f, 1])
    full = convXYZsep(v, nm.LPF_REDUCE, nm.LPF_REDUCE, nm.LPF_REDUCE, "repeat", "same")
    np.testing.assert_array_equal(red, full[::5, ::5, ::3])
    assert said == ["Please wait: Inplanes voxel size is [0.699999988079071;0.699999988079071;1]."
                    " Reducing to [3.49999994039536;3.49999994039536;3]..."]
    # nothing below the minimum: the volume itself, eye(4), no message
    same, rm2 = nm.mr_reduce_volume(v, [1, 1, 1], 1, "Volume", disp=said.append)
    assert same is v and np.array_equal(rm2, np.eye(4)) and len(said) == 1
    assert nm.reduction_message([1, 1, 1], 0, "Volume") is None
    np.testing.assert_array_equal(nm.reduction_factor([0.5, 2, 1], 1), [2, 1, 1])


# ----------------------------------------------------------------------------------------------
# interpVolume
# ----------------------------------------------------------------------------------------------
def interp_volume_literal(vol, xform, size, badval=np.nan):
    """interpVolume.m on whole arrays (interp3: render/imgproc.py's)."""
    from mrpytools.render.imgproc import interp3
    S = np.eye(4)
    S[:3, 3] = -1
    X = np.linalg.solve(S, xform) @ S
    y, x, z = np.meshgrid(np.arange(1, size[1] + 1.), np.arange(1, size[0] + 1.),
                          np.arange(1, size[2] + 1.))
    coords = np.vstack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F"),
                        np.ones(x.size)])
    c = X @ coords
    xi, yi, zi = (c[k].reshape(size, order="F") for k in range(3))
    return interp3(vol, yi, xi, zi, "linear", badval)


def test_interp_volume():
    rng = np.random.default_rng(8)
    vol = rng.random((12, 15, 9))
    # identity: every voxel, the last row / column / slice too (on the edge: inside)
    np.testing.assert_array_equal(nm.interp_volume(vol, np.eye(4), vol.shape), vol)
    # an integer shift: out of range -> NaN (or badval)
    T = np.eye(4)
    T[:3, 3] = [2, -1, 1]
    out = nm.interp_volume(vol, T, vol.shape, badval=-7)
    np.testing.assert_array_equal(out[:10, 1:, :8], vol[2:, :14, 1:])
    assert np.all(out[10:] == -7) and np.all(out[:, 0] == -7) and np.all(out[:, :, 8] == -7)
    # a rotation and a scaling, against the literal whole-array version
    th = 0.1
    R = np.array([[np.cos(th), -np.sin(th), 0, 1.3], [np.sin(th), np.cos(th), 0, -0.4],
                  [0, 0, 1.2, 0.6], [0, 0, 0, 1]])
    got = nm.interp_volume(vol, R, (10, 14, 11))
    want = interp_volume_literal(vol, R, (10, 14, 11))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.isnan(got).any()


def test_interp_volume_slabs():
    """A large output is computed slab by slab: the same values as one piece."""
    rng = np.random.default_rng(9)
    vol = rng.random((40, 50, 30))
    R = np.eye(4)
    R[:3, 3] = [0.3, -0.7, 0.45]
    got = nm.interp_volume(vol, R, (180, 170, 23))            # 30600 points a slice: 16 per slab
    want = interp_volume_literal(vol, R, (180, 170, 23))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)


# ----------------------------------------------------------------------------------------------
# imageMosaic, hist2, mutualInformation, clipRange
# ----------------------------------------------------------------------------------------------
def image_mosaic_literal(v1, v2, N=None):
    Ny, Nx, Nz = v1.shape
    if N is None:
        N = int(mlab.mround(max(Ny, Nx) / 15))
    mosaic = np.zeros((Ny, Nx, Nz))
    for k in range(Nz):
        s1 = v1[:, :, k].copy()
        s2 = v2[:, :, k].copy()
        s1[np.isnan(s1)] = 0
        s2[np.isnan(s2)] = 0
        basic = np.block([[np.ones((N, N)), np.zeros((N, N))], [np.zeros((N, N)), np.ones((N, N))]])
        check = np.tile(basic, (int(np.ceil(Ny / N)), int(np.ceil(Nx / N))))[:Ny, :Nx]
        mosaic[:, :, k] = check * s1 + (check == 0) * s2
    return mosaic


def test_image_mosaic():
    rng = np.random.default_rng(10)
    a, b = rng.random((37, 50, 3)), rng.random((37, 50, 3))
    a[1, 2, 0] = np.nan
    np.testing.assert_array_equal(nm.image_mosaic(a, b), image_mosaic_literal(a, b))
    np.testing.assert_array_equal(nm.image_mosaic(a, b, 4), image_mosaic_literal(a, b, 4))
    m = nm.image_mosaic(a, b)
    N = 3                                                    # round(50/15)
    assert m[0, 0, 1] == a[0, 0, 1] and m[0, N, 1] == b[0, N, 1] and m[N, N, 1] == a[N, N, 1]
    assert m[1, 2, 0] == 0
    assert nm.image_mosaic(a[:, :, 0], b[:, :, 0]).shape == (37, 50)
    with pytest.raises(ValueError):
        nm.image_mosaic(np.ones((5, 7)), np.ones((5, 7)))    # N = round(7/15) = 0


def hist2_literal(v1, v2, nbins=None):
    v1 = np.ravel(v1, order="F").astype(float)
    v2 = np.ravel(v2, order="F").astype(float)
    if nbins is None:
        nbins = int(mlab.mround(np.sqrt(len(v1) / 10)))
    h = np.zeros((nbins, nbins))
    thr = len(v1) / 1000
    cnt, val = mlab.hist(v1, 100)
    good = np.flatnonzero(cnt > thr)
    min1, max1 = val[good.min()], val[good.max()]
    cnt, val = mlab.hist(v2, 100)
    good = np.flatnonzero(cnt > thr)
    min2, max2 = val[good.min()], val[good.max()]
    w1 = (max1 - min1) / nbins
    w2 = (max2 - min2) / nbins
    bins = np.column_stack([mlab.mcolon(min1, w1, max1).ravel(),
                            mlab.mcolon(min2, w2, max2).ravel()])
    with np.errstate(invalid="ignore"):
        b1 = mlab.mround((v1 - min1) / w1)
        b2 = mlab.mround((v2 - min2) / w2)
    for i, j in zip(b1, b2):
        if 1 <= i <= nbins and 1 <= j <= nbins:
            h[int(i) - 1, int(j) - 1] += 1
    return h, np.array([w1, w2]), bins


def test_hist2():
    rng = np.random.default_rng(11)
    a = rng.normal(size=(30, 40, 5))
    b = 100 * rng.normal(size=(30, 40, 5)) + 10 + 20 * a
    a[0, 0, 0] = np.nan
    for nb in (None, 17):
        h, w, bins = nm.hist2(a, b, nb)
        hw, ww, binsw = hist2_literal(a, b, nb)
        np.testing.assert_array_equal(h, hw)
        np.testing.assert_array_equal(w, ww)
        np.testing.assert_array_equal(bins, binsw)
    assert nm.hist2(a, b)[0].shape == (24, 24)               # round(sqrt(6000/10))
    with pytest.raises(ValueError, match="Array sizes must be equal"):
        nm.hist2(a, b[:, :, :2])


def test_mutual_information():
    rng = np.random.default_rng(12)
    a = rng.normal(size=20000)
    b = rng.normal(size=20000)
    I, Pab, Pa, Pb = nm.mutual_information(a, b, 0, 30)
    h = hist2_literal(a, b, 30)[0]
    N = h.sum()
    Pa_w, Pb_w, Pab_w = h.sum(0, keepdims=True) / N, h.sum(1, keepdims=True) / N, h / N

    def H(P):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (P * np.log(P)).ravel(order="F")
        return -np.sum(t[np.isfinite(t)])
    np.testing.assert_allclose(I, H(Pa_w) + H(Pb_w) - H(Pab_w), rtol=1e-12)
    np.testing.assert_array_equal(Pab, Pab_w)
    assert Pa.shape == (1, 30) and Pb.shape == (30, 1)
    In = nm.mutual_information(a, b, 1, 30)[0]
    np.testing.assert_allclose(In, (H(Pa_w) + H(Pb_w)) / H(Pab_w), rtol=1e-12)
    assert nm.mutual_information(a, a, 0, 30)[0] > 1 > I     # a with itself: much more
    # MATLAB's default nbins: round(sqrt(length(a)/10)), length the largest dimension
    m = rng.normal(size=(200, 30))
    assert nm.mutual_information(m, m)[1].shape == (4, 4)


def clip_range_literal(image):
    image = np.asarray(image, float)
    thr = image.size / 1000
    cnt, val = mlab.hist(image, 100)
    good = np.flatnonzero(cnt > thr)
    if good.size == 0:
        cmin, cmax = 0.0, 1.0
    else:
        cmin, cmax = val[good.min()], val[good.max()]
    if cmax == cmin:
        cmax = cmax + 1
    return np.array([cmin, cmax])


def test_clip_range():
    rng = np.random.default_rng(13)
    for img in (rng.normal(size=(40, 30, 20)) * 50 + 300, rng.exponential(size=(64, 64, 3)),
                np.round(rng.normal(size=(20, 20, 10)) * 3)):
        np.testing.assert_array_equal(nm.clip_range(img), clip_range_literal(img))
    np.testing.assert_array_equal(nm.clip_range(np.full((4, 4, 4), np.nan)), [0, 1])
    np.testing.assert_array_equal(nm.clip_range(np.full((4, 4, 4), 7.0)), [7, 8])
    np.testing.assert_array_equal(nm.clip_range(np.zeros((0, 3))), [0, 1])
    out = nm.clip_range(np.arange(1000.0))
    assert isinstance(out, np.ndarray) and out.shape == (2,)


def test_chunked_hist_is_mlab_hist():
    """The chunked histogram behind the volumes' statistics is mlab.hist bit for bit -- NaN,
    values on the edges, a constant array, tiny ranges."""
    rng = np.random.default_rng(14)
    cases = [rng.normal(size=5000), np.arange(0, 101.0), np.full(50, 3.0),
             np.r_[rng.normal(size=300), [np.nan] * 20], 1 + 1e-15 * rng.random(100),
             np.round(rng.normal(size=4000) * 4) / 4]
    for v in cases:
        for nb in (1, 7, 100, 256):
            c1, x1 = mlab.hist(v, nb)
            c2, x2 = nm._hist_of_chunks(nm._flat_chunks(v, 137), nb)
            np.testing.assert_array_equal(c1, c2)
            np.testing.assert_array_equal(x1, x2)
