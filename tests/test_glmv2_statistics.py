"""GLM_v2's statistics (analysis/glmv2/statistics.py, adjust.py, estimates.py): getGlmStatistics'
OLS path, transformStatistic's FDR/FWE adjustments and conversions, getEstimates -- synthetic
data with known answers checked against independent computations (least squares by lstsq,
F-tests by nested models, p values from exact finite series in 60-digit decimal arithmetic),
literal transcriptions of the MATLAB code, null simulations, MATLAB's quirks and the fixes, and
MATLAB's own analysis stored in the 7T session (Concatenation/erAnal, read in pieces). The
effective degrees of freedom of a concatenation (the default): the noise model against
concatTSeries' processing of noise and against the full matrices, the statistics against their
definitions, and tools/glmv2_null_simulation.py's false-positive rates on the 7T session."""

import math
import os
import struct
import zlib
from decimal import Decimal, getcontext

import numpy as np
import pytest

from mrpytools.analysis.glmv2 import (convert_statistic, estimate_number_true_h0, f_to_p,
                                      fdr_adjust, fwe_adjust, get_estimates, get_glm_statistics,
                                      hrf_deconvolution, hrf_double_gamma, linear_step_up_fdr,
                                      make_design_matrix, t_equivalent_of_f, t_to_p,
                                      t_upper_quantile, test_design_matrix as null_columns,
                                      transform_statistic)
from mrpytools import specfun
from mrpytools.io.matfile import MatStruct

getcontext().prec = 60


# ------------------------------------------------------------------ exact reference p values
def _t_two_sided_exact(t, nu):
    """P(|T| > |t|) for Student's t with an even number of degrees of freedom: A&S 26.7.3,
    sin(theta) * sum_k (2k-1)!!/(2k)!! cos(theta)^(2k), in 60-digit decimals (cos^2 = nu/(nu+t^2)
    is rational, sin = |t|/sqrt(nu+t^2))."""
    assert nu % 2 == 0
    t = Decimal(repr(abs(float(t))))
    nu_d = Decimal(nu)
    c2 = nu_d / (nu_d + t * t)
    s = t / (nu_d + t * t).sqrt()
    term, total = Decimal(1), Decimal(1)
    for k in range(1, nu // 2):
        term = term * c2 * (2 * k - 1) / (2 * k)
        total += term
    return float(1 - s * total)


def _f_upper_exact(f, d1, d2):
    """P(F(d1, d2) > f) for an even d1: I_x(d2/2, d1/2) = x^(d2/2) sum_{j<d1/2} (a)_j/j! (1-x)^j,
    x = d2/(d2 + d1 f), in 60-digit decimals."""
    assert d1 % 2 == 0
    f = Decimal(repr(float(f)))
    x = Decimal(d2) / (Decimal(d2) + Decimal(d1) * f)
    a = Decimal(d2) / 2
    xa = x ** (d2 // 2) * (x.sqrt() if d2 % 2 else 1)
    term, total = Decimal(1), Decimal(1)
    for j in range(1, d1 // 2):
        term = term * (a + j - 1) / j * (1 - x)
        total += term
    return float(xa * total)


# ------------------------------------------------------------------------- synthetic GLMs
def _design(hrf, n_frames=121, stimvol=None, tr=1.5):
    if stimvol is None:
        stimvol = [np.arange(3, n_frames - 15, 9.0), np.arange(6, n_frames - 15, 11.0),
                   np.arange(10, n_frames - 15, 13.0)]
    d = MatStruct(hrf=hrf, tr=tr, stimvol=stimvol, stimNames=[f"ev{i + 1}" for i in
                                                               range(len(stimvol))],
                  stimDurations=[np.ones(len(s)) for s in stimvol], designSupersampling=1.0,
                  dim=np.array([[1, 1, 1, n_frames]], dtype=float))
    return make_design_matrix(d, None, 0)


def _with_data(d, shape, betas, sigma, rng, baseline=1000.0, nan_voxels=()):
    """d with data = baseline*(1 + (X b + noise)/100): voxel (i,j,k) has the EV weights
    betas[i, j, k] (EVs x components flattened like the scm's columns)."""
    x = np.asarray(d.scm)
    n = x.shape[0]
    b = np.broadcast_to(np.asarray(betas, dtype=float), tuple(shape) + (x.shape[1],))
    y = np.einsum("tk,xyzk->xyzt", x, b) + sigma * rng.standard_normal(tuple(shape) + (n,))
    data = baseline * (1 + y / 100)
    for v in nan_voxels:
        data[v] = np.nan
    out = d.copy(deep=False)
    out.data = data
    out.volumes = np.arange(1, n + 1, dtype=float).reshape(1, -1)
    out.emptyEVcomponents = None
    return out


def _expected(d):
    """The textbook OLS of the percent-signal-change series, independently of the port."""
    x = np.asarray(d.scm)
    n, p = x.shape
    data = np.asarray(d.data, dtype=float)
    ts = data.reshape(-1, n).T
    mu = ts.mean(axis=0)
    ts = 100 * (ts - mu) / mu
    b = np.linalg.lstsq(x, ts, rcond=None)[0]
    res = ts - x @ b
    rss = (res ** 2).sum(axis=0)
    rdf = n - p - 1
    q, r = np.linalg.qr(x)
    r_inv = np.linalg.inv(r)
    cov = r_inv @ r_inv.T
    return dict(b=b, rss=rss, tss=(ts ** 2).sum(axis=0), rdf=rdf, s2=rss / rdf, cov=cov, ts=ts,
                x=x, shape=data.shape[:3])


def _vol(e, a):
    return np.asarray(a).reshape(e["shape"] + np.shape(a)[1:]) if np.ndim(a) > 1 else \
        np.asarray(a).reshape(e["shape"])


def _null_space(r):
    u, s, vt = np.linalg.svd(r)
    rank = int((s > 1e-12 * s.max()).sum())
    return vt[rank:].T


# ------------------------------------------------------------------ estimates, s2, r2, T, F
@pytest.fixture(scope="module")
def canonical():
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    d = _design(hrf, n_frames=122)                 # rdf = 122 - 3 - 1 = 118, even
    rng = np.random.default_rng(11)
    betas = rng.uniform(-3, 3, (6, 5, 2, 3))
    return _with_data(d, (6, 5, 2), betas, 0.8, rng), betas


def test_ols_estimates_s2_r2(canonical):
    d, betas = canonical
    dd, out = get_glm_statistics(d, MatStruct(), 0, "double", 1, warn=print)
    e = _expected(d)
    assert dd.rdf == e["rdf"] == 122 - 3 - 1
    assert dd.ehdr.shape == (6, 5, 2, 3, 1) and dd.ehdr.dtype == np.float64
    got_b = dd.ehdr[..., 0].reshape(-1, 3).T
    assert np.allclose(got_b, e["b"], rtol=1e-12, atol=1e-12)
    assert np.allclose(dd.s2.ravel(), e["s2"], rtol=1e-12)
    assert np.allclose(out.r2.ravel(), 1 - e["rss"] / e["tss"], rtol=1e-12)
    # the estimates recover the simulated weights (percent of the baseline): standardized errors
    se = np.sqrt(np.diag(e["cov"])[:, None] * e["s2"][None, :])
    z = (got_b - betas.reshape(-1, 3).T) / se
    assert np.all(np.abs(z) < 4.5) and abs(np.mean(z ** 2) - 1) < 0.5
    assert "contrast" not in out and "parametricP" not in out and "statistic" not in out


def test_t_tests_against_the_textbook(canonical):
    d, _ = canonical
    c = np.array([[1.0, 0, 0], [1, -1, 0], [0, 1, 1]])
    e = _expected(d)
    for side in ("Both", "Right", "Left"):
        params = MatStruct(contrasts=c, computeTtests=1, numberContrasts=3, tTestSide=side,
                           outputStatistic=1)
        dd, out = get_glm_statistics(d, params, 0, "double", 1, warn=print)
        assert out.contrast.shape == (6, 5, 2, 3) and out.statistic.shape == (6, 5, 2, 3)
        for k in range(3):
            cb = c[k] @ e["b"]
            se = np.sqrt(e["s2"] * (c[k] @ e["cov"] @ c[k]))
            t = cb / se
            assert np.allclose(out.contrast[..., k].ravel(), cb, rtol=1e-11, atol=1e-12)
            want = {"Both": np.abs(t), "Right": t, "Left": -t}[side]
            assert np.allclose(out.statistic[..., k].ravel(), want, rtol=1e-10)
            p_two = np.array([_t_two_sided_exact(v, e["rdf"]) for v in t])
            p_want = {"Both": p_two, "Right": np.where(t > 0, p_two / 2, 1 - p_two / 2),
                      "Left": np.where(t < 0, p_two / 2, 1 - p_two / 2)}[side]
            p_want = np.maximum(p_want, 1e-16)
            got = out.parametricP[..., k].ravel()
            assert np.allclose(got, p_want, rtol=1e-9, atol=3e-16)


def test_f_tests_against_nested_models(canonical):
    d, _ = canonical
    restrictions = [np.array([[1.0, 0, 0], [0, 1, 0]]), np.array([[1.0, -1, 0], [0, 0, 0],
                                                                  [0, 1, -1]]),
                    np.array([[0.0, 0, 1], [1, 1, 0]])]
    params = MatStruct(restrictions=restrictions, fTestNames=["a", "b", "c"], outputStatistic=1)
    dd, out = get_glm_statistics(d, params, 0, "double", 1, warn=print)
    e = _expected(d)
    assert np.array_equal(dd.mdf, [[2, 2, 2]])            # the empty row of the 2nd was dropped
    for k, r in enumerate(restrictions):
        r = r[np.any(r != 0, axis=1)]
        xr = e["x"] @ _null_space(r)                       # the model under H0: R b = 0
        br = np.linalg.lstsq(xr, e["ts"], rcond=None)[0]
        rss_r = ((e["ts"] - xr @ br) ** 2).sum(axis=0)
        f = ((rss_r - e["rss"]) / r.shape[0]) / (e["rss"] / e["rdf"])
        assert np.allclose(out.statistic[..., k].ravel(), f, rtol=1e-9)
        p = np.maximum([_f_upper_exact(v, 2, e["rdf"]) for v in f], 1e-16)
        assert np.allclose(out.parametricP[..., k].ravel(), p, rtol=1e-9, atol=3e-16)


def test_contrasts_and_f_tests_together(canonical):
    d, _ = canonical
    params = MatStruct(contrasts=np.array([[1.0, 0, -1]]), computeTtests=1, numberContrasts=1,
                       restrictions=[np.eye(3)], outputStatistic=1)
    dd, out = get_glm_statistics(d, params, 0, "double", 1, warn=print)
    assert out.statistic.shape[-1] == 2 and out.parametricP.shape[-1] == 2
    _, alone = get_glm_statistics(d, MatStruct(restrictions=[np.eye(3)], outputStatistic=1), 0,
                                  "double", 1)
    assert np.array_equal(out.statistic[..., 1], alone.statistic[..., 0])
    assert np.array_equal(out.parametricP[..., 1], alone.parametricP[..., 0])
    # a contrast without computeTtests: its estimate, no T (NaN p for it)
    params2 = MatStruct(contrasts=np.array([[1.0, 0, -1]]), computeTtests=0, numberContrasts=1,
                        restrictions=[np.eye(3)])
    _, out2 = get_glm_statistics(d, params2, 0, "double", 1)
    assert np.all(np.isnan(out2.parametricP[..., 0]))
    assert np.array_equal(out2.parametricP[..., 1], out.parametricP[..., 1])
    assert np.array_equal(out2.contrast, out.contrast)
    assert "statistic" not in out2


def test_one_row_f_is_the_square_of_t(canonical):
    d, _ = canonical
    c = np.array([[1.0, -2, 0.5]])
    _, out = get_glm_statistics(d, MatStruct(contrasts=c, computeTtests=1, numberContrasts=1,
                                             restrictions=[c], outputStatistic=1), 0, "double", 1)
    t, f = out.statistic[..., 0], out.statistic[..., 1]
    assert np.allclose(t ** 2, f, rtol=1e-12)
    assert np.allclose(out.parametricP[..., 0], out.parametricP[..., 1], rtol=1e-9, atol=3e-16)


# ------------------------------------------------------------------------ the 'Or' combination
@pytest.fixture(scope="module")
def two_components():
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), 1.5, 0.75, True)
    d = _design(hrf)
    rng = np.random.default_rng(5)
    betas = rng.uniform(-2, 2, (5, 4, 2, 6))
    return _with_data(d, (5, 4, 2), betas, 1.0, rng)


def test_or_contrasts_are_f_tests(two_components):
    """'Or' with both components tested: each contrast is the F-test of kron(c, eye(2)) (one row
    per component, weights ignored), checked against nested models; MATLAB's "T" is sqrt(F), the
    port's the T with the F-test's two-sided p."""
    d = two_components
    c = np.array([[1.0, -1, 0], [0, 0, 1]])
    base = MatStruct(contrasts=c, computeTtests=1, numberContrasts=2, outputStatistic=1,
                     componentsCombination="Or", componentsToTest=np.array([[1.0, 2.0]]))
    dd, out = get_glm_statistics(d, base, 0, "double", 1)
    ddm, outm = get_glm_statistics(d, base, 0, "double", 1, or_t_statistic="sqrtF")
    assert "contrast" not in out                     # no T-test contrasts left
    assert dd.mdf.shape == (1, 0)                    # MATLAB drops the contrasts' mdf
    assert np.array_equal(out.parametricP, outm.parametricP)
    e = _expected(d)
    assert e["rdf"] == 114
    for k in range(2):
        r = np.kron(c[k:k + 1], np.eye(2))
        xr = e["x"] @ _null_space(r)
        br = np.linalg.lstsq(xr, e["ts"], rcond=None)[0]
        rss_r = ((e["ts"] - xr @ br) ** 2).sum(axis=0)
        f = ((rss_r - e["rss"]) / 2) / (e["rss"] / e["rdf"])
        assert np.allclose(outm.statistic[..., k].ravel(), np.sqrt(f), rtol=1e-9)   # MATLAB
        p_f = np.array([_f_upper_exact(v, 2, e["rdf"]) for v in f])
        assert np.allclose(out.parametricP[..., k].ravel(), np.maximum(p_f, 1e-16), rtol=1e-9,
                           atol=3e-16)
        t_eq = out.statistic[..., k].ravel()
        p_t = np.array([_t_two_sided_exact(v, e["rdf"]) for v in t_eq])
        assert np.allclose(p_t, p_f, rtol=1e-9, atol=1e-300)          # the same two-sided p
        assert np.all(t_eq >= 0)


def test_or_with_one_component_is_add(two_components):
    d = two_components
    c = np.array([[1.0, -1, 0]])
    p_or = MatStruct(contrasts=c, computeTtests=1, numberContrasts=1, outputStatistic=1,
                     componentsCombination="Or", componentsToTest=np.array([[0.0, 1.0]]))
    p_add = MatStruct(contrasts=c, computeTtests=1, numberContrasts=1, outputStatistic=1,
                      componentsCombination="Add", componentsToTest=np.array([[0.0, 1.0]]))
    _, o1 = get_glm_statistics(d, p_or, 0, "double", 1)
    _, o2 = get_glm_statistics(d, p_add, 0, "double", 1)
    assert np.array_equal(o1.statistic, o2.statistic) and "contrast" in o1


def test_add_weights_components(two_components):
    d = two_components
    w = np.array([[1.0, 0.5]])
    c = np.array([[1.0, 0, 0]])
    _, out = get_glm_statistics(d, MatStruct(contrasts=c, computeTtests=1, numberContrasts=1,
                                             componentsCombination="Add", componentsToTest=w),
                                0, "double", 1)
    e = _expected(d)
    assert np.allclose(out.contrast[..., 0].ravel(), np.kron(c, w) @ e["b"], rtol=1e-11,
                       atol=1e-12)


def _null_d(hrf, rng, shape=(40, 25, 10), n_frames=121):
    d = _design(hrf, n_frames=n_frames)
    out = d.copy(deep=False)
    out.data = 1000 + rng.standard_normal(shape + (n_frames,))
    out.volumes = np.arange(1, n_frames + 1, dtype=float).reshape(1, -1)
    out.emptyEVcomponents = None
    return out


def test_null_distributions_and_the_or_claim():
    """10000 null voxels: two-sided T-tests ('Add') and F-tests reject ~5% at p < 0.05; in 'Or'
    mode MATLAB's "T" = sqrt(F) with 2 components exceeds the two-sided 5% t value in ~2.2%
    (P(F(2,rdf) > t^2)), with 8 components in ~0.04% -- not a T; the port's T (the same
    two-sided p) in ~5%."""
    rng = np.random.default_rng(99)
    _, hrf2 = hrf_double_gamma(MatStruct(includeDerivative=1), 1.5, 0.75, True)
    d = _null_d(hrf2, rng)
    c = np.array([[1.0, -1, 0]])
    base = dict(contrasts=c, computeTtests=1, numberContrasts=1, outputStatistic=1)
    _, add = get_glm_statistics(d, MatStruct(base, componentsCombination="Add",
                                             restrictions=[np.eye(3)]), 0, "double", 1)
    rdf = 121 - 6 - 1
    tc = float(t_upper_quantile(np.array([0.025]), rdf)[0])
    n = d.data.size // d.data.shape[-1]
    tol = 4 * math.sqrt(0.05 * 0.95 / n)
    assert abs(np.mean(add.parametricP[..., 0] < 0.05) - 0.05) < tol
    assert abs(np.mean(add.parametricP[..., 1] < 0.05) - 0.05) < tol
    assert abs(np.mean(add.statistic[..., 0] > tc) - 0.05) < tol
    _, port = get_glm_statistics(d, MatStruct(base, componentsCombination="Or"), 0, "double", 1)
    _, mat = get_glm_statistics(d, MatStruct(base, componentsCombination="Or"), 0, "double", 1,
                                or_t_statistic="sqrtF")
    assert abs(np.mean(port.statistic > tc) - 0.05) < tol
    want = float(specfun.fcdf(tc ** 2, 2, rdf, "upper"))
    assert abs(want - 0.0225) < 0.002
    assert abs(np.mean(mat.statistic > tc) - want) < 4 * math.sqrt(want * (1 - want) / n)
    _, hrf8 = hrf_deconvolution(MatStruct(hdrlenS=12.0), 1.5, None, True)
    d8 = _null_d(hrf8, rng)
    _, mat8 = get_glm_statistics(d8, MatStruct(base, componentsCombination="Or"), 0, "double", 1,
                                 or_t_statistic="sqrtF")
    _, port8 = get_glm_statistics(d8, MatStruct(base, componentsCombination="Or"), 0, "double", 1)
    rdf8 = 121 - 24 - 1
    tc8 = float(t_upper_quantile(np.array([0.025]), rdf8)[0])
    assert np.mean(mat8.statistic > tc8) < 0.002
    assert abs(np.mean(port8.statistic > tc8) - 0.05) < tol


def test_t_quantile_and_equivalent():
    q = np.array([0.5, 0.25, 0.025, 1e-3, 1e-8, 1e-15, 1e-40, 1e-200, 1e-300])
    for nu in (3.0, 10.0, 114.0, 1611.0):
        t = t_upper_quantile(q, nu)
        back = np.asarray(specfun.t_upper_tail(t, nu), dtype=float)
        assert t[0] == 0
        # (as accurate as the tail function: ~1e-13, ~3e-12 for t = 1e100 at 3 df)
        assert np.allclose(back[1:], q[1:], rtol=1e-10, atol=0)
    # mdf = 1: the T of an F is sqrt(F)
    f = np.array([0.0, 0.5, 4.0, 30.0, 400.0])
    assert np.allclose(t_equivalent_of_f(f, 1.0, 114.0), np.sqrt(f), rtol=1e-12, atol=1e-14)
    assert np.isnan(t_equivalent_of_f(np.array([np.nan]), 2.0, 50.0)[0])
    huge = t_equivalent_of_f(np.array([1e6]), 3.0, 100.0)
    assert np.isfinite(huge).all()


def _t_quantile_strict(q, nu):
    """The first version's t_upper_quantile (Newton to 4 eps on every value, all values every
    iteration): the reference the faster stopping rule must agree with."""
    from mrpytools.analysis.glmv2.statistics import _t_log_pdf
    q = np.asarray(q, dtype=float)
    z = -np.asarray(specfun.norminv(q), dtype=float)
    t = np.maximum(z + (z ** 3 + z) / (4 * nu) + (5 * z ** 5 + 16 * z ** 3 + 3 * z)
                   / (96 * nu * nu), 0.0)
    lo, hi, log_q = np.zeros(q.shape), np.full(q.shape, np.inf), np.log(q)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        for _ in range(100):
            u = np.asarray(specfun.t_upper_tail(t, nu), dtype=float)
            lo = np.where(u > q, np.maximum(lo, t), lo)
            hi = np.where(u <= q, np.minimum(hi, t), hi)
            log_u = np.log(np.maximum(u, 1e-323))
            new = t + (log_u - log_q) * np.exp(log_u - _t_log_pdf(t, nu))
            bad = ~np.isfinite(new) | (new <= lo) | (new >= hi)
            new = np.where(bad, np.where(np.isfinite(hi), (lo + hi) / 2,
                                         np.maximum(2 * t, t + 1)), new)
            done = np.abs(new - t) <= 4 * np.finfo(float).eps * np.maximum(np.abs(new), 1e-300)
            t = new
            if np.all(done):
                break
    return np.where(q == 0.5, 0.0, t)


def test_t_quantile_stops_at_the_tail_accuracy(monkeypatch):
    """Finding 5: each value is iterated only until its Newton step is below 1e-12 relative --
    a few tail evaluations per value at GLM degrees of freedom (the first version took 35-61
    iterations of every value) -- and the results are the strict iteration's to ~1e-12."""
    import mrpytools.analysis.glmv2.statistics as st
    rng = np.random.default_rng(3)
    q = np.concatenate([10 ** -rng.uniform(0.31, 300, 3000), [0.5, 0.4999999, 0.25, 1e-300]])
    calls = []
    real = specfun.t_upper_tail

    def counting(t, nu):
        calls.append(np.size(t))
        return real(t, nu)

    for nu, max_per_value in ((1593.0, 4.0), (1611.0, 4.0), (114.0, 7.0), (10.0, 25.0)):
        calls.clear()
        monkeypatch.setattr(st.specfun, "t_upper_tail", counting)
        got = st.t_upper_quantile(q, nu)
        monkeypatch.setattr(st.specfun, "t_upper_tail", real)
        assert sum(calls) / q.size <= max_per_value, (nu, sum(calls) / q.size)
        want = _t_quantile_strict(q, nu)
        assert got[q == 0.5][0] == 0.0
        big = want > 1e-3
        assert np.allclose(got[big], want[big], rtol=2e-12, atol=0)
        assert np.allclose(got[~big], want[~big], rtol=0, atol=1e-14)


# --------------------------------------- effective degrees of freedom for a concatenation (D1)
def _concat_info(lengths, tr=1.5, cutoff=0.01, filter_type="Detrend and highpass",
                 projection=False, rng=None):
    from mrpytools.analysis.signalproc import hipass_filter
    ends = np.cumsum(lengths)
    runs = np.stack([ends - np.asarray(lengths) + 1, ends], axis=1).astype(float)
    ci = MatStruct(runTransition=runs, filterType=filter_type)
    if filter_type == "Detrend and highpass":
        ci.hipassfilter = np.empty((1, len(lengths)), dtype=object)
        for r, m in enumerate(lengths):
            ci.hipassfilter[0, r] = hipass_filter(m, tr, cutoff).reshape(1, -1)
    if projection:
        rng = rng or np.random.default_rng(0)
        ci.projection = np.empty((1, len(lengths)), dtype=object)
        for r, m in enumerate(lengths):
            v = rng.standard_normal(m)
            v -= v.mean()
            ci.projection[0, r] = MatStruct(sourceName="roi",
                                            sourceMeanVector=(v / np.linalg.norm(v)).reshape(1, -1))
    return ci


def _concat_tseries(raw, ci, percent_signal=True):
    """What concatTSeries does to each run of raw (voxels x frames): the port's validated
    filter code, projectOutMeanVector's detrend and projection, the division by the mean."""
    from mrpytools.analysis.signalproc import apply_hipass, event_related_detrend
    out = np.array(raw, dtype=float)
    runs = np.asarray(ci.runTransition, dtype=int)
    kind = str(ci.filterType).lower()
    for r, (a, b) in enumerate(runs):
        x = out[:, a - 1:b]
        if kind == "detrend and highpass":
            x = apply_hipass(x, np.asarray(ci.hipassfilter[0, r], dtype=float).ravel())
        elif kind == "detrend only":
            x = event_related_detrend(x.T).T
        if "projection" in ci:
            smv = np.asarray(ci.projection[0, r].sourceMeanVector, dtype=float).ravel()
            x = event_related_detrend(x.T).T
            x = x - np.outer(x @ smv, smv)
        if percent_signal:
            x = x / x.mean(axis=1, keepdims=True)
        out[:, a - 1:b] = x
    return out


@pytest.mark.parametrize("filter_type,projection,percent",
                         [("Detrend and highpass", False, True), ("Detrend only", False, True),
                          ("None", False, True), ("Detrend and highpass", True, True),
                          ("Detrend and highpass", False, False)])
def test_noise_model_is_concat_tseries_linear_part(filter_type, projection, percent):
    """K_r e is what concatTSeries makes of noise e around a baseline (to first order in
    noise/baseline: a baseline of 1e7 makes the rest 1e-7)."""
    from mrpytools.analysis.glmv2 import preprocessing_noise_model
    rng = np.random.default_rng(12)
    lengths = [40, 52, 47]
    ci = _concat_info(lengths, filter_type=filter_type, projection=projection, rng=rng)
    model = preprocessing_noise_model(ci, percent_signal=percent)
    assert model.n_frames == sum(lengths) and model.filter_type == filter_type
    assert model.projection == projection and model.percent_signal == percent
    base = 1e7
    e = rng.standard_normal((5, sum(lengths)))
    got = _concat_tseries(base + e, ci, percent)
    for r, (a, b) in enumerate(np.asarray(ci.runTransition, dtype=int)):
        k = model.operators[r]
        lin = (e[:, a - 1:b] @ k.T)
        want = 1 + lin / base if percent else base + lin
        assert np.allclose(got[:, a - 1:b], want, rtol=0, atol=1e-12 if percent else 1e-6)
    v = model.covariance()
    assert np.allclose(v, v.T) and v.shape == (sum(lengths),) * 2


def _brute_force(model, x, volumes=None):
    n_all = model.n_frames
    sel = np.arange(n_all) if volumes is None else np.asarray(volumes)
    n = sel.size
    b = model.covariance()[np.ix_(sel, sel)]
    c = np.eye(n) - np.ones((n, n)) / n
    v = c @ b @ c
    g = np.linalg.inv(x.T @ x)
    r = np.eye(n) - x @ g @ x.T
    rv = r @ v
    return dict(traceRV=np.trace(rv), traceRVRV=np.sum(rv * rv.T),
                betaCovariance=g @ x.T @ v @ x @ g), g


@pytest.mark.parametrize("percent", [True, False])
def test_noise_model_statistics_against_the_full_matrices(percent):
    from mrpytools.analysis.glmv2 import noise_model_statistics, preprocessing_noise_model
    rng = np.random.default_rng(13)
    ci = _concat_info([30, 41, 35], projection=True, rng=rng)
    model = preprocessing_noise_model(ci, percent_signal=percent)
    x = rng.standard_normal((106, 5))
    for design in (x - x.mean(axis=0), x):            # zero-mean columns, and not
        want, g = _brute_force(model, design)
        got = noise_model_statistics(model, design, g)
        for k in ("traceRV", "traceRVRV"):
            assert got[k] == pytest.approx(want[k], rel=1e-12), k
        assert np.allclose(got["betaCovariance"], want["betaCovariance"], rtol=1e-11,
                           atol=1e-15)
        assert got["rdf"] == pytest.approx(want["traceRV"] ** 2 / want["traceRVRV"], rel=1e-12)
    # a subset of the frames (d.volumes)
    vols = np.sort(rng.choice(106, 90, replace=False))
    want, g = _brute_force(model, x[vols], vols)
    got = noise_model_statistics(model, x[vols], g, vols)
    assert got["traceRV"] == pytest.approx(want["traceRV"], rel=1e-12)
    assert got["traceRVRV"] == pytest.approx(want["traceRVRV"], rel=1e-12)


def test_effective_df_without_preprocessing_is_matlabs():
    """With nothing done to the runs but getGlmStatistics' own mean removal (V = C) the model's
    trace(RV), Satterthwaite's rdf and the sandwich are n - p - 1, n - p - 1 and (X'X)^-1: the
    -1 of MATLAB's rdf is this model's."""
    from mrpytools.analysis.glmv2 import noise_model_statistics, preprocessing_noise_model
    ci = _concat_info([50, 60], filter_type="None")
    model = preprocessing_noise_model(ci, percent_signal=False)
    x = np.random.default_rng(1).standard_normal((110, 4))
    x -= x.mean(axis=0)
    g = np.linalg.inv(x.T @ x)
    got = noise_model_statistics(model, x, g)
    assert got["traceRV"] == pytest.approx(110 - 4 - 1, rel=1e-13)
    assert got["rdf"] == pytest.approx(110 - 4 - 1, rel=1e-13)
    assert np.allclose(got["betaCovariance"], g, rtol=1e-12)
    # percent signal per run: each run's mean is removed, n - p - nRuns
    model = preprocessing_noise_model(ci, percent_signal=True)
    xr = x.copy()
    xr[:50] -= xr[:50].mean(axis=0)
    xr[50:] -= xr[50:].mean(axis=0)
    got = noise_model_statistics(model, xr, np.linalg.inv(xr.T @ xr))
    assert got["traceRV"] == pytest.approx(110 - 4 - 2, rel=1e-13)


@pytest.fixture(scope="module")
def concatenation():
    """A synthetic concatenation: 3 runs (64, 70, 58 frames) filtered by concatTSeries, a
    canonical design with highpassDesign, data with signal (12 x 10 x 2 voxels)."""
    rng = np.random.default_rng(21)
    lengths = [64, 70, 58]
    ci = _concat_info(lengths)
    n = sum(lengths)
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    stimvol = [np.sort(rng.choice(np.arange(1, n - 10), 14, replace=False)).astype(float)
               for _ in range(3)]
    d = MatStruct(hrf=hrf, tr=1.5, stimvol=stimvol, stimNames=["a", "b", "c"],
                  stimDurations=[np.ones(s.size) for s in stimvol], designSupersampling=1.0,
                  dim=np.array([[12, 10, 2, n]], dtype=float), concatInfo=ci)
    sp = MatStruct(acquisitionDelay=0.75, highpassDesign=1.0, estimationSupersampling=1.0)
    d = make_design_matrix(d, MatStruct(scanParams=[sp]), 0, 1)
    x = np.asarray(d.scm)
    betas = rng.uniform(-2, 2, (12 * 10 * 2, 3))
    raw = 1000 * (1 + (betas @ x.T) / 100) + rng.standard_normal((240, n)) * 8
    data = _concat_tseries(raw, ci).reshape(12, 10, 2, n)
    d.data = data
    d.volumes = np.arange(1, n + 1, dtype=float).reshape(1, -1)
    d.emptyEVcomponents = None
    return d


def test_effective_statistics_are_their_definitions(concatenation):
    """s2 = RSS/trace(RV), T = c'b/sqrt(s2 c'Sigma c) with Sigma the sandwich, F the Wald form
    (Rb)'(R Sigma R')^-1 (Rb)/(q s2), p from t / F with Satterthwaite's rdf (MATLAB's
    1 - cdf arithmetic); 'matlab' keeps n - p - 1 and (X'X)^-1; estimates and r2 the same."""
    from mrpytools.analysis.glmv2 import noise_model_statistics, preprocessing_noise_model
    d = concatenation
    c = np.array([[1.0, 0, 0], [1, -1, 0]])
    restr = [np.eye(3), np.array([[1.0, -1, 0], [0, 1, -1]])]
    params = MatStruct(contrasts=c, computeTtests=1, numberContrasts=2, restrictions=restr,
                       outputStatistic=1)
    de, oe = get_glm_statistics(d, params, 0, "double", 1, warn=print)
    dm, om = get_glm_statistics(d, params, 0, "double", 1, warn=print, rdf_mode="matlab")
    assert "noiseModel" not in dm and dm.rdf == 192 - 3 - 1
    assert np.array_equal(de.ehdr, dm.ehdr) and np.array_equal(oe.r2, om.r2)
    assert np.array_equal(oe.contrast, om.contrast)
    x = np.asarray(d.scm)
    g = np.linalg.inv(x.T @ x)
    nm = noise_model_statistics(preprocessing_noise_model(d.concatInfo), x, g)
    assert de.rdf == pytest.approx(nm["rdf"], rel=1e-14)
    assert de.noiseModel.traceRV == pytest.approx(nm["traceRV"], rel=1e-14)
    assert 192 - 3 - 3 * 9 < nm["traceRV"] < 192 - 3 - 3      # ~9 per run lost to the filter
    e = _expected(d)
    sigma = nm["betaCovariance"]
    s2 = e["rss"] / nm["traceRV"]
    assert np.allclose(de.s2.ravel(), s2, rtol=1e-12)
    for k in range(2):
        t = (c[k] @ e["b"]) / np.sqrt(s2 * (c[k] @ sigma @ c[k]))
        assert np.allclose(oe.statistic[..., k].ravel(), np.abs(t), rtol=1e-10)
        p = np.maximum(2 * (1 - np.asarray(specfun.tcdf(np.abs(t), nm["rdf"]))), 1e-16)
        assert np.allclose(oe.parametricP[..., k].ravel(), p, rtol=1e-9, atol=3e-16)
    for k, r in enumerate(restr):
        rb = r @ e["b"]
        w = np.linalg.solve(r @ sigma @ r.T, rb)
        f = np.sum(rb * w, axis=0) / r.shape[0] / s2
        assert np.allclose(oe.statistic[..., 2 + k].ravel(), f, rtol=1e-9)
        p = np.maximum(1 - np.asarray(specfun.fcdf(f, r.shape[0], nm["rdf"])), 1e-16)
        assert np.allclose(oe.parametricP[..., 2 + k].ravel(), p, rtol=1e-9, atol=3e-16)
    # 'Or' on two components: the contrasts' F-tests and their T equivalents use the same rdf
    two = MatStruct(contrasts=c, computeTtests=1, numberContrasts=2, outputStatistic=1,
                    componentsCombination="Or", componentsToTest=np.array([[1.0, 1.0]]))
    _, hrf2 = hrf_double_gamma(MatStruct(includeDerivative=1), 1.5, 0.75, True)
    d2 = d.copy(deep=False)
    d2.hrf = hrf2
    sp = MatStruct(acquisitionDelay=0.75, highpassDesign=1.0, estimationSupersampling=1.0)
    d2 = make_design_matrix(d2, MatStruct(scanParams=[sp]), 0, 1)
    dd2, o2 = get_glm_statistics(d2, two, 0, "double", 1)
    pt = 2 * np.asarray(specfun.t_upper_tail(o2.statistic, dd2.rdf), dtype=float)
    ok = np.asarray(o2.parametricP) > 1e-12
    assert np.allclose(pt[ok], np.asarray(o2.parametricP)[ok], rtol=1e-8)


def test_effective_estimates_use_the_stored_covariance(concatenation):
    """getEstimates' standard errors of an effective-df analysis: sqrt(s2 diag(c Sigma c'))."""
    d = concatenation
    dd, _ = get_glm_statistics(d, MatStruct(), 0, "double", 1)
    sigma = np.asarray(dd.noiseModel.betaCovariance)
    ed = MatStruct(ehdr=dd.ehdr, s2=dd.s2, scm=d.scm, nhdr=d.nhdr,
                   nHrfComponents=d.nHrfComponents, tr=1.5, hrf=d.hrf, actualhrf=d.hrf,
                   dim=np.array([[12, 10, 2, 192.0]]), acquisitionDelay=0.75,
                   emptyEVcomponents=None, noiseModel=dd.noiseModel)
    c = np.array([[1.0, -1, 0]])
    lin = np.array([1, 50, 133, 240])
    est, _ = get_estimates(ed, MatStruct(contrasts=c, componentsToTest=np.ones((1, 1)),
                                         componentsCombination="Add", covCorrection=0), lin)
    s2 = np.asarray(dd.s2).ravel(order="F")[lin - 1]
    assert np.allclose(est.betaSte[:, 0, :], np.sqrt(np.diag(sigma)[:, None] * s2), rtol=1e-12)
    assert np.allclose(est.contrastBetaSte[0, 0, :], np.sqrt((c @ sigma @ c.T).item() * s2),
                       rtol=1e-12)
    hrf = np.asarray(d.hrf)
    big = np.kron(np.eye(3), hrf)
    hs = np.diag(big @ sigma @ big.T).reshape(hrf.shape[0], 3, order="F")
    want = np.sqrt(hs[:, :, None] * s2[None, None, :])
    assert np.allclose(est.hdrSte, np.where(want == 0, np.nan, want), rtol=1e-12,
                       equal_nan=True)
    # without the stored model (a MATLAB-made analysis): (X'X)^-1
    ed.rmfield("noiseModel")
    est_m, _ = get_estimates(ed, MatStruct(componentsCombination="Add", covCorrection=0), lin)
    g = np.linalg.inv(np.asarray(d.scm).T @ np.asarray(d.scm))
    assert np.allclose(est_m.betaSte[:, 0, :], np.sqrt(np.diag(g)[:, None] * s2), rtol=1e-10)


def test_effective_df_falls_back_to_matlab_with_a_warning(canonical):
    """No concatInfo: MATLAB's numbers bit for bit, no noiseModel; a concatInfo that cannot be
    modelled (a filter of the wrong length, frames that do not match) warns and keeps them."""
    d, _ = canonical
    params = MatStruct(contrasts=np.eye(3), computeTtests=1, numberContrasts=3,
                       restrictions=[np.eye(3)], outputStatistic=1)
    d1, o1 = get_glm_statistics(d, params, 0, "double", 1)
    d2, o2 = get_glm_statistics(d, params, 0, "double", 1, rdf_mode="matlab")
    assert "noiseModel" not in d1 and d1.rdf == d2.rdf == 122 - 3 - 1
    for k in ("statistic", "parametricP", "r2", "contrast"):
        assert np.array_equal(o1[k], o2[k])
    assert np.array_equal(d1.s2, d2.s2)
    bad = d.copy(deep=False)
    bad.concatInfo = _concat_info([60, 62])
    bad.concatInfo.hipassfilter[0, 1] = np.ones((1, 61))
    warned = []
    d3, o3 = get_glm_statistics(bad, params, 0, "double", 1, warn=warned.append)
    assert any("wrong-sized high-pass filter" in w for w in warned)
    assert "noiseModel" not in d3 and np.array_equal(o3.parametricP, o1.parametricP)
    other = d.copy(deep=False)
    other.concatInfo = _concat_info([60, 70])                 # 130 frames for 122
    warned.clear()
    d4, _ = get_glm_statistics(other, params, 0, "double", 1, warn=warned.append)
    assert any("130 frames, the data 122" in w for w in warned) and d4.rdf == 118
    with pytest.raises(ValueError, match="rdf_mode"):
        get_glm_statistics(d, params, 0, "double", 1, rdf_mode="exact")


def test_effective_df_needs_residual_degrees_of_freedom(concatenation):
    """A design with as many columns as frames (a single-trial model: n - p - 1 <= 0) keeps
    MATLAB's numbers -- no noise model, no p x p products."""
    d = concatenation.copy(deep=False)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((192, 191))
    d.scm = x - x.mean(axis=0)
    d.nhdr = 191.0
    d.nHrfComponents = 1.0
    d.data = np.asarray(concatenation.data)[:2, :2]
    dd, _ = get_glm_statistics(d, MatStruct(), 0, "double", 1, warn=lambda m: None)
    assert "noiseModel" not in dd and dd.rdf == 0.0


def _null_simulation_module():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "tools", "glmv2_null_simulation.py")
    spec = importlib.util.spec_from_file_location("glmv2_null_simulation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.session
def test_null_simulation_on_the_7t_concatenation(er_session_dir):
    """D1 validated: 20000 null voxels through the 7T session's own preprocessing and designs
    (tools/glmv2_null_simulation.py; 200000 voxels give the numbers of docs/differences.md):
    with the effective degrees of freedom every test rejects its nominal rate within 4.5
    binomial standard errors at .05, .01 and .001 and s2 is unbiased; MATLAB's s2 is low by
    trace(RV)/(n - p - 1) and its 68-row deconvolution F-test rejects ~9% at .05."""
    sim = _null_simulation_module()
    d = sim.load_concatenation(er_session_dir)
    res = sim.simulate(d, 20000, seed=20261128)
    for name, r in res.items():
        n = r["n"]
        eff, mat = r["effective"], r["matlab"]
        assert abs(eff["s2"] - 1) < 0.005, name
        assert mat["s2"] == pytest.approx(eff["traceRV"] / (1680 - mat["p"] - 1), rel=0.005)
        for j, a in enumerate(sim.ALPHAS):
            se = math.sqrt(a * (1 - a) / n)
            dev = (eff["reject"][:, j] - a) / se
            assert np.all(np.abs(dev) < 4.5), (name, a, eff["reject"][:, j])
    dec = res["deconvolution"]
    k = dec["tests"].index("F 68 rows eye(4)")
    assert dec["matlab"]["reject"][k, 0] > 0.075 and abs(dec["effective"]["reject"][k, 0]
                                                          - 0.05) < 0.007

# ---------------------------------------------------------------- MATLAB's p value arithmetic
def test_t2p_f2p_are_matlabs():
    t = np.array([0.5, 2.0, 9.0, 40.0, np.nan])
    p = t_to_p(t, 100.0, "Both")
    lit = 2 * (1 - np.asarray(specfun.tcdf(t, 100.0), dtype=float))   # T2p written out
    lit = np.maximum(lit, 1e-16)
    lit[np.isnan(t)] = np.nan
    assert np.array_equal(p, lit, equal_nan=True)
    assert p[3] == 1e-16                                                # floored
    assert t_to_p(np.array([-2.0]), 100.0, "Right")[0] == pytest.approx(
        1 - specfun.tcdf(-2.0, 100.0))
    f = np.array([[1.0, 3.0], [100.0, np.nan]])
    pf = f_to_p(f, 50.0, [2.0, 3.0])
    assert pf[0, 1] == pytest.approx(1 - specfun.fcdf(3.0, 3.0, 50.0))
    assert pf[1, 0] == 1e-16 and np.isnan(pf[1, 1])


# ------------------------------------------------------------------------ data and precision
def test_nan_voxels_stay_nan_and_others_unchanged(canonical):
    d, betas = canonical
    dn = d.copy(deep=False)
    data = np.array(d.data)
    data[2, 3, 1, :] = np.nan
    data[0, 0, 0, :] = 0.0                                       # mean 0: 0/0
    dn.data = data
    params = MatStruct(contrasts=np.eye(3), computeTtests=1, numberContrasts=3,
                       restrictions=[np.eye(3)])
    d1, o1 = get_glm_statistics(d, params, 0, "double", 1)
    d2, o2 = get_glm_statistics(dn, params, 0, "double", 1)
    for v in ((2, 3, 1), (0, 0, 0)):
        assert np.all(np.isnan(d2.ehdr[v])) and np.isnan(o2.r2[v]) and np.isnan(d2.s2[v])
        assert np.all(np.isnan(o2.parametricP[v]))
    mask = np.ones(o1.r2.shape, dtype=bool)
    mask[2, 3, 1] = mask[0, 0, 0] = False
    assert np.array_equal(o1.r2[mask], o2.r2[mask])
    assert np.array_equal(o1.parametricP[mask], o2.parametricP[mask])


def test_blocks_of_slices_give_the_same_numbers(canonical):
    """MATLAB computes slice by slice and row by row: a block of slices or one slice at a time
    gives the same numbers, bit for bit."""
    d, _ = canonical
    params = MatStruct(contrasts=np.eye(3), computeTtests=1, numberContrasts=3,
                       restrictions=[np.eye(3)], outputStatistic=1)
    dall, oall = get_glm_statistics(d, params, 0, "double", 1)
    for z in range(2):
        dz = d.copy(deep=False)
        dz.data = d.data[:, :, z:z + 1, :]
        ddz, oz = get_glm_statistics(dz, params, 0, "double", 1)
        assert np.array_equal(ddz.ehdr, dall.ehdr[:, :, z:z + 1])
        assert np.array_equal(oz.r2, oall.r2[:, :, z:z + 1])
        assert np.array_equal(oz.statistic, oall.statistic[:, :, z:z + 1])
        assert np.array_equal(oz.parametricP, oall.parametricP[:, :, z:z + 1])


def test_single_precision(canonical):
    d, _ = canonical
    ds = d.copy(deep=False)
    ds.data = np.asarray(d.data, dtype=np.float32)
    params = MatStruct(contrasts=np.eye(3), computeTtests=1, numberContrasts=3,
                       restrictions=[np.eye(3)], outputStatistic=1)
    d1, o1 = get_glm_statistics(d, params, 0, "double", 1)
    d2, o2 = get_glm_statistics(ds, params, 0, "single", 1)
    for a in (d2.ehdr, d2.s2, o2.r2, o2.contrast, o2.statistic, o2.parametricP):
        assert a.dtype == np.float32
    assert np.allclose(d2.ehdr, d1.ehdr, rtol=1e-3, atol=1e-3)
    assert np.allclose(o2.r2, o1.r2, rtol=1e-3, atol=1e-4)
    assert np.allclose(o2.statistic, o1.statistic, rtol=1e-3, atol=1e-3)


def test_empty_components_are_nan_and_double(canonical):
    d, _ = canonical
    de = d.copy(deep=False)
    scm = np.array(d.scm)
    scm[:, 1] = 0.0
    de.scm = scm
    de.data = np.asarray(d.data, dtype=np.float32)
    de.emptyEVcomponents = null_columns(scm, 3, 1, ["a", "b", "c"], disp=lambda m: None)
    assert np.array_equal(de.emptyEVcomponents, [[2]])
    dd, out = get_glm_statistics(de, MatStruct(contrasts=np.array([[1.0, 0, -1]]),
                                               computeTtests=1, numberContrasts=1), 0,
                                 "single", 1)
    assert np.all(np.isnan(dd.ehdr[..., 1, 0]))
    assert dd.ehdr.dtype == np.float64            # MATLAB quirk: nan(...) is double
    assert out.r2.dtype == np.float32
    # the fit without the empty column
    e = _expected(MatStruct(scm=scm[:, [0, 2]], data=d.data))
    assert np.allclose(dd.ehdr[..., [0, 2], 0].reshape(-1, 2).T, e["b"], rtol=1e-3, atol=1e-3)
    assert dd.rdf == 122 - 2 - 1


def test_options_not_ported_raise(canonical):
    d, _ = canonical
    for extra, word in [({"covCorrection": 1, "covCorrectionMethod": "preWhitening"},
                         "covCorrection"),
                        ({"bootstrapTests": 1}, "bootstrapTests"),
                        ({"bootstrapFweAdjustment": 1}, "bootstrapFweAdjustment"),
                        ({"bootstrapIntervals": 1}, "bootstrapIntervals"),
                        ({"spatialSmoothing": 2}, "spatialSmoothing"),
                        ({"TFCE": 1}, "TFCE")]:
        with pytest.raises(NotImplementedError, match=f"{word}.*not ported yet"):
            get_glm_statistics(d, MatStruct(extra), 0, "double", 1)
    # covCorrection without a method, or method 'none', is off (MATLAB)
    get_glm_statistics(d, MatStruct(covCorrection=1), 0, "double", 1)
    get_glm_statistics(d, MatStruct(covCorrection=1, covCorrectionMethod="none"), 0, "double", 1)
    # bootstrap options are off for permuted data (actualData 0)
    get_glm_statistics(d, MatStruct(bootstrapTests=1), 0, "double", 0)


def test_input_checks_and_no_side_effects(canonical):
    d, _ = canonical
    with pytest.raises(ValueError, match="contrasts incompatible with number of EVs"):
        get_glm_statistics(d, MatStruct(contrasts=np.eye(2)), 0, "double", 1)
    with pytest.raises(ValueError, match="F tests incompatible with number of EVs"):
        get_glm_statistics(d, MatStruct(restrictions=[np.eye(2)]), 0, "double", 1)
    with pytest.raises(ValueError, match="componentsToTest has 2 entries for 1 HRF components"):
        get_glm_statistics(d, MatStruct(contrasts=np.eye(3), componentsToTest=np.ones((1, 2))),
                           0, "double", 1)
    # read-only data (a stored array under MRPY_STRICT_ARRAYS) is not written to
    dr = d.copy(deep=False)
    dr.data = np.array(d.data)
    dr.data.setflags(write=False)
    _, o_ro = get_glm_statistics(dr, MatStruct(), 0, "double", 1)
    _, o_rw = get_glm_statistics(d, MatStruct(), 0, "double", 1)
    assert np.array_equal(o_ro.r2, o_rw.r2)
    keys = list(d.keys())
    params = MatStruct(contrasts=np.eye(3))
    pkeys = list(params.keys())
    get_glm_statistics(d, params, 0, "double", 1)
    assert list(d.keys()) == keys and list(params.keys()) == pkeys
    # no actual data: no estimates, r2 or p (MATLAB's permutation passes)
    dd, out = get_glm_statistics(d, MatStruct(restrictions=[np.eye(3)], outputStatistic=1), 0,
                                 "double", 0)
    assert "ehdr" not in dd and "r2" not in out and "parametricP" not in out
    assert "statistic" not in out               # outputStatistic && actualData


def test_progress_and_cancel(canonical):
    from mrpytools.core.jobs import Cancelled
    d, _ = canonical
    seen = []
    get_glm_statistics(d, MatStruct(), 0, "double", 1, progress=lambda f, t: seen.append(f))
    assert seen == [0.5, 1.0]
    with pytest.raises(Cancelled):
        get_glm_statistics(d, MatStruct(), 0, "double", 1, cancelled=lambda: True)


def test_memory_question(canonical):
    d, _ = canonical
    asked = []
    get_glm_statistics(d, MatStruct(), 0, "double", 1, max_blocksize=1000,
                       ask=lambda q: asked.append(q) or True)
    assert asked and "requires" in asked[0] and "Gb" in asked[0]
    with pytest.raises(RuntimeError, match="Analysis aborted"):
        get_glm_statistics(d, MatStruct(), 0, "double", 1, max_blocksize=1000,
                           ask=lambda q: False)


# --------------------------------------------------------------- transformStatistic, literally
@np.errstate(divide="ignore", invalid="ignore")
def _fdr_literal(p, method, assumption="Independence/Positive dependence", q=0.05,
                 est="Least Squares"):
    """transformStatistic.m fdrAdjust + linearStepUpFdr line by line (loops)."""
    flat = np.asarray(p, dtype=float).ravel(order="F")
    ok = ~np.isnan(flat)
    data = flat[ok]
    order = np.argsort(data, kind="stable")
    s = data[order]
    n = s.size
    c = 1.0 if assumption != "None" else sum(1.0 / i for i in range(1, n + 1))

    def step_up(ratio):
        qd = [min(s[i] * n / (i + 1) * c * ratio, 1.0) for i in range(n)]
        for i in range(n - 2, -1, -1):
            qd[i] = min(qd[i], qd[i + 1])
        return np.array(qd)

    if method == "Step-up":
        adj = step_up(1.0)
    elif method == "Adaptive Step-up":
        m0 = min(math.ceil(_h0_literal(s, est, q)[0]), n)
        adj = step_up(m0 / n)
    elif method == "Two-stage Step-up":
        adj = step_up(1.0)
        nf = int(np.sum(adj < q / (q + 1)))
        if nf:
            adj = step_up((n - nf) / n)
    elif method == "Multiple-stage Step-up":
        i, found = 0, True
        while i < n and found:
            i += 1
            found = any(s[l - 1] <= q * l / (n + 1 - i * (1 - q)) for l in range(i, n + 1))
        adj = s.copy()
        adj[i - 1:] = 1
    else:                                          # Multiple-stage Step-down
        adj = np.array([(s[i] * (n + 1) - s[i] * (i + 1)) / ((i + 1) - s[i] * (i + 1))
                        for i in range(n)])
        for i in range(1, n):
            adj[i] = max(adj[i - 1], adj[i])
        adj = np.minimum(adj, 1)
    out = np.empty(n)
    out[order] = adj
    res = np.full(flat.size, np.nan)
    res[ok] = out
    return res.reshape(np.shape(p), order="F")


@np.errstate(divide="ignore", invalid="ignore")
def _h0_literal(s_sorted, method, thr=0.05):
    """estimateNumberTrueH0.m line by line (on sorted p)."""
    s = np.asarray(s_sorted, dtype=float)
    n = s.size
    i = np.arange(1, n + 1, dtype=float)
    if method == "Raw P-values Cut-off":
        return min((n - np.sum(s < thr) + 1) / (1 - thr), n), thr
    if method == "Lowest Slope":
        m0 = (n + 1 - i) / (1 - s)
        ks = [k for k in range(n - 1) if m0[k + 1] - m0[k] > 0]
        if not ks:
            return None, None
        return min(m0[ks[0] + 1], n), s[ks[0]]
    beta = np.cumsum(i) / i ** 2
    x = s - beta
    y = i - n * beta
    m0 = min(np.sum(x * y) / np.sum(x ** 2), n)
    first = [k for k in range(n) if (n + 1 - (k + 1)) / (1 - s[k]) < m0]
    return m0, (s[first[0]] if first else None)


def _fwe_literal(p, method, m0=None, lam=None):
    """fweAdjust.m line by line, Hommel's quadratic loop included."""
    flat = np.asarray(p, dtype=float).ravel(order="F")
    ok = ~np.isnan(flat)
    data = flat[ok]
    order = np.argsort(data, kind="stable")
    s = data[order]
    n = s.size
    if m0 is None or lam is None:
        m0, lam = n, 0.0
    if method in ("Single-step (Bonferroni)", "Adaptive Single-step"):
        adj = s * m0
    elif method in ("Step-down (Holm)", "Adaptive Step-down"):
        adj = np.array([s[i] * (1 + lam) * min(n - i, m0) for i in range(n)])
        for i in range(1, n):
            adj[i] = max(adj[i], adj[i - 1])
    elif method == "Step-up (Hochberg)":
        adj = np.array([s[i] * (1 + lam) * min(n - i, m0) for i in range(n)])
        for i in range(n - 2, -1, -1):
            adj[i] = min(adj[i], adj[i + 1])
    else:                                              # Hommel
        adj = s.copy()
        for i in range(1, n):
            c_min = min((n + 1 - i) * s[i - 1 + k] / (k + 1) for k in range(n + 1 - i))
            for k in range(i - 1, n):
                adj[k] = max(adj[k], c_min)
            for k in range(i - 1):
                adj[k] = max(adj[k], min(c_min, (n + 1 - i) * s[k]))
    adj = np.minimum(adj, 1)
    out = np.empty(n)
    out[order] = adj
    res = np.full(flat.size, np.nan)
    res[ok] = out
    return res.reshape(np.shape(p), order="F")


def _p_maps(rng, n=(9, 7, 5)):
    """p maps with ties, values 1, NaNs and a mixture of alternatives."""
    z = rng.standard_normal(n)
    z[:3] += 3.5
    p = np.asarray(specfun.normcdf(-z), dtype=float)
    p = np.round(p, 3)                                   # ties
    p[0, 0, :2] = 1.0
    p[1, 1, 1] = np.nan
    p[2, 2, :] = np.nan
    p[3, 0, 0] = 1e-16
    return p


@pytest.mark.parametrize("method", ["Step-up", "Adaptive Step-up", "Two-stage Step-up",
                                    "Multiple-stage Step-down", "Multiple-stage Step-up"])
@pytest.mark.parametrize("assumption", ["Independence/Positive dependence", "None"])
def test_fdr_methods_match_the_matlab_code(method, assumption):
    rng = np.random.default_rng(len(method) + len(assumption))
    for trial in range(4):
        p = _p_maps(rng)
        for est in ("Least Squares", "Raw P-values Cut-off"):
            params = MatStruct(fdrMethod=method, fdrAssumption=assumption,
                               trueNullsEstimationMethod=est, trueNullsEstimationThreshold=0.05)
            got = fdr_adjust(p, params, multistage_step_up="matlab")
            want = _fdr_literal(p, method, assumption, 0.05, est)
            assert np.allclose(got, want, rtol=1e-14, atol=0, equal_nan=True), method


def test_multiple_stage_step_up_large_and_all_pass():
    rng = np.random.default_rng(4)
    for trial in range(30):
        n = int(rng.integers(1, 60))
        s = np.sort(np.concatenate([rng.uniform(0, 1, n), rng.uniform(0, 0.01, n)]))
        params = MatStruct(fdrMethod="Multiple-stage Step-up", trueNullsEstimationThreshold=0.2)
        assert np.array_equal(fdr_adjust(s, params, multistage_step_up="matlab"),
                              _fdr_literal(s, "Multiple-stage Step-up", q=0.2))
    s = np.array([1e-6, 2e-6, 3e-6])
    out = fdr_adjust(s, MatStruct(fdrMethod="Multiple-stage Step-up"),
                     multistage_step_up="matlab")
    assert np.array_equal(out, [1e-6, 2e-6, 1.0])   # MATLAB quirk: k = numberH0 when all pass


def _multiple_stage_rejections(s, q):
    """The procedure 'Multiple-stage Step-up' runs at level q (transformStatistic.m's loop,
    every hypothesis rejected when every step passes -- the definition): which of the sorted p
    it rejects."""
    m = s.size
    i, found = 0, True
    while i < m and found:
        i += 1
        found = any(s[l - 1] <= q * l / (m + 1 - i * (1 - q)) for l in range(i, m + 1))
    rejected = np.zeros(m, dtype=bool)
    rejected[:m if found else i - 1] = True
    return rejected


def test_multiple_stage_step_up_adjusted_p_is_the_procedure():
    """D2: the 'FDR-adjusted P' of 'Multiple-stage Step-up' is each voxel's smallest level of
    rejection: on a grid of q (away from the thresholds' rounding) the voxels with adjusted p
    <= q are exactly those the procedure rejects at q. (The running minimum from the top of
    q_j = p_(j)(m+1-j)/(j(1-p_(j))) is another procedure's: the plain step-up with the same
    constants, which rejects all ten p of Benjamini-Hochberg's example at .05 where this one
    rejects two.)"""
    rng = np.random.default_rng(31)
    checked = 0
    for trial in range(120):
        m = int(rng.integers(1, 60))
        s = np.sort(np.concatenate([rng.uniform(0, 1, m),
                                    rng.uniform(0, 1e-3, int(rng.integers(0, m + 1)))]))
        if trial % 5 == 0:
            s = np.round(s, 2)                                   # ties, and zeros
        adj = fdr_adjust(s, MatStruct(fdrMethod="Multiple-stage Step-up"))
        assert np.all(np.diff(adj) >= 0) and np.all(adj <= 1) and np.all(adj >= 0)
        for q in np.geomspace(1e-6, 0.99, 120):
            if np.any(np.abs(adj - q) <= 1e-10 * q):
                continue
            assert np.array_equal(adj <= q, _multiple_stage_rejections(s, q)), (trial, q)
            checked += 1
    assert checked > 10000
    s = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    adj = fdr_adjust(s, MatStruct(fdrMethod="Multiple-stage Step-up"))
    assert np.count_nonzero(adj <= 0.05) == 2 == np.count_nonzero(
        _multiple_stage_rejections(s, 0.05))
    # MATLAB's map at the dialog's level: the raw p of the same rejections
    mat = fdr_adjust(s, MatStruct(fdrMethod="Multiple-stage Step-up",
                                  trueNullsEstimationThreshold=0.05), multistage_step_up="matlab")
    assert np.array_equal(mat < 1, adj <= 0.05) and np.array_equal(mat[:2], s[:2])
    # every p passing: all rejected (MATLAB's map sets the last to 1)
    s = np.array([1e-6, 2e-6, 3e-6])
    assert np.all(fdr_adjust(s, MatStruct(fdrMethod="Multiple-stage Step-up")) < 0.05)
    # unsorted maps with NaNs: per voxel, NaNs kept
    p = _p_maps(rng)
    adj = fdr_adjust(p, MatStruct(fdrMethod="Multiple-stage Step-up"))
    assert np.array_equal(np.isnan(adj), np.isnan(p))
    flat = p.ravel(order="F")
    order = np.argsort(flat[~np.isnan(flat)], kind="stable")
    sorted_adj = adj.ravel(order="F")[~np.isnan(flat)][order]
    assert np.allclose(sorted_adj, fdr_adjust(np.sort(flat[~np.isnan(flat)]),
                                              MatStruct(fdrMethod="Multiple-stage Step-up")))
    with pytest.raises(ValueError, match="multistage_step_up"):
        fdr_adjust(p, MatStruct(fdrMethod="Multiple-stage Step-up"), multistage_step_up="x")


def test_multiple_stage_step_up_of_an_all_nan_map():
    """Finding 9: MATLAB errors (correctedP(0:end)) and aborts the analysis; the NaN map."""
    p = np.full((3, 2, 2), np.nan)
    for mode in ("adjusted", "matlab"):
        out = fdr_adjust(p, MatStruct(fdrMethod="Multiple-stage Step-up"),
                         multistage_step_up=mode)
        assert out.shape == p.shape and np.all(np.isnan(out))
    pp = np.stack([p, np.full(p.shape, 0.01)], axis=3)
    _, fdr, _ = transform_statistic(pp, "double", MatStruct(fdrMethod="Multiple-stage Step-up"))
    assert np.all(np.isnan(fdr[..., 0])) and np.all(fdr[..., 1] <= 0.05)
    _, fdr_m, _ = transform_statistic(pp, "double", MatStruct(fdrMethod="Multiple-stage Step-up"),
                                      multistage_step_up="matlab")
    assert np.all(np.isnan(fdr_m[..., 0]))


@pytest.mark.parametrize("method", ["Least Squares", "Lowest Slope", "Raw P-values Cut-off"])
def test_true_nulls_estimates_match_the_matlab_code(method):
    rng = np.random.default_rng(len(method))
    for trial in range(10):
        p = _p_maps(rng)
        flat = np.sort(p[~np.isnan(p)])
        got = estimate_number_true_h0(p, MatStruct(trueNullsEstimationMethod=method,
                                                   trueNullsEstimationThreshold=0.05))
        want = _h0_literal(flat, method, 0.05)
        assert (got[0] is None) == (want[0] is None)
        if got[0] is not None:
            assert got[0] == pytest.approx(want[0], rel=1e-13)
            assert (got[1] is None and want[1] is None) or got[1] == want[1]


def test_lowest_slope_without_increase():
    p = np.array([1e-9, 2e-9, 3e-9, 4e-9])                 # every test very significant
    assert estimate_number_true_h0(p, MatStruct(trueNullsEstimationMethod="Lowest Slope")) == \
        (None, None)
    params = MatStruct(fdrMethod="Adaptive Step-up", trueNullsEstimationMethod="Lowest Slope")
    assert np.allclose(fdr_adjust(p, params), fdr_adjust(p, MatStruct(fdrMethod="Step-up")))
    with pytest.raises(ValueError, match="matrix multiplication"):
        fdr_adjust(p, params, fix_empty_estimate=False)    # MATLAB's error


@pytest.mark.parametrize("method", ["Single-step (Bonferroni)", "Adaptive Single-step",
                                    "Step-down (Holm)", "Adaptive Step-down",
                                    "Step-up (Hochberg)", "Hommel"])
def test_fwe_methods_match_the_matlab_code(method):
    rng = np.random.default_rng(len(method))
    for trial in range(4):
        p = _p_maps(rng)
        if method.startswith("Adaptive"):
            m0, lam = estimate_number_true_h0(p, MatStruct(trueNullsEstimationMethod="Least "
                                                                                     "Squares"))
        else:
            m0, lam = float(np.sum(~np.isnan(p))), 0.0
        got = fwe_adjust(p, MatStruct(fweMethod=method), m0, lam)
        want = _fwe_literal(p, method, m0, lam)
        assert np.allclose(got, want, rtol=1e-14, atol=0, equal_nan=True)
    # an empty estimate means no adaptation (MATLAB's ieNotDefined)
    assert np.array_equal(fwe_adjust(p, MatStruct(fweMethod=method), None, 0.0),
                          _fwe_literal(p, method), equal_nan=True)


def test_transform_statistic_defaults_are_combines():
    from mrpytools.combine.functions import multiple_tests_adjustment
    rng = np.random.default_rng(8)
    p = np.stack([_p_maps(rng), _p_maps(rng)], axis=3)
    conv, fdr, fwe = transform_statistic(p)
    fdr_c, fwe_c = multiple_tests_adjustment(p, nargout=2)
    assert np.array_equal(conv, p, equal_nan=True)
    assert np.array_equal(fdr, fdr_c, equal_nan=True) and np.array_equal(fwe, fwe_c,
                                                                         equal_nan=True)
    # each test is adjusted over its own map
    _, fdr0, _ = transform_statistic(p[..., 0])
    assert np.array_equal(fdr[..., 0], fdr0, equal_nan=True)
    conv, fdr, fwe = transform_statistic(p, "double", MatStruct(fdrAdjustment=0,
                                                                 fweAdjustment=0))
    assert fdr is None and fwe is None


def test_transform_statistic_adaptive_fwe_and_outputs():
    rng = np.random.default_rng(9)
    p = _p_maps(rng)
    params = MatStruct(fweMethod="Adaptive Step-down", fdrMethod="Adaptive Step-up",
                       testOutput="-log10(P) value", trueNullsEstimationMethod="Lowest Slope")
    conv, fdr, fwe = transform_statistic(p, "single", params)
    m0, lam = estimate_number_true_h0(p, params)
    assert conv.dtype == fdr.dtype == fwe.dtype == np.float32
    def lg(x):                                  # convertStatistic: p = 0 taken as 1e-16
        return -np.log10(np.where(x == 0, 1e-16, x))
    assert np.allclose(fwe, lg(_fwe_literal(p, "Adaptive Step-down", m0, lam)), rtol=1e-6,
                       equal_nan=True)
    assert np.allclose(conv, lg(p), rtol=1e-6, equal_nan=True)


def test_convert_statistic():
    p = np.array([0.0, 1e-16, 1e-3, 0.5, 0.9, 1.0, np.nan])
    z = convert_statistic(p, "Z value", "double")
    lit = np.asarray(specfun.norminv(1 - np.where(p == 0, 1e-16, p)), dtype=float)
    lit[lit < 0] = 0
    assert np.array_equal(z, lit, equal_nan=True)
    assert z[0] == z[1] == pytest.approx(8.2095361516, rel=1e-10)   # norminv(1-1e-16)
    assert z[4] == 0 and z[5] == 0
    lg = convert_statistic(p, "-log10(P) value", "double")
    assert lg[0] == 16.0 and lg[3] == pytest.approx(math.log10(2))
    assert np.array_equal(convert_statistic(p, "P value", "single"), p.astype(np.float32),
                          equal_nan=True)


def test_linear_step_up_is_benjamini_hochberg():
    s = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = linear_step_up_fdr(s)
    raw = s * 10 / np.arange(1, 11)
    want = np.minimum.accumulate(raw[::-1])[::-1]
    assert np.allclose(q, np.minimum(want, 1))


# --------------------------------------------------------------------------------- getEstimates
def _c_index(lin, shape):
    """The C-order position of the voxels at MATLAB's (column-major, 1-based) linear indices."""
    return np.ravel_multi_index(np.unravel_index(np.asarray(lin) - 1, shape, order="F"), shape)


def _est_d(dd, d, hrf):
    return MatStruct(ehdr=dd.ehdr, s2=dd.s2, scm=d.scm, nhdr=d.nhdr,
                     nHrfComponents=d.nHrfComponents, tr=1.5, actualhrf=hrf, hrf=hrf,
                     dim=np.array([[*dd.s2.shape, d.scm.shape[0]]], dtype=float),
                     acquisitionDelay=0.75, emptyEVcomponents=None)


def test_estimates_against_the_textbook(two_components):
    d = two_components
    hrf = np.asarray(d.hrf)
    dd, _ = get_glm_statistics(d, MatStruct(), 0, "double", 1)
    e = _expected(d)
    c = np.array([[1.0, -1, 0], [0, 1, 1]])
    params = MatStruct(contrasts=c, componentsToTest=np.array([[1.0, 1.0]]),
                       componentsCombination="Add", covCorrection=0)
    lin = np.array([1, 7, 20, 33])
    est, idx = get_estimates(_est_d(dd, d, hrf), params, lin)
    assert np.array_equal(idx, lin)
    vox = _c_index(lin, dd.s2.shape)
    b = e["b"][:, vox]                                        # (6, 4): EV-major components
    assert np.allclose(est.betas, np.transpose(b.reshape(3, 2, 4), (0, 1, 2)), rtol=1e-11)
    se = np.sqrt(np.diag(e["cov"])[:, None] * e["s2"][vox][None, :])
    assert np.allclose(est.betaSte, se.reshape(3, 2, 4), rtol=1e-10)
    big = np.kron(np.eye(3), hrf)
    hdr_want = (big @ b).reshape((hrf.shape[0], 3, 4), order="F")
    hdr_want = np.where(hdr_want == 0, np.nan, hdr_want)
    assert np.allclose(est.hdr, hdr_want, rtol=1e-10, atol=1e-13, equal_nan=True)
    ext = np.kron(c, np.array([[1.0, 1.0]]))
    assert est.contrastBetas.shape == (2, 1, 4)
    assert np.allclose(est.contrastBetas[:, 0, :], ext @ b, rtol=1e-10, atol=1e-12)
    cse = np.sqrt(np.diag(ext @ e["cov"] @ ext.T)[:, None] * e["s2"][vox][None, :])
    assert np.allclose(est.contrastBetaSte[:, 0, :], cse, rtol=1e-10)
    assert np.allclose(est.time, 0.75 + 1.5 * np.arange(hrf.shape[0]))
    # subscripts give the same voxels
    sub = np.stack(np.unravel_index(lin - 1, dd.s2.shape, order="F"), 1) + 1
    est2, idx2 = get_estimates(_est_d(dd, d, hrf), params, sub)
    assert np.array_equal(idx2, lin) and np.array_equal(est2.betas, est.betas)


def test_estimates_or_contrast_ste_order(two_components):
    """'Or' with two components and two contrasts: the standard errors belong to their contrast
    and component (fixed); MATLAB interleaves them (fix_contrast_ste_order=False)."""
    d = two_components
    hrf = np.asarray(d.hrf)
    dd, _ = get_glm_statistics(d, MatStruct(), 0, "double", 1)
    e = _expected(d)
    c = np.array([[1.0, -1, 0], [0, 0, 1]])
    params = MatStruct(contrasts=c, componentsToTest=np.array([[1.0, 1.0]]),
                       componentsCombination="Or", covCorrection=0)
    lin = np.array([2, 9, 15])
    vox = _c_index(lin, dd.s2.shape)
    est, _ = get_estimates(_est_d(dd, d, hrf), params, lin)
    mat, _ = get_estimates(_est_d(dd, d, hrf), params, lin, fix_contrast_ste_order=False)
    assert est.contrastBetas.shape == (2, 2, 3)              # contrasts x components x voxels
    for k in range(2):
        for comp in range(2):
            row = np.kron(c[k:k + 1], np.eye(2)[comp:comp + 1])
            want_b = row @ e["b"][:, vox]
            want_se = np.sqrt((row @ e["cov"] @ row.T)[0, 0] * e["s2"][vox])
            assert np.allclose(est.contrastBetas[k, comp], want_b.ravel(), rtol=1e-10)
            assert np.allclose(est.contrastBetaSte[k, comp], want_se, rtol=1e-10)
    assert np.array_equal(mat.contrastBetas, est.contrastBetas)
    # MATLAB's second reshape: contrast 1 gets [c1k1, c2k1] (C-order flattening of (2,2))
    assert np.allclose(mat.contrastBetaSte[0, 1], est.contrastBetaSte[1, 0])
    assert not np.allclose(mat.contrastBetaSte, est.contrastBetaSte)


def test_estimates_novalue_and_formats(two_components, headless_ui):
    d = two_components
    hrf = np.asarray(d.hrf)
    dd, _ = get_glm_statistics(d, MatStruct(), 0, "double", 1)
    ed = _est_d(dd, d, hrf)
    s2 = np.array(dd.s2)
    s2[0, 0, 0] = np.nan
    ed.s2 = s2
    est, idx = get_estimates(ed, MatStruct(componentsCombination="Add", covCorrection=0),
                             np.array([[1, 2, 3, 4]]))        # (a row of indices)
    assert np.array_equal(idx, [2, 3, 4]) and est.betas.shape[2] == 3
    # (a 1 x 3 vector is one voxel's subscripts, as in MATLAB)
    _, idx3 = get_estimates(ed, MatStruct(componentsCombination="Add", covCorrection=0),
                            np.array([[2, 3, 2]]))
    assert np.array_equal(idx3, [2 + 5 * 2 + 20 * 1])
    warned = []
    assert get_estimates(ed, MatStruct(), np.ones((2, 2)), warn=warned.append) == (None, None)
    assert warned == ["(getEstimates) Wrong voxel indices format"]
    with pytest.raises(NotImplementedError, match="covCorrection"):
        ed2 = ed.copy(deep=False)
        ed2.autoCorrelationParameters = np.zeros((1, 1, 1, 9))
        get_estimates(ed2, MatStruct(covCorrection=1, componentsCombination="Add"), np.array([5]))


# ------------------------------------------------- MATLAB's erAnal in the 7T session (read-only)
_DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8",
       13: "u8"}


class _Stream:
    """Sequential reading of a compressed MAT element: the stored erAnal is 345 MB compressed,
    420 MB of arrays, ~1.5 GB through the general loader; this reads only what a test needs."""

    def __init__(self, f, nbytes):
        self.f, self.left = f, nbytes
        self.dec = zlib.decompressobj()
        self.buf, self.pos = b"", 0

    def _more(self):
        chunk = self.f.read(min(1 << 22, self.left))
        if not chunk:
            raise EOFError("truncated MAT file")
        self.left -= len(chunk)
        self.buf = self.buf[self.pos:] + self.dec.decompress(chunk)
        self.pos = 0

    def read(self, n):
        while len(self.buf) - self.pos < n:
            self._more()
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def skip(self, n):
        while n > 0:
            avail = len(self.buf) - self.pos
            if avail <= 0:
                self._more()
                continue
            k = min(avail, n)
            self.pos += k
            n -= k


def _tag(s):
    w = struct.unpack("<I", s.read(4))[0]
    if w >> 16:
        return w & 0xFFFF, w >> 16, True
    return w, struct.unpack("<I", s.read(4))[0], False


def _element(s):
    t, n, small = _tag(s)
    if small:
        return t, s.read(4)[:n]
    raw = s.read(n)
    s.skip((-n) % 8)
    return t, raw


def _numeric(s, dims, box):
    t, n, small = _tag(s)
    dt = np.dtype(_DT[t])
    if small:
        return np.frombuffer(s.read(4)[:n], dtype=dt).astype(float).reshape(dims, order="F")
    if box is None:
        a = np.frombuffer(s.read(n), dtype=dt).astype(float).reshape(dims, order="F")
        s.skip((-n) % 8)
        return a
    ranges = [range(*b.indices(d)) for b, d in zip(box, dims)]
    out = np.empty([len(r) for r in ranges], dtype=dt)
    strides = np.cumprod((1,) + dims[:-1])
    x0, nx = ranges[0].start, len(ranges[0])
    pos = 0
    for idx in np.ndindex(*[len(r) for r in ranges[:0:-1]]):
        sub = [ranges[k + 1][i] for k, i in enumerate(idx[::-1])]
        off = (x0 + sum(int(strides[k + 1]) * sub[k] for k in range(len(sub)))) * dt.itemsize
        s.skip(off - pos)
        out[(slice(None),) + tuple(idx[::-1])] = np.frombuffer(s.read(nx * dt.itemsize),
                                                               dtype=dt)
        pos = off + nx * dt.itemsize
    s.skip(n - pos + (-n) % 8)
    return out


def _value(s, want):
    _, flags = _element(s)
    cls = struct.unpack("<I", flags[:4])[0] & 0xFF
    t, raw = _element(s)
    dims = tuple(int(x) for x in np.frombuffer(raw, dtype=_DT[t]))
    _element(s)                                                    # the name
    if 6 <= cls <= 15:                                             # numeric
        return _numeric(s, dims, want if isinstance(want, tuple) else None)
    if cls == 4:                                                   # char
        t, raw = _element(s)
        if t in (16, 17, 18):
            return raw.decode({16: "utf-8", 17: "utf-16-le", 18: "utf-32-le"}[t])
        return "".join(chr(c) for c in np.frombuffer(raw, dtype=_DT[t]))
    if cls == 1:                                                   # cell
        out = []
        for k in range(int(np.prod(dims))):
            _, nb, _ = _tag(s)
            sel = want.get(k, True) if isinstance(want, dict) else True
            out.append(_value(s, sel))
        return out
    if cls == 2:                                                   # struct
        _, raw = _element(s)
        flen = int(np.frombuffer(raw, dtype="<i4")[0])
        _, raw = _element(s)
        names = [raw[i:i + flen].split(b"\0")[0].decode() for i in range(0, len(raw), flen)]
        out = {}
        for _k in range(int(np.prod(dims))):
            for name in names:
                _, nb, _ = _tag(s)
                if isinstance(want, dict) and name not in want:
                    s.skip(nb + (-nb) % 8)
                    continue
                out[name] = _value(s, want[name] if isinstance(want, dict) else True)
        return out
    raise ValueError(f"MAT class {cls} not handled")


def _extract(path, want):
    with open(path, "rb") as f:
        f.read(128)
        t, n = struct.unpack("<II", f.read(8))
        assert t == 15                                             # miCOMPRESSED
        s = _Stream(f, n)
        t2, _, _ = _tag(s)
        assert t2 == 14                                            # miMATRIX
        return _value(s, want)


BOX = (slice(40, 52), slice(50, 58), slice(20, 22))               # x 41-52, y 51-58, z 21-22


@pytest.fixture(scope="module")
def stored_eranal(er_session_dir):
    path = os.path.join(er_session_dir, "Concatenation", "erAnal", "erAnal.mat")
    if not os.path.isfile(path):
        pytest.skip("Concatenation/erAnal/erAnal.mat not found in the event-related session")
    full = BOX + (slice(None), slice(None))
    r = _extract(path, {"d": {0: {"scm": True, "stimvol": True, "stimNames": True, "ehdr": full,
                                  "ehdrste": full, "nhdr": True, "hdrlen": True, "tr": True}},
                        "overlays": {"data": {0: BOX}}})
    d = r["d"][0]
    return MatStruct(scm=d["scm"], stimvol=[np.asarray(v).ravel() for v in d["stimvol"]],
                     stimNames=list(d["stimNames"]), ehdr=d["ehdr"], ehdrste=d["ehdrste"],
                     r2=r["overlays"]["data"][0], tr=float(np.ravel(d["tr"])[0]),
                     hdrlen=float(np.ravel(d["hdrlen"])[0]))


@pytest.mark.session
def test_deconvolution_reproduces_matlabs_eranal(stored_eranal, er_session_dir):
    """GLM_v2's hrfDeconvolution design for the stored analysis' stimvols (25 s at 1.5 s: 17
    lags, the concatenation's hipass filter applied; MATLAB's makeDesignMatrix,
    ``fix_detrend=False`` -- the port's default is also detrended like the data and differs where
    the concatenation detrended) is MATLAB's eventRelated design matrix, and
    getGlmStatistics' estimates and r2 on a box of the time series are MATLAB's (stored in
    single precision: within half a float32 ulp of the double results); with MATLAB's degrees of
    freedom its s2 differs from getr2's by the residual degrees of freedom only (n-p-1 against
    n-p); with the port's default (effective degrees of freedom) the standard errors are the
    sandwich's over trace(RV)."""
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.io.tseries import read_tseries
    ref = stored_eranal
    open_session(er_session_dir)
    try:
        mlr.disp = lambda m: None
        v = new_view()
        g = view_get(v, "groupNum", "Concatenation")
        d = load_scan(v, 1, g, 0)
        path = view_get(v, "tseriesPathStr", 1, g)
        nslices = view_get(v, "nslices", 1, g)
        junk = int(view_get(v, "junkframes", 1, g))
    finally:
        close_session()
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=25.0), d.tr, d.tr / 2, True)
    assert hrf.shape == (17, 17) and ref.hdrlen == 17
    d.hrf = hrf
    d.stimvol = ref.stimvol
    d.stimNames = ref.stimNames
    d.stimDurations = [np.ones(s.size) for s in ref.stimvol]
    d.designSupersampling = 1.0
    sp = MatStruct(highpassDesign=1.0, estimationSupersampling=1.0, acquisitionDelay=d.tr / 2)
    dm = make_design_matrix(d, MatStruct(scanParams=[sp]), 1, 1, warn=print, fix_detrend=False)
    assert dm.scm.shape == ref.scm.shape == (1680, 68)
    assert np.abs(dm.scm - ref.scm).max() < 1e-14
    from mrpytools.analysis.eventrelated import concat_detrended
    fixed = make_design_matrix(d, MatStruct(scanParams=[sp]), 0, 1)
    assert bool(np.abs(fixed.scm - ref.scm).max() > 1e-6) is concat_detrended(d.concatInfo)
    data = read_tseries(path, [21, 22], None, [41, 52], [51, 58], "double", nslices=nslices)
    dm.data = data[:, :, :, junk:junk + int(d.nFrames)]
    dm.volumes = np.arange(1, 1681, dtype=float).reshape(1, -1)
    dm.emptyEVcomponents = null_columns(dm.scm, dm.nhdr, dm.nHrfComponents, ref.stimNames)
    ds, out = get_glm_statistics(dm, MatStruct(), 1, "double", 1, warn=print, rdf_mode="matlab")
    ulp = np.spacing(np.abs(ref.ehdr).astype(np.float32)).astype(float)
    assert np.max(np.abs(ds.ehdr - ref.ehdr) / ulp) <= 0.5 + 1e-6
    ulp_r2 = np.spacing(np.abs(ref.r2).astype(np.float32)).astype(float)
    assert np.max(np.abs(out.r2 - ref.r2) / ulp_r2) <= 0.5 + 1e-6

    def ste_of(dd, **extra):
        est, _ = get_estimates(MatStruct(ehdr=dd.ehdr, s2=dd.s2, scm=dm.scm, nhdr=dm.nhdr,
                                         nHrfComponents=dm.nHrfComponents, tr=d.tr, hrf=hrf,
                                         dim=np.array([[12, 8, 2, 1680.0]]), **extra),
                               MatStruct(componentsCombination="Add", covCorrection=0),
                               np.arange(1, 12 * 8 * 2 + 1))
        return np.transpose(est.betaSte.reshape(4, 17, 12, 8, 2, order="F"), (2, 3, 4, 0, 1))

    ratio = ste_of(ds) / ref.ehdrste
    n, p = 1680, 68
    assert np.allclose(ratio, math.sqrt((n - p) / (n - p - 1)), rtol=1e-6)
    # the port's default for this concatenation: the same estimates and r2, s2 = RSS/trace(RV)
    # and the standard errors from the OLS sandwich getGlmStatistics stores (d.noiseModel)
    de, oute = get_glm_statistics(dm, MatStruct(), 1, "double", 1, warn=print)
    assert np.array_equal(de.ehdr, ds.ehdr) and np.array_equal(oute.r2, out.r2)
    nm = de.noiseModel
    assert nm.rdfMatlab == n - p - 1 and 1500 < nm.traceRV < 1540 and de.rdf > nm.traceRV
    assert de.rdf == pytest.approx(nm.traceRV ** 2 / nm.traceRVRV, rel=1e-14)
    assert np.allclose(de.s2 * nm.traceRV, ds.s2 * (n - p - 1), rtol=1e-12)     # both RSS
    inv_xx = np.linalg.inv(dm.scm.T @ dm.scm)
    per = np.sqrt(np.diag(nm.betaCovariance) / np.diag(inv_xx)).reshape(17, 4, order="F").T
    want = per * math.sqrt((n - p) / nm.traceRV)
    assert np.allclose(ste_of(de, noiseModel=nm) / ref.ehdrste, want, rtol=1e-6)
    assert 0.94 < per.min() and per.max() < 1.0          # V <= I: the sandwich is smaller
