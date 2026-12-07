"""GLM_v2's statistics (Plugin/GLM_v2/newGlmAnalysis/getGlmStatistics.m): ordinary least
squares at every voxel of a block of slices -- estimates, residual variance, r2, contrast
estimates, parametric T-tests (two-sided, 'Right', 'Left') and F-tests (restriction matrices),
with the HRF components combined by 'Add' (weighted sum) or 'Or' (each component tested: an
F-test) -- MATLAB's code layout kept (slices, rows of y, the bootstrap loop with its single
pass) so that the steps not ported yet slot in where MATLAB has them: correlated-noise correction
(covCorrection), spatial smoothing, the residual bootstrap, TFCE. Asking for one of those raises
NotImplementedError naming it; nothing is silently ignored.

Compute stage: no mlr, view_get or prefs when ``precision`` is given and the ``disp`` / ``warn``
callables are passed (a job passes its own); ``cancelled`` is polled before each slice (raising
core.jobs.Cancelled) and ``progress(fraction, text)`` called after each.

Precision ('double' or 'single', MATLAB's defaultPrecision preference or getNumSlicesAtATime's
choice): the stored arrays (estimates, s2, r2, contrasts, statistics, p values) have that class,
and the time series keeps the class of ``d.data`` -- single data are computed in single as MATLAB
does (a double matrix times single data gives single).

Fixed on purpose (docs/differences.md, "GLM_v2 analysis: design, HRFs and statistics"):

* Degrees of freedom and variances for a concatenation (the user's decision, 2026-11-28).
  MATLAB tests with rdf = n - p - 1 and s2 = RSS/rdf as if the residuals were white; but each
  run of a concatenation was detrended, high-pass filtered and divided by its mean by
  concatTSeries before the GLM sees it, which removes ~9 degrees of freedom per run (the 7T
  session: n - p - 1 = 1675, trace(RV) = 1583.5): s2 is 5.5% too small (and the design's own
  high-pass makes (X'X)^-1 1.5-5.4% too large), so in the null simulation of the 7T session
  (tools/glmv2_null_simulation.py, 200,000 voxels; docs/differences.md "GLM_v2 analysis:
  design, HRFs and statistics") the T-tests reject 5.2-5.4% of null voxels at p < 0.05 and the
  deconvolution's F-tests 6.8-8.8%, the more so the more rows they have (17 rows 6.8%, 34 7.6%,
  68 8.8%). The port's default (``rdf_mode='effective'``) models the noise as white before the
  preprocessing -- residual covariance sigma^2 R V R with V = K K', K the linear part of the
  preprocessing (:func:`preprocessing_noise_model`, built from concatInfo with concatTSeries'
  own filter code) -- and uses the consistent statistics: s2 = RSS / trace(RV) (unbiased), the
  estimates' covariance s2 (X'X)^-1 X'VX (X'X)^-1 (the OLS sandwich: exact for any V) in the
  T and F statistics, and Satterthwaite's rdf = trace(RV)^2 / trace(RVRV) for the t and F
  distributions (an F-test's numerator, a Wald form with the sandwich covariance, is exactly
  chi2 of its rows). A scan without filtering information (not a concatenation) has V = the
  mean removal getGlmStatistics does itself, for which all of this is exactly MATLAB's n - p - 1
  and (X'X)^-1: such scans give MATLAB's numbers bit for bit. ``rdf_mode='matlab'`` reproduces
  MATLAB for every scan.
* In 'Or' mode with more than one component tested, MATLAB's "T" statistic of a contrast is
  sqrt(F) of an F-test with as many numerator degrees of freedom as components -- not
  t-distributed, so the number on the "T (...)" overlay does not mean what a T means (its p
  values are right). The port stores the T with the same two-sided p
  (:func:`t_equivalent_of_f`); ``or_t_statistic='sqrtF'`` reproduces MATLAB.
"""

from __future__ import annotations

import math

import numpy as np

from ... import specfun
from ...io.matfile import MatStruct, is_empty
from ...mlab import as_cell_items
from .design import compute_normal_equations
from .numerics import as_index_list, mrdivide, row

__all__ = ["get_glm_statistics", "t_to_p", "f_to_p", "t_equivalent_of_f", "t_upper_quantile",
           "OR_T_STATISTICS", "RDF_MODES", "PreprocessingNoiseModel",
           "preprocessing_noise_model", "noise_model_statistics"]

#: the 'Or'-mode "T" statistics: 'equivalent' (the port's default: the T with the F-test's
#: two-sided p) and 'sqrtF' (MATLAB's)
OR_T_STATISTICS = ("equivalent", "sqrtF")

#: the residual degrees of freedom and variances: 'effective' (the port's default: the noise
#: white before a concatenation's preprocessing, Satterthwaite's rdf) and 'matlab' (n - p - 1)
RDF_MODES = ("effective", "matlab")

_TINY = np.finfo(float).tiny          # the smallest positive normal double


# ----------------------------------------------------------------------------------- helpers
def _defined(p, name) -> bool:
    return isinstance(p, (MatStruct, dict)) and name in p and not is_empty(p[name])


def _flag(p, name) -> bool:
    """A numeric switch of params: false when missing or empty (MATLAB's ``if []``)."""
    if not _defined(p, name):
        return False
    v = p[name]
    if isinstance(v, str):
        return bool(v)
    return bool(np.all(np.asarray(v, dtype=float) != 0))


def _scalar(x) -> float:
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return float(np.asarray(x, dtype=float).ravel()[0])


def _matrices(c) -> list:
    """A cell of matrices (restrictions) as a list of 2-D float arrays."""
    if c is None or (not isinstance(c, (list, tuple, np.ndarray)) and is_empty(c)):
        return []
    if isinstance(c, np.ndarray) and c.dtype != object:
        return [np.atleast_2d(np.asarray(c, dtype=float))]
    return [np.atleast_2d(np.asarray(m if m is not None else np.zeros((0, 0)), dtype=float))
            for m in as_cell_items(c)]


def _dtype(precision):
    p = str(precision).lower()
    if p == "single":
        return np.float32
    if p == "double":
        return np.float64
    raise ValueError(f"(getGlmStatistics) unknown precision '{precision}' (single or double)")


def _warn_fn(warn):
    if warn is not None:
        return warn
    from ...core.mlr import mlr
    return mlr.warn


# -------------------------------------------------------- the preprocessing's noise model (D1)
class PreprocessingNoiseModel:
    """The linear part of the preprocessing each run of a concatenation went through before the
    GLM (concatTSeries: eventRelatedHighpass's detrending and high-pass filter -- or the
    detrending alone --, projectOutMeanVector, then the division by the run's mean), as one
    matrix per run: the time series y_r of run r is ``K_r e_r`` plus the run's baseline, for
    the noise ``e_r`` as acquired. With e white (variance sigma^2), the concatenated noise has
    covariance sigma^2 V, ``V = blockdiag(K_r K_r')`` -- conjugated by the mean removal of
    getGlmStatistics' percent-signal conversion (:func:`noise_model_statistics` does that).

    ``runs``: (nRuns, 2) 1-based first and last frames (concatInfo.runTransition);
    ``operators``: the K_r (m_r x m_r); ``percent_signal``: whether each run was divided by its
    mean (concatTSeries' percentSignal: then each run's mean is removed exactly, a centering
    the K_r include; to first order in noise/baseline, ~1e-2 for fMRI); ``filter_type``:
    the filterType modelled (concatInfo's; for an older concatInfo without one, its params' from
    the .mat file, else 'Detrend and highpass' / 'None' by its high-pass filter:
    :func:`preprocessing_noise_model`); ``projection``: whether a mean vector was projected out."""

    def __init__(self, runs, operators, percent_signal, filter_type, projection=False):
        self.runs = np.asarray(runs, dtype=np.int64).reshape(-1, 2)
        self.operators = tuple(np.asarray(k, dtype=float) for k in operators)
        self.percent_signal = bool(percent_signal)
        self.filter_type = str(filter_type)
        self.projection = bool(projection)
        self.n_frames = int(self.runs[-1, 1]) if self.runs.size else 0

    def covariance(self):
        """V before getGlmStatistics' own mean removal: the n x n block-diagonal
        ``blockdiag(K_r K_r')`` (for tests and small scans; the statistics use the blocks)."""
        v = np.zeros((self.n_frames, self.n_frames))
        for (a, b), k in zip(self.runs, self.operators):
            v[a - 1:b, a - 1:b] = k @ k.T
        return v

    def __repr__(self):
        return (f"PreprocessingNoiseModel({self.runs.shape[0]} runs, {self.n_frames} frames, "
                f"filter_type={self.filter_type!r}, percent_signal={self.percent_signal}, "
                f"projection={self.projection})")


def _concat_field(ci, name):
    if isinstance(ci, (MatStruct, dict)) and name in ci and not is_empty(ci[name]):
        return ci[name]
    return None


def _concat_cells(c) -> list:
    if c is None:
        return []
    if isinstance(c, np.ndarray) and c.dtype != object:
        return [c]
    return list(as_cell_items(c))


def preprocessing_noise_model(concat_info, *, percent_signal=True, warn=None, filter_type=None):
    """The noise model of a concatenation (:class:`PreprocessingNoiseModel`) from its
    ``concatInfo`` -- concatTSeries' per-run processing applied to unit impulses with the
    port's validated code (analysis/signalproc.py ``event_related_detrend`` and
    ``apply_hipass``, the filters of ``concatInfo.hipassfilter``), so each K_r is exactly the
    linear map concatTSeries applied: 'Detrend and highpass' (eventRelatedHighpass: the slope
    removed, then the run's filter), 'Detrend only' (the slope), 'None'; a projected mean vector
    (``concatInfo.projection{r}.sourceMeanVector``: projectOutMeanVector detrends and removes it
    -- assumed applied to every voxel analysed, the conservative choice: concatInfo does not
    say which voxels its target ROI held); ``percent_signal`` (concatTSeries' params, not kept in
    concatInfo: the driver reads them from the scan's .mat file, ``viewGet(v,'params')``) adds
    the run's mean removal. The filterType is concatInfo's when it is a text; for an older
    concatInfo without one, ``filter_type`` -- the concatenation's params.filterType from the same
    .mat file (analysis/eventrelated.py ``concat_filter_type`` / ``scan_filter_type``: the old
    codes 0, 1, 2 as 'None', 'Detrend and highpass', 'Detrend only') --, and without that the rule
    of eventrelated.py ``concat_detrended``: 'Detrend and highpass' when concatInfo holds a
    high-pass filter, 'None' otherwise (the designs' detrend follows the same reading).

    None -- MATLAB's model, rdf = n - p - 1 -- when there is no concatInfo or no runTransition
    (not a concatenation); also, after a warning, when concatInfo cannot be modelled (runs not
    contiguous from frame 1, a filter whose length is not its run's, a 'Detrend and highpass'
    run without its filter)."""
    ci = concat_info
    runs = _concat_field(ci, "runTransition")
    if runs is None:
        return None
    runs = np.atleast_2d(np.asarray(runs, dtype=float))
    if runs.ndim != 2 or runs.shape[1] != 2 or runs.shape[0] == 0:
        return None
    say = _warn_fn(warn)
    if not np.all(runs == np.round(runs)) or runs[0, 0] != 1 or np.any(runs[:, 1] < runs[:, 0]) \
            or np.any(runs[1:, 0] != runs[:-1, 1] + 1):
        say("(getGlmStatistics) the concatenation's runTransition is not a contiguous series of "
            "runs: degrees of freedom as MATLAB's (n - p - 1)")
        return None
    runs = runs.astype(np.int64)
    from ..eventrelated import concat_filter_type, _filter_type_name
    filters = _concat_cells(_concat_field(ci, "hipassfilter"))
    filter_type = concat_filter_type(ci) or _filter_type_name(filter_type)
    if filter_type is None:
        # no filterType (an older concatTSeries') and none from its params: detrended and
        # filtered exactly when concatInfo holds a filter, which only eventRelatedHighpass
        # writes (the rule of analysis/eventrelated.py concat_detrended, the designs' detrend)
        filter_type = "Detrend and highpass" if filters else "None"
    filter_type = str(filter_type)
    kind = filter_type.lower()
    if kind not in ("detrend and highpass", "detrend only", "none"):
        # concatTSeries applies no filter for an unknown filterType (with a message)
        kind = "none"
    projections = _concat_cells(_concat_field(ci, "projection"))
    from ..signalproc import apply_hipass, event_related_detrend
    operators = []
    for r in range(runs.shape[0]):
        m = int(runs[r, 1] - runs[r, 0] + 1)
        k = np.eye(m)
        if kind == "detrend and highpass":
            f = filters[r] if r < len(filters) else None
            f = None if f is None or is_empty(f) else np.asarray(f, dtype=float).ravel(order="F")
            if f is None or f.size != m:
                say(f"(getGlmStatistics) the concatenation's run {r + 1} has "
                    f"{'no' if f is None else 'a wrong-sized'} high-pass filter in concatInfo: "
                    "degrees of freedom as MATLAB's (n - p - 1)")
                return None
            # eventRelatedHighpass: rows are time series -- apply_hipass(I) = (F D)'
            k = apply_hipass(np.eye(m), f).T
        elif kind == "detrend only":
            k = event_related_detrend(np.eye(m))                    # D (time first)
        proj = projections[r] if r < len(projections) else None
        smv = None
        if isinstance(proj, (MatStruct, dict)) and "sourceMeanVector" in proj \
                and not is_empty(proj["sourceMeanVector"]):
            smv = np.asarray(proj["sourceMeanVector"], dtype=float).ravel(order="F")
            if smv.size != m:
                say(f"(getGlmStatistics) the concatenation's run {r + 1} has a projection vector "
                    "of another length: degrees of freedom as MATLAB's (n - p - 1)")
                return None
            # projectOutMeanVector: detrend (no demean), then remove the unit-norm mean vector
            k = event_related_detrend(k)
            k = k - np.outer(smv, smv @ k)
        if percent_signal:
            k = k - k.mean(axis=0, keepdims=True)                  # the run's mean removed
        operators.append(k)
    return PreprocessingNoiseModel(runs, operators, percent_signal, filter_type,
                                   projection=bool(projections))


def noise_model_statistics(model, design, inv_cov, volumes=None) -> dict:
    """The quantities of the effective-degrees-of-freedom statistics for the design ``design``
    (frames x regressors, the empty components removed) and ``inv_cov`` = (X'X)^-1 (or MATLAB's
    pinv(X'X) for a rank-deficient design: computeNormalEquations), under ``model``
    (:class:`PreprocessingNoiseModel`); ``volumes`` (0-based frames used; default all).

    With B = blockdiag(K_r K_r') and getGlmStatistics' mean removal C = I - 11'/n, the noise
    covariance is sigma^2 V, V = C B C; the residuals r = R y, R = I - X (X'X)^-1 X', have
    E[r'r] = sigma^2 trace(RV); the estimates b = (X'X)^-1 X' y have covariance sigma^2
    (X'X)^-1 X'VX (X'X)^-1. Computed from the blocks (O(n m p), m the run length) through
    X'VX = Xc'B Xc, X'V^2X = Xc'B^2 Xc - (Xc'B1)(1'B Xc)/n (Xc = CX), trace(V) = trace(B) -
    1'B1/n, trace(V^2) = trace(B^2) - 2 1'B^2 1/n + (1'B1/n)^2, trace(RV) = trace(V) -
    trace(G X'VX) and trace(RVRV) = trace(V^2) - 2 trace(G X'V^2X) + trace((G X'VX)^2), G =
    ``inv_cov``.

    Returns a dict: ``traceRV``, ``traceRVRV``, ``rdf`` (Satterthwaite: traceRV^2/traceRVRV),
    ``betaCovariance`` (G X'VX G, symmetric: the estimates' covariance over sigma^2),
    ``traceV``."""
    x = np.asarray(design, dtype=float)
    g = np.asarray(inv_cov, dtype=float)
    n_total = model.n_frames
    if volumes is None:
        volumes = np.arange(n_total)
    volumes = np.asarray(volumes, dtype=np.int64).ravel()
    n = volumes.size
    if x.shape[0] != n:
        raise ValueError(f"(getGlmStatistics) the design has {x.shape[0]} frames, the noise "
                         f"model {n}")
    if np.any(volumes < 0) or np.any(volumes >= n_total):
        raise ValueError("(getGlmStatistics) volumes outside the concatenation's runs")
    xc = x - x.mean(axis=0, keepdims=True)
    p = x.shape[1]
    tr_b = tr_b2 = one_b_one = one_b2_one = 0.0
    xbx = np.zeros((p, p))
    xb2x = np.zeros((p, p))
    xb1 = np.zeros(p)
    pos = np.full(n_total, -1, dtype=np.int64)
    pos[volumes] = np.arange(n)
    for (a, b_), k in zip(model.runs, model.operators):
        frames = np.arange(a - 1, b_)
        rows = pos[frames]
        keep = rows >= 0
        if not np.any(keep):
            continue
        kr = k[keep, :]                                 # the run's frames used, all of its noise
        xr = xc[rows[keep], :]
        br = kr @ kr.T
        tr_b += float(np.sum(kr * kr))
        tr_b2 += float(np.sum(br * br))
        b1 = br.sum(axis=1)
        one_b_one += float(b1.sum())
        one_b2_one += float(b1 @ b1)
        kx = kr.T @ xr
        xbx += kx.T @ kx
        bx = br @ xr
        xb2x += bx.T @ bx
        xb1 += xr.T @ b1
    trace_v = tr_b - one_b_one / n
    trace_v2 = tr_b2 - 2 * one_b2_one / n + (one_b_one / n) ** 2
    xv2x = xb2x - np.outer(xb1, xb1) / n
    gxvx = g @ xbx
    trace_rv = trace_v - float(np.trace(gxvx))
    trace_rvrv = trace_v2 - 2 * float(np.trace(g @ xv2x)) + float(np.sum(gxvx * gxvx.T))
    beta_cov = gxvx @ g
    beta_cov = (beta_cov + beta_cov.T) / 2
    return dict(traceRV=trace_rv, traceRVRV=trace_rvrv, rdf=trace_rv ** 2 / trace_rvrv,
                betaCovariance=beta_cov, traceV=trace_v)



def _nbytes(v, seen=None) -> int:
    """About what MATLAB's ``whos('d')`` counts: the bytes of the arrays a struct holds."""
    if seen is None:
        seen = set()
    if id(v) in seen:
        return 0
    seen.add(id(v))
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return sum(_nbytes(x, seen) for x in v.ravel())
        return int(v.nbytes)
    if isinstance(v, MatStruct):
        return sum(_nbytes(x, seen) for x in v.values())
    if isinstance(v, dict):
        return sum(_nbytes(x, seen) for x in v.values())
    if isinstance(v, (list, tuple)):
        return sum(_nbytes(x, seen) for x in v)
    if isinstance(v, str):
        return 2 * len(v)
    if isinstance(v, (float, int, np.number)):
        return 8
    return 0


class _Alloc:
    """getGlmStatistics' alloc(): NaN arrays of the precision, keeping count of the bytes held
    (the time series included); past the maxBlocksize preference MATLAB asks whether to go on
    ("This analysis requires %.2f Gb ...") at every further allocation and aborts on No. Here
    ``ask(question) -> bool`` is called when given (with ``max_blocksize``); without it the
    analysis goes on (a compute stage cannot ask: its prepare stage checks the size first)."""

    def __init__(self, total, dtype, max_blocksize, ask, disp):
        self.total = int(total)
        self.dtype = dtype
        self.max_blocksize = max_blocksize
        self.ask = ask
        self.disp = disp

    def __call__(self, *shape):
        shape = tuple(int(s) for s in shape)
        n = int(np.prod(shape)) if shape else 1
        self.total += n * np.dtype(self.dtype).itemsize
        if self.max_blocksize is not None and self.total > float(self.max_blocksize) \
                and self.ask is not None:
            question = ("(getGlmStatistics) This analysis requires %.2f Gb of data to be loaded "
                        "in memory at once,\nwhich is more than your MemoryBlock preference. This "
                        "presumably happens because you are using a large ROI.\nConsider running "
                        "the analysis on a (sub)volume or a smaller ROI.\nAre you sure you want "
                        "to proceed ?" % (self.total / 1024 ** 3))
            if not self.ask(question):
                raise RuntimeError("(getGlmStatistics) Analysis aborted")
        return np.full(shape, np.nan, dtype=self.dtype)


# ------------------------------------------------------------------------------ p values
def t_to_p(t, rdf, t_test_side="Both"):
    """getGlmStatistics' T2p: ``p = 1 - tcdf(T, rdf)`` (in double), doubled for a two-sided test
    ('Both'; T is then |T|), floored at 1e-16 ("cdf cannot return values less than 1e-16"),
    NaN where T is NaN -- MATLAB's arithmetic, ``1 - cdf`` rounding included."""
    t = np.asarray(t, dtype=float)
    with np.errstate(invalid="ignore"):
        p = 1.0 - np.asarray(specfun.tcdf(t, float(rdf)), dtype=float)
        if str(t_test_side) == "Both":
            p = 2 * p
        p = np.maximum(p, 1e-16)
    p[np.isnan(t)] = np.nan
    return p


def f_to_p(f, rdf, mdf):
    """getGlmStatistics' F2p: ``p = 1 - fcdf(F, mdf, rdf)`` column by column (``mdf`` one per
    column of F), floored at 1e-16, NaN where F is NaN."""
    f = np.asarray(f, dtype=float)
    mdf = np.asarray(mdf, dtype=float).ravel()
    with np.errstate(invalid="ignore"):
        p = 1.0 - np.asarray(specfun.fcdf(f, mdf[None, :] if f.ndim == 2 else mdf, float(rdf)),
                             dtype=float)
        p = np.maximum(p, 1e-16)
    p[np.isnan(f)] = np.nan
    return p


def _t_log_pdf(t, nu):
    return (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
            - (nu + 1) / 2 * np.log1p(t * t / nu))


#: t_upper_quantile's stopping rule: a Newton step below this, relative to max(t, 1e-3) -- the
#: tail function (specfun.t_upper_tail) is accurate to ~1e-13 relative, so smaller steps are
#: rounding noise (with quadratic convergence the last step's iterate is already that accurate)
_QUANTILE_RTOL = 1e-12


def t_upper_quantile(q, nu):
    """The t >= 0 whose upper tail P(T > t) under Student's t with ``nu`` degrees of freedom is
    ``q`` (0 < q <= 1/2), without tail loss: Newton's method on log P(T > t) (specfun's
    t_upper_tail, computed without cancellation) from the Cornish-Fisher expansion around the
    normal quantile, kept inside a bracket (bisection when a step leaves it), each value
    iterated until its Newton step is below 1e-12 relative (absolute below t = 1e-3) -- 3 tail
    evaluations per value at nu ~ 1600, 6 at nu ~ 100, tens for nu < 10 far in the tail (the
    expansion is poor there). As accurate as the tail function allows, ~1e-12 relative or
    better (5e-14 to 1e-12 measured against 50-digit arithmetic), down to q = 1e-300. q of 0.5
    gives 0; NaN gives NaN."""
    q = np.asarray(q, dtype=float)
    nu = float(nu)
    out = np.full(q.shape, np.nan)
    ok = np.isfinite(q) & (q > 0) & (q <= 0.5) & (nu > 0)
    if not np.any(ok):
        return out
    qq = q[ok]
    z = -np.asarray(specfun.norminv(qq), dtype=float)
    t = z + (z ** 3 + z) / (4 * nu) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * nu * nu)
    t = np.maximum(t, 0.0)
    lo = np.zeros(qq.shape)
    hi = np.full(qq.shape, np.inf)
    log_q = np.log(qq)
    active = qq < 0.5
    t[~active] = 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        for _ in range(200):
            idx = np.flatnonzero(active)
            if not idx.size:
                break
            ta, qa = t[idx], qq[idx]
            u = np.asarray(specfun.t_upper_tail(ta, nu), dtype=float).reshape(ta.shape)
            above = u > qa                      # t too small
            la = np.where(above, np.maximum(lo[idx], ta), lo[idx])
            ha = np.where(~above, np.minimum(hi[idx], ta), hi[idx])
            lo[idx], hi[idx] = la, ha
            log_u = np.log(np.maximum(u, 1e-323))
            step = (log_u - log_q[idx]) * np.exp(log_u - _t_log_pdf(ta, nu))
            new = ta + step
            scale = np.maximum(np.abs(ta), 1e-3)
            converged = np.isfinite(step) & (np.abs(step) <= _QUANTILE_RTOL * scale)
            bad = ~converged & (~np.isfinite(new) | (new <= la) | (new >= ha))
            mid = np.where(np.isfinite(ha), (la + ha) / 2, np.maximum(2 * ta, ta + 1))
            new = np.where(bad, mid, new)
            # a bracket narrowed to the tolerance has converged too (bisection's end)
            converged |= np.isfinite(ha) & (ha - la <= _QUANTILE_RTOL * scale)
            t[idx] = np.where(converged & ~np.isfinite(new), ta, new)
            active[idx[converged]] = False
    t = np.where(qq == 0.5, 0.0, t)
    out[ok] = t
    return out


def t_equivalent_of_f(f, mdf, rdf):
    """The T (>= 0) that has the same two-sided p as an F statistic: ``p = P(F(mdf, rdf) > f)``
    (the upper tail, computed without cancellation), then the t with ``P(|T| > t) = p`` under
    ``rdf`` degrees of freedom. For mdf = 1 this is ``sqrt(f)`` (to rounding); for mdf > 1 it is
    what the 'Or'-mode "T" overlay shows in the port (MATLAB shows sqrt(f)). p below the
    smallest normal double (2.2e-308) is taken as that value, so the result stays finite."""
    f = np.asarray(f, dtype=float)
    mdf = np.broadcast_to(np.asarray(mdf, dtype=float), f.shape)
    with np.errstate(invalid="ignore"):
        p = np.asarray(specfun.fcdf(f, mdf, float(rdf), "upper"), dtype=float)
    q = np.where(np.isnan(p), np.nan, np.maximum(p / 2, _TINY))
    return t_upper_quantile(q, float(rdf))


# --------------------------------------------------------------------------- getGlmStatistics
def get_glm_statistics(d, params=None, verbose=1, precision=None, actual_data=1, *,
                       disp=None, warn=None, progress=None, cancelled=None, max_blocksize=None,
                       ask=None, or_t_statistic="equivalent", rdf_mode="effective",
                       percent_signal=True, noise_model=None):
    """``[d, out] = getGlmStatistics(d, params, verbose, precision, actualData)``: fits the GLM
    ``d.scm`` to every voxel's time series and computes the tests.

    ``d``: ``data`` (x, y, z, frames: a block of slices, single or double), ``volumes`` (1-based
    frames used, normally all), ``scm`` (frames x EVs*components, from make_design_matrix),
    ``nhdr``, ``nHrfComponents``, ``emptyEVcomponents`` (testDesignMatrix's: removed from the
    fit, their estimates NaN) and, for a concatenation, ``concatInfo`` (loadScan's). Each voxel's
    time series is converted to percent signal change (``100*(ts - mean)/mean``) and fitted by
    OLS (computeNormalEquations; residuals through ``eye(n) - scm*pinv(scm)``).

    Degrees of freedom and variances (``rdf_mode``): 'matlab' -- rdf = nFrames - nRegressors - 1,
    s2 = RSS/rdf, the estimates' covariance s2 (X'X)^-1 -- for every scan; 'effective' (the
    default) -- for a concatenation the noise is modelled as white before concatTSeries' per-run
    preprocessing (``noise_model``, or :func:`preprocessing_noise_model` of ``d.concatInfo``
    with ``percent_signal``, concatTSeries' option): s2 = RSS/trace(RV), the covariance s2
    (X'X)^-1 X'VX (X'X)^-1, rdf = trace(RV)^2/trace(RVRV) (Satterthwaite) for the T and F p
    values; a scan without filtering information keeps MATLAB's numbers exactly (module
    docstring), as does a design without residual degrees of freedom (n - p - 1 <= 0: a
    single-trial model). The model's numbers go into ``d.noiseModel``.

    ``params`` (missing fields get MATLAB's defaults): ``contrasts`` (one row per contrast,
    weights of the EVs; the T-tests when ``computeTtests``), ``tTestSide`` ('Both', 'Right',
    'Left'), ``restrictions`` (one matrix per F-test, its rows contrasts; empty rows dropped),
    ``componentsToTest`` (weights of the HRF components) and ``componentsCombination`` ('Add':
    each contrast/restriction row tests the weighted sum of components; 'Or' with more than one
    component tested: one row per component, so every contrast becomes an F-test),
    ``outputStatistic`` (keep T/F values), and the options not ported yet (``covCorrection``
    with a method other than 'none', ``spatialSmoothing``, ``bootstrapTests`` /
    ``bootstrapFweAdjustment`` / ``bootstrapIntervals``, ``TFCE``), which raise
    NotImplementedError.

    Returns ``(d, out)``: a new ``d`` (the caller's is not changed) with ``rdf`` (the residual
    degrees of freedom of the p values: an integer for MATLAB's model, Satterthwaite's real
    number for the effective one), ``mdf`` (one per F-test: rows of its restriction),
    ``noiseModel`` (effective degrees of freedom only: ``traceRV``, ``traceRVRV``,
    ``betaCovariance`` -- the estimates' covariance over s2, which getEstimates uses for the
    standard errors --, ``rdfMatlab`` = n - p - 1, ``percentSignal``, ``filterType``) and, for
    the actual data, ``ehdr`` (x, y, z, EVs, components) and ``s2`` (x, y, z: the residual
    variance); ``out`` with ``contrast`` (x, y, z, contrasts; when there are T-test contrasts),
    ``statistic`` (x, y, z, tests: contrasts then F-tests; with outputStatistic),
    ``parametricP`` (x, y, z, tests; for the actual data when there are tests) and ``r2`` (x, y,
    z). p values are MATLAB's arithmetic (1 - cdf, at least 1e-16).

    ``max_blocksize`` / ``ask``: MATLAB's memory question (see _Alloc). ``or_t_statistic``: the
    'Or'-mode "T" ('equivalent', default; 'sqrtF' reproduces MATLAB)."""
    if or_t_statistic not in OR_T_STATISTICS:
        raise ValueError(f"(getGlmStatistics) or_t_statistic must be one of {OR_T_STATISTICS}")
    if rdf_mode not in RDF_MODES:
        raise ValueError(f"(getGlmStatistics) rdf_mode must be one of {RDF_MODES}")
    out = MatStruct()
    optimal_x_length = 60   # optimizes the OLS residual and MSS computing time

    # ------------------------------------------------------------------ DEFAULT VALUES
    if verbose is None or is_empty(verbose):
        verbose = 1
    if precision is None or is_empty(precision):
        from ...core.prefs import get_pref
        precision = get_pref("defaultPrecision") or "double"
    ft = _dtype(precision)
    if actual_data is None or is_empty(actual_data):
        actual_data = 1
    actual_data = bool(_scalar(actual_data))

    if params is None or (not isinstance(params, (MatStruct, dict)) and is_empty(params)):
        p = MatStruct()
    else:
        p = params.copy(deep=False) if isinstance(params, MatStruct) else MatStruct(dict(params))

    d = d.copy(deep=False)
    scm_full = np.atleast_2d(np.asarray(d.scm, dtype=float))
    if "nHrfComponents" not in d:
        d.nHrfComponents = float(scm_full.shape[1] / _scalar(d.nhdr))
    n_hrf = int(round(_scalar(d.nHrfComponents)))
    n_hdr = int(round(_scalar(d.nhdr)))

    # check that contrasts and fTests have the same number of columns as the design matrix
    if not _defined(p, "contrasts"):
        contrast_matrix = np.zeros((0, scm_full.shape[1] // max(n_hrf, 1)))
        p.contrasts = []
    else:
        contrast_matrix = np.atleast_2d(np.asarray(p.contrasts, dtype=float))
        if scm_full.shape[1] != contrast_matrix.shape[1] * n_hrf:
            raise ValueError("contrasts incompatible with number of EVs")
    contrasts = [contrast_matrix[i:i + 1, :] for i in range(contrast_matrix.shape[0])]

    if "numberContrasts" not in p:
        p.numberContrasts = 0.0
    if "computeTtests" not in p:
        p.computeTtests = 0.0
    if "tTestSide" not in p:
        p.tTestSide = "Both"
    if not _defined(p, "fTestNames"):
        p.fTestNames = []
    if not _defined(p, "restrictions"):
        restrictions = []
    else:
        restrictions = _matrices(p.restrictions)
        if restrictions and scm_full.shape[1] != restrictions[0].shape[1] * n_hrf:
            raise ValueError("F tests incompatible with number of EVs")
        # remove empty contrasts from restriction matrix (not necessary but why not)
        restrictions = [r if np.all(np.any(r != 0, axis=1)) else r[np.any(r != 0, axis=1), :]
                        for r in restrictions]
    if not _defined(p, "componentsToTest"):
        p.componentsToTest = np.ones((1, n_hrf))
    components_to_test = np.asarray(p.componentsToTest, dtype=float).reshape(1, -1)
    if components_to_test.size != n_hrf:
        # MATLAB errors at the first product of the expanded contrasts with the estimates
        raise ValueError(f"(getGlmStatistics) componentsToTest has {components_to_test.size} "
                         f"entries for {n_hrf} HRF components")
    if not _defined(p, "componentsCombination"):
        p.componentsCombination = "Add"
    if str(p.componentsCombination) == "Or" and np.count_nonzero(components_to_test) == 1:
        p.componentsCombination = "Add"   # set to add if there is only one component to test

    if not _defined(p, "outputStatistic"):
        p.outputStatistic = 0.0
    output_statistic = _flag(p, "outputStatistic") and actual_data
    p.outputStatistic = float(output_statistic)

    if not _defined(p, "bootstrapFweAdjustment"):
        p.bootstrapFweAdjustment = 0.0
    bootstrap_fwe_adjustment = _flag(p, "bootstrapFweAdjustment") and actual_data
    if not _defined(p, "bootstrapTests"):
        p.bootstrapTests = 0.0
    if not _defined(p, "noDoubleBootstrap"):
        p.noDoubleBootstrap = 0.0
    bootstrap_tests = _flag(p, "bootstrapTests") and actual_data
    if not _defined(p, "bootstrapIntervals"):
        p.bootstrapIntervals = 0.0
    bootstrap_intervals = _flag(p, "bootstrapIntervals") and actual_data
    if not _defined(p, "alphaConfidenceIntervals"):
        p.alphaConfidenceIntervals = .05
    compute_bootstrap = bootstrap_tests or bootstrap_fwe_adjustment or bootstrap_intervals
    if not compute_bootstrap:
        n_resamples = 0
    elif not _defined(p, "nResamples"):
        n_resamples = 10000
    else:
        n_resamples = int(_scalar(p.nResamples))
    if "covCorrection" not in p or "covCorrectionMethod" not in p \
            or str(p.covCorrectionMethod) == "none":
        p.covCorrection = 0.0
    if _flag(p, "covCorrection"):
        raise NotImplementedError(
            "(getGlmStatistics) covCorrection (correlated-noise correction: "
            f"'{p.get('covCorrectionMethod')}' with Tukey-taper noise covariance estimation) "
            "not ported yet")
    p.covCorrectionMethod = "none"
    cov_correction_method = "none"
    if compute_bootstrap:
        which = [n for n, on in (("bootstrapTests", bootstrap_tests),
                                 ("bootstrapFweAdjustment", bootstrap_fwe_adjustment),
                                 ("bootstrapIntervals", bootstrap_intervals)) if on]
        raise NotImplementedError(f"(getGlmStatistics) {', '.join(which)} (residual bootstrap) "
                                  "not ported yet")
    if _flag(p, "spatialSmoothing"):
        raise NotImplementedError("(getGlmStatistics) spatialSmoothing not ported yet")
    if _flag(p, "TFCE"):
        raise NotImplementedError("(getGlmStatistics) TFCE (threshold-free cluster enhancement, "
                                  "which needs FSL) not ported yet")
    del n_resamples                             # 0: one pass of the bootstrap loop

    # ------------------------------------------------------------------ INITIALIZATION
    empty_ev = as_index_list(d.get("emptyEVcomponents") if "emptyEVcomponents" in d else None)
    empty_set = set(empty_ev)
    keep_cols = [k for k in range(scm_full.shape[1]) if k not in empty_set]
    scm = scm_full[:, keep_cols]                 # remove empty components if any
    # precalculate the normal equation for Ordinary Least Squares
    inv_cov_evs, pinv_x = compute_normal_equations(scm, warn=warn)

    volumes = as_index_list(d.volumes) if "volumes" in d and not is_empty(d.get("volumes")) \
        else None
    data = np.asarray(d.data)
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64)
    shape = list(data.shape) + [1] * (4 - data.ndim)
    data = data.reshape(shape)
    if volumes is None:
        volumes = list(range(shape[3]))
    n_frames = len(volumes)
    dim = (shape[0], shape[1], shape[2], n_frames)

    residual_forming = np.eye(n_frames) - scm @ pinv_x   # computes the residuals directly
    # MATLAB's comment says "SHOULD BE nFrames-size(scm,2)"; the -1 is right for white noise:
    # the data's mean is removed (one more degree of freedom) and the design's columns have
    # zero mean. For a concatenation the runs' preprocessing removes more (effective model)
    d.rdf = float(n_frames - scm.shape[1] - 1)
    s2_divisor = d.rdf                  # RSS / s2_divisor = s2
    p_rdf = d.rdf                       # the degrees of freedom of the t and F distributions
    beta_cov = inv_cov_evs              # the estimates' covariance over s2
    if rdf_mode == "effective" and d.rdf > 0:
        # (no residual degrees of freedom -- a design with as many columns as frames, e.g. a
        # single-trial model -- leaves MATLAB's numbers, which say so, and spares p x p products)
        model = noise_model
        if model is None:
            model = preprocessing_noise_model(d.get("concatInfo") if "concatInfo" in d else None,
                                              percent_signal=percent_signal, warn=warn)
        if model is not None:
            if model.n_frames != shape[3]:
                _warn_fn(warn)(f"(getGlmStatistics) the concatenation has {model.n_frames} "
                               f"frames, the data {shape[3]}: degrees of freedom as MATLAB's "
                               "(n - p - 1)")
            else:
                nm = noise_model_statistics(model, scm, inv_cov_evs, volumes)
                s2_divisor = nm["traceRV"]
                p_rdf = nm["rdf"]
                beta_cov = nm["betaCovariance"]
                d.noiseModel = MatStruct(
                    description="white noise before the preprocessing of each run "
                                "(concatTSeries); OLS sandwich covariance; Satterthwaite rdf",
                    filterType=model.filter_type, percentSignal=float(model.percent_signal),
                    projection=float(model.projection), traceRV=nm["traceRV"],
                    traceRVRV=nm["traceRVRV"], rdfMatlab=d.rdf, betaCovariance=beta_cov)
                d.rdf = float(p_rdf)

    number_contrasts = len(contrasts)
    if str(p.componentsCombination) == "Or" and np.count_nonzero(components_to_test) > 1:
        # components of a given EV are tested independently from each other in an F test: the
        # contrasts become F tests (two-sided)
        components_to_test = np.diag((components_to_test.ravel() != 0).astype(float))
        restrictions = contrasts + restrictions
        contrasts = []
    number_f_tests = len(restrictions)

    # expand restriction matrices using kronecker products, remove empty EV components
    restrictions = [np.kron(r, components_to_test)[:, keep_cols] for r in restrictions]
    contrasts = [np.kron(c, components_to_test)[:, keep_cols] for c in contrasts]

    r_inv_cov_ev_rp = []
    if restrictions:
        mdf = list(np.asarray(d.mdf, dtype=float).ravel()) if "mdf" in d \
            and not is_empty(d.get("mdf")) else []
        for i_r in range(number_f_tests):
            r = restrictions[i_r]
            restrictions[i_r] = r = r[np.any(r != 0, axis=1), :]          # remove lines of 0
            if i_r < len(mdf):
                mdf[i_r] = float(r.shape[0])
            else:
                mdf.extend([0.0] * (i_r - len(mdf)) + [float(r.shape[0])])
            r_inv_cov_ev_rp.append((r @ beta_cov) @ r.T)
        d.mdf = row(mdf)

    number_t_tests = len(contrasts)
    number_tests = number_t_tests + number_f_tests
    compute_t_tests = _flag(p, "computeTtests")
    t_test_side = str(p.tTestSide)

    # ------------------------------------------------------------------ PRE-ALLOCATION
    n_comp = n_hdr * n_hrf - len(empty_ev)
    alloc = _Alloc(_nbytes(d), ft, max_blocksize, ask, disp)
    betas = alloc(n_comp, dim[0])
    this_s2 = alloc(dim[0], 1)
    this_residuals = alloc(dim[3], dim[0])
    rss = tss = None
    if actual_data:
        d.ehdr = alloc(n_comp, dim[0], dim[1], dim[2])
        rss = alloc(dim[0], dim[1], dim[2])
        tss = alloc(dim[0], dim[1], dim[2])
        d.s2 = alloc(dim[0], dim[1], dim[2])
    this_contrast_betas = None
    if number_t_tests:
        this_contrast_betas = alloc(dim[0], number_t_tests)
        out.contrast = alloc(number_t_tests, dim[0], dim[1], dim[2])
    this_statistic = this_parametric_p = this_contrast_beta_ste = mss = None
    if number_f_tests or compute_t_tests:
        this_statistic = alloc(dim[0], number_tests)
        this_parametric_p = alloc(dim[0], number_tests)
        this_contrast_beta_ste = alloc(dim[0], len(contrasts))
        if compute_bootstrap or output_statistic:
            out.statistic = alloc(number_tests, dim[0], dim[1], dim[2])
        if actual_data:
            # always output the parametric P if it's the actual data
            out.parametricP = alloc(number_tests, dim[0], dim[1], dim[2])
        if number_f_tests:
            mss = alloc(dim[0], number_f_tests)
    del betas, this_s2, this_residuals          # (reassigned whole, as in MATLAB)

    # ------------------------------------------------------------------ MAIN LOOP
    from ...core.jobs import check_cancelled
    # MATLAB multiplies these double matrices with single data in single: cast them once
    dt = data.dtype
    rf = residual_forming.astype(dt, copy=False)
    px = pinv_x.astype(dt, copy=False)
    contrasts_dt = [c.astype(dt, copy=False) for c in contrasts]
    restrictions_dt = [r.astype(dt, copy=False) for r in restrictions]
    c_inv_c = [((c @ beta_cov) @ c.T).item() for c in contrasts]
    rdf = float(p_rdf)
    mdf_values = [float(x) for x in np.asarray(d.mdf, dtype=float).ravel()] if number_f_tests \
        else []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for z in range(dim[2]):
            if cancelled is not None:
                check_cancelled(cancelled)
            # permute timeseries frames in first dimension to compute residuals (one copy, in
            # Fortran order so that each row of y is contiguous)
            block = data[:, :, z, :]
            if volumes != list(range(block.shape[2])):
                block = block[:, :, volumes]
            timeseries = np.array(np.moveaxis(block, 2, 0), order="F")      # always a new array
            del block
            # subtract off column means, convert to percent signal change (in place on the copy:
            # MATLAB's operations in MATLAB's order, ts - mean, then 100*ts, then ./mean)
            colmeans = timeseries.mean(axis=0, keepdims=True)
            timeseries -= colmeans
            timeseries *= 100
            timeseries /= colmeans
            del colmeans
            # (spatial smoothing goes here: not ported, raised above)

            # -------------------------------- ORDINARY LEAST SQUARES
            residuals = np.full(timeseries.shape, np.nan, dtype=ft, order="F")
            for y in range(dim[1]):
                residuals[:, :, y] = rf @ timeseries[:, :, y]
            # (noise covariance estimation goes here: not ported, raised above)

            # -------------------------------- LOOP over Y: STATISTICS
            for y in range(dim[1]):
                # (covariance matrix estimation per row goes here: not ported)
                if cov_correction_method != "generalizedFTest":
                    if cov_correction_method in ("none", "varianceCorrection"):
                        betas = px @ timeseries[:, :, y]          # the OLS beta weights
                    # ---- BOOTSTRAP LOOP (one pass: the actual data; resampling not ported)
                    for i_boot in range(1):
                        this_residuals = residuals[:, :, y]
                        if actual_data or number_f_tests or (number_t_tests and compute_t_tests):
                            this_rss = np.sum(this_residuals ** 2, axis=0)
                            this_s2 = this_rss / s2_divisor

                        # ---------------------------- T-TESTS
                        if number_t_tests:
                            for i_c in range(number_t_tests):
                                this_contrast_betas[:, i_c] = (contrasts_dt[i_c] @ betas)[0]
                            if compute_t_tests:
                                for i_c in range(number_t_tests):
                                    this_contrast_beta_ste[:, i_c] = this_s2 * c_inv_c[i_c]
                                this_contrast_beta_ste = np.sqrt(this_contrast_beta_ste)
                                this_statistic[:, :number_t_tests] = \
                                    this_contrast_betas / this_contrast_beta_ste
                                if t_test_side == "Both":
                                    this_statistic[:, :number_t_tests] = \
                                        np.abs(this_statistic[:, :number_t_tests])
                                elif t_test_side == "Left":
                                    this_statistic[:, :number_t_tests] = \
                                        -1 * this_statistic[:, :number_t_tests]
                                this_parametric_p[:, :number_t_tests] = t_to_p(
                                    this_statistic[:, :number_t_tests], rdf, t_test_side)

                        # ---------------------------- F-TESTS
                        # F = (MSS / number of betas of interest) / (RSS / rdf), with
                        # MSS = b'R'(R inv(X'X) R')^-1 R b, 60 voxels at a time
                        for i_r in range(number_f_tests):
                            ss_beta = restrictions_dt[i_r] @ betas
                            for i_x in range(int(math.ceil(dim[0] / optimal_x_length))):
                                xs = slice(i_x * optimal_x_length,
                                           min((i_x + 1) * optimal_x_length, dim[0]))
                                w = mrdivide(ss_beta[:, xs].T, r_inv_cov_ev_rp[i_r])
                                mss[xs, i_r] = np.einsum("ij,ji->i", w, ss_beta[:, xs])
                            this_statistic[:, number_t_tests + i_r] = \
                                (mss[:, i_r] / mdf_values[i_r]) / this_s2
                        if number_f_tests:
                            this_parametric_p[:, number_t_tests:] = f_to_p(
                                this_statistic[:, number_t_tests:], rdf,
                                mdf_values[:number_f_tests])
                        # (TFCE and the bootstrap counters go here: not ported)

                        if i_boot == 0:            # actual values to save
                            if actual_data:
                                d.ehdr[:, :, y, z] = betas
                                rss[:, y, z] = this_rss
                                tss[:, y, z] = np.sum(timeseries[:, :, y] ** 2, axis=0)
                                d.s2[:, y, z] = this_s2
                            if number_t_tests:
                                out.contrast[:, :, y, z] = this_contrast_betas.T
                            if (number_f_tests or compute_t_tests) and actual_data:
                                out.parametricP[:, :, y, z] = this_parametric_p.T
                            if (number_f_tests or (number_t_tests and compute_t_tests)) \
                                    and output_statistic:
                                out.statistic[:, :, y, z] = this_statistic.T
                    # (bootstrap p values and confidence intervals go here: not ported)
            del residuals, timeseries
            if progress is not None:
                progress((z + 1) / dim[2], "(getGlmStatistics) Estimating model parameters")

        # in the case we computed contrasts on several components using option 'Or', the first
        # numberContrasts F values are the contrasts' tests
        if number_contrasts > number_t_tests and output_statistic:
            f_values = np.asarray(out.statistic[:number_contrasts], dtype=float)
            if or_t_statistic == "sqrtF":
                # MATLAB (getGlmStatistics.m:962): "T values are the square roots of the
                # numberContrasts first F values" -- true for one component only
                t_values = np.sqrt(f_values)
            else:
                mdf_c = np.asarray(d.mdf[0, :number_contrasts], dtype=float)
                t_values = t_equivalent_of_f(f_values, mdf_c.reshape(-1, 1, 1, 1), d.rdf)
            stat = out.statistic.copy()
            stat[:number_contrasts] = t_values
            out.statistic = stat
            # MATLAB removes params.numberContrasts entries (the same number, as glmAnalysis
            # sets params.numberContrasts = size(contrasts,1))
            d.mdf = d.mdf[:, number_contrasts:]

        # reshape to the right dimensions
        if number_t_tests:
            out.contrast = np.moveaxis(out.contrast, 0, 3)
        if actual_data:
            # variance accounted for by the estimated hdr
            out.r2 = (1 - rss / tss).astype(ft, copy=False)
            ehdr = d.ehdr
            if empty_ev:
                # replace empty EV parameter estimates by NaNs -- MATLAB quirk: nan(...) is
                # double, so with empty components d.ehdr is double whatever the precision
                full = np.full((n_hrf * n_hdr,) + dim[:3], np.nan)
                full[keep_cols] = ehdr
                ehdr = full
            # nhdr and components on two dimensions: (x, y, z, EV, component)
            d.ehdr = np.transpose(ehdr.reshape((n_hdr, n_hrf) + dim[:3]), (2, 3, 4, 0, 1))
        if number_tests:
            if (number_f_tests or compute_t_tests) and actual_data:
                out.parametricP = np.moveaxis(out.parametricP, 0, 3)
            if (number_f_tests or compute_t_tests) and output_statistic:
                out.statistic = np.moveaxis(out.statistic, 0, 3)
    # (MATLAB's negative-variance warnings come from the covCorrection paths only)
    return d, out
