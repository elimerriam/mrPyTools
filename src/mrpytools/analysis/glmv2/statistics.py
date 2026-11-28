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

Fixed on purpose (docs/differences.md, "GLM_v2 analysis: design, HRFs and statistics"): in 'Or'
mode with more than one component tested, MATLAB's "T" statistic of a contrast is sqrt(F) of an
F-test with as many numerator degrees of freedom as components -- not t-distributed, so the
number on the "T (...)" overlay does not mean what a T means (its p values are right). The port
stores the T with the same two-sided p (:func:`t_equivalent_of_f`); ``or_t_statistic='sqrtF'``
reproduces MATLAB.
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
           "OR_T_STATISTICS"]

#: the 'Or'-mode "T" statistics: 'equivalent' (the port's default: the T with the F-test's
#: two-sided p) and 'sqrtF' (MATLAB's)
OR_T_STATISTICS = ("equivalent", "sqrtF")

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


def t_upper_quantile(q, nu):
    """The t >= 0 whose upper tail P(T > t) under Student's t with ``nu`` degrees of freedom is
    ``q`` (0 < q <= 1/2), without tail loss: Newton's method on log P(T > t) (specfun's
    t_upper_tail, computed without cancellation) from the Cornish-Fisher expansion around the
    normal quantile, kept inside a bracket (bisection when a step leaves it). Accurate to a few
    1e-14 relative down to q = 1e-300. q of 0.5 gives 0; NaN gives NaN."""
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
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        for _ in range(100):
            u = np.asarray(specfun.t_upper_tail(t, nu), dtype=float)
            above = u > qq                      # t too small
            lo = np.where(above, np.maximum(lo, t), lo)
            hi = np.where(~above, np.minimum(hi, t), hi)
            log_u = np.log(np.maximum(u, 1e-323))
            step = (log_u - log_q) * np.exp(log_u - _t_log_pdf(t, nu))
            new = t + step
            bad = ~np.isfinite(new) | (new <= lo) | (new >= hi)
            mid = np.where(np.isfinite(hi), (lo + hi) / 2, np.maximum(2 * t, t + 1))
            new = np.where(bad, mid, new)
            done = np.abs(new - t) <= 4 * np.finfo(float).eps * np.maximum(np.abs(new), 1e-300)
            t = new
            if np.all(done):
                break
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
                       ask=None, or_t_statistic="equivalent"):
    """``[d, out] = getGlmStatistics(d, params, verbose, precision, actualData)``: fits the GLM
    ``d.scm`` to every voxel's time series and computes the tests.

    ``d``: ``data`` (x, y, z, frames: a block of slices, single or double), ``volumes`` (1-based
    frames used, normally all), ``scm`` (frames x EVs*components, from make_design_matrix),
    ``nhdr``, ``nHrfComponents`` and ``emptyEVcomponents`` (testDesignMatrix's: removed from the
    fit, their estimates NaN). Each voxel's time series is converted to percent signal change
    (``100*(ts - mean)/mean``), fitted by OLS (computeNormalEquations; residuals through
    ``eye(n) - scm*pinv(scm)``), with ``rdf = nFrames - nRegressors - 1``.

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

    Returns ``(d, out)``: a new ``d`` (the caller's is not changed) with ``rdf``, ``mdf`` (one per
    F-test: rows of its restriction), and, for the actual data, ``ehdr`` (x, y, z, EVs,
    components) and ``s2`` (x, y, z: the residual variance); ``out`` with ``contrast`` (x, y, z,
    contrasts; when there are T-test contrasts), ``statistic`` (x, y, z, tests: contrasts then
    F-tests; with outputStatistic), ``parametricP`` (x, y, z, tests; for the actual data when
    there are tests) and ``r2`` (x, y, z). p values are MATLAB's (1 - cdf, at least 1e-16).

    ``max_blocksize`` / ``ask``: MATLAB's memory question (see _Alloc). ``or_t_statistic``: the
    'Or'-mode "T" ('equivalent', default; 'sqrtF' reproduces MATLAB)."""
    if or_t_statistic not in OR_T_STATISTICS:
        raise ValueError(f"(getGlmStatistics) or_t_statistic must be one of {OR_T_STATISTICS}")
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
    # MATLAB's comment says "SHOULD BE nFrames-size(scm,2)"; it is right as it is: the data's mean
    # is removed (one more degree of freedom) and the design's columns have zero mean
    d.rdf = float(n_frames - scm.shape[1] - 1)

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
            r_inv_cov_ev_rp.append((r @ inv_cov_evs) @ r.T)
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
    c_inv_c = [((c @ inv_cov_evs) @ c.T).item() for c in contrasts]
    rdf = float(d.rdf)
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
                            this_s2 = this_rss / rdf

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
