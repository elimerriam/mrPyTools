"""p-value transforms and multiple-testing adjustments of GLM_v2's statistics:
``mrLoadRet/Analysis/transformStatistic.m`` (convertStatistic, fdrAdjust, linearStepUpFdr) and
``Plugin/GLM_v2/newGlmAnalysis/fweAdjust.m`` and ``estimateNumberTrueH0.m``.

glmAnalysis adjusts each test's p-value map over all the voxels analysed (one volume per test),
with every method its advanced statistics dialog offers:

* FDR (``fdrMethod``): 'Step-up' (Benjamini-Hochberg; with ``fdrAssumption`` 'None' the
  Benjamini-Yekutieli constant sum(1/i)), 'Adaptive Step-up' (BH with the estimated number of
  true null hypotheses), 'Two-stage Step-up' and 'Multiple-stage Step-up' / 'Step-down'
  (Benjamini, Krieger & Yekutieli 2006, definitions 6 and 7; 'Multiple-stage Step-up' as the
  adjusted p of MATLAB's procedure, a fix -- MATLAB's map is its rejections at one level);
* FWE (``fweMethod``): 'Single-step (Bonferroni)', 'Adaptive Single-step', 'Step-down (Holm)',
  'Adaptive Step-down', 'Step-up (Hochberg)', 'Hommel';
* the number of true nulls (``trueNullsEstimationMethod``, for the adaptive methods): 'Raw
  P-values Cut-off' (Storey), 'Lowest Slope' (Hochberg & Benjamini 1990), 'Least Squares'
  (Hsueh et al. 2003);

then converts p to the overlay's ``testOutput``: 'P value', 'Z value' (norminv(1-p), negative Z
set to 0) or '-log10(P) value'.

MATLAB's arithmetic in double precision; for single-precision p maps (MATLAB then adjusts in
single) the adjustment is computed in double and stored in single -- the same values to within
an ulp of single. The Hommel adjustment is combine/functions.py's O(n log n) one (equal to
fweAdjust.m's quadratic loop bit for bit); 'Multiple-stage Step-up' (MATLAB's map, with
``multistage_step_up='matlab'``) finds MATLAB's stopping index without its quadratic loop,
exactly, and its adjusted p (the default) is O(n) on the sorted p.
"""

from __future__ import annotations

import numpy as np

from ... import specfun
from ...io.matfile import MatStruct, is_empty

__all__ = ["transform_statistic", "convert_statistic", "fdr_adjust", "linear_step_up_fdr",
           "fwe_adjust", "estimate_number_true_h0", "FDR_METHODS", "FWE_METHODS",
           "TRUE_NULLS_ESTIMATION_METHODS", "FDR_ASSUMPTIONS", "TEST_OUTPUTS",
           "MULTISTAGE_STEP_UP_OUTPUTS"]

#: the choices of getGlmAdvancedStatisticParamsGUI
FDR_METHODS = ("Step-up", "Adaptive Step-up", "Two-stage Step-up", "Multiple-stage Step-down",
               "Multiple-stage Step-up")
FWE_METHODS = ("Single-step (Bonferroni)", "Adaptive Single-step", "Step-down (Holm)",
               "Adaptive Step-down", "Step-up (Hochberg)", "Hommel")
TRUE_NULLS_ESTIMATION_METHODS = ("Lowest Slope", "Raw P-values Cut-off", "Least Squares")
FDR_ASSUMPTIONS = ("Independence/Positive dependence", "None")
TEST_OUTPUTS = ("P value", "Z value", "-log10(P) value")


def _get(params, name, default):
    """``params.name`` unless fieldIsNotDefined (missing or empty)."""
    if isinstance(params, (MatStruct, dict)) and name in params and not is_empty(params[name]):
        return params[name]
    return default


def _flag(v) -> bool:
    return bool(np.all(np.asarray(v, dtype=float) != 0))


def _dtype(precision):
    p = "double" if precision is None or is_empty(precision) else str(precision).lower()
    if p == "single":
        return np.float32
    if p == "double":
        return np.float64
    raise ValueError(f"(transformStatistic) unknown precision '{precision}' (single or double)")


def _sorted_finite(p):
    """``isNotNan = ~isnan(p); p = p(isNotNan); [p, sortingIndex] = sort(p)``: the non-NaN values
    in MATLAB's linear (column-major) order, sorted stably; with the mask and the order."""
    p = np.asarray(p, dtype=float)
    flat = p.ravel(order="F")
    ok = ~np.isnan(flat)
    data = flat[ok]
    order = np.argsort(data, kind="stable")
    return data[order], order, ok, p.shape


def _unsorted(adjusted, order, ok, shape):
    """``adjustedP(sortingIndex) = adjustedP; adjustedPdata = NaN(sizePdata);
    adjustedPdata(isNotNan) = adjustedP``."""
    vals = np.empty(adjusted.size)
    vals[order] = adjusted
    flat = np.full(ok.size, np.nan)
    flat[ok] = vals
    return flat.reshape(shape, order="F")


# ------------------------------------------------------------------- estimateNumberTrueH0.m
def estimate_number_true_h0(p, params=None):
    """``[numberTrueH0, lambda] = estimateNumberTrueH0(p, params)``: the estimated number of true
    null hypotheses among the non-NaN p values, and the raw p cut-off that corresponds to it,
    by ``params.trueNullsEstimationMethod``:

    * 'Raw P-values Cut-off' (Storey et al. 2004): lambda = ``trueNullsEstimationThreshold``,
      m0 = (#{p >= lambda} + 1)/(1 - lambda);
    * 'Lowest Slope' (Hochberg & Benjamini 1990): m0_i = (m + 1 - i)/(1 - p_(i)) at the first i
      where it increases; lambda = p_(i);
    * 'Least Squares' (Hsueh et al. 2003): the least-squares fit of the number of rejections at
      each cut-off; lambda the first p at which Storey's estimate drops below it;
    * anything else: m0 = m, lambda = 0.

    m0 is capped at m. Returns ``(None, None)`` -- MATLAB's empty results -- where MATLAB finds no
    estimate ('Lowest Slope' when the estimates never increase; lambda alone for 'Least Squares'
    when no p qualifies)."""
    s, _, _, _ = _sorted_finite(p)
    n = s.size
    method = str(_get(params, "trueNullsEstimationMethod", ""))
    i = np.arange(1, n + 1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "Raw P-values Cut-off":
            lam = float(np.asarray(_get(params, "trueNullsEstimationThreshold", .05),
                                   dtype=float).ravel()[0])
            m0 = (n - np.count_nonzero(s < lam) + 1) / (1 - lam)
            return float(np.fmin(m0, n)), lam
        if method == "Lowest Slope":
            m0s = (n + 1 - i) / (1 - s)
            inc = np.flatnonzero(np.diff(m0s) > 0)
            if inc.size == 0:
                return None, None                  # MATLAB: numberTrueH0([]+1) is empty
            k = int(inc[0])                        # 0-based k (MATLAB's k-1)
            return float(np.fmin(m0s[k + 1], n)), float(s[k])
        if method == "Least Squares":
            beta = np.cumsum(i) / i ** 2
            x = s - beta
            y = i - n * beta
            m0 = float(np.sum(x * y) / np.sum(x ** 2))
            m0 = float(np.fmin(m0, n))
            below = np.flatnonzero((n + 1 - i) / (1 - s) < m0)
            lam = float(s[below[0]]) if below.size else None
            return m0, lam
    return float(n), 0.0


# ---------------------------------------------------------------------------------- fdrAdjust
def linear_step_up_fdr(p_sorted, dependence_correction_constant=1.0, true_h0_ratio=1.0):
    """linearStepUpFdr (transformStatistic.m:185): the step-up adjusted p values of sorted p
    values, ``min(p.*m./(1:m)'.*c*ratio, 1)``, made monotonic from the largest down (each the
    minimum of itself and the next)."""
    s = np.asarray(p_sorted, dtype=float)
    n = s.size
    if n == 0:
        return s.copy()
    with np.errstate(invalid="ignore"):
        q = np.fmin(s * n / np.arange(1, n + 1, dtype=float) * float(dependence_correction_constant)
                    * float(true_h0_ratio), 1.0)
    return np.fmin.accumulate(q[::-1])[::-1]


def _multiple_stage_step_up_k(s, q) -> int:
    """MATLAB's ``while i<numberH0 && ~isempty(l), i=i+1; l = find(pData(i:numberH0) <=
    q*(i:numberH0)'./(numberH0+1-i*(1-q)),1,'last'); end; k=i`` without its quadratic loop: for
    each l the threshold fl(fl(q*l)/D_i), D_i = fl(fl(m+1) - fl(i*fl(1-q))), never decreases with
    i, so p_(l) passes from some i_l on (found by bisection, with the same floating-point
    operations); some l >= i passes at step i iff min over l >= i of i_l is <= i."""
    n = s.size
    if n == 0:
        return 0
    one_minus_q = 1.0 - q
    ell = np.arange(1, n + 1, dtype=float)
    a = q * ell

    def passes(i_vals):                     # p_(l) <= q*l/(m+1-i*(1-q)), elementwise in l
        den = (n + 1.0) - i_vals * one_minus_q
        return s <= a / den

    lo = np.ones(n)                         # bisection on i in [1, n+1] (n+1: never)
    hi = np.full(n, n + 1.0)
    ok_hi = passes(np.full(n, float(n)))
    hi = np.where(ok_hi, float(n), hi)
    lo_pass = passes(lo)
    hi = np.where(lo_pass, 1.0, hi)
    active = ~lo_pass & ok_hi
    while np.any(active):
        mid = np.floor((lo + hi) / 2)
        pm = passes(mid)
        hi = np.where(active & pm, mid, hi)
        lo = np.where(active & ~pm, mid, lo)
        active = active & (hi - lo > 1)
    first_i = hi                            # i_l (n+1 when p_(l) never passes)
    suffix_min = np.minimum.accumulate(first_i[::-1])[::-1]
    fails = np.flatnonzero(suffix_min > np.arange(1, n + 1))
    return int(min(fails[0] + 1, n)) if fails.size else n


def _multiple_stage_step_up_adjusted(s):
    """The adjusted p of MATLAB's 'Multiple-stage Step-up' procedure (Benjamini, Krieger &
    Yekutieli 2006, definition 7's step-up within step-down): at level q it rejects H_(1..k),
    k = max{i : for all j <= i there exists l >= j with p_(l) <= q l/(m+1-j(1-q))}. The smallest
    q at which H_(i) is rejected: p_(l) passes step j iff q >= p_(l)(m+1-j)/(l - j p_(l)) (the
    critical value grows with q), so step j passes iff q >= Q_j = min_{l>=j} of that, which is
    (m+1-j)/(M_j - j) with M_j = max_{l>=j} l/p_(l); H_(i) needs every step j <= i: adjusted
    p_(i) = min(1, max_{j<=i} Q_j). O(m) on the sorted p (checked against the procedure on a
    grid of q: the same rejections away from the rounding of the thresholds). p = 0 gives 0."""
    n = s.size
    if n == 0:
        return s.copy()
    j = np.arange(1, n + 1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = j / s                                  # l/p_(l) (inf for p = 0)
        m_j = np.maximum.accumulate(ratio[::-1])[::-1]
        q_j = (n + 1 - j) / (m_j - j)
    q_j = np.where(np.isnan(q_j), np.inf, q_j)         # (0/0 cannot happen: n+1-j >= 1)
    return np.fmin(np.maximum.accumulate(q_j), 1.0)


#: 'Multiple-stage Step-up''s FDR-adjusted overlay: 'adjusted' (the port's default: the adjusted
#: p of the procedure) and 'matlab' (MATLAB's map: raw p where rejected at
#: trueNullsEstimationThreshold, 1 elsewhere)
MULTISTAGE_STEP_UP_OUTPUTS = ("adjusted", "matlab")


def fdr_adjust(p, params=None, *, fix_empty_estimate=True, multistage_step_up="adjusted"):
    """fdrAdjust (transformStatistic.m:83): FDR-adjusted p values of one map (NaNs are not tests
    and stay NaN), by ``params.fdrMethod`` and ``params.fdrAssumption`` (module docstring).

    Fixed on purpose: 'Multiple-stage Step-up' -- MATLAB returns a corrected p rather than an
    adjusted p: the raw p of the hypotheses rejected at level ``trueNullsEstimationThreshold``,
    1 for the others ("the adjustment procedure seems a bit complicated... so I'll leave it for
    now"), and when every hypothesis passes the last is set to 1 all the same (k = numberH0) --
    so its "FDR-adjusted P" overlay is not an adjusted p (thresholding it at another level does
    not give that level's rejections) and depends on a threshold the overlay does not show. The
    port gives the adjusted p of the same procedure (:func:`_multiple_stage_step_up_adjusted`):
    the smallest level at which each voxel is rejected, so that the overlay thresholded at q
    is the procedure at level q. ``multistage_step_up='matlab'`` gives MATLAB's map. Like
    MATLAB's, the procedure ignores ``fdrAssumption``.

    Fixed on purpose (crashes): 'Adaptive Step-up' with 'Lowest Slope' errors in MATLAB when the
    slope estimates never increase (estimateNumberTrueH0 returns [], and ``x*[]`` fails); the
    port uses the number of tests then (no adaptation), as fweAdjust does with an empty
    estimate (``fix_empty_estimate=False`` raises MATLAB's error). 'Multiple-stage Step-up' of a
    map without any non-NaN p (MATLAB: ``correctedP(0:end)``, an index error that aborts the
    analysis) gives the NaN map."""
    if multistage_step_up not in MULTISTAGE_STEP_UP_OUTPUTS:
        raise ValueError(f"(transformStatistic) multistage_step_up must be one of "
                         f"{MULTISTAGE_STEP_UP_OUTPUTS}")
    s, order, ok, shape = _sorted_finite(p)
    n = s.size
    assumption = str(_get(params, "fdrAssumption", "Independence/Positive dependence"))
    if assumption == "Independence/Positive dependence":
        c = 1.0
    elif assumption == "None":
        c = float(np.sum(1.0 / np.arange(1, n + 1, dtype=float)))
    else:
        raise ValueError(f"(transformStatistic) unknown fdrAssumption '{assumption}'")
    method = str(_get(params, "fdrMethod", "Step-up"))
    q_thr = float(np.asarray(_get(params, "trueNullsEstimationThreshold", .05),
                             dtype=float).ravel()[0])
    if method == "Step-up":
        adjusted = linear_step_up_fdr(s, c, 1.0)
    elif method == "Adaptive Step-up":            # definition 3 in Benjamini et al. 2006
        m0, _ = estimate_number_true_h0(s, params)
        if m0 is None:
            if not fix_empty_estimate:
                raise ValueError("(transformStatistic) Incorrect dimensions for matrix "
                                 "multiplication (estimateNumberTrueH0 returned [])")
            m0 = float(n)
        m0 = float(np.fmin(np.ceil(m0), n))
        with np.errstate(invalid="ignore", divide="ignore"):
            adjusted = linear_step_up_fdr(s, c, m0 / n if n else np.nan)
    elif method == "Two-stage Step-up":           # definition 6 in Benjamini et al. 2006
        adjusted = linear_step_up_fdr(s, c, 1.0)
        number_false_h0 = int(np.count_nonzero(adjusted < (q_thr / (q_thr + 1))))
        if number_false_h0:
            nh0 = adjusted.size
            adjusted = linear_step_up_fdr(s, c, (nh0 - number_false_h0) / nh0)
    elif method == "Multiple-stage Step-up":      # definition 7 (step-up within step-down)
        if n == 0:
            adjusted = s.copy()                       # no test: the NaN map (MATLAB errors)
        elif multistage_step_up == "adjusted":
            adjusted = _multiple_stage_step_up_adjusted(s)
        else:
            k = _multiple_stage_step_up_k(s, q_thr)
            adjusted = s.copy()
            adjusted[k - 1:] = 1.0
    elif method == "Multiple-stage Step-down":    # step-down version of definition 7
        i = np.arange(1, n + 1, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted = (s * (n + 1) - s * i) / (i - s * i)
        if n:
            adjusted = np.fmax.accumulate(adjusted)   # monotonicity from the smallest p up
        adjusted = np.fmin(adjusted, 1.0)
    else:
        raise ValueError(f"(transformStatistic) unknown fdrMethod '{method}'")
    return _unsorted(np.asarray(adjusted, dtype=float), order, ok, shape)


# ---------------------------------------------------------------------------------- fweAdjust
def fwe_adjust(p, params=None, number_true_h0=None, lam=None):
    """``adjustedP = fweAdjust(p, params, numberTrueH0, lambda)``: FWE-adjusted p values of one
    map (NaNs stay NaN), by ``params.fweMethod`` (module docstring; Wright 1992's adjusted
    versions). The step-down / step-up methods use ``min(m-i+1, numberTrueH0)`` and the factor
    ``1+lambda``; an empty (None) ``number_true_h0`` or ``lam`` means m and 0. Bounded by 1."""
    method = str(_get(params, "fweMethod", "Hommel"))
    if method == "Hommel":
        from ...combine.functions import hommel_adjust
        return hommel_adjust(np.asarray(p, dtype=float))
    s, order, ok, shape = _sorted_finite(p)
    n = s.size
    if number_true_h0 is None or is_empty(number_true_h0) or lam is None or is_empty(lam):
        m0, lam_v = float(n), 0.0
    else:
        m0 = float(np.asarray(number_true_h0, dtype=float).ravel()[0])
        lam_v = float(np.asarray(lam, dtype=float).ravel()[0])
    if method in ("Single-step (Bonferroni)", "Adaptive Single-step"):
        adjusted = s * m0
    elif method in ("Step-down (Holm)", "Adaptive Step-down"):
        adjusted = s * (1 + lam_v) * np.minimum(np.arange(n, 0, -1, dtype=float), m0)
        if n:
            adjusted = np.fmax.accumulate(adjusted)
    elif method == "Step-up (Hochberg)":
        adjusted = s * (1 + lam_v) * np.minimum(np.arange(n, 0, -1, dtype=float), m0)
        if n:
            adjusted = np.fmin.accumulate(adjusted[::-1])[::-1]
    else:
        raise ValueError(f"(fweAdjust) unknown fweMethod '{method}'")
    adjusted = np.fmin(adjusted, 1.0)
    return _unsorted(adjusted, order, ok, shape)


# -------------------------------------------------------------------------- convertStatistic
def convert_statistic(p, test_output="P value", output_precision="double"):
    """convertStatistic (transformStatistic.m:60): p values to the overlay's ``testOutput`` --
    'Z value': ``norminv(1-p)`` with p = 0 taken as 1e-16 and negative Z set to 0; '-log10(P)
    value': ``-log10(p)``, p = 0 taken as 1e-16; anything else: p itself -- in
    ``output_precision`` ('double' or 'single').

    MATLAB's arithmetic kept on purpose: unlike PtoZ (Combine/Transform, which the port computes
    as -norminv(p)), the p here are never below 1e-16 (getGlmStatistics floors them), so
    norminv(1-p) has no infinities, and glmAnalysis sets the Z overlays' range and clip to
    norminv(1-1e-16) = 8.2095 -- a Z computed without MATLAB's rounding of 1-p would reach 8.2221
    and fall outside the clip, hiding the strongest voxels."""
    dt = _dtype(output_precision)
    out = np.array(p, dtype=float)
    test_output = str(test_output)
    with np.errstate(invalid="ignore", divide="ignore"):
        if test_output == "Z value":
            out[out == 0] = 1e-16
            out = np.asarray(specfun.norminv(1 - out), dtype=float).reshape(out.shape)
            out[out < 0] = 0
        elif test_output == "-log10(P) value":
            out[out == 0] = 1e-16
            out = -np.log10(out)
    return out.astype(dt)


# ------------------------------------------------------------------------- transformStatistic
def transform_statistic(p, output_precision="double", params=None, *, fix_empty_estimate=True,
                        multistage_step_up="adjusted"):
    """``[convertedStatistic, fdrAdjustedStatistic, fweAdjustedStatistic] =
    transformStatistic(p, outputPrecision, params)``: ``p`` a p-value map, (x, y, z) or (x, y,
    z, tests) -- each test adjusted over its own map. ``params`` (defaults as MATLAB's
    transformStatistic: fweMethod 'Hommel', testOutput 'P value', fdrMethod 'Step-up',
    fdrAssumption 'Independence/Positive dependence', trueNullsEstimationMethod 'Least Squares',
    fweAdjustment 1, fdrAdjustment 1). For the adaptive FWE methods the number of true nulls is
    estimated per test (estimateNumberTrueH0); for the others it is the number of non-NaN p.
    ``fix_empty_estimate`` and ``multistage_step_up`` go to :func:`fdr_adjust`.

    Returns the converted p, the converted FDR-adjusted p and the converted FWE-adjusted p
    (None where that adjustment is off), all in ``output_precision``. The adjusted p are first
    stored in the class of ``p`` (``fdrAdjustedP = p``), as MATLAB does."""
    p = np.asarray(p)
    p_dtype = p.dtype if p.dtype in (np.float32, np.float64) else np.float64
    test_output = str(_get(params, "testOutput", "P value"))
    fdr_on = _flag(_get(params, "fdrAdjustment", 1))
    fwe_on = _flag(_get(params, "fweAdjustment", 1))
    fwe_method = str(_get(params, "fweMethod", "Hommel"))
    prm = MatStruct() if params is None else (params if isinstance(params, MatStruct)
                                              else MatStruct(dict(params)))
    filled = MatStruct(dict(prm.items()))
    for name, default in (("fweMethod", "Hommel"), ("fdrMethod", "Step-up"),
                          ("fdrAssumption", "Independence/Positive dependence"),
                          ("trueNullsEstimationMethod", "Least Squares")):
        filled[name] = _get(prm, name, default)

    converted = convert_statistic(p, test_output, output_precision)
    tests = [()] if p.ndim <= 3 else list(np.ndindex(*p.shape[3:]))

    def volume(k):
        return p[(slice(None),) * 3 + k] if k else p

    fdr = None
    if fdr_on:
        adjusted = np.array(p, dtype=p_dtype)
        for k in tests:
            sl = (slice(None),) * 3 + k if k else (Ellipsis,)
            adjusted[sl] = fdr_adjust(volume(k), filled, fix_empty_estimate=fix_empty_estimate,
                                      multistage_step_up=multistage_step_up)
        fdr = convert_statistic(adjusted, test_output, output_precision)
    fwe = None
    if fwe_on:
        adjusted = np.array(p, dtype=p_dtype)
        for k in tests:
            sl = (slice(None),) * 3 + k if k else (Ellipsis,)
            v = volume(k)
            if fwe_method in ("Adaptive Step-down", "Adaptive Single-step"):
                m0, lam = estimate_number_true_h0(v, filled)
            else:
                m0, lam = float(np.count_nonzero(~np.isnan(np.asarray(v, dtype=float)))), 0.0
            adjusted[sl] = fwe_adjust(v, filled, m0, lam)
        fwe = convert_statistic(adjusted, test_output, output_precision)
    return converted, fdr, fwe
