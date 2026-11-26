"""The combine/transform functions of GLM_v2 (Plugin/GLM_v2/combineTransformOverlayFunctions/),
ported, and the table of combine functions the dialog lists.

Each function takes MATLAB's arguments in MATLAB's order -- overlays as 3-D arrays (x, y, z),
then the dialog's additional arguments (numbers, anonymous functions such as ``@(x)x<=.05`` as
callables) -- and returns MATLAB's outputs (a tuple when ``nargout`` asks for several). Overlays
are computed in double precision. Errors MATLAB would raise are raised (Combine/Transform
Overlays reports them as MATLAB's try/catch does: a warning, nothing installed).

Statistics fixed on purpose (docs/differences.md, "Combine/Transform Overlays"); the MATLAB
arithmetic is reproduced with ``matlab=True`` on each function, or for a whole Combine/Transform
run with ``combine_transform_overlays(..., matlab=True)`` (:func:`matlab_statistics`). An overlay
made by one of these five functions records which arithmetic made it in
``params.mrpytoolsStatistics`` ('corrected' or 'matlab'; :func:`record_fixed_functions`):

* coherenceToP: MATLAB applies the correlation t-test (one regressor) to a coherence fitted with
  two (cos and sin); the null distribution of C^2 for white noise after mean removal is
  Beta(1, (n-3)/2), i.e. F(2, n-3), so p = (1-C^2)^((n-3)/2) (~10x larger near usual thresholds).
  corAnal's detrending (by default 'Highpass') removes degrees of freedom: n is then the
  effective number of frames, :func:`coranal_effective_n` (150.6 for 160 frames, 10 cycles).
* PtoZ: MATLAB's norminv(1-p) loses the tail -- Inf for p < 5.6e-17 -- the port takes
  -norminv(p) (exact to 5e-16 down to the smallest double), as its source comment intends; p = 0
  is taken as the smallest double (Z = 38.47) instead of 1e-16 (Z = 8.22), so Z stays monotone.
* rmHotellingT2: the mean vector from complete samples only (MATLAB: nanmean of each variable,
  while N and the covariance use complete samples), and the exact F distribution for every N
  (MATLAB switches to the chi-square approximation when 50 or more overlay pairs are given,
  whatever the voxel's N: p up to ~25% too small at n = 50).
* spatialSmooth: a FWHM vector [x y z] smooths x with x (MATLAB's meshgrid applies FWHM(1) to
  the second array dimension and FWHM(2) to the first).
* clusterComMax: minSize keeps clusters of minSize voxels, as its help says ('minimum number of
  voxels'; MATLAB's test is sizes > minSize).

multipleTestsAdjustment's Hommel adjustment is computed in O(n log n) (:func:`hommel_adjust`),
equal to the quadratic loop of fweAdjust.m bit for bit, so that it runs on whole volumes.

The table: the 14 functions, functions that Python plugins register
(:func:`register_combine_function`), and the files in the folders of the
'overlayCombineTransformPaths' preference: ``name.py`` defining a function ``name`` is loaded and
listed; ``name.m`` (MATLAB code, which cannot run here) is listed as MATLAB lists it, and choosing
it says so.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib.util
import os

import numpy as np

from .. import specfun
from ..mlab import mround
from .mexpr import (MatlabExprError, NotSupported, _num, call_function, is_function_handle, msize,
                    to_logical)

__all__ = ["p_to_z", "coherence_to_p", "coranal_effective_n", "fdr_adjustment",
           "multiple_tests_adjustment", "hard_threshold", "mask_a_with_b", "mask_b_with_a",
           "mask_with_last", "index_max", "index_min", "weighted_mean_std", "spatial_smooth",
           "cluster_com_max", "rm_hotelling_t2", "label_components", "fdr_step_up",
           "hommel_adjust", "simes_of_largest", "CombineFunction", "COMBINE_FUNCTIONS",
           "register_combine_function", "combine_function_names", "find_combine_function",
           "combine_function_help", "matlab_statistics", "record_fixed_functions",
           "statistics_variant", "STATISTICS_FIELD"]

_MATLAB = contextvars.ContextVar("matlab_statistics", default=False)
_RECORD = contextvars.ContextVar("fixed_functions_used", default=None)

#: the overlay params field that records which arithmetic made an overlay of a fixed function
STATISTICS_FIELD = "mrpytoolsStatistics"


@contextlib.contextmanager
def matlab_statistics(on=True):
    """``with matlab_statistics():`` the ported functions reproduce MATLAB's arithmetic where it
    was fixed (their ``matlab=None`` default reads this)."""
    token = _MATLAB.set(bool(on))
    try:
        yield
    finally:
        _MATLAB.reset(token)


@contextlib.contextmanager
def record_fixed_functions():
    """``with record_fixed_functions() as used:`` -- ``used`` collects, for each call of a
    function whose arithmetic the port fixes (coherenceToP, PtoZ, rmHotellingT2, spatialSmooth,
    clusterComMax), its name and whether it ran MATLAB's arithmetic: {name: {False, True}}.
    Combine/Transform Overlays records the result in the new overlays' params
    (:data:`STATISTICS_FIELD`)."""
    used = {}
    token = _RECORD.set(used)
    try:
        yield used
    finally:
        _RECORD.reset(token)


def statistics_variant(used):
    """The value of :data:`STATISTICS_FIELD` for what :func:`record_fixed_functions` collected:
    None when no fixed function ran, else 'corrected', 'matlab', or 'mixed'."""
    flags = set().union(*used.values()) if used else set()
    if not flags:
        return None
    if flags == {True}:
        return "matlab"
    return "corrected" if flags == {False} else "mixed"


def _matlab(flag, name=None):
    on = _MATLAB.get() if flag is None else bool(flag)
    if name is not None:
        used = _RECORD.get()
        if used is not None:
            used.setdefault(name, set()).add(on)
    return on


def _usage(text):
    return MatlabExprError(text)


def _call1(fn, *args):
    if not is_function_handle(fn):
        raise MatlabExprError("the test argument must be a function handle, e.g. @(x)x<=.05")
    return call_function(fn, list(args), 1)[0]


def _same_size(a, b):
    if msize(a) != msize(b):
        raise MatlabExprError("All inputs must have the same size")


def _scalar_value(v):
    a = np.asarray(_num(v))
    if a.size != 1:
        raise MatlabExprError("Unable to perform assignment because the left and right sides have "
                              "a different number of elements.")
    return float(a.ravel()[0])


# ==============================================================================================
# p-values and z-values
# ==============================================================================================
def p_to_z(P, *, matlab=None):
    """Z = PtoZ(P): converts P value to Z value (one-sided; negative Z set to 0).
    transformStatistic's 'Z value' conversion.

    The port computes ``-norminv(p)`` (exact to 5e-16 for every p down to the smallest double),
    and takes p = 0 as the smallest positive double, 4.9e-324: Z = 38.47, the largest Z of any
    double p, so that Z stays monotone in p (a p of 0 is one that underflowed; it stays finite,
    so that it is displayed and counted in clip ranges). p values computed as 1-cdf (MATLAB's
    habit) are 0 already below 1.1e-16: their Z is then 38.47 rather than about 8.2.

    ``matlab=True`` reproduces MATLAB: p = 0 taken as 1e-16 first (Z = 8.22, below the Z of every
    p in (0, 1e-16)), then ``norminv(1-p)``, which loses the tail: Inf for p < 5.6e-17, and off
    by MATLAB's rounding of 1-p, up to 2^-54/phi(Z) (1.7e-10 relative at p = 1e-8, 1.1e-6 at
    1e-12, 0.013 at p = 1e-16)."""
    p = np.array(_num(P), dtype=float)
    mat = _matlab(matlab, "PtoZ")
    p[p == 0] = 1e-16 if mat else np.nextafter(0.0, 1.0)
    with np.errstate(invalid="ignore"):
        if mat:
            z = np.asarray(specfun.norminv(1.0 - p), dtype=float)
        else:
            z = -np.asarray(specfun.norminv(p), dtype=float)
        z = np.where(z < 0, 0.0, z) + 0.0
    return z


p_to_z.pointwise = True


def coherence_to_p(C, n=None, *args, matlab=None):
    """P = coherenceToP(C,n): converts a coherence to a p value, under the assumption that time
    samples are independent. C: coherence data; n: number of time samples in the original time
    series -- for corAnal's coherence, its effective number (below).

    corAnal's coherence C is the amplitude at the stimulus frequency over the root sum of squares
    of the amplitudes at all frequencies (DC to Nyquist) of the detrended, mean-removed time
    series. Without detrending, and for an odd number of frames, that is the correlation with the
    best-fitting sinusoid -- a fit of two regressors, cos and sin -- so for white Gaussian noise
    C^2 follows Beta(1, (n-3)/2), i.e. F(2, n-3), exactly: p = (1 - C^2)^((n-3)/2), computed
    without tail loss. Detrending removes degrees of freedom from the denominator -- corAnal's
    default 'Highpass' (removeBaseline, period nFrames/nCycles) of the order of nCycles of them
    (10.4 for 160 frames and 10 cycles) -- and with an even number of frames the Nyquist term
    weighs double. So give the effective n,
    ``coranal_effective_n(nFrames, nCycles, detrend)`` (the n at which Beta(1, (n-3)/2) has the
    mean of corAnal's C^2 under white noise); the dialog proposes it for a corAnal when
    additionalArgs is left empty. For 160 frames and 10 cycles it is 161.0 with detrend 'None'
    (n+1 for an even number of frames, n for an odd one), 160.5 'Linear', 159.5 'Quadratic',
    150.6 'Highpass' (Highpass: 141.7 for 160 frames and 16 cycles, 113.1 for 120 and 8, 228.5
    for 240 and 12).

    White noise, 160 frames, 10 cycles, Highpass (corAnal's coherence of 10 million simulated
    voxels): with n = 150.6, 5.01% / 1.00% / 0.0995% / 0.0102% of the p values fall below
    0.05 / 0.01 / 0.001 / 1e-4; with n = 160, 6.00% / 1.32% / 0.151% / 0.0176% (too small);
    MATLAB's formula gives 28% / 7.9% / 1.14% / 0.153%. Temporal autocorrelation of real fMRI
    noise still makes p too small, as in MATLAB.

    ``matlab=True`` reproduces MATLAB's ``1 - tcdf(C*sqrt(n-2)/sqrt(1-C^2), n-2)``, the
    one-regressor correlation test, about 10x too small near usual thresholds (n = 160,
    C = 0.25: 7.2e-4 where the right p is 8.6e-3 with n = 150.6 for a Highpass corAnal, 6.3e-3
    without detrending). n <= 3 (n <= 2 for MATLAB's) or |C| > 1 give NaN."""
    if n is None or args:
        raise _usage("(coherenceToP) usage: P = coherenceToP(C,n)")
    c, nn = np.broadcast_arrays(_num(C), _num(n))
    with np.errstate(invalid="ignore", divide="ignore"):
        if _matlab(matlab, "coherenceToP"):
            t = c * np.sqrt(nn - 2) / np.sqrt(1 - c ** 2)
            p = 1.0 - np.asarray(specfun.tcdf(t, nn - 2), dtype=float)
            p = np.where(np.abs(c) > 1, np.nan, p)
        else:
            base = 1.0 - c * c
            p = np.where(np.abs(c) <= 1, np.power(np.maximum(base, 0.0), (nn - 3) / 2.0), np.nan)
            p = np.where(nn > 3, p, np.nan)
            p = np.where(np.isnan(c) | np.isnan(nn), np.nan, p)
    return np.asarray(p, dtype=float)


coherence_to_p.pointwise = True


CORANAL_DETRENDS = ("None", "Highpass", "Linear", "Quadratic")


@functools.lru_cache(maxsize=64)
def _coranal_effective_n(n, k, detrend):
    from ..analysis.signalproc import percent_tseries
    period = int(mround(n / k))                       # computeCoranal's highpassPeriod
    total = at_k = 0.0
    block = max(1, min(n, 2_000_000 // n))            # identity columns per pass (~16 MB)
    for start in range(0, n, block):
        m = min(block, n - start)
        e = np.zeros((n, m))
        e[start + np.arange(m), np.arange(m)] = 1.0
        pt = percent_tseries(e, detrend=detrend, highpass_period=period,
                             spatial_normalization="None", subtract_mean="Yes")
        power = np.abs(np.fft.rfft(pt, axis=0)) ** 2      # bins 0..fix(n/2), as computeCoranal
        total += float(power.sum())
        at_k += float(power[k].sum())
    return 1.0 + 2.0 * total / at_k


def coranal_effective_n(n_frames, n_cycles, detrend="Highpass"):
    """The n to give coherenceToP for a coherence computed by corAnal (computeCoranal) from
    ``n_frames`` frames with the stimulus at ``n_cycles`` cycles and ``detrend`` 'None',
    'Highpass' (corAnal's default), 'Linear' or 'Quadratic'.

    corAnal's preprocessing (percentTSeries: detrending, then mean removal; the division by the
    mean does not change the coherence) is linear, x -> P x. With G the one-sided DFT (bins 0 to
    fix(n/2), as computeCoranal keeps) of P and g its row at the stimulus frequency, the coherence
    of white noise x has C^2 = |g x|^2 / ||G x||^2, and E|g x|^2 / E||G x||^2 = ||g||^2/||G||^2.
    Without detrending and for an odd number of frames C^2 ~ Beta(1, (n-3)/2) exactly, with mean
    2/(n-1); the effective n is the one that gives that mean, ``1 + 2 ||G||^2 / ||g||^2`` (P is
    computed by applying percentTSeries to the identity matrix) -- the ratio of the expectations,
    within 0.1 of matching E[C^2] itself (simulated 1 + 2/mean(C^2): 150.51 +- 0.07 for 160
    frames, 10 cycles, Highpass, against 150.56). Its p values match simulated white noise to the
    Monte-Carlo error down to 1e-5 (coherence_to_p's help has the numbers)."""
    n, k = int(n_frames), int(n_cycles)
    if detrend not in CORANAL_DETRENDS:
        raise ValueError(f"(coranal_effective_n) detrend must be one of {CORANAL_DETRENDS}, "
                         f"not {detrend!r}")
    if n < 4:
        raise ValueError(f"(coranal_effective_n) {n} frames: at least 4 are needed")
    if not 1 <= k < n / 2:
        raise ValueError(f"(coranal_effective_n) the stimulus frequency ({k} cycles) must be at "
                         f"least 1 cycle and below the Nyquist frequency ({n / 2:g} cycles for "
                         f"{n} frames)")
    return _coranal_effective_n(n, k, str(detrend))


def fdr_step_up(p):
    """transformStatistic's fdrAdjust with its defaults (method 'Step-up', assumption
    'Independence/Positive dependence'): Benjamini-Hochberg adjusted p values of one volume.
    NaNs are not tests (m = number of non-NaN p values) and stay NaN; ties get equal values (the
    minimum is taken from the largest p value down, as MATLAB's loop and R's p.adjust 'BH')."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    data = p.ravel(order="F")[ok.ravel(order="F")]
    if data.size:
        order = np.argsort(data, kind="stable")
        s = data[order]
        n = s.size
        q = np.minimum(s * n / np.arange(1, n + 1), 1.0)
        q = np.minimum.accumulate(q[::-1])[::-1]
        adj = np.empty(n)
        adj[order] = q
        flat = out.ravel(order="F")
        flat[ok.ravel(order="F")] = adj
        out = flat.reshape(p.shape, order="F")
    return out


def simes_of_largest(s):
    """For p values ``s`` sorted in ascending order (n of them): the Simes p values of the sets of
    the j largest, j = 1..n, ``S[j-1] = min_{k=1..j} (j*s[n-j+k-1])/k`` (each term computed as
    fweAdjust.m computes it). In O(n log n): writing m = n-j, S is j times the smallest slope
    from (m, 0) to the points (r, s_r), r > m; the leftmost minimizing r never decreases as m
    grows (the points' y never decreases with x, so of two points the right one, once preferred,
    stays preferred), so divide and conquer over m restricts each minimum to the range between
    its neighbours' minimizers -- one vectorized pass per level, log2(n) levels."""
    s = np.asarray(s, dtype=float)
    n = s.size
    out = np.empty(n)
    if n == 0:
        return out
    # nodes of one level: offsets m in [m_lo, m_hi] whose minimizer lies in [r_lo, r_hi]
    # (r 1-based); the root covers every m with every r
    m_lo, m_hi = np.array([0]), np.array([n - 1])
    r_lo, r_hi = np.array([1]), np.array([n])
    while m_lo.size:
        mid = (m_lo + m_hi) // 2
        lo = np.maximum(r_lo, mid + 1)
        lengths = r_hi - lo + 1
        offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        total = int(lengths.sum())
        node = np.repeat(np.arange(mid.size), lengths)
        pos = np.arange(total)
        r = lo[node] + (pos - offsets[node])
        vals = ((n - mid)[node] * s[r - 1]) / (r - mid[node])
        best = np.minimum.reduceat(vals, offsets)
        first = np.minimum.reduceat(np.where(vals == best[node], pos, total), offsets)
        opt = r[first]                                  # the leftmost minimizer of each node
        out[n - mid - 1] = best
        left, right = m_lo <= mid - 1, mid + 1 <= m_hi
        m_lo, m_hi, r_lo, r_hi = (np.concatenate((m_lo[left], mid[right] + 1)),
                                  np.concatenate((mid[left] - 1, m_hi[right])),
                                  np.concatenate((r_lo[left], opt[right])),
                                  np.concatenate((opt[left], r_hi[right])))
    return out


def _hommel_sorted(s):
    """Hommel adjusted p values of the sorted p values ``s``. Hommel's procedure rejects H_(i) at
    level a when s_i <= a/h(a), h(a) = max{j : the Simes test of the j largest p values does not
    reject at a} = #{j : t_j > a}, t_j = max_{j' >= j} S_j' (S: :func:`simes_of_largest`); the
    adjusted p value inf{a : a >= h(a) s_i} equals min_{m=0..n} max(t_{m+1}, m s_i) (t_{n+1} =
    -Inf), attained where m s_i first reaches t_{m+1}: min(m s_i, t_m) -- found for all i at once
    by bisection over m."""
    n = s.size
    t = np.maximum.accumulate(simes_of_largest(s)[::-1])[::-1]
    t_next = np.concatenate((t, [-np.inf]))            # t_next[m] = t_{m+1}
    lo = np.zeros(n, dtype=np.int64)
    hi = np.full(n, n, dtype=np.int64)                 # m = n always qualifies
    while True:
        active = lo < hi
        if not active.any():
            break
        mid = (lo + hi) // 2
        reached = (mid * s) >= t_next[mid]
        hi = np.where(active & reached, mid, hi)
        lo = np.where(active & ~reached, mid + 1, lo)
    m = lo
    adj = np.where(m >= 1, np.minimum(m * s, t_next[np.maximum(m - 1, 0)]),
                   np.maximum(t_next[0], 0.0))
    return np.minimum(adj, 1.0)


def hommel_adjust(p):
    """fweAdjust's 'Hommel' (Wright 1992's adjusted p values, which fweAdjust.m and R's
    p.adjust(p, 'hommel') compute with a loop of O(n^2) operations) for one volume; NaNs are not
    tests and stay NaN. Computed in O(n log n) through Hommel's h(a) (:func:`_hommel_sorted`):
    equal to the loop bit for bit (tests/test_combine.py: random sets with ties, zeros, ones and
    NaNs), about 0.5 s for a million p values."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    data = p.ravel(order="F")[ok.ravel(order="F")]
    if data.size:
        order = np.argsort(data, kind="stable")
        res = np.empty(data.size)
        res[order] = _hommel_sorted(data[order])
        flat = out.ravel(order="F")
        flat[ok.ravel(order="F")] = res
        out = flat.reshape(p.shape, order="F")
    return out


def _per_volume(f, p):
    """transformStatistic adjusts each p(:,:,:,iTest) separately."""
    p = np.asarray(_num(p), dtype=float)
    if p.ndim <= 3:
        return f(p)
    out = np.empty(p.shape)
    for k in np.ndindex(*p.shape[3:]):
        sl = (slice(None),) * 3 + k
        out[sl] = f(p[sl])
    return out


def fdr_adjustment(p, *args):
    """fdrAdjustedP = fdrAdjustment(p): adjusts p values using the False Discovery Rate Step-up
    method (Benjamini-Hochberg; transformStatistic's defaults). Each 3-D volume separately; NaNs
    are not counted as tests."""
    if args:
        raise _usage("(fdrAdjustment) usage: fdrAdjustedP = fdrAdjustment(p)")
    return _per_volume(fdr_step_up, p)


def multiple_tests_adjustment(p, *args, nargout=1):
    """[fdrAdjustedP,fweAdjustedP] = multipleTestsAdjustment(p): adjusts p values using the False
    Discovery Rate Step-up method and the Hommel Bonferroni correction (transformStatistic's
    defaults). Each 3-D volume separately; NaNs are not counted as tests. The Hommel adjustment
    is computed only when the second output is asked for (:func:`hommel_adjust`)."""
    if args:
        raise _usage("(multipleTestsAdjustment) usage: [fdrAdjustedP,fweAdjustedP] = "
                     "multipleTestsAdjustment(p)")
    fdr = _per_volume(fdr_step_up, p)
    if nargout < 2:
        return fdr
    fwe = _per_volume(hommel_adjust, p)
    return fdr, fwe


# ==============================================================================================
# masks
# ==============================================================================================
def mask_b_with_a(A, B=None, test=None, newValue=np.nan, *args):
    """maskBwithA(A,B,test,newValue): masks an overlay B according to a test on the values of
    overlay A. test is an anonymous function applied to A, e.g. @(x)x<=.05; newValue replaces
    the values of B that do NOT pass the test (default NaN)."""
    if test is None or args:
        raise _usage("(maskBwithA) usage: maskBwithA(A,B,test,<newValue>)")
    out = np.array(_num(B), dtype=float)
    keep = to_logical(_call1(test, A), "test result")
    if msize(keep) != msize(out):
        raise MatlabExprError("The logical indices of the test result do not match the size of "
                              "the overlay.")
    out[~np.reshape(keep, out.shape)] = _scalar_value(newValue)
    return out


def mask_a_with_b(A, B=None, test=None, newValue=np.nan, *args):
    """maskAwithB(A,B,test,newValue): masks an overlay A according to a test on the values of
    overlay B (= maskBwithA(B,A,test,newValue))."""
    if test is None or args:
        raise _usage("(maskAwithB) usage: maskAwithB(A,B,test,<newValue>)")
    return mask_b_with_a(B, A, test, newValue)


def hard_threshold(A, test=None, newValue=np.nan, *args):
    """hardThreshold(A,test,newValue): masks an overlay A according to a test on its own values
    (= maskBwithA(A,A,test,newValue)); newValue (default NaN) replaces the values that do NOT
    pass the test."""
    if test is None or args:
        raise _usage("(hardThreshold) usage: hardThreshold(A,test,<newValue>)")
    return mask_b_with_a(A, A, test, newValue)


for _f in (mask_b_with_a, mask_a_with_b, hard_threshold):
    _f.pointwise = None          # decided per call: pointwise iff the test is (see is_pointwise)


def mask_with_last(*args, nargout=1):
    """maskWithLast(A,B,...,test,<newValue>): masks several overlays according to a test on the
    values of the last selected overlay. test is an anonymous function applied to the last
    overlay, e.g. @(x)x<=.05; newValue (default NaN) replaces the values of the other overlays
    that do NOT pass the test. One output per masked overlay (all but the last)."""
    if args and is_function_handle(args[-1]):
        n_overlays, test, new_value = len(args) - 2, args[-1], np.nan
    elif len(args) >= 2 and is_function_handle(args[-2]):
        n_overlays, test, new_value = len(args) - 3, args[-2], args[-1]
    else:
        raise MatlabExprError("(maskWithLast) the last or second-to-last argument must be the "
                              "test, a function handle such as @(x)x<=.05")
    if n_overlays < 1:
        raise MatlabExprError("(maskWithLast) give at least two overlays")
    if nargout > n_overlays:
        raise MatlabExprError("Too many output arguments.")
    keep = to_logical(_call1(test, args[n_overlays]), "test result")
    value = _scalar_value(new_value)
    outs = []
    for o in range(n_overlays):
        x = np.array(_num(args[o]), dtype=float)
        if msize(keep) != msize(x):
            raise MatlabExprError("The logical indices of the test result do not match the size "
                                  "of the overlay.")
        x[~np.reshape(keep, x.shape)] = value
        outs.append(x)
    return tuple(outs) if nargout > 1 else outs[0]


# ==============================================================================================
# across overlays
# ==============================================================================================
def _stack(arrays):
    """MATLAB's cat(nDims+1, varargin{:}) after checking that the sizes agree: a new last axis."""
    if not arrays:
        raise MatlabExprError("Not enough input arguments.")
    first = _num(arrays[0])
    for a in arrays[1:]:
        _same_size(first, a)
    return np.stack([np.asarray(_num(a), dtype=float).reshape(first.shape) for a in arrays],
                    axis=-1)


def _index_extreme(arrays, nargout, largest):
    array = _stack(arrays)
    nan = np.isnan(array)
    with np.errstate(invalid="ignore"):
        filled = np.where(nan, -np.inf if largest else np.inf, array)
        ext = filled.max(axis=-1) if largest else filled.min(axis=-1)
        hit = (array == ext[..., None]) & ~nan
        index = (np.argmax(hit, axis=-1) + 1).astype(float)
    allnan = nan.all(axis=-1)
    index = np.where(hit.any(axis=-1), index, 1.0)
    ext = np.where(allnan, np.nan, ext)
    index[allnan] = np.nan                   # put NaNs if all values are NaNs
    return (index, ext) if nargout > 1 else index


def index_max(*arrays, nargout=1):
    """[index, maximum] = indexMax(x,y,z,...): index of the maximum value across the inputs (and
    the maximum as second output). NaNs are ignored (MATLAB's max); NaN where all are NaN. E.g.
    x=[4 5], y=[6 4], z=[5 6]: index=[2 3], max=[6 6]."""
    return _index_extreme(arrays, nargout, True)


def index_min(*arrays, nargout=1):
    """[index, minimum] = indexMin(x,y,z,...): index of the minimum value across the inputs (and
    the minimum as second output); NaN where all are NaN."""
    return _index_extreme(arrays, nargout, False)


def weighted_mean_std(*arrays, nargout=1):
    """[average,stddev] = weightedMeanStd(x,y,z,...): weighted average and standard deviation of
    the overlay indices 1..n, each index weighted by its overlay's value (negative values set to
    0): average = (1*x+2*y+3*z)/(x+y+z), stddev = sqrt((x*(1-average)^2 + y*(2-average)^2 +
    z*(3-average)^2)/(x+y+z)) -- the centre and width of a tuning curve over ordered conditions.
    Any NaN input gives NaN.

    The partial-sampling bias correction (third and fourth outputs) calls meanEstimationBias,
    which is not part of mrTools: MATLAB fails there, and so does this. MATLAB also fails on
    single-slice overlays (it hard-codes the 4th dimension); the port does not."""
    if nargout >= 3:
        if nargout == 3:
            raise MatlabExprError('Output argument "correctedAverage" (and possibly others) not '
                                  "assigned a value in the execution with weightedMeanStd.")
        raise MatlabExprError("Unrecognized function or variable 'meanEstimationBias' "
                              "(weightedMeanStd's bias correction calls it; it is not part of "
                              "mrTools).")
    array = _stack(arrays)
    n = array.shape[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        array = np.where(array <= 0, 0.0, array)
        indices = np.arange(1, n + 1, dtype=float)
        total = np.sum(array, axis=-1)
        average = np.sum(array * indices, axis=-1) / total
        stddev = np.sqrt(np.sum(array * (indices - average[..., None]) ** 2, axis=-1) / total)
    return (average, stddev) if nargout > 1 else average


# ==============================================================================================
# spatial smoothing
# ==============================================================================================
def _gaussian_factors(fwhm, matlab):
    """The 1-D factors of gaussianKernel(FWHM) along array dimensions 1, 2, 3 (each normalised;
    their outer product is the normalised 3-D kernel)."""
    f = np.atleast_1d(np.asarray(_num(fwhm), dtype=float)).ravel()
    if f.size == 1:
        f = np.repeat(f, 3)
    if f.size != 3:
        raise MatlabExprError("(spatialSmooth) FWHM must be one number or three ([x y z])")
    sigma = f / 2.35482
    w = np.ceil(f).astype(int)
    kdims = 2 * w + 1
    centres = np.ceil(kdims / 2.0)
    factors = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in range(3):
            x = np.arange(1, kdims[k] + 1, dtype=float)
            factors.append(np.exp(-((x - centres[k]) ** 2 / (2 * sigma[k] ** 2))))
    if matlab:          # meshgrid(1:kd(1),1:kd(2),1:kd(3)): FWHM(1) runs along the 2nd dimension
        factors = [factors[1], factors[0], factors[2]]
    return [g / np.sum(g) for g in factors]


def _conv_same_axis(a, g, axis):
    """convn(a, g along ``axis``, 'same') with zero padding, for an odd-length kernel g."""
    w = (len(g) - 1) // 2
    out = np.zeros(a.shape)
    n = a.shape[axis]
    for j in range(len(g)):
        shift = j - w                           # out[i] += a[i - shift] * g[j]
        if abs(shift) >= n:
            continue
        dst = [slice(None)] * a.ndim
        src = [slice(None)] * a.ndim
        if shift >= 0:
            dst[axis] = slice(shift, n)
            src[axis] = slice(0, n - shift)
        else:
            dst[axis] = slice(0, n + shift)
            src[axis] = slice(-shift, n)
        out[tuple(dst)] += a[tuple(src)] * g[j]
    return out


def spatial_smooth(overlay, FWHM=None, *args, matlab=None):
    """smoothed = spatialSmooth(overlay,FWHM): spatially smooths an overlay with a 3-D Gaussian of
    the given FWHM in voxels (one number, or [x y z]), ignoring NaNs (nanconvn: each value is
    normalised by the kernel weight of the non-NaN voxels it averages, the edges included); NaN
    voxels stay NaN. The kernel extends ceil(FWHM) voxels each way.

    A FWHM vector [x y z] smooths dimension 1 with x; ``matlab=True`` reproduces MATLAB, whose
    meshgrid applies FWHM(1) to dimension 2 and FWHM(2) to dimension 1 (the same for one number).
    The kernel is applied as its three 1-D factors (equal to MATLAB's 3-D kernel to rounding)."""
    if FWHM is None or args:
        raise _usage("(spatialSmooth) usage: smoothed = spatialSmooth(overlay,FWHM)")
    a = np.array(_num(overlay), dtype=float)
    shape = a.shape
    a3 = a.reshape(shape + (1,) * (3 - a.ndim)) if a.ndim < 3 else a
    if a3.ndim > 3:
        raise MatlabExprError("(spatialSmooth) the overlay must be a 3-D array")
    factors = _gaussian_factors(FWHM, _matlab(matlab, "spatialSmooth"))
    nan = np.isnan(a3)
    data = np.where(nan, 0.0, a3)
    weights = (~nan).astype(float)
    for axis, g in enumerate(factors):
        data = _conv_same_axis(data, g, axis)
        weights = _conv_same_axis(weights, np.abs(g), axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = data / weights
    smoothed[nan] = np.nan
    return smoothed.reshape(shape)


# ==============================================================================================
# clusters
# ==============================================================================================
def label_components(mask):
    """MATLAB's ``bwconncomp(mask, 6)`` for a 2-D or 3-D logical array: the components' voxel
    lists (0-based linear indices in MATLAB's column-major order, each sorted), ordered by their
    first voxel in that order -- MATLAB's PixelIdxList. Union-find with pointer jumping, numpy
    only."""
    m = np.asarray(mask, dtype=bool)
    m3 = m.reshape(m.shape + (1,) * (3 - m.ndim)) if m.ndim < 3 else m
    flat = m3.ravel(order="F")
    fg = np.flatnonzero(flat)
    if fg.size == 0:
        return []
    shape = m3.shape
    pos = np.full(flat.size, -1, dtype=np.int64)
    pos[fg] = np.arange(fg.size)
    sub = np.unravel_index(fg, shape, order="F")
    strides = (1, shape[0], shape[0] * shape[1])
    ea, eb = [], []
    for axis in range(3):
        ok = sub[axis] < shape[axis] - 1
        nb = fg[ok] + strides[axis]
        good = flat[nb]
        ea.append(pos[fg[ok][good]])
        eb.append(pos[nb[good]])
    a = np.concatenate(ea)
    b = np.concatenate(eb)
    parent = np.arange(fg.size)
    while a.size:
        pa, pb = parent[a], parent[b]
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        diff = lo != hi
        if not diff.any():
            break
        parent[hi[diff]] = lo[diff]
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
        keep = parent[a] != parent[b]
        a, b = a[keep], b[keep]
    roots = parent
    order = np.lexsort((fg, roots))
    r_sorted = roots[order]
    cuts = np.flatnonzero(np.diff(r_sorted)) + 1
    groups = np.split(fg[order], cuts)
    groups.sort(key=lambda g: g[0])
    return groups


def cluster_com_max(inputOverlay, test=None, minSize=0, *args, nargout=1, matlab=None):
    """[clusterOverlay, comOverlay, maxOverlay] = clusterComMax(inputOverlay, test, minSize):
    finds clusters of connected voxels (6-connectivity) that pass ``test`` (an anonymous function
    thresholding the map, e.g. @(x)x>1.65) and have at least minSize voxels (default 0).
    Outputs: each cluster's voxels set to its size; only the centre of mass (weighted by the
    values, rounded) of each cluster, set to its size; only the maximum of each cluster.

    minSize keeps clusters of exactly minSize voxels ('minimum number of voxels'; ``matlab=True``
    reproduces MATLAB's ``sizes > minSize``, which drops them). A centre of mass outside the
    volume (possible when a cluster's values have both signs: MATLAB fails on it) is left out."""
    if test is None or args:
        raise _usage("(clusterComMax) usage: [clusterOverlay, comOverlay, maxOverlay] = "
                     "clusterComMax(inputOverlay, test, <minSize>)")
    if not is_function_handle(test):
        raise MatlabExprError("(clusterMax) first additional argument must be an anonymous "
                              "function")
    data = np.asarray(_num(inputOverlay), dtype=float)
    shape = data.shape
    passing = to_logical(_call1(test, data), "test result")
    if msize(passing) != msize(data):
        raise MatlabExprError("(clusterComMax) the test must return one value per voxel")
    comps = label_components(np.reshape(passing, shape))
    min_size = _scalar_value(minSize)
    sizes = np.array([len(c) for c in comps], dtype=float)
    keep = sizes > min_size if _matlab(matlab, "clusterComMax") else sizes >= min_size
    comps = [c for c, k in zip(comps, keep) if k]
    sizes = sizes[keep]
    order = np.argsort(-sizes, kind="stable")
    fdata = data.ravel(order="F")
    dims3 = shape + (1,) * (3 - len(shape))
    c_f = np.full(data.size, np.nan)
    m_f = np.full(data.size, np.nan)
    com3 = np.full(dims3, np.nan)
    for k in order:
        idx = comps[k]
        size = sizes[k]
        c_f[idx] = size
        cdata = fdata[idx]
        coords = np.stack(np.unravel_index(idx, dims3, order="F"), axis=1).astype(float) + 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            weights = cdata / np.sum(cdata)
            centre = mround(np.sum(weights[:, None] * coords, axis=0))
        if np.all(np.isfinite(centre)) and np.all(centre >= 1) and \
                np.all(centre <= np.asarray(dims3)):
            com3[int(centre[0]) - 1, int(centre[1]) - 1, int(centre[2]) - 1] = size
        nan = np.isnan(cdata)               # MATLAB's max: NaN ignored, the first maximum
        j = 0 if nan.all() else int(np.argmax(np.where(nan, -np.inf, cdata)))
        m_f[idx[j]] = cdata[j]
    if nargout > 3:
        raise MatlabExprError("Too many output arguments.")
    outs = (c_f.reshape(shape, order="F"), com3.reshape(shape), m_f.reshape(shape, order="F"))
    return outs[:nargout] if nargout > 1 else outs[0]


# ==============================================================================================
# repeated-measures Hotelling T2
# ==============================================================================================
def rm_hotelling_t2(*overlays, nargout=1, matlab=None, amplitude_phase=False):
    """[P,N,T2] = rmHotellingT2(x1,y1,x2,y2,...): repeated-measures Hotelling T2 test of a zero mean
    vector, the number of variables fixed to 2: overlays alternate between the two variables
    (pairs per subject or session; at least 3 pairs). N is the number of complete pairs (both
    values non-NaN) at each voxel; T2 = N m' S^-1 m with m and S the mean and covariance of those
    pairs; P from F = (N-2)/(2(N-1)) T2 ~ F(2, N-2), here in closed form
    ``P = (1 + T2/(N-1))^(-(N-2)/2)``. Voxels with N <= 2 are NaN. A negative T2 (pairs so
    nearly collinear that their computed covariance is not positive definite, where T2 is decided
    by rounding, as in MATLAB) gives P = 1, the upper tail of F at F <= 0 (the closed form would
    exceed 1, or be NaN below T2 = -(N-1)).

    ``matlab=True`` reproduces MATLAB: the mean of each variable over its own non-NaN values
    (nanmean, while N and S use complete pairs -- different only where the NaNs of the two
    variables differ) and, with 50 or more pairs given, P from the chi-square approximation
    1 - chi2cdf(T2, 2) instead of the F distribution (MATLAB's chi2cdf and fcdf are 0 for a
    negative argument, so a negative T2 gives P = 1 there too). ``amplitude_phase=True``
    (MATLAB's hard-coded amplitudePhase flag) takes each pair as amplitude and phase, and tests
    the complex amplitude's real and imaginary parts."""
    p = 2
    nargin = len(overlays)
    n = int(mround(nargin / p))
    if n <= p:
        raise MatlabExprError("(rmHotellingT2) Sample-size (n) must be greater than the number of "
                              "variables (p).")
    if nargin != n * p:
        raise MatlabExprError("(rmHotellingT2) The number of input overlays must be a multiple of "
                              f"the number of variables ({p})")
    first = np.asarray(_num(overlays[0]), dtype=float)
    shape = first.shape
    for o in overlays[1:]:
        _same_size(first, o)
    nvox = first.size
    X = np.empty((nvox, n, p))
    for i in range(n):
        for j in range(p):
            X[:, i, j] = np.asarray(_num(overlays[p * i + j]), dtype=float).ravel(order="F")
    if amplitude_phase:
        amp, ph = X[:, :, 0].copy(), X[:, :, 1].copy()
        X[:, :, 0] = amp * np.cos(ph)
        X[:, :, 1] = amp * np.sin(ph)
    mat = _matlab(matlab, "rmHotellingT2")
    complete = ~np.isnan(X).any(axis=2)                       # (nvox, n)
    N = complete.sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = complete[:, :, None]
        Xc = np.where(w, X, 0.0)
        Nc = N[:, None]
        mean_c = Xc.sum(axis=1) / Nc                          # complete-pair means
        if mat:
            valid = ~np.isnan(X)
            m = np.where(valid, X, 0.0).sum(axis=1) / valid.sum(axis=1)   # nanmean
        else:
            m = mean_c
        D = np.where(w, X - mean_c[:, None, :], 0.0)
        s11 = (D[:, :, 0] ** 2).sum(axis=1) / (N - 1)
        s22 = (D[:, :, 1] ** 2).sum(axis=1) / (N - 1)
        s12 = (D[:, :, 0] * D[:, :, 1]).sum(axis=1) / (N - 1)
        det = s11 * s22 - s12 * s12
        quad = (s22 * m[:, 0] ** 2 - 2 * s12 * m[:, 0] * m[:, 1] + s11 * m[:, 1] ** 2) / det
        T2 = N * quad
        good = N > p
        T2 = np.where(good, T2, np.nan)
        if mat and n >= 50:
            P = 1.0 - (-np.expm1(-T2 / 2.0))                 # 1-chi2cdf(T2,2) as MATLAB rounds it
            P = np.where(T2 < 0, 1.0, P)                     # chi2cdf(x < 0) = 0
        elif mat:
            F = (N - p) / ((N - 1) * p) * T2
            v2 = N - p
            P = 1.0 - (1.0 - (v2 / (v2 + p * F)) ** (v2 / 2.0))   # 1-fcdf(F,2,v2)
            P = np.where(F < 0, 1.0, P)                      # fcdf(F < 0) = 0
        else:
            P = np.power(1.0 + np.maximum(T2, 0.0) / (N - 1.0), -(N - 2.0) / 2.0)
        P = np.where(good, P, np.nan)
    outs = (P.reshape(shape, order="F"), N.reshape(shape, order="F"),
            T2.reshape(shape, order="F"))
    if nargout > 3:
        raise MatlabExprError("Too many output arguments.")
    return outs[:nargout] if nargout > 1 else outs[0]


# ==============================================================================================
# the table of combine functions
# ==============================================================================================
class CombineFunction:
    """A combine function of the dialog's list: ``fn`` (None for a MATLAB file that cannot run),
    its help text, and where it comes from ('mrTools' for the 14 ported ones, 'plugin', or the
    file it was found in)."""

    def __init__(self, name, fn, help="", origin="plugin", path=None):
        self.name = name
        self.fn = fn
        self.help = help or (fn.__doc__ or "" if fn is not None else "")
        self.origin = origin
        self.path = path

    def resolve(self):
        """The callable (loading a .py file now; raising for a MATLAB file)."""
        if self.fn is not None:
            return self.fn
        if self.path is not None and self.path.lower().endswith(".py"):
            return _load_py_function(self.path, self.name)
        raise MatlabExprError(
            f"(combineTransformOverlays) {self.name} is a MATLAB function ({self.path}): MATLAB "
            f"code cannot run in mrPyTools. Write {self.name}.py, defining a Python function "
            f"{self.name}, in the same folder (an 'overlayCombineTransformPaths' folder), or use "
            "'User Defined'.")


COMBINE_FUNCTIONS: dict = {}


def register_combine_function(name, fn, help=None, *, replace=False, origin="plugin"):
    """Add ``fn`` to the combine functions under the MATLAB-style ``name`` (a Python plugin's
    counterpart of a .m file in an overlayCombineTransformPaths folder). ``fn(*inputs,
    *additionalArgs)`` gets the overlays as 3-D float arrays and returns the output overlay(s): a
    tuple for several outputs, and a ``nargout`` keyword if it accepts one. Set
    ``fn.pointwise = True`` if it works element by element (Scalar mode then calls it once on
    whole arrays)."""
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"a combine function needs a MATLAB-style name, got {name!r}")
    if name in COMBINE_FUNCTIONS and not replace:
        raise ValueError(f"combine function {name!r} is already registered (replace=True)")
    COMBINE_FUNCTIONS[name] = CombineFunction(name, fn, help, origin)
    return fn


for _name, _fn in (("PtoZ", p_to_z), ("clusterComMax", cluster_com_max),
                   ("coherenceToP", coherence_to_p), ("fdrAdjustment", fdr_adjustment),
                   ("hardThreshold", hard_threshold), ("indexMax", index_max),
                   ("indexMin", index_min), ("maskAwithB", mask_a_with_b),
                   ("maskBwithA", mask_b_with_a), ("maskWithLast", mask_with_last),
                   ("multipleTestsAdjustment", multiple_tests_adjustment),
                   ("rmHotellingT2", rm_hotelling_t2), ("spatialSmooth", spatial_smooth),
                   ("weightedMeanStd", weighted_mean_std)):
    register_combine_function(_name, _fn, origin="mrTools")
del _name, _fn

_PORTED = tuple(COMBINE_FUNCTIONS)


def _pref_folders():
    """commaDelimitedToCell(mrGetPref('overlayCombineTransformPaths'))."""
    from ..core.prefs import get_pref
    text = get_pref("overlayCombineTransformPaths") or ""
    if isinstance(text, (list, tuple)):
        text = ",".join(str(t) for t in text)
    folders = []
    rest = str(text)
    while rest:
        tok = rest.lstrip(",")
        cut = tok.find(",")
        folder, rest = (tok, "") if cut < 0 else (tok[:cut], tok[cut:])
        if folder:
            folders.append(os.path.expanduser(folder))
    return folders


def _folder_functions():
    """{name: CombineFunction} for the .py and .m files in the preference's folders (a .py file
    wins over a .m file of the same name; names of the table's functions are not replaced)."""
    out = {}
    for folder in _pref_folders():
        try:
            entries = sorted(os.listdir(folder))
        except OSError:
            continue
        for f in entries:
            base, ext = os.path.splitext(f)
            ext = ext.lower()
            if ext not in (".m", ".py") or not base.isidentifier() or base in COMBINE_FUNCTIONS:
                continue
            if base in out and out[base].path.lower().endswith(".py"):
                continue
            if ext == ".m" and base in out:
                continue
            out[base] = CombineFunction(base, None, "", origin=folder,
                                        path=os.path.join(folder, f))
    return out


def _load_py_function(path, name):
    spec = importlib.util.spec_from_file_location(f"mrpytools_combine_user_{name}", path)
    if spec is None or spec.loader is None:
        raise MatlabExprError(f"(combineTransformOverlays) cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, name, None)
    if not callable(fn):
        raise MatlabExprError(f"(combineTransformOverlays) {path} defines no function {name}")
    return fn


def combine_function_names(include_folders=True) -> list:
    """The combine functions the dialog lists, sorted as MATLAB's sort sorts text (character
    codes: capitals first): the ported 14, plugins', and the preference folders' files."""
    names = set(COMBINE_FUNCTIONS)
    if include_folders:
        names |= set(_folder_functions())
    return sorted(names)


def find_combine_function(name, required=True):
    """The callable of the combine function ``name`` (None, or an error if ``required``)."""
    entry = COMBINE_FUNCTIONS.get(name)
    if entry is None:
        entry = _folder_functions().get(name)
    if entry is None:
        if required:
            raise MatlabExprError(f"Unrecognized function or variable '{name}'.")
        return None
    if entry.fn is None and not entry.path.lower().endswith(".py"):
        # a MATLAB file: resolving it gives the explanation when it is called
        def matlab_file(*args, nargout=1, _e=entry):
            return _e.resolve()
        matlab_file.__doc__ = f"{name}: MATLAB file {entry.path} (cannot run in mrPyTools)"
        return matlab_file
    return entry.resolve()


def combine_function_help(name) -> str:
    """The help text the dialog's 'Print combineFunction Help' button shows."""
    from .builtins import BUILTIN_HELP
    entry = COMBINE_FUNCTIONS.get(name) or _folder_functions().get(name)
    if entry is not None:
        if entry.fn is not None:
            return entry.help.strip()
        if entry.path.lower().endswith(".py"):
            try:
                return (entry.resolve().__doc__ or "").strip()
            except MatlabExprError as e:
                return str(e)
        return f"{name}: a MATLAB function ({entry.path}); MATLAB code cannot run in mrPyTools."
    if name in BUILTIN_HELP:
        return f"{name}: MATLAB's {BUILTIN_HELP[name]}"
    return ""


def is_pointwise(fn, args=()) -> bool:
    """Whether calling ``fn`` on whole arrays equals calling it element by element (Scalar mode
    then calls it once): the MATLAB built-ins that work element-wise, anonymous functions made
    of them, PtoZ and coherenceToP, the masks when their test is element-wise, and functions
    that declare ``pointwise = True``. This judges the function (and, for the masks, which of
    ``args`` are tests); the caller checks that the arguments other than the overlays are the
    same in every per-voxel call and can stand in for them -- scalars, text, function handles
    (edit/combine.py: a vector there would be broadcast instead of failing as cellfun does, and
    max(x,[]) would reduce the whole array)."""
    from .mexpr import AnonymousFunction, FunctionHandle
    if isinstance(fn, FunctionHandle):
        fn = fn.fn
    if isinstance(fn, AnonymousFunction):
        return fn.pointwise
    if fn in (mask_b_with_a, mask_a_with_b, hard_threshold):
        tests = [a for a in args if is_function_handle(a)]
        return bool(tests) and all(is_pointwise(t, ()) for t in tests)
    if fn is mask_with_last:
        tests = [a for a in args if is_function_handle(a)]
        return bool(tests) and all(is_pointwise(t, ()) for t in tests)
    rule = getattr(fn, "pointwise", None)
    if rule is None:
        return False
    if callable(rule):
        return bool(rule(len(args)))
    return bool(rule)
