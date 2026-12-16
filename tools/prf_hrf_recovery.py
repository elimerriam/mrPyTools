#!/usr/bin/env python3
"""Each voxel's HRF chosen from GLMsingle's library, fitted (gaussian-hdr) or pRFv2's one
canonical HRF: what recovers the pRF and the HRF better, more stably and faster -- a simulation.

    python tools/prf_hrf_recovery.py               the default design (below) on synthetic bars
                                                   sweeping in 8 directions
    python tools/prf_hrf_recovery.py --truths gamma --sizes 2 --noise 0.5 --n 30
    python tools/prf_hrf_recovery.py --session SESSION --group Concatenation --scan 1 --n 20
                                (SESSION: a session's folder, e.g. <7T retinotopy session>;
                                read only)
    python tools/prf_hrf_recovery.py --merge a.json b.json        (pieces of one design: one
                                                   table and one JSON; no fits)

The user's hypothesis (2026-12-03): "use the HRF library from glmsingle to choose the best HRF for
each particular voxel. That may be more efficient and stable than allowing each HRF parameter to
float freely in the optimization routine [gaussian-hdr]." Synthetic voxels whose pRF and HRF are
known are fitted three ways, exactly as Analysis > pRF Analysis (v2) fits a voxel, the same voxels
(centres, HRFs, noise) for every method and algorithm:
  canonical  rfType 'gaussian', hrfType 'canonical': pRFv2's gamma HRF with pRFGUI's timelag 1 s,
             tau 0.6 s, exponent 6 (time to peak 4 s), the same for every voxel;
  library    rfType 'gaussian', hrfType 'GLMsingle library': the joint prefit over the 20 HRFs,
             the nonlinear fit with the chosen HRF fixed, the 20 re-checked at the fitted
             parameters and at most one refit (docs/differences.md, "the port's own HRF option
             'GLMsingle library'");
  hdr        rfType 'gaussian-hdr': the gamma HRF's timelag and tau fitted with the pRF (prefit and
             start with pRFGUI's timelag and tau; levenberg-marquardt keeps timelag in 0-3 s and
             tau >= 0, nelder-mead ignores constraints, as MATLAB's).

True HRFs (--truths; the library must not win just because the truth was drawn from it):
  library    a random library HRF per voxel (uniform over the 20): the library's own family;
  gamma      pRFv2's gamma -- the family gaussian-hdr fits -- with timelag uniform in 0.2-1.8 s and
             tau in 0.4-0.9 s (--gamma-timelag, --gamma-tau): time to peak (timelag + 5 tau)
             2.2-6.3 s and full width at half maximum (5.30 tau) 2.1-4.8 s -- around pRFGUI's
             default (1 s and 0.6 s: 4.0 s and 3.2 s), spanning GLMsingle's peaks (2.7-5.7 s
             for a 0.1-s stimulus; the kernels the fit uses, responses to one 1.5-s frame, peak
             at 3.4-6.5 s: the gammas reach up to 1.2 s before the earliest of them and stay
             below the latest) and reaching below its narrowest
             HRF (3.0 s; widest 5.1 s), inside gaussian-hdr's constraints and 0.2 s from its
             timelag bound 0 (so that a fit ending on the bound is an error);
  spm        SPM double-gamma HRFs (spm_hrf, as GLMsingle made its library from NSD's
             parameters) with NSD-like parameters perturbed: those of a random library HRF
             (:data:`NSD_SPM_PARAMS`, spm_hrf parameters that reproduce each of the 20 library
             HRFs within 4e-4 of its peak: checked at every run), each delay and dispersion times
             exp(U(-J, J)), the ratio times exp(U(-2J, 2J)), the onset plus U(-0.5, 0.5) s (at
             least 0), J = --spm-jitter (0.15) -- neither one of the 20 nor a gamma of
             gaussian-hdr's family (most have an undershoot, all another shape), but near the
             library's family; the oracle columns (below) say how near;
  canonical  pRFv2's default gamma itself (timelag 1 s, tau 0.6 s): the canonical fit's own.
  Each truth's kernel is sampled at the stimulus' time step dt (pRFFit's stimDeltaT) as the models
  sample theirs: a library HRF is hrflibrary.prf_library(dt)'s kernel (getcanonicalhrflibrary(dt,
  dt): the response to a stimulus lasting one time step, sampled at dt, peak 1); an SPM HRF the
  same computation on its spm_hrf curve at 0.1 s over 50 s (:func:`kernels_at`, which gives
  prf_library's kernels bit for bit from the library's curves); a gamma getCanonicalHRF at dt (the
  gamma's value at the samples, to 25 s, peak 1).

True pRFs: circular Gaussians of SD --sizes (deg; pRF_gaussian's rfWidth), centres at
eccentricities --ecc (2-8 deg) at a uniform polar angle, drawn again until inside the stimulus
(prf_elliptical_recovery's geometry: the same centres as that tool's voxels for the same seed).
Voxel k's centre, HRF and noise come from the seed and k alone: the same for every method,
algorithm, size and noise level (paired comparisons), and the pieces of a design (--start, --n)
are voxels of the whole.

Time courses: the models' own, pRFFit's getModelResponse at the truth (stimulus products in double,
the scan's or concatenation's filtering): rfType 'gaussian' with hrfType 'GLMsingle library' and
hrfIndex k (library), rfType 'gaussian-hdr' with [x y rfWidth timelag tau] (gamma), rfType
'gaussian' with pRFGUI's gamma (canonical), and for spm rfType 'gaussian' with the library's kernel
1 replaced by the voxel's SPM kernel while that voxel's truth is computed (:func:`library_kernel`:
the model's own code with another kernel; nothing of it reaches the fits). Then as
prf_elliptical_recovery: the shape (SD 1) times --amplitude percent, plus noise of SD --noise
times the signal's (white, or AR(1) --ar; filtered as pRFFit filters the model) -- the truth's r2
about 1/(1 + noise^2) --, a scan's series 1000*(1 + pct/100), a concatenation's in percent.

Stimulus: prf_elliptical_recovery's -- bars8 (default: bars like the user's bar runs, 3 deg wide,
8 directions, 143 frames of 1.5 s, 0.15-deg pixels on +-10.5 deg), bars4 (the cardinal directions
only), or --session PATH --scan N [--group G]: a scan's stimulus as pRF builds it, read only (that
tool's session_stimulus: mlr.read_only set, nothing saved, no voxel data read).

Fits: pRFFit through the pRF worker pool (analysis/prf/pool.py FitPool: --workers
processes, default every core, BLAS pinned to one thread each; one worker fits in this process),
pRFGUI's defaults (defaultConstraints, applyFiltering, betaEachScan off, timelag 1, tau 0.6,
exponent 6), the full prefit (--quick-prefit: the quick one), the lean objective; each method's
prefit computed once (pRF's first call) and given to every voxel.

Report, per stimulus, truth, method, algorithm, size, noise (and AR coefficient): N; the centre's
error (median with its 95 % order-statistics interval, 95th percentile); the size's relative error
(median, IQR); r2 (median; the truth's); failures -- no fit or NaN, the fitted centre outside the
stimulus' field, gaussian-hdr's HRF at an extreme (timelag within 0.01 s of 0 or 3 s or beyond --
levenberg-marquardt's bounds, which nelder-mead ignores --, tau <= 0.01 s) or implausible (time to
peak outside 1.5-9 s or FWHM outside 1-8 s); HRF recovery -- with library truth the library fit's
hrfIndex exact and within +-1 (%, 95 % Wilson intervals in the JSON), and for every method the
time to peak of its HRF against the truth's (the continuous HRF whose samples the model convolves
with: a gamma's timelag + 5 tau; a library or SPM kernel's response to one time step, its 0.1-s
curve convolved and interpolated by pchip as getcanonicalhrflibrary does, on a 0.01-s grid -- for
a library HRF about 0.7 s after its 0.1-s curve's peak at dt = 1.5 s) and the correlation of the
method's kernel with the true one at dt (zero-padded to the library's length: the gammas end at
25 s); the oracle: the best correlation the method's family could reach for that truth (the
canonical kernel's own; the best of the 20 library kernels; the best gamma on a grid within
gaussian-hdr's constraints, timelag 0-3 s by 0.05, tau 0.05-2 s by 0.01); ms per voxel per worker
(below). Then the same pooled over the sizes (descriptive: a voxel counts once per size; with the
share of centres more than 1 deg off). Then the paired comparisons on the same voxels: per
condition and pair of methods the voxels where A's centre error is the smaller (|size error|
smaller, kernel correlation larger), ties (within 0.01 deg, 0.005, 0.001) left out, a failed fit
the worse of the two; the fraction A wins (95 % Wilson interval) and the exact two-sided sign
test's p. Then the time per voxel: each condition's fits of a method are one FitPool run, timed
by the wall clock after a first, untimed round of one voxel per worker (the processes started,
their caches made), times the workers over the voxels -- ms of one worker
per voxel --; with one worker also each voxel's own time (median, IQR); the prefits (once per
scan) apart. The methods' pools run side by side, condition by condition, so that a change in the
computer's load meets all three alike.

The JSON keeps every voxel's truth (centre, size, HRF and its oracles) and fit (parameters, r2,
hrfIndex, the metrics), the stimulus, the settings, the spm_hrf check and the computer, the
summary, the pooled table, the paired comparisons and the timings; --merge joins pieces. Run it
in the venv from the repository's folder. Results go to
validation/out/prf_hrf_recovery_<host>_<time>.json (git-ignored) unless --out says where. The
default design (4 truths x 4 sizes x 3 noise levels x 50 voxels x 3 methods x 2 algorithms:
14,400 fits) takes about 23 minutes of one worker in the Claude sandbox -- per voxel and worker
on bars8 there (2026-12-03, 3 workers) 27 / 35 / 92 ms for canonical / library / hdr with
levenberg-marquardt and 57 / 64 / 300 ms with nelder-mead; on the user's 8-run concatenation
(1,244 frames) 103 / 128 / 233 and 266 / 305 / 929 ms --: a minute or two on 20 cores.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _load_elliptical_tool():
    """tools/prf_elliptical_recovery.py as a module (tools/ is not a package): its stimuli,
    centres, noise, statistics and file helpers are this tool's too."""
    spec = importlib.util.spec_from_file_location(
        "_prf_elliptical_recovery_for_hrf", os.path.join(HERE, "prf_elliptical_recovery.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ER = _load_elliptical_tool()

TOOL = "prf_hrf_recovery"
METHODS = ("canonical", "library", "hdr")
TRUTHS = ("library", "gamma", "spm", "canonical")
ALGORITHMS = ER.ALGORITHMS
SHORT = ER.SHORT
LIBRARY = "GLMsingle library"
#: pRFGUI's defaults for the fit (fitTypeParams): prf_elliptical_recovery's, rfType 'gaussian'
FIT_PARAMS = dict(ER.FIT_PARAMS, rfType="gaussian", hrfType="canonical")
#: each method's rfType and hrfType
METHOD_FIT = {"canonical": dict(rfType="gaussian", hrfType="canonical"),
              "library": dict(rfType="gaussian", hrfType=LIBRARY),
              "hdr": dict(rfType="gaussian-hdr", hrfType="canonical")}
GAMMA_TIMELAG = (0.2, 1.8)          # s: the gamma truths' timelag range (module docstring)
GAMMA_TAU = (0.4, 0.9)              # s: their tau range
SPM_JITTER = 0.15                   # the spm truths' log-perturbation J
SPM_ONSET_JITTER = 0.5              # s: their onset's perturbation
INF = float("inf")
#: spm_hrf parameters [delay of response, delay of undershoot, dispersion of response, dispersion
#: of undershoot, ratio, onset] (s; SPM's p1-p6, with p7 -- the kernel's length -- 50 s) that
#: reproduce GLMsingle's library HRF k (row k-1: spm_hrf(0.1, p) as its .m records it was made from
#: NSD's hrfparams.mat, which is not public) within 4e-4 of the HRF's peak (checked at every run:
#: :func:`nsd_check`). Found by nelder-mead fits (log parameters, many starts) to the bundled
#: getcanonicalhrflibrary.tsv in the Claude sandbox, 2026-12-03, rounded; HRFs 18-20 have no
#: undershoot (the fits' ratios were 5e3-6e5: unidentified), written with ratio inf. Not unique
#: (the onset trades off against the response's delay and dispersion): one parameterisation of
#: each library HRF, the centre of the spm truths' perturbations.
NSD_SPM_PARAMS = (
    (3.9173, 6.8537, 1.0925, 0.4631, 1.7523, 0.0),
    (4.0427, 6.9306, 1.0388, 0.5258, 1.8364, 0.0),
    (4.3013, 6.8990, 1.0175, 0.6628, 1.7823, 0.0),
    (4.0399, 6.0474, 0.7505, 1.3082, 1.6663, 0.0),
    (3.7802, 8.2487, 0.6008, 2.7461, 2.1967, 0.0),
    (3.8787, 10.8178, 0.5793, 4.5067, 2.3012, 0.0),
    (4.0577, 13.6221, 0.5870, 6.5675, 2.2036, 0.0),
    (4.2646, 16.8226, 0.6238, 10.0281, 2.0568, 0.0),
    (4.4696, 19.7560, 0.5847, 5.8684, 2.5389, 0.0),
    (4.6699, 20.4342, 0.5803, 3.2408, 3.1405, 0.0),
    (4.8516, 20.7428, 0.6043, 1.9942, 3.9205, 0.0640),
    (4.6823, 20.6079, 0.7152, 1.4339, 4.9487, 0.5396),
    (4.4917, 20.4042, 0.8706, 1.1595, 6.3279, 1.0781),
    (4.4112, 20.2634, 1.0564, 0.9679, 8.7660, 1.5381),
    (4.3272, 20.1623, 1.2653, 0.9128, 12.3871, 2.0329),
    (4.1803, 20.1098, 1.5246, 0.9303, 18.6350, 2.6212),
    (4.1152, 21.3524, 1.8290, 1.1988, 35.6603, 3.1484),
    (4.1278, 20.0, 2.1263, 1.0, INF, 3.6018),
    (4.0549, 20.0, 2.7400, 1.0, INF, 4.2602),
    (4.2282, 20.0, 3.1549, 1.0, INF, 4.5925))
NSD_TOLERANCE = 5e-4                # of the peak: nsd_check's bound
SPM_LENGTH = 50.0                   # s: spm_hrf's p7, as the library's (501 samples at 0.1 s)
HDR_TIMELAG_BOUNDS = (0.0, 3.0)     # gaussian-hdr's default constraints (setParams' limits)
EXTREME_TOL = 0.01                  # s: an HRF parameter this near a bound is at it
PLAUSIBLE_TTP = (1.5, 9.0)          # s: a fitted HRF's time to peak outside: implausible
PLAUSIBLE_FWHM = (1.0, 8.0)         # s: its FWHM outside: implausible
TIES = {"centre": 0.01, "size": 0.005, "kernel": 0.001}
PAIRS = (("library", "canonical"), ("library", "hdr"), ("hdr", "canonical"))
FINE = 0.01                         # s: the grid of the times to peak
CHUNK = 1                           # voxels per task of the worker pool
CONDITION_KEYS = ("stimulus", "truth", "method", "algorithm", "size", "noise", "ar")
PAIR_KEYS = ("stimulus", "truth", "algorithm", "size", "noise", "ar")


def _quiet(_msg):
    pass


# ----------------------------------------------------------------------------------------------
# HRFs: SPM's, the library's way of sampling, gammas, their times to peak and correlations
# ----------------------------------------------------------------------------------------------
def _gamma_pdf(t, k, theta):
    """The gamma density of shape k and scale theta (s) at t (0 at t <= 0; SPM's spm_Gpdf in
    seconds: spm_hrf's microtime units only scale both of its gammas alike)."""
    import numpy as np
    out = np.zeros_like(t, dtype=float)
    m = t > 0
    out[m] = np.exp((k - 1) * np.log(t[m]) - t[m] / theta - math.lgamma(k) - k * math.log(theta))
    return out


def spm_hrf(p, rt=0.1, length=SPM_LENGTH):
    """SPM12's ``spm_hrf(RT, [p1..p6 length])``: the response's gamma (shape p1/p3, scale p3 s)
    minus the undershoot's (shape p2/p4, scale p4 s) over the ratio p5 (inf: none), from the
    onset p6, at 0, RT, ..., floor(length/RT)*RT s (the points spm_hrf picks from its microtime
    grid), divided by its sum."""
    import numpy as np
    p1, p2, p3, p4, p5, p6 = (float(v) for v in p)
    t = np.arange(int(math.floor(length / rt)) + 1) * rt - p6
    h = _gamma_pdf(t, p1 / p3, p3)
    if math.isfinite(p5):
        h = h - _gamma_pdf(t, p2 / p4, p4) / p5
    return h / np.sum(h)


def nsd_check():
    """How closely :data:`NSD_SPM_PARAMS` reproduce the library: the largest |spm_hrf - library
    HRF| over each HRF's peak, for each of the 20 (the bundled file's curves at 0.1 s)."""
    import numpy as np
    from mrpytools.analysis.prf import hrflibrary as HL
    base = HL.base_library()
    return [float(np.max(np.abs(spm_hrf(p) - base[j])) / np.max(base[j]))
            for j, p in enumerate(NSD_SPM_PARAMS)]


def kernels_at(curves, dt):
    """getcanonicalhrflibrary's steps (hrflibrary.py: the boxcar of the duration, pchip at the TR,
    each row's peak 1) for curves at 0.1 s (rows) with duration and TR the time step ``dt``, as
    hrflibrary.prf_library(dt) takes them: given the library's 20 curves (hrflibrary.base_library)
    its kernels bit for bit. Rows x samples."""
    import numpy as np
    from mrpytools.analysis.prf import hrflibrary as HL
    from mrpytools.mlab import mcolon
    dt = float(dt)
    h = HL.conv2_ones(np.atleast_2d(np.asarray(curves, dtype=float)), HL.boxcar_length(dt))
    n = h.shape[1]
    knots = np.arange(n, dtype=float) * 0.1
    xq = mcolon(0, dt, (n - 1) * 0.1).ravel()
    h = HL.pchip(knots, h, xq)
    return h / np.fmax.reduce(h, axis=1)[:, None]


def pulse_peaks(curves, dt):
    """The time to peak (s) of each curve's response to a stimulus lasting one time step -- the
    continuous function whose samples at dt :func:`kernels_at` takes: the 0.1-s curve convolved
    with the boxcar, pchip between its knots, its maximum on a 0.01-s grid over 0-20 s."""
    import numpy as np
    from mrpytools.analysis.prf import hrflibrary as HL
    h = HL.conv2_ones(np.atleast_2d(np.asarray(curves, dtype=float)),
                      HL.boxcar_length(float(dt)))
    knots = np.arange(h.shape[1], dtype=float) * 0.1
    fine = np.arange(0, int(round(20 / FINE)) + 1) * FINE
    return fine[np.argmax(HL.pchip(knots, h, fine), axis=1)]


def gamma_struct(timelag, tau, exponent):
    """pRFv2's canonical HRF parameters (p.canonical: type gamma, 25 s, no second gamma) for a
    gamma of ``timelag``, ``tau`` and ``exponent``."""
    from mrpytools.io.matfile import MatStruct
    return MatStruct(type="gamma", lengthInSeconds=25.0, timelag=float(timelag), tau=float(tau),
                     exponent=float(exponent), offset=0.0, diffOfGamma=0.0, amplitudeRatio=0.3,
                     timelag2=2.0, tau2=1.2, exponent2=6.0, offset2=0.0)


def gamma_kernel(timelag, tau, dt, exponent):
    """getCanonicalHRF's gamma kernel at the time step ``dt`` (1-D; NaN where it has none)."""
    import numpy as np
    from mrpytools.analysis.prf.hrf import get_canonical_hrf
    with np.errstate(all="ignore"):
        return np.ravel(get_canonical_hrf(gamma_struct(timelag, tau, exponent), dt).hrf)


def gamma_peak(timelag, tau, exponent):
    """thisGamma's time to peak: timelag + (round(exponent) - 1) * tau (NaN unless tau > 0)."""
    from mrpytools.mlab import mround
    if not (tau > 0 and math.isfinite(timelag) and math.isfinite(tau)):
        return float("nan")
    return float(timelag + (float(mround(exponent)) - 1) * tau)


def gamma_fwhm_per_tau(exponent):
    """thisGamma's full width at half maximum for tau = 1 s (it scales with tau): 5.30 s for
    exponent 6."""
    import numpy as np
    from mrpytools.analysis.prf.hrf import this_gamma
    t = np.arange(0, 60 + FINE / 2, FINE / 10)
    g = this_gamma(t, 1, 0, 0, 1.0, exponent)
    i = int(np.argmax(g))
    return float(np.interp(0.5, g[i:][::-1], t[i:][::-1]) - np.interp(0.5, g[:i + 1], t[:i + 1]))


def _padded(k, n):
    import numpy as np
    out = np.zeros(n)
    k = np.ravel(np.asarray(k, dtype=float))[:n]
    out[:k.size] = k
    return out


def kernel_r(a, b, n):
    """The correlation of two kernels at the time step, each zero-padded to n samples (NaN if one
    is not finite or constant)."""
    import numpy as np
    A, B = _padded(a, n), _padded(b, n)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return float("nan")
    A, B = A - A.mean(), B - B.mean()
    d = math.sqrt(float(A @ A) * float(B @ B))
    return float(A @ B) / d if d > 0 else float("nan")


def _unit_rows(K):
    import numpy as np
    K = K - K.mean(axis=1, keepdims=True)
    nrm = np.sqrt(np.sum(K * K, axis=1, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nrm > 0, K / nrm, np.nan)


class Kernels:
    """The HRFs of one stimulus (time step ``dt``): the library's kernels and times to peak, the
    canonical (pRFGUI's) gamma, gaussian-hdr's family on a grid (the oracle), the common length
    the kernels are compared at (the library's), the gamma's FWHM per second of tau."""

    def __init__(self, dt, fit_params):
        import numpy as np
        from mrpytools.analysis.prf import hrflibrary as HL
        self.dt = float(dt)
        self.exponent = float(fit_params["exponent"])
        self.lib = np.array(HL.prf_library(self.dt))                     # 20 x n
        self.n = self.lib.shape[1]
        self.lib_ttp = pulse_peaks(HL.base_library(), self.dt)
        self.lib_unit = _unit_rows(np.stack([_padded(k, self.n) for k in self.lib]))
        self.canon_timelag = float(fit_params["timelag"])
        self.canon_tau = float(fit_params["tau"])
        self.canon = gamma_kernel(self.canon_timelag, self.canon_tau, self.dt, self.exponent)
        self.canon_ttp = gamma_peak(self.canon_timelag, self.canon_tau, self.exponent)
        self.fwhm_per_tau = gamma_fwhm_per_tau(self.exponent)
        # gaussian-hdr's family on a grid within its constraints (timelag 0-3 s by 0.05 s, tau
        # 0.05-2 s by 0.01 s): thisGamma's formula at getCanonicalHRF's samples, peak 1
        from mrpytools.mlab import mcolon, mround
        t = mcolon(0, self.dt, 25.0).ravel()
        lags = np.arange(0, 61) * 0.05
        taus = 0.05 + np.arange(0, 196) * 0.01
        LAG, TAU = (a.ravel() for a in np.meshgrid(lags, taus, indexing="ij"))
        d = t[None, :] - LAG[:, None]
        e = float(mround(self.exponent)) - 1
        with np.errstate(all="ignore"):
            g = np.where(d >= 0, (np.maximum(d, 0) / TAU[:, None]) ** e * np.exp(-d / TAU[:, None]),
                         0.0)
            g = g / g.max(axis=1, keepdims=True)
        G = np.zeros((g.shape[0], self.n))
        G[:, :min(t.size, self.n)] = g[:, :self.n]
        self.hdr_unit = _unit_rows(G)

    def oracle(self, kernel):
        """The best correlation each method's family reaches with ``kernel``: {'canonical',
        'library' (and 'libraryIndex', 1-based), 'hdr'}."""
        import numpy as np
        u = _unit_rows(_padded(kernel, self.n)[None, :])[0]
        rl = self.lib_unit @ u
        j = int(np.nanargmax(rl))
        return {"canonical": kernel_r(kernel, self.canon, self.n), "library": float(rl[j]),
                "libraryIndex": j + 1, "hdr": float(np.nanmax(self.hdr_unit @ u))}


# ----------------------------------------------------------------------------------------------
# ground truth
# ----------------------------------------------------------------------------------------------
def draw_hrf(family, args, k, K):
    """Voxel k's true HRF of ``family`` (from the seed, the family and k alone): its description
    for the JSON (with its time to peak and oracles) and its kernel at the time step."""
    import numpy as np
    rng = np.random.default_rng([int(args.seed), 3, TRUTHS.index(family), int(k)])
    if family == "library":
        j = int(rng.integers(1, 21))
        d = {"family": family, "index": j, "ttp": float(K.lib_ttp[j - 1])}
        kernel = K.lib[j - 1]
    elif family in ("gamma", "canonical"):
        if family == "gamma":
            lag = float(rng.uniform(*args.gamma_timelag))
            tau = float(rng.uniform(*args.gamma_tau))
        else:
            lag, tau = K.canon_timelag, K.canon_tau
        d = {"family": family, "timelag": lag, "tau": tau,
             "ttp": gamma_peak(lag, tau, K.exponent), "fwhm": K.fwhm_per_tau * tau}
        kernel = gamma_kernel(lag, tau, K.dt, K.exponent)
    elif family == "spm":
        j = int(rng.integers(1, 21))
        J = float(args.spm_jitter)
        f = np.exp(rng.uniform(-J, J, 4))
        p = list(NSD_SPM_PARAMS[j - 1])
        p[0], p[1], p[2], p[3] = p[0] * f[0], p[1] * f[1], p[2] * f[2], p[3] * f[3]
        p[4] = p[4] * float(np.exp(rng.uniform(-2 * J, 2 * J)))
        p[5] = max(0.0, p[5] + float(rng.uniform(-SPM_ONSET_JITTER, SPM_ONSET_JITTER)))
        curve = spm_hrf(p)
        d = {"family": family, "base": j, "params": [float(v) for v in p],
             "ttp": float(pulse_peaks(curve, K.dt)[0])}
        kernel = kernels_at(curve, K.dt)[0]
    else:
        raise ValueError(family)
    d["oracle"] = K.oracle(kernel)
    return d, np.asarray(kernel, dtype=float)


@contextlib.contextmanager
def library_kernel(kernel):
    """While a truth is computed: the GLMsingle library's kernel 1 is ``kernel`` (a kernel at the
    stimulus' time step, as long as the library's there), so that getModelResponse with hrfType
    'GLMsingle library' and hrfIndex 1 is the model's time course with that kernel through the
    model's own code. hrflibrary.prf_library is put back on leaving (the fits never see it)."""
    import numpy as np
    from mrpytools.analysis.prf import hrflibrary as HL
    original = HL.prf_library
    kernel = np.ravel(np.asarray(kernel, dtype=float))

    def patched(sample_rate):
        lib = np.array(original(sample_rate))
        if lib.shape[1] != kernel.size:
            raise ValueError("(prf_hrf_recovery) the kernel has %i samples, the library %i at "
                             "%r s" % (kernel.size, lib.shape[1], sample_rate))
        lib[0] = kernel
        lib.setflags(write=False)
        return lib

    HL.prf_library = patched
    try:
        yield
    finally:
        HL.prf_library = original


class Truth(ER.Truth):
    """prf_elliptical_recovery's Truth (the probe series, a scan's raw series) with each truth's
    own model: :meth:`model`."""

    def model(self, P, fit_params, hrf_index=None):
        """The model's time course at ``P`` with fitTypeParams ``fit_params`` (and the library's
        ``hrf_index``), mean 0 and SD 1 -- prf_elliptical_recovery's Truth.shape for another
        model (None: constant or not finite)."""
        import numpy as np
        from mrpytools.analysis.prf import fit as F
        kw = {} if hrf_index is None else {"hrfIndex": float(hrf_index)}
        for sign in (1.0, -1.0):
            probe = sign * self.fluct + (0.0 if self.concat else ER.BASELINE)
            g = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=self.op, concatInfo=self.ci,
                         fitTypeParams=fit_params, params=np.asarray(P, float).reshape(1, -1),
                         getModelResponse=1, tSeries=probe, framePeriod=self.frame_period,
                         junkFrames=self.junk, double=True, lean=False, disp=_quiet,
                         warn=_quiet, **kw)
            mr = np.ravel(np.asarray(g.modelResponse, dtype=float))
            if mr.size != self.n or not np.all(np.isfinite(mr)):
                return None
            sd = float(mr.std())
            if sd > 1e-12 * (0.1 if not self.concat else 1.0):
                return (mr - mr.mean()) / sd
        return None

    def of(self, hrf, kernel, x, y, size):
        """The parameters and time course (SD 1) of a pRF at (x, y) of SD ``size`` with the true
        HRF ``hrf`` (:func:`draw_hrf`)."""
        fam = hrf["family"]
        if fam == "gamma":
            P = [x, y, size, hrf["timelag"], hrf["tau"]]
            return P, self.model(P, dict(FIT_PARAMS, rfType="gaussian-hdr"))
        P = [x, y, size]
        if fam == "canonical":
            return P, self.model(P, FIT_PARAMS)
        lib = dict(FIT_PARAMS, hrfType=LIBRARY)
        if fam == "library":
            return P, self.model(P, lib, hrf["index"])
        with library_kernel(kernel):
            return P, self.model(P, lib, 1)


def make_voxels(args, field, truth, K):
    """Every voxel of the design: its truth (centre, size, HRF), series (as pRFFit gets them) and
    the truth's r2. A voxel's model is computed once per truth and size, its noise once."""
    import numpy as np
    voxels = []
    noises = {}
    for k in range(args.start, args.start + args.n):
        x, y, ecc, _theta = ER.geometry(args.seed, k, args.ecc, "random", field)
        for fam in args.truths:
            hrf, kernel = draw_hrf(fam, args, k, K)
            for size in args.sizes:
                P, m = truth.of(hrf, kernel, x, y, size)
                if m is None:
                    raise SystemExit("(prf_hrf_recovery) the model of voxel %i (%s, %s) is "
                                     "constant on this stimulus" % (k, fam, P))
                for noise in args.noise:
                    ar = args.ar if noise > 0 else 0.0
                    if noise > 0:
                        if (k, ar) not in noises:
                            noises[(k, ar)] = ER.unit_noise(args.seed, k, ar, truth.ci)
                        pct = args.amplitude * (m + noise * noises[(k, ar)])
                    else:
                        pct = args.amplitude * m
                    with np.errstate(invalid="ignore", divide="ignore"):
                        r2_true = float(np.corrcoef(m, pct)[0, 1] ** 2) if noise > 0 else 1.0
                    voxels.append({"k": k, "truth": fam, "size": size, "noise": noise, "ar": ar,
                                   "params": [float(v) for v in P], "ecc": ecc, "hrf": hrf,
                                   "kernel": kernel, "r2True": r2_true,
                                   "series": truth.series(pct)})
    return voxels


# ----------------------------------------------------------------------------------------------
# the fits
# ----------------------------------------------------------------------------------------------
def fit_type_params(method, algorithm, quick):
    return dict(FIT_PARAMS, **METHOD_FIT[method], algorithm=algorithm,
                quickPrefit=1 if quick else 0)


def first_calls(stim, ci, frame_period, junk, methods, algorithms, quick, warn):
    """pRF's first pRFFit call per method and algorithm (the method's prefit computed once and
    reused, paramsInfo, the voxels' concatInfo) and the stimulus operators: ({(method,
    algorithm): (fit, operator, fitTypeParams)}, {double: operator}, {method: prefit seconds})."""
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    ops, out, prefits, seconds = {}, {}, {}, {}
    for m in methods:
        for alg in algorithms:
            ftp = fit_type_params(m, alg, quick)
            double = bool(F.fit_in_double(ftp))
            if double not in ops:
                ops[double] = M.prepare_stim(stim, double=double)
            t0 = time.perf_counter()
            first = F.pRFFit(None, 1, [], [], [], stim=ops[double], concatInfo=ci,
                             concatInfoIsOwn=True, fitTypeParams=ftp, returnPrefit=True,
                             framePeriod=frame_period, junkFrames=junk, prefit=prefits.get(m),
                             disp=_quiet, warn=warn)
            if first is None:
                raise SystemExit("(prf_hrf_recovery) pRFFit's first call returned nothing")
            if m not in prefits:
                prefits[m] = first.prefit
                seconds[m] = time.perf_counter() - t0
            out[(m, alg)] = (first, ops[double], ftp)
    return out, ops, seconds


def _static(first, op, ftp, n, frame_period, junk):
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf.pool import FitStatic
    return FitStatic(stim=op, concat_info=first.concatInfo, prefit=first.prefit,
                     params_info=first.paramsInfo, fit_type_params=ftp,
                     frame_period=frame_period, junk_frames=junk, scan=1,
                     group_name="simulation", n=n, matlab=False, model=None,
                     literal_power=False, double=bool(F.fit_in_double(ftp)),
                     lean=bool(F.LEAN_OBJECTIVE))


def _tasks(voxels, idx):
    import numpy as np
    out = []
    for c in range(0, len(idx), CHUNK):
        sel = idx[c:c + CHUNK]
        coords = np.asarray(sel, dtype=float) + 1
        out.append((np.asarray(sel), coords, coords, coords,
                    np.stack([voxels[i]["series"] for i in sel])))
    return out


def fit_all(voxels, firsts, methods, algorithms, workers, frame_period, junk, warn):
    """pRFFit on every voxel with every method and algorithm through the pRF FitPool -- per
    algorithm one pool per method, side by side; per condition (truth, size, noise) one timed run
    of each. Returns ({(method, algorithm): per voxel None or the worker's result (a
    pool.VoxelFit)}, {(method, algorithm): per voxel seconds or None (one worker only)},
    timings)."""
    from mrpytools.analysis.prf.pool import FitPool
    groups = {}
    for i, v in enumerate(voxels):
        groups.setdefault((v["truth"], v["size"], v["noise"], v["ar"]), []).append(i)
    kw = {"blas_threads": 1}
    results, seconds, timings = {}, {}, []
    for alg in algorithms:
        with contextlib.ExitStack() as stack:
            pools = {}
            for m in methods:
                first, op, ftp = firsts[(m, alg)]
                pool = stack.enter_context(FitPool(_static(first, op, ftp, len(voxels),
                                                             frame_period, junk),
                                                     workers, None, **kw))
                # (an untimed round of one voxel per worker: the processes started, their
                # caches made, before anything is timed)
                pool.run(_tasks(voxels, list(range(min(workers, len(voxels))))),
                         cancelled=lambda: False)
                pools[m] = pool
                results[(m, alg)] = [None] * len(voxels)
                seconds[(m, alg)] = [None] * len(voxels)
            for cond, idx in groups.items():
                for m in methods:
                    tasks = _tasks(voxels, idx)
                    stamps = {}
                    t0 = time.perf_counter()
                    res = pools[m].run(tasks, cancelled=lambda: False,
                                       on_done=lambda j, _r: stamps.__setitem__(
                                           j, time.perf_counter()))
                    dt = time.perf_counter() - t0
                    used = min(workers, len(tasks))
                    timings.append({"truth": cond[0], "size": cond[1], "noise": cond[2],
                                    "ar": cond[3], "method": m, "algorithm": alg,
                                    "voxels": len(idx), "seconds": dt, "workers": used})
                    prev = t0
                    for j, (task, (out, msgs)) in enumerate(zip(tasks, res)):
                        for kind, msg in msgs:
                            if kind == "warn":
                                warn(msg)
                        for i, one in zip(task[0], out):
                            results[(m, alg)][int(i)] = one
                        if workers == 1 and CHUNK == 1:
                            seconds[(m, alg)][int(task[0][0])] = stamps[j] - prev
                            prev = stamps[j]
    return results, seconds, timings


# ----------------------------------------------------------------------------------------------
# what a fit recovered
# ----------------------------------------------------------------------------------------------
def metrics(v, method, one, K, field_extent):
    """A fit's errors, failure flags and HRF recovery against its voxel's truth."""
    import numpy as np
    x0, x1, y0, y1 = field_extent
    out = {"nofit": True, "off": False, "hrfExtreme": False, "hrfImplausible": False}
    if one is None:
        return out
    params = [float(p) for p in np.ravel(one.params)]
    r2 = float(one.r2)
    if not (np.all(np.isfinite(params)) and math.isfinite(r2)):
        return out
    out["nofit"] = False
    tx, ty, ts = v["params"][:3]
    out["centreErr"] = math.hypot(params[0] - tx, params[1] - ty)
    out["sizeErr"] = params[2] / ts - 1
    out["off"] = not (x0 <= params[0] <= x1 and y0 <= params[1] <= y1)
    if method == "canonical":
        kernel, ttp = K.canon, K.canon_ttp
    elif method == "library":
        j = int(round(float(one.hrf_index)))
        kernel, ttp = K.lib[j - 1], float(K.lib_ttp[j - 1])
        if v["hrf"]["family"] == "library":
            out["indexExact"] = j == v["hrf"]["index"]
            out["indexWithin1"] = abs(j - v["hrf"]["index"]) <= 1
    else:
        lag, tau = params[3], params[4]
        kernel = gamma_kernel(lag, tau, K.dt, K.exponent)
        ttp = gamma_peak(lag, tau, K.exponent)
        fwhm = K.fwhm_per_tau * tau
        lo, hi = HDR_TIMELAG_BOUNDS
        bound = ("timelag %g" % lo if lag <= lo + EXTREME_TOL else
                 "timelag %g" % hi if lag >= hi - EXTREME_TOL else
                 "tau 0" if tau <= EXTREME_TOL else None)
        out["hrfExtreme"] = bound is not None
        if bound is not None:
            out["hrfBound"] = bound
        out["hrfImplausible"] = bool(not out["hrfExtreme"] and not (
            PLAUSIBLE_TTP[0] <= ttp <= PLAUSIBLE_TTP[1]
            and PLAUSIBLE_FWHM[0] <= fwhm <= PLAUSIBLE_FWHM[1]))
        out["fwhmFit"] = fwhm
    out["ttpFit"] = ttp
    out["ttpErr"] = ttp - v["hrf"]["ttp"]
    out["kernelR"] = kernel_r(kernel, v["kernel"], K.n)
    return out


def _failed(m):
    return m["nofit"] or m["off"] or m["hrfExtreme"] or m["hrfImplausible"]


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def sign_test_p(wins, losses):
    """The exact two-sided sign test's p for ``wins`` against ``losses`` (ties left out): 2 *
    P(Binomial(n, 1/2) <= min) capped at 1 (NaN for n = 0)."""
    n = wins + losses
    if n == 0:
        return float("nan")
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _finite(values):
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def _frac(k, n):
    return {"k": k, "n": n, "fraction": k / n if n else float("nan"),
            "ci": list(ER.wilson(k, n))}


def summarize(records, timings):
    """Per condition (CONDITION_KEYS) the report's numbers (module docstring)."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in CONDITION_KEYS), []).append(r)
    times = {}
    for t in timings:
        key = tuple(t[k] for k in CONDITION_KEYS)
        a = times.setdefault(key, [0.0, 0])
        a[0] += t["seconds"] * t["workers"]
        a[1] += t["voxels"]
    out = []
    for key in sorted(groups, key=_condition_order):
        rs = groups[key]
        ms = [r["m"] for r in rs]
        ok = [m for m in ms if not m["nofit"]]
        centre = [m["centreErr"] for m in ok]
        size = [m["sizeErr"] for m in ok]
        s = dict(zip(CONDITION_KEYS, key))
        s.update(n=len(rs), nFit=len(ok))
        bounds = {}
        for m in ms:
            if m.get("hrfBound"):
                bounds[m["hrfBound"]] = bounds.get(m["hrfBound"], 0) + 1
        s.update(centreErrMedian=ER._med(centre), centreErrCI=list(ER.median_ci(centre)),
                 centreErrP95=ER._q(centre, 95), sizeErrMedian=ER._med(size),
                 sizeErrIQR=[ER._q(size, 25), ER._q(size, 75)],
                 r2Median=ER._med(_finite(r["r2"] for r in rs)),
                 r2TrueMedian=ER._med([r["r2True"] for r in rs]),
                 failures={"nofit": sum(m["nofit"] for m in ms), "off": sum(m["off"] for m in ms),
                           "hrfExtreme": sum(m["hrfExtreme"] for m in ms),
                           "hrfImplausible": sum(m["hrfImplausible"] for m in ms),
                           "hrfBounds": bounds, "any": sum(_failed(m) for m in ms)})
        if any("indexExact" in m for m in ok):
            s["indexExact"] = _frac(sum(bool(m.get("indexExact")) for m in ok), len(rs))
            s["indexWithin1"] = _frac(sum(bool(m.get("indexWithin1")) for m in ok), len(rs))
        ttp = _finite(m.get("ttpErr") for m in ok)
        kr = _finite(m.get("kernelR") for m in ok)
        oracle = _finite(r["hrf"]["oracle"][key[2]] for r in rs)
        s.update(ttpErrMedian=ER._med(ttp), ttpErrIQR=[ER._q(ttp, 25), ER._q(ttp, 75)],
                 ttpAbsErrMedian=ER._med([abs(v) for v in ttp]), kernelRMedian=ER._med(kr),
                 kernelRP10=ER._q(kr, 10), oracleRMedian=ER._med(oracle))
        secs = _finite(r.get("seconds") for r in rs)
        if key in times and times[key][1]:
            s["msPerVoxel"] = 1e3 * times[key][0] / times[key][1]
        if secs:
            s["msPerVoxelOwn"] = {"median": 1e3 * ER._med(secs), "iqr": [1e3 * ER._q(secs, 25),
                                                                         1e3 * ER._q(secs, 75)]}
        out.append(s)
    return out


def _condition_order(key):
    st, tr, me, al, size, noise, ar = key
    return (str(st), TRUTHS.index(tr) if tr in TRUTHS else 9,
            ALGORITHMS.index(al) if al in ALGORITHMS else 9, size, noise, ar,
            METHODS.index(me) if me in METHODS else 9)


POOL_KEYS = ("stimulus", "truth", "algorithm", "noise", "ar", "method")


def pooled(records, timings):
    """Per stimulus, truth, algorithm, noise level, AR coefficient and method, the voxels of all
    sizes together (descriptive: a voxel k counts once per size): N and the sizes pooled, the
    centre error's median (95 % order-statistics interval) and 95th percentile, the share of
    centres more than 1 deg off, |size error|'s median, gaussian-hdr's HRFs at an extreme or
    implausible (share, Wilson interval), the kernel correlation's median, |TTP error|'s median
    and 90th percentile, ms per voxel per worker."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in POOL_KEYS), []).append(r)
    times = {}
    for t in timings:
        a = times.setdefault(tuple(t[k] for k in POOL_KEYS), [0.0, 0])
        a[0] += t["seconds"] * t["workers"]
        a[1] += t["voxels"]
    out = []
    for key in sorted(groups, key=lambda t: _condition_order((t[0], t[1], t[5], t[2], 0, t[3],
                                                              t[4]))):
        rs = groups[key]
        ms = [r["m"] for r in rs]
        ok = [m for m in ms if not m["nofit"]]
        centre = [m["centreErr"] for m in ok]
        hrf = sum(m["hrfExtreme"] or m["hrfImplausible"] for m in ms)
        ttp = [abs(v) for v in _finite(m.get("ttpErr") for m in ok)]
        s = dict(zip(POOL_KEYS, key))
        s.update(n=len(rs), sizes=sorted({r["size"] for r in rs}),
                 centreErrMedian=ER._med(centre), centreErrCI=list(ER.median_ci(centre)),
                 centreErrP95=ER._q(centre, 95),
                 centreOver1=_frac(sum(1 for m in ms if m["nofit"] or m["centreErr"] > 1),
                                   len(rs)),
                 sizeAbsErrMedian=ER._med([abs(m["sizeErr"]) for m in ok]),
                 hrfFailed=_frac(hrf, len(rs)),
                 kernelRMedian=ER._med(_finite(m.get("kernelR") for m in ok)),
                 ttpAbsErrMedian=ER._med(ttp), ttpAbsErrP90=ER._q(ttp, 90))
        if key in times and times[key][1]:
            s["msPerVoxel"] = 1e3 * times[key][0] / times[key][1]
        out.append(s)
    return out


def _better(ma, mb, metric):
    """+1 when fit a is the better on ``metric``, -1 when b is, 0 for a tie (a failed fit -- no
    fit, or the metric not finite -- is the worse; both failed: a tie)."""
    def value(m):
        if m["nofit"]:
            return None
        v = {"centre": m.get("centreErr"), "size": abs(m["sizeErr"]) if "sizeErr" in m else None,
             "kernel": m.get("kernelR")}[metric]
        return v if v is not None and math.isfinite(v) else None
    a, b = value(ma), value(mb)
    if a is None and b is None:
        return 0
    if a is None or b is None:
        return 1 if b is None else -1
    if abs(a - b) <= TIES[metric]:
        return 0
    if metric == "kernel":
        return 1 if a > b else -1
    return 1 if a < b else -1


def paired(records):
    """Per condition (PAIR_KEYS) and pair of methods (PAIRS) on the same voxels: for the centre
    error, |size error| and kernel correlation the voxels where A is the better, the worse, the
    same (within TIES), the fraction A wins (Wilson interval) and the sign test's p."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in PAIR_KEYS), {}).setdefault(
            r["method"], {})[r["k"]] = r
    out = []
    for key in sorted(groups, key=lambda t: _condition_order(t[:2] + ("canonical",) + t[2:])):
        by = groups[key]
        for a, b in PAIRS:
            if a not in by or b not in by:
                continue
            ks = sorted(set(by[a]) & set(by[b]))
            row = dict(zip(PAIR_KEYS, key))
            row.update(a=a, b=b, n=len(ks), metrics={})
            for metric in ("centre", "size", "kernel"):
                c = [_better(by[a][k]["m"], by[b][k]["m"], metric) for k in ks]
                w, lo, ti = c.count(1), c.count(-1), c.count(0)
                row["metrics"][metric] = {"wins": w, "losses": lo, "ties": ti,
                                          "fraction": w / (w + lo) if w + lo else float("nan"),
                                          "ci": list(ER.wilson(w, w + lo)),
                                          "p": sign_test_p(w, lo)}
            out.append(row)
    return out


def time_table(records, timings, prefit_seconds):
    """Per stimulus, method and algorithm: ms per voxel per worker over all its conditions, the
    range of the conditions' values, each voxel's own time (one worker), the prefit's seconds."""
    rows = {}
    for t in timings:
        key = (t["stimulus"], t["method"], t["algorithm"])
        a = rows.setdefault(key, {"workerSeconds": 0.0, "voxels": 0, "conditions": {}})
        a["workerSeconds"] += t["seconds"] * t["workers"]
        a["voxels"] += t["voxels"]
        ck = (t["truth"], t["size"], t["noise"], t["ar"])
        c = a["conditions"].setdefault(ck, [0.0, 0])
        c[0] += t["seconds"] * t["workers"]
        c[1] += t["voxels"]
    own = {}
    for r in records:
        if r.get("seconds") is not None:
            own.setdefault((r["stimulus"], r["method"], r["algorithm"]), []).append(r["seconds"])
    out = []
    for key in sorted(rows, key=lambda t: (str(t[0]), ALGORITHMS.index(t[2])
                                           if t[2] in ALGORITHMS else 9,
                                           METHODS.index(t[1]) if t[1] in METHODS else 9)):
        a = rows[key]
        per = [1e3 * s / n for s, n in a["conditions"].values() if n]
        row = {"stimulus": key[0], "method": key[1], "algorithm": key[2], "voxels": a["voxels"],
               "msPerVoxel": 1e3 * a["workerSeconds"] / a["voxels"] if a["voxels"] else None,
               "conditionRange": [min(per), max(per)] if per else None,
               "prefitSeconds": prefit_seconds.get(key[0], {}).get(key[1])}
        secs = own.get(key)
        if secs:
            row["own"] = {"n": len(secs), "median": 1e3 * ER._med(secs),
                          "iqr": [1e3 * ER._q(secs, 25), 1e3 * ER._q(secs, 75)],
                          "medianCI": [1e3 * v for v in ER.median_ci(secs)]}
        out.append(row)
    return out


# ----------------------------------------------------------------------------------------------
# the tables
# ----------------------------------------------------------------------------------------------
_g = ER._g


def _pct(f):
    return "-" if f != f else "%.0f" % (100 * f)


def _noise_text(s):
    return ER._noise_text(s)


def _signed(v, fmt="%+.2f"):
    return "-" if v != v else fmt % v


def print_tables(summary, pairs, times, out=print, pools=None):
    out("\nRecovery per condition (the same voxels for every method)")
    out("%-9s %-9s %-6s %4s %5s %4s | %-24s | %-22s | %-9s | %-11s | %-7s | %-20s | %-21s | %s" % (
        "truth", "method", "alg", "size", "noise", "N", "centre err med (95% CI) p95",
        "size err med (IQR)", "r2 fit/tr", "n/o/x/i", "idx =/1", "TTP err med (IQR) s",
        "kernel r med p10 [or]", "ms/vox"))
    last = None
    for s in summary:
        cond = tuple(s[k] for k in PAIR_KEYS)
        if last is not None and cond != last:
            out("")
        last = cond
        f = s["failures"]
        idx = "-"
        if "indexExact" in s:
            idx = "%s/%s" % (_pct(s["indexExact"]["fraction"]), _pct(s["indexWithin1"]["fraction"]))
        out("%-9s %-9s %-6s %4g %5s %4i | %5s (%5s-%5s) %5s | %7s (%6s %6s) | %4.2f/%4.2f | "
            "%2i/%2i/%2i/%2i | %-7s | %6s (%6s %6s) | %5s %5s [%5s] | %s" % (
                s["truth"], s["method"], SHORT.get(s["algorithm"], s["algorithm"]), s["size"],
                _noise_text(s), s["n"], _g(s["centreErrMedian"]), _g(s["centreErrCI"][0]),
                _g(s["centreErrCI"][1]), _g(s["centreErrP95"]),
                _signed(100 * s["sizeErrMedian"], "%+.1f%%"),
                _signed(100 * s["sizeErrIQR"][0], "%+.1f"),
                _signed(100 * s["sizeErrIQR"][1], "%+.1f"), s["r2Median"], s["r2TrueMedian"],
                f["nofit"], f["off"], f["hrfExtreme"], f["hrfImplausible"], idx,
                _signed(s["ttpErrMedian"]), _signed(s["ttpErrIQR"][0]),
                _signed(s["ttpErrIQR"][1]), _r3(s["kernelRMedian"]), _r3(s["kernelRP10"]),
                _r3(s["oracleRMedian"]), "%.0f" % s["msPerVoxel"] if "msPerVoxel" in s else "-"))
    out("\nN: voxels per condition. centre err: deg (95%% CI of the median by order statistics; "
        "p95: 95th percentile). size err: the fitted SD's relative error. fail n/o/x/i: no fit "
        "or NaN / centre outside the stimulus / gaussian-hdr's HRF at an extreme (timelag at "
        "0 or 3 s, tau at 0: the JSON says which) / implausible (time to peak outside %g-%g s "
        "or FWHM outside %g-%g s). idx =/1: library truth, the library fit's hrfIndex exact / "
        "within +-1 (%%). TTP err: the fitted HRF's time to peak minus the truth's (s; a library "
        "or SPM kernel's response to one time step). kernel r: the fitted kernel's correlation "
        "with the true one at the time step (median, 10th percentile; [or]: the median of the "
        "best the method's family could reach for these truths). ms/vox: ms of one worker per "
        "voxel." % (PLAUSIBLE_TTP + PLAUSIBLE_FWHM))
    if pools:
        print_pooled(pools, out)
    if pairs:
        print_pairs(pairs, out)
    if times:
        print_times(times, out)


def print_pooled(pools, out=print):
    out("\nPooled over the sizes (descriptive: a voxel counts once per size)")
    out("%-15s %-9s %-6s %5s %-9s %5s %-11s | %-24s | %-5s | %-6s | %-14s | %-7s | %-11s | %s" % (
        "stimulus", "truth", "alg", "noise", "method", "N", "sizes",
        "centre err med (95% CI) p95", ">1deg", "|size|", "HRF fail (CI)", "kernel r",
        "|TTP| med p90", "ms/vox"))
    last = None
    for s in pools:
        cond = tuple(s[k] for k in POOL_KEYS[:5])
        if last is not None and cond != last:
            out("")
        last = cond
        h = s["hrfFailed"]
        out("%-15s %-9s %-6s %5s %-9s %5i %-11s | %5s (%5s-%5s) %5s | %4s%% | %5.1f%% | "
            "%3s%% (%2s-%2s) | %7s | %5s %5s | %s" % (
                s["stimulus"][:15], s["truth"], SHORT.get(s["algorithm"], s["algorithm"]),
                _noise_text(s), s["method"], s["n"], ",".join("%g" % v for v in s["sizes"])[:11],
                _g(s["centreErrMedian"]), _g(s["centreErrCI"][0]), _g(s["centreErrCI"][1]),
                _g(s["centreErrP95"]), _pct(s["centreOver1"]["fraction"]),
                100 * s["sizeAbsErrMedian"], _pct(h["fraction"]), _pct(h["ci"][0]),
                _pct(h["ci"][1]), _r3(s["kernelRMedian"]), _g(s["ttpAbsErrMedian"]),
                _g(s["ttpAbsErrP90"]), "%.0f" % s["msPerVoxel"] if "msPerVoxel" in s else "-"))
    out("\n>1deg: centres more than 1 deg off (or no fit). |size|: the size error's absolute value "
        "(median). HRF fail: gaussian-hdr's HRF at an extreme or implausible (95% Wilson "
        "interval). |TTP|: the time to peak's absolute error, s (median, 90th percentile).")


def _r3(v):
    return "-" if v != v else "%.3f" % v


def _cell(c):
    return "%2i/%2i/%2i %3s%% (%3s-%3s) p=%s" % (
        c["wins"], c["losses"], c["ties"], _pct(c["fraction"]), _pct(c["ci"][0]),
        _pct(c["ci"][1]), "-" if c["p"] != c["p"] else ("%.3f" % c["p"] if c["p"] >= 0.001
                                                        else "%.0e" % c["p"]))


def print_pairs(pairs, out=print):
    out("\nPaired comparisons on the same voxels: A better / worse / tie, % A better (95% CI), "
        "sign test p")
    out("%-9s %-6s %4s %5s | %-17s | %-36s | %-36s | %s" % (
        "truth", "alg", "size", "noise", "A vs B", "centre error smaller",
        "|size error| smaller", "kernel r larger"))
    for p in pairs:
        mt = p["metrics"]
        out("%-9s %-6s %4g %5s | %-17s | %-36s | %-36s | %s" % (
            p["truth"], SHORT.get(p["algorithm"], p["algorithm"]), p["size"], _noise_text(p),
            "%s-%s" % (p["a"], p["b"]), _cell(mt["centre"]), _cell(mt["size"]),
            _cell(mt["kernel"])))
    out("\nTies: within %g deg, %g (relative size), %g (r); a failed fit is the worse. p: exact "
        "two-sided sign test, ties left out." % (TIES["centre"], TIES["size"], TIES["kernel"]))
    tally = {}
    for p in pairs:
        for metric in ("centre", "size", "kernel"):
            c = p["metrics"][metric]
            t = tally.setdefault((p["truth"], p["algorithm"], p["a"], p["b"], metric), [0, 0, 0])
            if c["p"] == c["p"] and c["p"] < 0.05:
                t[0 if c["fraction"] > 0.5 else 1] += 1
            else:
                t[2] += 1
    out("\nConditions (size x noise) where A is significantly better / worse (p < 0.05) / "
        "neither:")
    for (truth, alg, a, b, metric), (bt, wo, ne) in sorted(
            tally.items(), key=lambda kv: (TRUTHS.index(kv[0][0]) if kv[0][0] in TRUTHS else 9,
                                           kv[0][1], kv[0][2], kv[0][3], kv[0][4])):
        out("  %-9s %-6s %-17s %-7s %2i / %2i / %2i" % (
            truth, SHORT.get(alg, alg), "%s-%s" % (a, b), metric, bt, wo, ne))


def print_times(times, out=print):
    out("\nTime per voxel (ms of one worker; the prefit once per scan apart)")
    out("%-16s %-9s %-6s %6s | %9s %-15s | %-26s | %s" % (
        "stimulus", "method", "alg", "voxels", "ms/voxel", "[conditions]",
        "own: median (IQR) [1 worker]", "prefit s"))
    for t in times:
        own = "-"
        if "own" in t:
            own = "%.0f (%.0f-%.0f), n=%i" % (t["own"]["median"], t["own"]["iqr"][0],
                                              t["own"]["iqr"][1], t["own"]["n"])
        rng = "-" if not t["conditionRange"] else "[%.0f-%.0f]" % tuple(t["conditionRange"])
        out("%-16s %-9s %-6s %6i | %9.1f %-15s | %-26s | %s" % (
            t["stimulus"][:16], t["method"], SHORT.get(t["algorithm"], t["algorithm"]),
            t["voxels"], t["msPerVoxel"], rng, own,
            "-" if t["prefitSeconds"] is None else "%.1f" % t["prefitSeconds"]))


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def _range(text, name):
    v = ER._floats(text, name)
    if len(v) != 2 or not v[0] <= v[1]:
        raise SystemExit("--%s: MIN,MAX with MIN <= MAX" % name)
    return v


def _check(args):
    args.sizes = ER._floats(args.sizes, "sizes")
    args.noise = ER._floats(args.noise, "noise")
    args.ecc = ER._floats(args.ecc, "ecc")
    args.gamma_timelag = _range(args.gamma_timelag, "gamma-timelag")
    args.gamma_tau = _range(args.gamma_tau, "gamma-tau")
    args.truths = [t.strip() for t in args.truths.split(",") if t.strip()]
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    args.algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    for name, values, allowed in (("truths", args.truths, TRUTHS),
                                  ("methods", args.methods, METHODS),
                                  ("algorithms", args.algorithms, ALGORITHMS)):
        bad = [x for x in values if x not in allowed]
        if bad or not values or len(set(values)) != len(values):
            raise SystemExit("--%s: some of %s (each once), not %s" % (name, ",".join(allowed),
                                                                       ",".join(values)))
    if any(v <= 0 for v in args.sizes):
        raise SystemExit("--sizes: positive (deg)")
    if any(v < 0 for v in args.noise):
        raise SystemExit("--noise: >= 0")
    if not -1 < args.ar < 1:
        raise SystemExit("--ar: an AR(1) coefficient in (-1, 1)")
    if len(args.ecc) != 2 or not 0 <= args.ecc[0] < args.ecc[1]:
        raise SystemExit("--ecc: MIN,MAX with 0 <= MIN < MAX (deg)")
    if args.gamma_tau[0] <= 0:
        raise SystemExit("--gamma-tau: positive (s)")
    if not 0 <= args.spm_jitter < 1:
        raise SystemExit("--spm-jitter: in [0, 1)")
    if args.n < 1 or args.start < 0:
        raise SystemExit("--n >= 1, --start >= 0")
    if args.session is not None and args.scan is None:
        raise SystemExit("--session needs --scan (and --group, default Raw)")
    if args.session is None and (args.scan is not None or args.group is not None):
        raise SystemExit("--scan and --group go with --session")
    if args.workers is not None and args.workers < 1:
        raise SystemExit("--workers >= 1")


def _session_stimulus(path, scan, group):
    try:
        return ER.session_stimulus(path, scan, group, fit_type_params("canonical",
                                                                      ALGORITHMS[0], False))
    except SystemExit as e:                 # (that tool's messages, under this tool's name)
        raise SystemExit(str(e).replace("(prf_elliptical_recovery)", "(prf_hrf_recovery)"))


def run(args) -> int:
    import numpy as np
    from mrpytools.analysis.prf import models as M
    t_start = time.time()
    info = ER.machine_info()
    workers = args.workers or ER._usable_cpus()
    warnings = {}

    def warn(msg):
        warnings[msg] = warnings.get(msg, 0) + 1

    if args.session is not None:
        stim, ci, frame_period, junk, desc = _session_stimulus(args.session, args.scan,
                                                               args.group or "Raw")
    else:
        stim, ci, frame_period, junk, desc = ER.synthetic_stimulus(args.stimulus)
    field = ER.Field(stim)
    label = desc["label"]
    nsd = nsd_check()
    if max(nsd) > NSD_TOLERANCE:
        raise SystemExit("(prf_hrf_recovery) NSD_SPM_PARAMS no longer reproduce the bundled "
                         "library (largest error %.2g of a peak)" % max(nsd))
    conditions = [(t, s, L) for t in args.truths for s in args.sizes for L in args.noise]
    n_vox = len(conditions) * args.n
    print("pRF (v2) HRF recovery on %s (%s): stimulus %s -- %i frames in %i run(s), TR %g s, "
          "pixel %.4g deg, field x %.1f..%.1f y %.1f..%.1f deg" % (
              info["host"], info.get("cpus", "%s CPUs" % info["cpu_count"]), label,
              desc["frames"], desc["runs"], frame_period, field.pixel, *field.extent))
    print("  truths %s x sizes %s x noise %s x %i voxels (k %i-%i) = %i voxels; methods %s with "
          "%s on %i worker(s); %s prefit" % (
              ",".join(args.truths), ",".join("%g" % s for s in args.sizes),
              ",".join("%g" % s for s in args.noise), args.n, args.start,
              args.start + args.n - 1, n_vox, ",".join(args.methods),
              ",".join(args.algorithms), workers, "quick" if args.quick_prefit else "full"),
          flush=True)

    t0 = time.time()
    firsts, ops, prefit_seconds = first_calls(stim, ci, frame_period, junk, args.methods,
                                              args.algorithms, args.quick_prefit, warn)
    first0 = firsts[(args.methods[0], args.algorithms[0])][0]
    dt = float(M.median(np.diff(np.ravel(np.asarray(first0.stimT, dtype=float)))))
    K = Kernels(dt, FIT_PARAMS)
    op_truth = ops.get(True)
    if op_truth is None:
        op_truth = M.prepare_stim(stim, double=True)
    truth = Truth(op_truth, first0.concatInfo, None, None, None, frame_period, junk)
    voxels = make_voxels(args, field, truth, K)
    del truth, op_truth
    print("  prefits %s s, %i time courses: %.1f s in all (time step %.6g s; NSD-like spm_hrf "
          "parameters reproduce the library within %.1e of a peak)" % (
              ", ".join("%s %.1f" % kv for kv in prefit_seconds.items()), n_vox,
              time.time() - t0, dt, max(nsd)), flush=True)

    t0 = time.time()
    results, seconds, timings = fit_all(voxels, firsts, args.methods, args.algorithms, workers,
                                        frame_period, junk, warn)
    print("  fits: %.1f s" % (time.time() - t0), flush=True)
    records = []
    for (m, alg), res in results.items():
        for i, (v, one) in enumerate(zip(voxels, res)):
            records.append({
                "stimulus": label, "truth": v["truth"], "method": m, "algorithm": alg,
                "size": v["size"], "noise": v["noise"], "ar": v["ar"], "k": v["k"],
                "ecc": v["ecc"], "truthParams": v["params"], "hrf": v["hrf"],
                "fit": None if one is None else [float(p) for p in np.ravel(one.params)],
                "r2": None if one is None else float(one.r2),
                "hrfIndex": None if one is None or one.hrf_index is None
                else float(one.hrf_index),
                "r2True": v["r2True"], "seconds": seconds[(m, alg)][i],
                "m": metrics(v, m, one, K, field.extent)})
    for t in timings:
        t["stimulus"] = label
    desc.update(pixel=field.pixel, field=list(field.extent), timeStep=dt)
    stimuli = {label: desc}
    prefits = {label: prefit_seconds}
    summary = summarize(records, timings)
    pools = pooled(records, timings)
    pairs = paired(records)
    times = time_table(records, timings, prefits)
    print_tables(summary, pairs, times, pools=pools)
    for msg, count in warnings.items():
        print("  (said %i times) %s" % (count, msg))
    settings = {"stimulus": label, "seed": args.seed, "quickPrefit": bool(args.quick_prefit),
                "amplitude": args.amplitude, "ecc": args.ecc,
                "gammaTimelag": args.gamma_timelag, "gammaTau": args.gamma_tau,
                "spmJitter": args.spm_jitter, "spmOnsetJitter": SPM_ONSET_JITTER,
                "fitTypeParams": {k: v for k, v in FIT_PARAMS.items()
                                  if k not in ("algorithm", "rfType", "hrfType")}}
    doc = {"tool": TOOL, "version": 1, "machine": info,
           "argv": sys.argv[1:] if args.argv is None else args.argv,
           "design": {"truths": args.truths, "methods": args.methods,
                      "algorithms": args.algorithms, "sizes": args.sizes, "noise": args.noise,
                      "ar": args.ar, "n": args.n, "start": args.start, "workers": workers},
           "settings": {label: settings}, "stimuli": stimuli, "prefitSeconds": prefits,
           "nsdCheck": nsd, "nsdParams": [list(p) for p in NSD_SPM_PARAMS],
           "kernels": {label: {"timeStep": dt, "libraryTimeToPeak": [float(v) for v in K.lib_ttp],
                               "canonicalTimeToPeak": K.canon_ttp,
                               "gammaFwhmPerTau": K.fwhm_per_tau, "samples": K.n}},
           "timings": timings, "seconds": time.time() - t_start, "warnings": warnings,
           "summary": summary, "pooled": pools, "paired": pairs, "times": times,
           "voxels": records}
    ER._save(doc, args.out or ER._default_out(TOOL, info["host"]))
    return 0


def merge(args) -> int:
    """Join the JSONs of pieces of a design: their voxels (one record per stimulus, truth, method,
    algorithm, size, noise, AR coefficient and voxel k: a repeated one must be identical) and
    timings, one summary and table."""
    docs = []
    for p in args.merge:
        with open(os.path.expanduser(p)) as f:
            docs.append((p, json.load(f)))
    stimuli, settings, prefits, seen = {}, {}, {}, {}
    records, timings, pieces = [], [], []
    for p, d in docs:
        if d.get("tool") != TOOL:
            raise SystemExit("%s: not a %s result" % (p, TOOL))
        for label, st in d["stimuli"].items():
            if label in stimuli and stimuli[label] != st:
                raise SystemExit("%s: stimulus %s differs from an earlier piece's" % (p, label))
            stimuli[label] = st
        for label, se in d["settings"].items():
            if label in settings and settings[label] != se:
                raise SystemExit("%s: the settings of %s differ from an earlier piece's: %s "
                                 "against %s" % (p, label, se, settings[label]))
            settings[label] = se
        for label, ps in d.get("prefitSeconds", {}).items():
            for m, s in ps.items():
                prefits.setdefault(label, {}).setdefault(m, s)
        for r in d["voxels"]:
            key = tuple(r[k] for k in CONDITION_KEYS) + (r["k"],)
            if key in seen:
                if seen[key] != r:
                    raise SystemExit("%s: voxel %s appears twice with different values" % (p, key))
                continue
            seen[key] = r
            records.append(r)
        timings += d.get("timings", [])
        pieces.append({"file": os.path.abspath(p), "argv": d.get("argv"),
                       "design": d.get("design"), "seconds": d.get("seconds"),
                       "machine": d.get("machine"), "prefitSeconds": d.get("prefitSeconds")})
    summary = summarize(records, timings)
    pools = pooled(records, timings)
    pairs = paired(records)
    times = time_table(records, timings, prefits)
    print("Merged %i pieces: %i voxel fits" % (len(docs), len(records)))
    print_tables(summary, pairs, times, pools=pools)
    info = docs[0][1].get("machine", {}) if docs else {}
    doc = {"tool": TOOL, "version": 1, "merged": pieces, "machine": info,
           "argv": sys.argv[1:] if args.argv is None else args.argv, "settings": settings,
           "stimuli": stimuli, "prefitSeconds": prefits, "timings": timings,
           "summary": summary, "pooled": pools, "paired": pairs, "times": times,
           "voxels": records}
    ER._save(doc, args.out or ER._default_out(TOOL + "_merged",
                                              info.get("host", socket.gethostname())))
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring (tools/prf_hrf_recovery.py) "
                                        "for what is simulated and how.")
    ap.add_argument("--stimulus", choices=("bars8", "bars4"), default="bars8",
                    help="synthetic bars in 8 directions (default) or the 4 cardinal ones")
    ap.add_argument("--session", default=None,
                    help="a session folder: its scan's stimulus instead (read only)")
    ap.add_argument("--scan", type=int, default=None, help="the scan of --session")
    ap.add_argument("--group", default=None, help="the group of --session (default Raw)")
    ap.add_argument("--truths", default=",".join(TRUTHS),
                    help="true HRFs: some of %s (default all)" % ",".join(TRUTHS))
    ap.add_argument("--methods", default=",".join(METHODS),
                    help="some of %s (default all)" % ",".join(METHODS))
    ap.add_argument("--algorithms", default="levenberg-marquardt,nelder-mead",
                    help="comma-separated (default levenberg-marquardt,nelder-mead)")
    ap.add_argument("--sizes", default="0.5,1,2,4", help="pRF SDs, deg (default 0.5,1,2,4)")
    ap.add_argument("--noise", default="0,0.5,1",
                    help="noise SD / model SD; 0 = noise-free (default 0,0.5,1)")
    ap.add_argument("--ar", type=float, default=0.0,
                    help="AR(1) coefficient of the noise (default 0: white)")
    ap.add_argument("--ecc", default="2,8", help="centres' eccentricities MIN,MAX deg (default "
                                                 "2,8)")
    ap.add_argument("--gamma-timelag", default="%g,%g" % GAMMA_TIMELAG,
                    help="the gamma truths' timelag range, s (default %g,%g)" % GAMMA_TIMELAG)
    ap.add_argument("--gamma-tau", default="%g,%g" % GAMMA_TAU,
                    help="their tau range, s (default %g,%g)" % GAMMA_TAU)
    ap.add_argument("--spm-jitter", type=float, default=SPM_JITTER,
                    help="the spm truths' log-perturbation J (default %g)" % SPM_JITTER)
    ap.add_argument("--n", type=int, default=50, help="voxels per condition (default 50)")
    ap.add_argument("--start", type=int, default=0,
                    help="the first voxel's index (pieces of a design: --start 50 --n 50 ...)")
    ap.add_argument("--seed", type=int, default=1, help="(default 1)")
    ap.add_argument("--quick-prefit", action="store_true",
                    help="pRFGUI's quickPrefit (default: the full prefit, pRFGUI's default)")
    ap.add_argument("--amplitude", type=float, default=1.0,
                    help="the signal's SD in percent signal change (default 1)")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: every core)")
    ap.add_argument("--out", default=None,
                    help="the JSON file (default validation/out/prf_hrf_recovery_...json)")
    ap.add_argument("--merge", nargs="+", default=None, metavar="JSON",
                    help="join the JSONs of pieces of a design (no fits)")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    args.argv = list(argv) if argv is not None else None
    if args.merge:
        return merge(args)
    _check(args)
    return run(args)


if __name__ == "__main__":
    # one BLAS thread in this process too (its own fits with one worker; the workers pin theirs
    # themselves), set before numpy is imported -- unless the environment says otherwise
    for _name in ER.BLAS_VARS:
        os.environ.setdefault(_name, "1")
    try:
        import mrpytools  # noqa: F401
    except ImportError:                 # (not installed: the checkout's own src)
        sys.path.insert(0, os.path.join(REPO, "src"))
    sys.exit(main())
