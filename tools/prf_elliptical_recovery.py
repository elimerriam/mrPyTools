#!/usr/bin/env python3
"""What the elliptical pRF model ('gaussian-elliptical') can and cannot recover: a simulation.

    python tools/prf_elliptical_recovery.py              the default design (below) on synthetic
                                                         bars sweeping in 8 directions
    python tools/prf_elliptical_recovery.py --stimulus bars4 --ratios 2 --noise 0,1
    python tools/prf_elliptical_recovery.py --session SESSION --group Concatenation --scan 1
                                (SESSION: a session's folder, e.g.
                                ~/dataLocal/CB_data/CBPatient4_scan2_retinotopy)
    python tools/prf_elliptical_recovery.py --merge a.json b.json      (pieces of one design: one
                                                         table and one JSON; no fits)

The validation Lerma-Usabiaga, Winawer & Wandell (2021, J Neurosci 41:2420) ran on the AFNI model
Silson et al. (2018) used, for mrPyTools' own rfType 'gaussian-elliptical' (docs/differences.md,
"the port's own rfType 'gaussian-elliptical'") and the user's stimuli. Synthetic voxels with
known pRFs, fitted exactly as Analysis > pRF Analysis (v2) fits a voxel, answer: (1) does a
circular pRF come back circular (they found aspect ratios of 2.5-3 for noise-free circular
ground truth with AFNI's fits)? (2) is an elliptical pRF recovered -- its aspect ratio
(sigmaRatio), orientation (theta), size and centre? (3) with noise, how far are the aspect
ratio's estimates inflated -- as a function of pRF size, noise level and optimizer? (4) with bars
in the cardinal directions only, each sweep sees only the RF's marginal along one axis, so the
RF's tilt (its covariance term) is invisible: theta and -theta -- and every ellipse with the same
two marginal variances, a one-parameter family of sigmaRatio and theta -- give the same time
course; --stimulus bars4 against bars8 shows what that does to the estimates.

Stimulus
  bars8 (default): synthetic bars like the user's bar runs (CBPatient4_scan2_retinotopy's
      240228_stim09-12: bars 3 deg wide moving in 8 directions -- in his order --, 16 positions
      per sweep, 7 blank frames at the start and after the second sweep, 143 frames, TR 1.5 s,
      0.15 deg pixels, single precision), on a square field of +-10.5 deg so that centres up to 8
      deg eccentricity lie inside every sweep (his bars sweep +-7.1 deg: positions -9 to 9 deg,
      1.2 deg apart, where his are 0.75 deg apart). A scan, not a concatenation: pRFFit converts
      the series to percent signal change (percentTSeries) and detrends the model.
  bars4: the same, with the four cardinal directions twice each (the same frames otherwise).
  --session PATH --scan N [--group G]: the stimulus of a scan of a real session as pRF builds it
      (analysis/prf/driver.py first_fit_concat_info, stimulus.py get_stim: the stimfiles' saved
      images, else drawn; the runs of a concatenation), with its frame period, junk frames and
      concatInfo -- a concatenation's detrending, hipass filters and projection, which pRFFit
      applies to the model and this tool to the noise. **Read only**: core/mlr.py
      ``mlr.read_only`` is set before anything is opened and again once mrSession.mat is read
      (open_session starts by resetting it), so that io/writeguard.py refuses any write into the
      session; saveStimImage and recomputeStimImage are off; nothing is saved (no analysis, no
      driver run, no stimfile); no voxel data are read -- only mrSession.mat and the scan's
      stimfiles.

Ground truth (per condition, --n voxels)
  size: the equal-area SD in deg, rfWidth*sqrt(sigmaRatio) (the rfHalfWidth overlay); ratio:
  sigmaRatio = major SD / minor SD (1: a circle); theta: the major axis' angle counter-clockwise
  from +x, uniform in [-90, 90) deg ('random'), the 8 orientations 22.5 deg apart ('grid') or a
  list (voxel k takes the (k mod n)-th); centre: eccentricity uniform in --ecc, polar angle
  uniform, drawn again until it lies inside the stimulus (its pixel stimulated in at least half
  as many frames as the most stimulated pixel); noise: none, or --noise levels = the noise SD
  over the model time course's SD, white or AR(1) (--ar). Voxel k's centre, orientation and noise
  come from the seed and k alone: the same voxels for every algorithm, size, ratio and noise level
  (paired comparisons), and the pieces of a design (--start, --n) are voxels of the whole.

Time courses
  The model's own: pRFFit with getModelResponse at the true parameters (pRF's HRF, the scan's or
  concatenation's filtering, the stimulus products in double). getModelResponse returns the model
  scaled to a series given (scaleAndOffset, its slope clipped at 0): given a probe series it
  returns slope*model + offset, the model's own shape, the probe's sign chosen so that the slope
  is positive. That shape (SD 1) times --amplitude (percent signal), plus the noise -- each run's
  filtered as pRFFit filters the model (applyConcatFiltering: the linear trend, a concatenation's
  hipass filter and projection, the mean) and scaled so that its SD is exactly the noise level
  times the signal's in the series pRFFit fits (the truth's r2 is then about 1/(1 + noise^2)).
  A scan gets the raw series 1000*(1 + pct/100), which pRFFit's percentTSeries turns back into
  that series; a concatenation the percent series itself (as concatTSeries made his).

Fits
  pRFFit through the driver's worker pool (analysis/prf/driver.py FitPool: --workers processes,
  default every core, BLAS pinned to one thread each; one worker fits in this process), with the
  analysis' settings: rfType 'gaussian-elliptical', pRFGUI's defaults (defaultConstraints on --
  the centre within the stimulus' extent for levenberg-marquardt and nelder-mead-bnd, sigmaRatio
  >= 1 and, since 2026-12-03, the minor SD at least one stimulus pixel; nelder-mead
  unconstrained --, the HRF's timelag 1, tau 0.6, exponent 6, applyFiltering,
  betaEachScan off), the full prefit (--quick-prefit: the quick one), the lean objective; the
  prefit, the shape grid and the canonical form as for any voxel of a pRF run.

Report (per stimulus, algorithm, size, ratio, noise level, AR coefficient): N; sigmaRatio's
median, its 95 % confidence interval (order statistics) and interquartile range, its largest
error and its median without the needles; for circular truth the fractions of fits with
sigmaRatio > 1.25, 1.5 and 2 (spurious ellipticity; 95 % Wilson intervals); for elliptical truth
the median's bias (median estimate - truth) and the orientation error modulo 180 deg (median
absolute error, with its interquartile range, and the same with theta's sign left free); the
equal-area size's relative error and the centre's error (medians); the fits' and the truth's
median r2; the "needles" (a fitted minor SD below one stimulus pixel) and the fits whose centre
left the stimulus. Then the detectability (per stimulus, algorithm, size, noise level and AR
coefficient, for the elliptical ratios of the run): how often an elliptical pRF's fit is told from
a circle by a cut on sigmaRatio that a circle's fit of the same condition exceeds with probability
at most 5 % -- an order statistic of the run's own circles (the largest of 19-38, the second
largest of 39-58, ...), each ellipse compared with the circles of the other voxels; the bound
holds whatever sigmaRatio's distribution (exchangeability: detection_cut) --, with the cut's own
false-positive rate's 95 % upper bound and 95 % Wilson intervals. The JSON keeps every voxel's
truth and estimate, the stimulus, the settings and the computer, the summary and the
detectability; --merge joins pieces.

Run it in the venv from the repository's folder. Results go to
validation/out/prf_elliptical_recovery_<host>_<time>.json (git-ignored) unless --out says where.
The default design (4 sizes x 4 ratios x 4 noise levels x 3 algorithms x 50 voxels: 9600 fits)
takes a few minutes on 20 cores: a fit of this model on bars8 took 0.06 s of one core in the
Claude sandbox noise-free with levenberg-marquardt, 0.2 s with noise, 0.3 s with nelder-mead;
on the user's 8-run concatenation 0.35 s and 1 s.
"""

from __future__ import annotations

import argparse
import datetime
import fractions
import inspect
import json
import math
import os
import platform
import socket
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLAS_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
RF_TYPE = "gaussian-elliptical"
ALGORITHMS = ("levenberg-marquardt", "nelder-mead", "nelder-mead-bnd")
SHORT = {"levenberg-marquardt": "LM", "nelder-mead": "NM", "nelder-mead-bnd": "NM-bnd"}
#: pRFGUI's defaults for the fit (fitTypeParams), with rfType 'gaussian-elliptical'
FIT_PARAMS = dict(rfType=RF_TYPE, betaEachScan=0, algorithm="levenberg-marquardt",
                  defaultConstraints=1, prefitOnly=0, quickPrefit=0, verbose=0,
                  yFlipStimulus=0, xFlipStimulus=0, timeShiftStimulus=0, timelag=1.0, tau=0.6,
                  exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2,
                  exponent2=6.0, saveStimImage=0, recomputeStimImage=0, applyFiltering=1,
                  stimImageDiffTolerance=5, dispFit=0.0)
BASELINE = 1000.0                   # a scan's raw series: BASELINE * (1 + percent / 100)

# the synthetic bars (module docstring): his bar runs' timing and bars on a larger field
TR = 1.5
FIELD = 10.5                        # deg: the square field's half width
PIXEL = 0.15                        # deg (his: 0.1499 x 0.1517)
BAR_WIDTH = 3.0                     # deg
POSITIONS = 16                      # per sweep
BLANK = 7                           # frames, at the start and where None stands below
#: the directions of motion (deg, counter-clockwise from +x) of the sweeps, in order; None: blank
SWEEPS = {"bars8": (135, 90, None, 180, 225, 0, 270, 45, 315),      # his runs' order
          "bars4": (180, 90, None, 0, 270, 180, 90, 0, 270)}
THETA_GRID = (-90.0, -67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5)
INSIDE_FRACTION = 0.5               # the centre's pixel: this fraction of the most stimulated's
THRESHOLDS = (1.25, 1.5, 2.0)       # spurious ellipticity: sigmaRatio above these
DETECT_PERCENT = 5                  # detectability: the false-positive rate its cuts allow, %
CHUNK = 4                           # voxels per task of the worker pool
PROBE_SEED = 20261203               # the probe series of getModelResponse (Truth.shape)


def _quiet(_msg):
    pass


# ----------------------------------------------------------------------------------------------
# the computer
# ----------------------------------------------------------------------------------------------
def machine_info() -> dict:
    import numpy as np
    info = {"host": socket.gethostname(), "platform": platform.platform(),
            "machine": platform.machine(), "python": sys.version.split()[0],
            "numpy": np.__version__, "cpu_count": os.cpu_count()}
    try:
        from mrpytools.core import cpus
        info["cpus"] = cpus.cpu_info().text
        info["usable_cpus"] = cpus.cpu_info().usable
    except Exception:  # noqa: BLE001  (an older checkout)
        pass
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        info["blas"] = "%s %s" % (blas.get("name", "?"), blas.get("version", ""))
    except Exception:  # noqa: BLE001  (older numpy)
        info["blas"] = "unknown"
    return info


def _usable_cpus() -> int:
    try:
        from mrpytools.core import cpus
        return max(1, int(cpus.cpu_info().usable))
    except Exception:  # noqa: BLE001
        return max(1, os.cpu_count() or 1)


# ----------------------------------------------------------------------------------------------
# the stimulus
# ----------------------------------------------------------------------------------------------
def single_concat_info(n_frames):
    """pRFFit's own concatInfo of a scan that is no concatenation (isConcat false, no filters)."""
    import numpy as np
    from mrpytools.io.matfile import MatStruct
    return MatStruct(isConcat=False, n=1.0, whichScan=np.ones((1, n_frames)),
                     whichVolume=np.arange(1, n_frames + 1.0).reshape(1, -1),
                     runTransition=np.array([[1.0, float(n_frames)]]), junkFrames=0.0,
                     totalJunkedFrames=0.0)


def synthetic_stimulus(kind):
    """(stim cell, concatInfo, frame period, junk frames, description) of 'bars8' / 'bars4'."""
    import numpy as np
    from mrpytools.io.matfile import MatStruct
    xs = np.linspace(-FIELD, FIELD, int(round(2 * FIELD / PIXEL)) + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")           # (x along axis 0, as pRF's images)
    blank = np.zeros(X.shape, bool)
    frames = [blank] * BLANK
    positions = np.linspace(-(FIELD - BAR_WIDTH / 2), FIELD - BAR_WIDTH / 2, POSITIONS)
    for direction in SWEEPS[kind]:
        if direction is None:
            frames += [blank] * BLANK
            continue
        c, s = math.cos(math.radians(direction)), math.sin(math.radians(direction))
        c, s = (0.0 if abs(c) < 1e-12 else c), (0.0 if abs(s) < 1e-12 else s)
        proj = X * c + Y * s                            # (position along the motion)
        frames += [np.abs(proj - p) <= BAR_WIDTH / 2 + 1e-9 for p in positions]
    frames.append(frames[-1])                           # (his frame 143 repeats frame 142)
    im = np.asfortranarray(np.stack(frames, axis=2).astype(np.float32))
    n = im.shape[2]
    t = (np.arange(n) * TR + 1 / 60).reshape(1, -1)
    desc = {"kind": kind, "label": kind, "frames": int(n), "runs": 1, "framePeriod": TR,
            "junkFrames": 0.0, "grid": [int(X.shape[0]), int(X.shape[1])],
            "field": [-FIELD, FIELD, -FIELD, FIELD], "pixel": PIXEL, "barWidth": BAR_WIDTH,
            "positionsPerSweep": POSITIONS, "barStep": float(positions[1] - positions[0]),
            "sweeps": [d for d in SWEEPS[kind]], "concatenation": False}
    return [MatStruct(x=X, y=Y, t=t, im=im)], single_concat_info(n), TR, 0.0, desc


def session_stimulus(path, scan, group, fit_params):
    """(stim cell, concatInfo, frame period, junk frames, description) of scan ``scan`` of group
    ``group`` of the session in ``path``, as pRF builds them -- the session opened read only
    (module docstring), closed again before the fits."""
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.io.matfile import MatStruct
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(os.path.join(path, "mrSession.mat")):
        raise SystemExit("(prf_elliptical_recovery) no mrSession.mat in %s" % path)
    mlr.read_only = True                # (before anything is opened ...)
    open_session(path)                  # (reads mrSession.mat; it resets the flag first, so:)
    mlr.read_only = True                # nothing is written into the session from now on
    try:
        v = new_view()
        g = view_get(v, "groupNum", group)
        if g is None:
            raise SystemExit("(prf_elliptical_recovery) the session has no group %r" % group)
        g = int(g)
        n_scans = int(view_get(v, "nScans", g) or 0)
        if not 1 <= scan <= n_scans:
            raise SystemExit("(prf_elliptical_recovery) group %s has scans 1-%i, not %i"
                             % (group, n_scans, scan))
        ci = D.first_fit_concat_info(v, scan, g)
        fp = MatStruct(**fit_params)
        fp.saveStimImage = 0
        fp.recomputeStimImage = 0
        fp.concatInfo = ci
        stim = S.get_stim(v, scan, fp, group_num=g)
        if stim is None:
            raise SystemExit("(prf_elliptical_recovery) no stimulus for %s scan %i (no stimfile?)"
                             % (group, scan))
        frame_period = float(view_get(v, "framePeriod", scan, g))
        junk = view_get(v, "junkFrames", scan, g)
        stimfile = view_get(v, "stimFileName", scan, g)
    finally:
        S.clear_stim_cache()
        close_session()                 # (nothing saved: the state is dropped)
    import numpy as np
    st0 = stim[0]
    X, Y = np.asarray(st0.x, float), np.asarray(st0.y, float)
    n_frames = [int(np.shape(st.im)[2]) if np.ndim(st.im) >= 3 else 1 for st in stim]
    desc = {"kind": "session", "label": "%s:%i" % (group, scan),
            "session": path, "group": group, "scan": int(scan), "frames": int(sum(n_frames)),
            "runs": len(stim), "framesPerRun": n_frames, "framePeriod": frame_period,
            "junkFrames": np.asarray(junk, float).ravel().tolist() if junk is not None else None,
            "grid": [int(X.shape[0]), int(X.shape[1])],
            "field": [float(X.min()), float(X.max()), float(Y.min()), float(Y.max())],
            "concatenation": "hipassfilter" in ci, "stimfile": str(stimfile)}
    return stim, ci, frame_period, junk, desc


class Field:
    """Where centres may go and what a pixel is: the first run's grid, each pixel's count of
    stimulated frames (every run on that grid), the stimulus' extent."""

    def __init__(self, stim):
        import numpy as np
        st0 = stim[0]
        self.X = np.asarray(st0.x, float)
        self.Y = np.asarray(st0.y, float)
        cover = np.zeros(self.X.shape)
        for st in stim:
            im = np.asarray(st.im)
            if im.shape[:2] == self.X.shape:
                cover += np.count_nonzero(im.reshape(im.shape[0], im.shape[1], -1) != 0, axis=2)
        self.cover = cover
        self.threshold = INSIDE_FRACTION * float(cover.max())
        d0 = math.hypot(self.X[1, 0] - self.X[0, 0], self.Y[1, 0] - self.Y[0, 0])
        d1 = math.hypot(self.X[0, 1] - self.X[0, 0], self.Y[0, 1] - self.Y[0, 0])
        self.pixel = float(min(d0, d1))
        self.extent = (float(self.X.min()), float(self.X.max()), float(self.Y.min()),
                       float(self.Y.max()))
        self.accepted = 0                   # centres drawn inside / outside the stimulus
        self.rejected = 0

    def inside(self, x, y) -> bool:
        import numpy as np
        d2 = (self.X - x) ** 2 + (self.Y - y) ** 2
        k = int(np.argmin(d2))
        ok = float(d2.ravel()[k]) <= self.pixel ** 2 and float(self.cover.ravel()[k]) >= \
            self.threshold
        if ok:
            self.accepted += 1
        else:
            self.rejected += 1
        return ok


# ----------------------------------------------------------------------------------------------
# ground truth and time courses
# ----------------------------------------------------------------------------------------------
def geometry(seed, k, ecc, theta, field):
    """Voxel k's centre (x, y), eccentricity and orientation (deg): from the seed and k alone."""
    import numpy as np
    rng = np.random.default_rng([int(seed), 1, int(k)])
    th = float(rng.uniform(-90.0, 90.0))
    if theta == "grid":
        th = THETA_GRID[k % len(THETA_GRID)]
    elif theta != "random":
        th = float(theta[k % len(theta)])
    for _ in range(10000):
        e = float(rng.uniform(ecc[0], ecc[1]))
        a = float(rng.uniform(0.0, 2 * math.pi))
        x, y = e * math.cos(a), e * math.sin(a)
        if field.inside(x, y):
            return x, y, e, th
    raise SystemExit("(prf_elliptical_recovery) no centre at eccentricities %g-%g deg lies inside "
                     "the stimulus" % tuple(ecc))


def truth_params(x, y, size, ratio, theta_deg):
    """[x y rfWidth sigmaRatio theta] of a pRF of equal-area SD ``size`` (canonical: theta in
    [-pi/2, pi/2); a circle's theta 0)."""
    s = size / math.sqrt(ratio)
    th = math.radians(theta_deg) if ratio != 1 else 0.0
    return [x, y, s, float(ratio), th]


def run_lengths(ci):
    import numpy as np
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    return [int(b - a + 1) for a, b in rt]


def unit_noise(seed, k, ar, ci):
    """Voxel k's noise: white, or AR(1) with coefficient ``ar`` (unit innovations, stationary),
    each run's filtered as pRFFit filters the model (applyConcatFiltering), the whole scaled to
    SD 1."""
    import numpy as np
    from mrpytools.analysis.prf import models as M
    lens = run_lengths(ci)
    e = np.random.default_rng([int(seed), 2, int(k)]).standard_normal(sum(lens))
    pieces = []
    start = 0
    c = math.sqrt(1 - ar * ar)
    for i, n in enumerate(lens, 1):
        z = e[start:start + n].copy()
        start += n
        if ar:
            for t in range(1, n):
                z[t] = ar * z[t - 1] + c * z[t]
        pieces.append(M.apply_concat_filtering(z, ci, i))
    v = np.concatenate(pieces)
    return v / v.std()


class Truth:
    """The model's own time course at true parameters: pRFFit's getModelResponse (module
    docstring), on a double-precision stimulus operator."""

    def __init__(self, op, ci, prefit, params_info, fit_params, frame_period, junk):
        import numpy as np
        self.op, self.ci, self.prefit, self.params_info = op, ci, prefit, params_info
        self.fit_params = fit_params
        self.frame_period = frame_period
        self.junk = junk
        self.n_junk = int(np.ravel(np.asarray(junk, float))[0]) if junk is not None and \
            np.size(junk) else 0
        self.concat = "hipassfilter" in ci
        self.n = sum(run_lengths(ci))
        rng = np.random.default_rng(PROBE_SEED)
        self.fluct = rng.standard_normal(self.n + self.n_junk)

    def series(self, pct):
        """What pRFFit is given for a percent-signal series ``pct``: a scan's raw series (pRFFit
        converts it back), a concatenation's as it is; junk frames in front (pRFFit drops them)."""
        import numpy as np
        if self.concat:
            out = np.asarray(pct, float)
            pad = 0.0
        else:
            out = BASELINE * (1 + np.asarray(pct, float) / 100)
            pad = BASELINE
        if self.n_junk:
            out = np.concatenate([np.full(self.n_junk, pad), out])
        return out

    def shape(self, P):
        """The model's time course at ``P`` with mean 0 and SD 1 (None: the model is constant or
        not finite there)."""
        import numpy as np
        from mrpytools.analysis.prf import fit as F
        for sign in (1.0, -1.0):
            probe = sign * self.fluct + (0.0 if self.concat else BASELINE)
            g = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=self.op, concatInfo=self.ci,
                         prefit=self.prefit, fitTypeParams=self.fit_params,
                         params=np.asarray(P, float).reshape(1, -1), getModelResponse=1,
                         tSeries=probe, framePeriod=self.frame_period, junkFrames=self.junk,
                         paramsInfo=self.params_info, double=True, lean=False, disp=_quiet,
                         warn=_quiet)
            mr = np.ravel(np.asarray(g.modelResponse, dtype=float))
            if mr.size != self.n or not np.all(np.isfinite(mr)):
                return None
            sd = float(mr.std())
            scale = 0.1 if not self.concat else 1.0          # (the probe's SD as pRFFit sees it)
            if sd > 1e-12 * scale:
                return (mr - mr.mean()) / sd
        return None


def make_voxels(args, field, truth, conditions):
    """Every voxel of the design: its truth, its series (as pRFFit gets them) and the truth's r2.
    Voxel k's model is computed once per (size, ratio), its noise once per AR coefficient."""
    import numpy as np
    voxels = []
    shapes = {}
    noises = {}
    for k in range(args.start, args.start + args.n):
        x, y, ecc, th = geometry(args.seed, k, args.ecc, args.theta, field)
        for (size, ratio, noise, ar) in conditions:
            key = (size, ratio)
            if (k, key) not in shapes:
                P = truth_params(x, y, size, ratio, th)
                shapes[(k, key)] = (P, truth.shape(P))
            P, m = shapes[(k, key)]
            if m is None:
                raise SystemExit("(prf_elliptical_recovery) the model of voxel %i (%s) is constant "
                                 "on this stimulus" % (k, P))
            if noise > 0:
                if (k, ar) not in noises:
                    noises[(k, ar)] = unit_noise(args.seed, k, ar, truth.ci)
                pct = args.amplitude * (m + noise * noises[(k, ar)])
            else:
                pct = args.amplitude * m
            with np.errstate(invalid="ignore", divide="ignore"):
                r2_true = float(np.corrcoef(m, pct)[0, 1] ** 2) if noise > 0 else 1.0
            voxels.append({"k": k, "size": size, "ratio": ratio, "noise": noise, "ar": ar,
                           "truth": P, "ecc": ecc, "r2True": r2_true,
                           "series": truth.series(pct)})
    return voxels


# ----------------------------------------------------------------------------------------------
# the fits
# ----------------------------------------------------------------------------------------------
def fit_type_params(algorithm, quick):
    return dict(FIT_PARAMS, algorithm=algorithm, quickPrefit=1 if quick else 0)


def first_calls(stim, ci, frame_period, junk, algorithms, quick, warn):
    """pRF's first pRFFit call per algorithm (the prefit, computed once and reused; the model's
    paramsInfo; the concatInfo the voxels' calls get) and the stimulus operators: {algorithm:
    (fit, operator, fitTypeParams)} and the double operator (None when no algorithm fits in
    double)."""
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    ops = {}
    out = {}
    prefit = None
    for alg in algorithms:
        ftp = fit_type_params(alg, quick)
        double = bool(F.fit_in_double(ftp))
        if double not in ops:
            ops[double] = M.prepare_stim(stim, double=double)
        first = F.pRFFit(None, 1, [], [], [], stim=ops[double], concatInfo=ci,
                         concatInfoIsOwn=True, fitTypeParams=ftp, returnPrefit=True,
                         framePeriod=frame_period, junkFrames=junk, prefit=prefit, disp=_quiet,
                         warn=warn)
        if first is None:
            raise SystemExit("(prf_elliptical_recovery) pRFFit's first call returned nothing")
        prefit = first.prefit
        out[alg] = (first, ops[double], ftp)
    return out, ops.get(True)


def fit_voxels(voxels, first, op, ftp, frame_period, junk, workers, warn):
    """pRFFit on every voxel through the driver's FitPool: per voxel None or (r2, params)."""
    import numpy as np
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import fit as F
    n = len(voxels)
    static = {"scan": 1, "groupName": "simulation", "stim": op,
              "concatInfo": first.concatInfo, "prefit": first.prefit, "fitTypeParams": ftp,
              "n": n, "framePeriod": frame_period, "junkFrames": junk,
              "paramsInfo": first.paramsInfo, "matlab": False, "model": None,
              "literalPower": False, "double": bool(F.fit_in_double(ftp)),
              "lean": bool(getattr(F, "LEAN_OBJECTIVE", True))}
    coords = np.arange(1, n + 1, dtype=float)
    tasks = []
    for c in range(0, n, CHUNK):
        sel = slice(c, min(c + CHUNK, n))
        tasks.append((np.arange(c, sel.stop), coords[sel], coords[sel], coords[sel],
                      np.stack([voxels[i]["series"] for i in range(c, sel.stop)])))
    kw = {}
    if "blas_threads" in inspect.signature(D.FitPool).parameters:
        kw["blas_threads"] = 1
    pool = D.FitPool(static, min(workers, max(1, len(tasks))), len(tasks), **kw)
    try:
        results = pool.run(tasks, cancelled=lambda: False)
    except BaseException:
        pool.close(terminate=True)
        raise
    pool.close()
    out = [None] * n
    for task, (res, msgs) in zip(tasks, results):
        for kind, m in msgs:
            if kind == "warn":
                warn(m)
        for i, one in zip(task[0], res):
            if one is not None:
                out[int(i)] = (float(one[0]), [float(p) for p in np.ravel(one[4])])
    return out


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def wrap180(d):
    """An angle difference in degrees modulo 180, in [-90, 90)."""
    return (d + 90.0) % 180.0 - 90.0


def median_ci(values, conf=0.95):
    """A distribution-free confidence interval of the median: order statistics x(l)..x(n-l+1)
    with the largest l for which P(Binomial(n, 1/2) <= l-1) <= (1-conf)/2 (the full range, with
    less coverage, when n is too small for any)."""
    v = sorted(values)
    n = len(v)
    if n == 0:
        return (float("nan"), float("nan"))
    alpha = (1 - conf) / 2
    cdf, l = 0.0, 0
    for j in range(n + 1):
        cdf += math.comb(n, j) / 2 ** n
        if cdf > alpha:
            break
        l = j + 1
    if l == 0:
        return (v[0], v[-1])
    return (v[l - 1], v[n - l])


def wilson(k, n, z=1.959963984540054):
    """The Wilson 95 % interval of a fraction k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _q(values, q):
    import numpy as np
    return float(np.percentile(values, q)) if len(values) else float("nan")


def _med(values):
    import numpy as np
    return float(np.median(values)) if len(values) else float("nan")


CONDITION_KEYS = ("stimulus", "algorithm", "size", "ratio", "noise", "ar")


def summarize(records, stimuli):
    """Per condition (CONDITION_KEYS) the report's numbers (module docstring)."""
    import numpy as np
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in CONDITION_KEYS), []).append(r)
    out = []
    for key in sorted(groups, key=lambda t: (str(t[0]), ALGORITHMS.index(t[1])
                                              if t[1] in ALGORITHMS else 9, t[3], t[2], t[4],
                                              t[5])):
        rs = groups[key]
        st = stimuli.get(key[0], {})
        pixel = float(st.get("pixel", float("nan")))
        x0, x1, y0, y1 = st.get("field", [-np.inf, np.inf, -np.inf, np.inf])
        size, ratio = key[2], key[3]
        ok = [r for r in rs if r["fit"] is not None and np.all(np.isfinite(r["fit"]))]
        R = [r["fit"][3] for r in ok]
        s = dict(zip(CONDITION_KEYS, key))
        s.update(n=len(rs), nFit=len(ok))
        lo, hi = median_ci(R)
        s.update(ratioMedian=_med(R), ratioCI=[lo, hi], ratioIQR=[_q(R, 25), _q(R, 75)],
                 ratioMaxAbsErr=max((abs(v - ratio) for v in R), default=float("nan")),
                 ratioMedianNoNeedles=_med([r["fit"][3] for r in ok if r["fit"][2] >= pixel]))
        if ratio == 1:
            for t in THRESHOLDS:
                k = sum(1 for v in R if v > t)
                s["above%g" % t] = {"k": k, "fraction": k / len(R) if R else float("nan"),
                                    "ci": list(wilson(k, len(R)))}
        else:
            s.update(ratioBias=s["ratioMedian"] - ratio, ratioBiasCI=[lo - ratio, hi - ratio],
                     ratioRelMedian=_med([v / ratio for v in R]))
            th_err, th_free, undefined = [], [], 0
            for r in ok:
                if r["fit"][3] == 1:            # (a circle: no orientation)
                    undefined += 1
                    continue
                t_hat, t_true = math.degrees(r["fit"][4]), math.degrees(r["truth"][4])
                th_err.append(abs(wrap180(t_hat - t_true)))
                th_free.append(min(abs(wrap180(t_hat - t_true)), abs(wrap180(t_hat + t_true))))
            s.update(thetaErrMedian=_med(th_err), thetaErrIQR=[_q(th_err, 25), _q(th_err, 75)],
                     thetaErrCI=list(median_ci(th_err)), thetaErrSignFreeMedian=_med(th_free),
                     thetaUndefined=undefined)
        size_err = [r["fit"][2] * math.sqrt(abs(r["fit"][3])) / size - 1 for r in ok]
        centre = [math.hypot(r["fit"][0] - r["truth"][0], r["fit"][1] - r["truth"][1])
                  for r in ok]
        s.update(sizeErrMedian=_med(size_err), sizeErrIQR=[_q(size_err, 25), _q(size_err, 75)],
                 centreErrMedian=_med(centre), centreErrIQR=[_q(centre, 25), _q(centre, 75)],
                 r2Median=_med([r["r2"] for r in ok]),
                 r2TrueMedian=_med([r["r2True"] for r in rs]),
                 needles=sum(1 for r in ok if r["fit"][2] < pixel),
                 offStimulus=sum(1 for r in ok if not (x0 <= r["fit"][0] <= x1
                                                        and y0 <= r["fit"][1] <= y1)))
        out.append(s)
    return out


# ----------------------------------------------------------------------------------------------
# detectability: can an elliptical pRF be told from a circle?
# ----------------------------------------------------------------------------------------------
def detection_cut(values, percent=DETECT_PERCENT):
    """A cut on sigmaRatio that a circle's fit exceeds with probability at most ``percent`` %,
    from the sigmaRatios ``values`` of m circles' fits of one condition: ``(cut, k, r)`` -- the
    k-th smallest value, k = m + 1 - r, r = floor(percent * (m + 1) / 100), a fit counting as
    elliptical when its sigmaRatio is strictly above it --, or None when r is 0 (fewer than 19
    values for 5 %: even their largest would leave a circle 1/(m + 1)).

    The guarantee is exact and needs no assumption about sigmaRatio's distribution -- needles'
    heavy tail, the 1s of noise-free circles to rounding, ties --, only exchangeability: let C_0
    be the fitted sigmaRatio of a new circle drawn from the same design as the m circles (the
    same stimulus, algorithm, size and noise level; its centre, orientation and noise drawn
    independently: what the tool does for each voxel k) and fitted the same way, so that C_0,
    C_1, ..., C_m are exchangeable. In any realization of these m + 1 values at most m + 1 - k =
    r of them have k or more of the other m strictly below them (none of the k smallest can: the
    j-th smallest has at most j - 1 values below it), and by exchangeability C_0 is equally
    likely to be any of the m + 1; so P(C_0 > the k-th smallest of C_1..C_m) <= r / (m + 1) <=
    percent / 100, with equality when there are no ties. (The circles' own 95th percentile,
    np.percentile(values, 95), is anti-conservative: a new circle exceeds it with probability up
    to 2/21 = 9.5 % for m = 20, 3/31 = 9.7 % for 30, 4/51 = 7.8 % for 50 -- 8.7, 7.5 and 6.5 %
    for lognormal values.)"""
    v = sorted(float(x) for x in values)
    m = len(v)
    r = math.floor(fractions.Fraction(m + 1) * fractions.Fraction(str(percent)) / 100)
    if r < 1:
        return None
    k = m + 1 - r
    return v[k - 1], k, r


def cut_fpr_upper(m, k, conf=0.95):
    """How large the false-positive rate of the one cut drawn -- P(a new circle > the cut), given
    the m circles -- can be: the ``conf`` upper confidence bound u with P(rate > u) <= 1 - conf.
    The rate is 1 - F(X_(k)), F the circles' distribution function, and F(X_(k)) >= U_(k), the
    k-th smallest of m uniforms (equal for a continuous F; a point mass only lowers the rate):
    P(1 - U_(k) > u) = P(at least k of m uniforms below 1 - u) = P(Binomial(m, u) <= m - k),
    solved for u by bisection. NaN without a cut."""
    if k is None or not 1 <= k <= m:
        return float("nan")

    def tail(u):                        # P(Binomial(m, u) <= m - k)
        if u <= 0.0:
            return 1.0
        if u >= 1.0:
            return 1.0 if k == 0 else 0.0
        lu, l1 = math.log(u), math.log1p(-u)
        return sum(math.exp(math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
                            + i * lu + (m - i) * l1) for i in range(0, m - k + 1))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if tail(mid) > 1.0 - conf:
            lo = mid
        else:
            hi = mid
    return hi


DETECT_KEYS = ("stimulus", "algorithm", "size", "noise", "ar")


def _fit_ok(r):
    import numpy as np
    return r["fit"] is not None and bool(np.all(np.isfinite(r["fit"])))


def detectability(records, stimuli, percent=DETECT_PERCENT):
    """Per stimulus, algorithm, size, noise level and AR coefficient (DETECT_KEYS) with circles
    and ellipses in the records: how often an elliptical truth's fit is called elliptical by the
    circles' cut (detection_cut). Each elliptical voxel k is compared with the cut of the circles
    of the OTHER voxels of its condition -- its own voxel's circle shares its centre and noise,
    the others are independent of it, so that every comparison is one of an ellipse with circles
    independent of it, which detection_cut's bound is about. Circles whose fit failed are left
    out (the bound then holds for a circle whose fit succeeds); an ellipse whose fit failed is
    not called. ``called``: per ratio {"k", "n", "fraction", "ci" (Wilson)}; ``cut``: the (lower)
    median of the cuts used, ``cutNeedle`` whether it is a needle's sigmaRatio (a circle's fit
    with a minor SD below one pixel), ``fprBound`` the largest bound r / (m + 1) used and
    ``fprUpper95`` the largest :func:`cut_fpr_upper`; None where no cut exists."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in DETECT_KEYS), []).append(r)
    out = []
    for key in sorted(groups, key=lambda t: (str(t[0]), ALGORITHMS.index(t[1])
                                              if t[1] in ALGORITHMS else 9, t[4], t[2], t[3])):
        rs = groups[key]
        ratios = sorted({r["ratio"] for r in rs if r["ratio"] != 1})
        circles = {r["k"]: r for r in rs if r["ratio"] == 1 and _fit_ok(r)}
        n_circles = sum(1 for r in rs if r["ratio"] == 1)
        if not ratios or not n_circles:
            continue
        pixel = float(stimuli.get(key[0], {}).get("pixel", float("nan")))
        cut_of = {}                         # voxel k -> (cut, k-th, r, m, needle) or None
        called = {}
        for ratio in ratios:
            hits = n = 0
            for e in (r for r in rs if r["ratio"] == ratio):
                if e["k"] not in cut_of:
                    others = [(c["fit"][3], c["fit"][2] < pixel) for kk, c in circles.items()
                              if kk != e["k"]]
                    c = detection_cut([v for v, _ in others], percent)
                    if c is None:
                        cut_of[e["k"]] = None
                    else:
                        needle = any(nd for v, nd in others if v == c[0])
                        cut_of[e["k"]] = (c[0], c[1], c[2], len(others), needle)
                c = cut_of[e["k"]]
                if c is None:
                    continue
                n += 1
                if _fit_ok(e) and e["fit"][3] > c[0]:
                    hits += 1
            called[ratio] = {"k": hits, "n": n, "fraction": hits / n if n else float("nan"),
                             "ci": list(wilson(hits, n))}
        used = [c for c in cut_of.values() if c is not None]
        s = dict(zip(DETECT_KEYS, key))
        s.update(nCircles=n_circles, nCirclesFitted=len(circles), called=called)
        if used:
            mid = sorted(used, key=lambda c: c[0])[(len(used) - 1) // 2]   # (the lower median)
            s.update(cut=mid[0], cutNeedle=bool(mid[4]),
                     fprBound=max(c[2] / (c[3] + 1) for c in used),
                     fprUpper95=max(cut_fpr_upper(m, k) for m, k in {(c[3], c[1]) for c in used}),
                     circlesPerCut=sorted({c[3] for c in used}))
        else:
            s.update(cut=None, cutNeedle=False, fprBound=None, fprUpper95=None,
                     circlesPerCut=[])
        out.append(s)
    return out


# ----------------------------------------------------------------------------------------------
# the tables
# ----------------------------------------------------------------------------------------------
def _g(v):
    """A number in at most 5 characters: 1.37, 12.4, 183 (nan as -)."""
    if v != v:
        return "-"
    a = abs(v)
    return "%.2f" % v if a < 9.995 else "%.1f" % v if a < 99.95 else "%.0f" % v


def _pct(f):
    return "-" if f != f else "%.0f" % (100 * f)


def _frac(d):
    return "%3s (%s-%s)" % (_pct(d["fraction"]), _pct(d["ci"][0]), _pct(d["ci"][1]))


def _ratio_cell(s):
    return "%s (%s-%s) %s-%s" % (_g(s["ratioMedian"]), _g(s["ratioCI"][0]), _g(s["ratioCI"][1]),
                                 _g(s["ratioIQR"][0]), _g(s["ratioIQR"][1]))


def _max_err(s):
    v = s.get("ratioMaxAbsErr", float("nan"))
    e = "-" if v != v else ("%.0e" % v if v < 0.01 else _g(v))
    return "%7s %6s" % (e, _g(s.get("ratioMedianNoNeedles", float("nan"))))


def _common_cells(s):
    return ("%+6.1f%% %5.2f" % (100 * s["sizeErrMedian"], s["centreErrMedian"]),
            "%4.2f / %4.2f" % (s["r2Median"], s["r2TrueMedian"]),
            "%i/%i%s" % (s["needles"], s["offStimulus"], _failed(s)))


def print_tables(summary, stimuli, out=print, detect=None):
    circles = [s for s in summary if s["ratio"] == 1]
    ellipses = [s for s in summary if s["ratio"] != 1]
    pix = sorted({stimuli[s["stimulus"]].get("pixel") for s in summary
                  if s["stimulus"] in stimuli and stimuli[s["stimulus"]].get("pixel")})
    head = "%-16s %-6s %4s" % ("stimulus", "alg", "size")
    if circles:
        out("\nCircular truth (sigmaRatio 1): spurious ellipticity")
        out("%s %7s %4s | %-31s %14s | %-11s %-11s %-11s | %13s | %-11s | %s" % (
            head, "noise", "N", "sigmaRatio median (95% CI) IQR", "max|dR| w/o n.", "% > 1.25",
            "% > 1.5", "% > 2", "size   centre", "r2 fit/true", "needles/off"))
        for s in circles:
            size_centre, r2, rest = _common_cells(s)
            out("%-16s %-6s %4g %7s %4i | %-31s %14s | %-11s %-11s %-11s | %13s | %-11s | %s" % (
                s["stimulus"][:16], SHORT.get(s["algorithm"], s["algorithm"]), s["size"],
                _noise_text(s), s["n"], _ratio_cell(s), _max_err(s), _frac(s["above1.25"]),
                _frac(s["above1.5"]), _frac(s["above2"]), size_centre, r2, rest))
    if ellipses:
        out("\nElliptical truth: sigmaRatio's bias, orientation error (deg, modulo 180)")
        out("%s %4s %7s %4s | %-31s %14s | %-19s | %-22s | %13s | %-11s | %s" % (
            head, "R", "noise", "N", "sigmaRatio median (95% CI) IQR", "max|dR| w/o n.",
            "bias (95% CI)", "theta err med IQR (+-)", "size   centre", "r2 fit/true",
            "needles/off"))
        for s in ellipses:
            size_centre, r2, rest = _common_cells(s)
            bias = "%s (%s %s)" % (_g(s["ratioBias"]), _g(s["ratioBiasCI"][0]),
                                   _g(s["ratioBiasCI"][1]))
            theta = "%s %s-%s (%s)" % (_g(s["thetaErrMedian"]), _g(s["thetaErrIQR"][0]),
                                       _g(s["thetaErrIQR"][1]), _g(s["thetaErrSignFreeMedian"]))
            out("%-16s %-6s %4g %4g %7s %4i | %-31s %14s | %-19s | %-22s | %13s | %-11s | %s" % (
                s["stimulus"][:16], SHORT.get(s["algorithm"], s["algorithm"]), s["size"],
                s["ratio"], _noise_text(s), s["n"], _ratio_cell(s), _max_err(s), bias, theta,
                size_centre, r2, rest))
    out("\nN: voxels per condition (the same voxels -- centres, orientations, noise -- for every "
        "algorithm, size, ratio and noise level). 95%% CI: of the median by order statistics, of "
        "a fraction by Wilson. max|dR|: the largest |sigmaRatio error|; w/o n.: sigmaRatio's "
        "median without the needles. noise: noise SD / signal "
        "SD in the series pRFFit fits (r2 of the truth about 1/(1+noise^2)). size: the "
        "equal-area SD's median relative error; centre: median error (deg). theta err: median "
        "absolute error and IQR; (+-): with theta's sign left free. needles: fitted minor SD "
        "below one pixel (%s deg); off: fitted centre outside the stimulus."
        % ", ".join("%.4g" % p for p in pix))
    if detect:
        print_detectability(detect, out)


def print_detectability(detect, out=print):
    """The table of :func:`detectability`'s rows."""
    ratios = sorted({r for d in detect for r in d["called"]})
    heads = ["R %g: %% called (95%% CI)" % r for r in ratios]
    out("\nDetectability: elliptical truth called elliptical by a cut on sigmaRatio that circles "
        "of the same condition exceed with probability <= %g %%" % DETECT_PERCENT)
    out("%-16s %-6s %4s %7s | %7s %7s %6s %7s | %s" % (
        "stimulus", "alg", "size", "noise", "circles", "cut", "FPR <=", "95% up",
        " | ".join(heads)))
    for d in detect:
        cells = []
        for r, h in zip(ratios, heads):
            c = d["called"].get(r)
            cells.append("%-*s" % (len(h), _frac(c) if c and c["n"] else "-"))
        if d["cut"] is None:
            cut, bound, up = "-", "-", "-"
        else:
            cut = _g(d["cut"]) + ("*" if d["cutNeedle"] else "")
            bound = "%.1f%%" % (100 * d["fprBound"])
            up = "%.0f%%" % (100 * d["fprUpper95"])
        n = "%i" % d["nCircles"] + ("" if d["nCirclesFitted"] == d["nCircles"]
                                    else "/%i" % d["nCirclesFitted"])
        out("%-16s %-6s %4g %7s | %7s %7s %6s %7s | %s" % (
            d["stimulus"][:16], SHORT.get(d["algorithm"], d["algorithm"]), d["size"],
            _noise_text(d), n, cut, bound, up, " | ".join(cells)))
    out("\nDetectability: each elliptical voxel's fitted sigmaRatio against a cut from the "
        "circles of the OTHER voxels of its condition (stimulus, algorithm, size, noise; its "
        "own voxel's circle shares its centre and noise): the k-th smallest of their m "
        "sigmaRatios, k = m + 1 - floor(%g %% of m + 1) -- the largest for m = %i-%i, the "
        "second largest for %i-%i, ... --, which a new circle of the condition exceeds with "
        "probability <= floor(%g %% of m + 1)/(m + 1) <= %g %% whatever sigmaRatio's "
        "distribution (exchangeability: detection_cut's docstring). FPR <=: that bound; 95%% up: "
        "the false-positive rate of the one cut drawn varies from draw to draw and is below "
        "this with 95 %% probability (the fewer circles, the larger). cut: the median cut; *: "
        "a needle's sigmaRatio -- the circles' own needles reach the %g %% level, and an "
        "ellipse is called there only by ending in a larger needle. called: the ellipses above "
        "their cut (95 %% Wilson interval, the circles taken as given; a failed fit is not "
        "called). circles: N (/ fitted, if fits failed). -: no cut (fewer than %i other "
        "circles) or no ellipse of that ratio." % (
            DETECT_PERCENT, _min_circles(1), _min_circles(2) - 1, _min_circles(2),
            _min_circles(3) - 1, DETECT_PERCENT, DETECT_PERCENT, DETECT_PERCENT,
            _min_circles(1)))


def _min_circles(r):
    """The fewest circles m for which detection_cut leaves r of them above its cut."""
    return math.ceil(fractions.Fraction(100 * r) / fractions.Fraction(str(DETECT_PERCENT))) - 1


def _noise_text(s):
    if s["noise"] == 0:
        return "0"
    return "%g" % s["noise"] + ("r%g" % s["ar"] if s["ar"] else "")


def _failed(s):
    return "" if s["nFit"] == s["n"] else "  (%i fits failed)" % (s["n"] - s["nFit"])


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def _floats(text, name):
    try:
        vals = [float(v) for v in str(text).split(",") if v.strip()]
    except ValueError:
        raise SystemExit("--%s: a comma-separated list of numbers, not %r" % (name, text))
    if not vals:
        raise SystemExit("--%s: no values" % name)
    return vals


def _check(args):
    args.sizes = _floats(args.sizes, "sizes")
    args.ratios = _floats(args.ratios, "ratios")
    args.noise = _floats(args.noise, "noise")
    args.ecc = _floats(args.ecc, "ecc")
    args.algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    if args.theta not in ("random", "grid"):
        args.theta = _floats(args.theta, "theta")
    if any(v <= 0 for v in args.sizes):
        raise SystemExit("--sizes: positive (deg)")
    if any(v < 1 for v in args.ratios):
        raise SystemExit("--ratios: sigmaRatio >= 1 (1: a circle)")
    if any(v < 0 for v in args.noise):
        raise SystemExit("--noise: >= 0")
    if not -1 < args.ar < 1:
        raise SystemExit("--ar: an AR(1) coefficient in (-1, 1)")
    if len(args.ecc) != 2 or not 0 <= args.ecc[0] < args.ecc[1]:
        raise SystemExit("--ecc: MIN,MAX with 0 <= MIN < MAX (deg)")
    bad = [a for a in args.algorithms if a not in ALGORITHMS]
    if bad or not args.algorithms:
        raise SystemExit("--algorithms: some of %s, not %s" % (",".join(ALGORITHMS), bad))
    if args.n < 1 or args.start < 0:
        raise SystemExit("--n >= 1, --start >= 0")
    if args.session is not None and args.scan is None:
        raise SystemExit("--session needs --scan (and --group, default Raw)")
    if args.session is None and (args.scan is not None or args.group is not None):
        raise SystemExit("--scan and --group go with --session")
    if args.workers is not None and args.workers < 1:
        raise SystemExit("--workers >= 1")


def _default_out(prefix, host):
    return os.path.join(REPO, "validation", "out", "%s_%s_%s.json" % (
        prefix, "".join(c if c.isalnum() else "-" for c in host).strip("-"),
        datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))


def run(args) -> int:
    t_start = time.time()
    info = machine_info()
    workers = args.workers or _usable_cpus()
    warnings = {}

    def warn(msg):
        warnings[msg] = warnings.get(msg, 0) + 1

    if args.session is not None:
        group = args.group or "Raw"
        stim, ci, frame_period, junk, desc = session_stimulus(
            args.session, args.scan, group, fit_type_params(args.algorithms[0], args.quick_prefit))
    else:
        stim, ci, frame_period, junk, desc = synthetic_stimulus(args.stimulus)
    field = Field(stim)
    desc.update(pixel=field.pixel, field=list(field.extent),
                insideThreshold=field.threshold, insideFraction=INSIDE_FRACTION)
    label = desc["label"]
    conditions = [(s, r, L, args.ar if L > 0 else 0.0) for s in args.sizes for r in args.ratios
                  for L in args.noise]
    conditions = list(dict.fromkeys(conditions))
    n_vox = len(conditions) * args.n
    print("pRF (v2) 'gaussian-elliptical' recovery on %s (%s): stimulus %s -- %i frames in %i "
          "run(s), TR %g s, pixel %.4g deg, field x %.1f..%.1f y %.1f..%.1f deg" % (
              info["host"], info.get("cpus", "%s CPUs" % info["cpu_count"]), label,
              desc["frames"], desc["runs"], frame_period, field.pixel, *field.extent))
    print("  %i conditions x %i voxels (k %i-%i) = %i voxels, fitted with %s on %i worker(s); "
          "%s prefit" % (len(conditions), args.n, args.start, args.start + args.n - 1, n_vox,
                         ", ".join(args.algorithms), workers,
                         "quick" if args.quick_prefit else "full"), flush=True)

    t0 = time.time()
    firsts, op_double = first_calls(stim, ci, frame_period, junk, args.algorithms,
                                    args.quick_prefit, warn)
    first0, _op, ftp0 = firsts[args.algorithms[0]]
    if op_double is None:
        from mrpytools.analysis.prf import models as M
        op_truth = M.prepare_stim(stim, double=True)
    else:
        op_truth = op_double
    truth = Truth(op_truth, first0.concatInfo, first0.prefit, first0.paramsInfo, ftp0,
                  frame_period, junk)
    voxels = make_voxels(args, field, truth, conditions)
    del truth, op_truth                     # (a double copy of the frames, unless a fit needs it)
    t_prep = time.time() - t0
    print("  prefit and %i time courses: %.1f s (centres: %i drawn outside the stimulus and "
          "drawn again, %i inside)" % (n_vox, t_prep, field.rejected, field.accepted), flush=True)

    records = []
    timings = []
    for alg in args.algorithms:
        first, op, ftp = firsts[alg]
        t0 = time.time()
        res = fit_voxels(voxels, first, op, ftp, frame_period, junk, workers, warn)
        dt = time.time() - t0
        timings.append({"algorithm": alg, "voxels": n_vox, "seconds": dt, "workers": workers})
        print("  %-19s %i voxels in %.1f s (%.0f ms per voxel)" % (alg, n_vox, dt,
                                                                     1e3 * dt / n_vox),
              flush=True)
        for v, one in zip(voxels, res):
            records.append({"stimulus": label, "algorithm": alg, "size": v["size"],
                            "ratio": v["ratio"], "noise": v["noise"], "ar": v["ar"], "k": v["k"],
                            "ecc": v["ecc"], "truth": v["truth"],
                            "fit": None if one is None else one[1],
                            "r2": None if one is None else one[0], "r2True": v["r2True"]})
    stimuli = {label: desc}
    summary = summarize(records, stimuli)
    detect = detectability(records, stimuli)
    print_tables(summary, stimuli, detect=detect)
    for msg, count in warnings.items():
        print("  (said %i times) %s" % (count, msg))
    settings = {"stimulus": label, "seed": args.seed, "quickPrefit": bool(args.quick_prefit),
                "amplitude": args.amplitude, "ecc": args.ecc, "theta": args.theta,
                "fitTypeParams": {k: v for k, v in ftp0.items() if k != "algorithm"}}
    doc = {"tool": "prf_elliptical_recovery", "version": 1, "machine": info,
           "argv": sys.argv[1:] if args.argv is None else args.argv,
           "design": {"sizes": args.sizes, "ratios": args.ratios, "noise": args.noise,
                      "ar": args.ar, "algorithms": args.algorithms, "n": args.n,
                      "start": args.start, "workers": workers},
           "settings": {label: settings}, "stimuli": stimuli, "timings": timings,
           "centres": {"inside": field.accepted, "outsideDrawnAgain": field.rejected},
           "seconds": time.time() - t_start, "warnings": warnings, "summary": summary,
           "detectability": detect, "voxels": records}
    _save(doc, args.out or _default_out("prf_elliptical_recovery", info["host"]))
    return 0


def _save(doc, path):
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f, indent=None, separators=(",", ":"), allow_nan=True)
    print("\nSaved %s" % path)


def merge(args) -> int:
    """Join the JSONs of pieces of a design: their voxels (one record per stimulus, algorithm,
    condition and voxel k: a repeated one must be identical), one summary and table."""
    docs = []
    for p in args.merge:
        with open(os.path.expanduser(p)) as f:
            docs.append((p, json.load(f)))
    stimuli, settings, seen = {}, {}, {}
    records, pieces = [], []
    for p, d in docs:
        if d.get("tool") != "prf_elliptical_recovery":
            raise SystemExit("%s: not a prf_elliptical_recovery result" % p)
        for label, st in d["stimuli"].items():
            if label in stimuli and stimuli[label] != st:
                raise SystemExit("%s: stimulus %s differs from an earlier piece's" % (p, label))
            stimuli[label] = st
        for label, se in d["settings"].items():
            if label in settings and settings[label] != se:
                raise SystemExit("%s: the settings of %s (seed, prefit, amplitude, "
                                 "eccentricities, theta, fit parameters) differ from an earlier "
                                 "piece's: %s against %s" % (p, label, se, settings[label]))
            settings[label] = se
        for r in d["voxels"]:
            key = tuple(r[k] for k in CONDITION_KEYS) + (r["k"],)
            if key in seen:
                if seen[key] != r:
                    raise SystemExit("%s: voxel %s appears twice with different values" % (p, key))
                continue
            seen[key] = r
            records.append(r)
        pieces.append({"file": os.path.abspath(p), "argv": d.get("argv"),
                       "design": d.get("design"), "timings": d.get("timings"),
                       "centres": d.get("centres"), "seconds": d.get("seconds"),
                       "machine": d.get("machine")})
    summary = summarize(records, stimuli)
    detect = detectability(records, stimuli)
    print("Merged %i pieces: %i voxel fits" % (len(docs), len(records)))
    print_tables(summary, stimuli, detect=detect)
    info = docs[0][1].get("machine", {}) if docs else {}
    doc = {"tool": "prf_elliptical_recovery", "version": 1, "merged": pieces, "machine": info,
           "argv": sys.argv[1:] if args.argv is None else args.argv, "settings": settings,
           "stimuli": stimuli, "summary": summary, "detectability": detect, "voxels": records}
    _save(doc, args.out or _default_out("prf_elliptical_recovery_merged",
                                        info.get("host", socket.gethostname())))
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring (tools/"
                                        "prf_elliptical_recovery.py) for what is simulated "
                                        "and how.")
    ap.add_argument("--stimulus", choices=("bars8", "bars4"), default="bars8",
                    help="synthetic bars in 8 directions (default) or the 4 cardinal ones")
    ap.add_argument("--session", default=None,
                    help="a session folder: its scan's stimulus instead (read only)")
    ap.add_argument("--scan", type=int, default=None, help="the scan of --session")
    ap.add_argument("--group", default=None, help="the group of --session (default Raw)")
    ap.add_argument("--sizes", default="0.5,1,2,4",
                    help="equal-area pRF SDs, deg: rfWidth*sqrt(sigmaRatio) (default 0.5,1,2,4)")
    ap.add_argument("--ratios", default="1,1.5,2,3",
                    help="sigmaRatio = major / minor SD (default 1,1.5,2,3)")
    ap.add_argument("--theta", default="random",
                    help="orientations: random (default), grid (8, 22.5 deg apart) or a list "
                         "of degrees")
    ap.add_argument("--ecc", default="2,8",
                    help="centres' eccentricities MIN,MAX deg (default 2,8)")
    ap.add_argument("--noise", default="0,0.5,1,2",
                    help="noise SD / model SD; 0 = noise-free (default 0,0.5,1,2)")
    ap.add_argument("--ar", type=float, default=0.0,
                    help="AR(1) coefficient of the noise (default 0: white)")
    ap.add_argument("--algorithms", default=",".join(ALGORITHMS),
                    help="comma-separated (default all three)")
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
                    help="the JSON file (default validation/out/prf_elliptical_recovery_...json)")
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
    for _name in BLAS_VARS:
        os.environ.setdefault(_name, "1")
    try:
        import mrpytools  # noqa: F401
    except ImportError:                 # (not installed: the checkout's own src)
        sys.path.insert(0, os.path.join(REPO, "src"))
    sys.exit(main())
