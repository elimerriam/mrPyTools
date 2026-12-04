#!/usr/bin/env python3
"""Can the user's stimulus tell 'gaussian-css' from 'divNorm-neural' by cross-validation? The
model-recovery simulation of notes/08 (section 5), on synthetic voxels made from fits to his own
V1 voxels, with his stimulus and his noise.

    python tools/prf_model_comparison_sim.py --truths TRUTHS.json
                                     100 synthetic voxels per truth model, every core, the
                                     quick prefit (the session from the truths' settings)
    python tools/prf_model_comparison_sim.py --truths TRUTHS.json --full-prefit
    python tools/prf_model_comparison_sim.py --truths TRUTHS.json --workers 3 --start 0 \\
        --count 30 --out piece1.json       a piece: synthetic voxels 0-29 of the design
    python tools/prf_model_comparison_sim.py --merge piece1.json piece2.json ... --out sim.json
                                     pieces of one design: one JSON, one report (no fits)

TRUTHS.json is tools/prf_v1_truths.py's output for his session with fits of every truth model
(default 'gaussian', 'gaussian-css' and 'divNorm-neural': prf_v1_truths.py --models
gaussian,gaussian-css,divNorm-neural, or pieces of it merged).

**The question** (notes/08: his decisions of 2026-12-04). Which of 'gaussian-css' and
'divNorm-neural' (the port's divNorm with the division on the neural drives, before the HRF) a
voxel follows, judged by 4-fold cross-validation across runs (analysis/prf/crossval.py: per fold
the whole fit on the training runs -- the joint library prefit, the nonlinear fit, the HRF
re-check --, the held-out runs predicted with the training amplitude), both models with hrfType
'GLMsingle library'. Here the truth is known: (1) can his stimulus tell the two apart, and for
which voxels; (2) how often does cross-validation pick the wrong model, per voxel and per ROI;
(3) what are the actual error rates of crossval.py's within-subject tests (their nominal p is not
calibrated: crossval.py's module docstring, "Caveat"); (4) which of divNorm-neural's parameters
are recovered.

**Synthetic voxels.** Truth models (--truth-models; default 'gaussian', 'gaussian-css',
'divNorm-neural'). One permutation of the truths JSON's voxels (from --seed and their number);
truth model T's sources are the permutation's voxels with a usable fit of T (finite parameters,
a library HRF, residual SD and AR(1) coefficient), in its order, and synthetic voxel k of T takes
the (k mod their number)-th: the same source voxel for every truth model at the same k wherever
every fit is usable. It takes that voxel's fit of T -- its parameters and library HRF. Its series
= the true signal + noise:
  * the true signal is that fit's scaled model time course on the whole concatenation -- what
    pRFFit's getModelResponse returns for the fit with the voxel's real series: the unscaled model
    (crossval's CVPlan.model_time_course on all runs: getModelResidual's justGetModel, each run's
    concatenation filtering) times scaleAndOffset's amplitude plus its offset on the real series
    (models.scale_and_offset) -- his amplitudes and means (the series of a concatenation have
    mean 1; the truths' percent units are percent of the series' mean);
  * the noise is AR(1) with the fit's ``ar1BeforeFiltering`` (the coefficient whose filtered
    noise has the residual's pooled lag-1 autocorrelation: prf_v1_truths.py), unit innovations,
    stationary start, generated per run and filtered per run as concatTSeries filtered his data
    (models.apply_concat_filtering: the linear trend, the run's hipass filter, the mean --
    crossval.py's module docstring, "For the model-recovery simulation", (1)), then scaled so that
    its SD after the filtering (each run's mean out, pooled over the runs) is exactly --noise-scale
    times the fit's residual SD in the series' units: ``residualSD / 100 * mean(series)``
    (prf_v1_truths.py's residualSD is 100 * that SD / the series' mean). Its seed: (--seed, 2, k)
    -- the same noise innovations for every truth model at the same k, so that the truth models'
    pools differ only in the truth (paired); each k its own.
  * Recorded per synthetic voxel: the residual SD recomputed from the real series and the true
    signal minus the truths' value (``residualSDCheck``: rounding level -- the true signal is
    getModelResponse's), the true signal's SD, the noise SD, their ratio (the effective noise
    ratio), the truth's own r2 on the synthetic series (``r2True`` = 1 - SS(noise) / SS(series),
    each run's mean out: the oracle -- the cvR2 the true parameters would reach on held-out runs).

**The fits** (per synthetic voxel and fitted model, --fit-models; default 'gaussian-css',
'divNorm-neural' and 'gaussian' as a reference): crossval.py's prepare_cv with his runs' labels
from their stimfiles (stratified folds: {1,5}, {2,6}, {3,7}, {4,8} for Concatenation 1),
hrfType 'GLMsingle library', pRFGUI's defaults otherwise (prf_v1_truths.FIT_PARAMS), algorithm
'levenberg-marquardt' -- lsqnonlin's trust-region-reflective algorithm, which honours the
models' constraints (divNorm-neural's widths, gains and constants >= 0, the centre within the
stimulus' extent, CSS's exponent in 0-5); pRFv2's plain nelder-mead (MATLAB's fminsearch) ignores
them, and a negative divisive constant or surround gain gives divNorm's denominator a zero, a
pole; 'nelder-mead-bnd' (--algorithm) honours them too --, the quick prefit (--full-prefit: the
full one; the library's full joint prefit is 0.57 GB per fold on his folds, which the worker pool
also writes to TMPDIR). Per fitted model, per fold: fold.prepare() (the training prefit), the
driver's FitPool (--workers processes) through fold.static / fold.tasks, fold.release(), then
fold.evaluate for every voxel (the training amplitude, each held-out run's SSres, SStot, R2, r,
peakRatio and flag), combine_folds -> cvR2, cvr, per stimulus type, flagged runs. The stimulus
frames (0/1, single precision in his stimfiles) are converted to double once when every fit is in
double (levenberg-marquardt): exact, so the fits are bit for bit those with the single frames
(checked: tests/test_prf_model_comparison_sim_tool.py), and the worker pool writes one double copy
per pool instead of the single frames plus a double copy (194 against 271 MB on his folds).

**The report** (dcvR2 = cvR2(A) - cvR2(B), --compare A,B; default divNorm-neural,gaussian-css):
  * per truth model: each fitted model's cvR2 (median, IQR) against the oracle r2True; dcvR2's
    distribution and P(dcvR2 > 0) with its 95 % Wilson interval; dcvr; per stimulus type (wedges,
    rings, bars) the pooled difference; each compared model against the Gaussian;
  * voxel-wise calls beyond the null spread: the Gaussian truth (which both models nest) gives
    the null distribution of dcvR2; a voxel is called A where its dcvR2 lies above a cut that a
    Gaussian-truth voxel exceeds with probability <= 2.5 %, B where below the mirror cut (each the
    order statistic of prf_elliptical_recovery.detection_cut: the bound holds whatever the
    distribution, by exchangeability), each voxel against the Gaussian-truth voxels of the other
    k (its own k shares its source voxel and noise) -- under the Gaussian truth itself the share
    called is then the honest false-call rate (<= 5 % in all);
  * the same by the effective noise ratio, pRF size (Gaussian: rfWidth; CSS: rfWidth/sqrt(css),
    Kay et al.'s; divNorm-neural: centerWidth), eccentricity (terciles of each truth's pool), for
    CSS truths by the exponent (< 0.5, 0.5-1, >= 1), for divNorm-neural truths by the
    normalisation strength ``normStrength`` = (gs/dc) * the mean surround drive over the frames
    whose centre drive is at least half its largest (the drives: the unnormalised Gaussians times
    each frame, summed over the pixels, as the model computes them): how far the denominator
    gs*q + dc rises above dc while the voxel responds (< 0.1, 0.1-1, >= 1);
  * in sample: the folds' training r2 of A minus B (what an r2 map would say), and the local
    optima -- folds whose training fit of a model nesting the Gaussian ended more than
    prf_v1_truths.NESTED_TOL below the Gaussian's training r2 on the same fold;
  * the nested fallback: the comparison again with every fold of A or B whose training r2 is below
    the Gaussian's replaced by the Gaussian's fold fit -- which CSS (exponent 1) and divNorm
    (gs = 0) reproduce exactly, so its held-out scores are the Gaussian's --: a two-start fit
    (the default start and the Gaussian's fit, keeping the better training fit) with the
    optimizer assumed to stay at the Gaussian's start (dcvR2, calls, the ROI-level tests);
  * ROI level: --roi-resamples ROIs (default 1000) of n voxels (--roi-sizes, default 50 and 100)
    drawn with replacement from each truth model's pool; per ROI crossval's run_differences per
    voxel, run_means per run (dR2 and dR2w, the ROI mean and median; voxels with a failed fold or
    a non-finite prediction left out, crossval's default) -> sign_flip_test per run (256 sign
    patterns) and per fold (blocks = the runs' folds: 16 patterns, p >= 0.125, so never <= 0.05:
    reported at its floor), and run_means per fold (dR2Fold, dR2wFold) -> corrected_t_test; the
    share of ROIs with p <= 0.05 saying A better and saying B better under each truth: power,
    wrong-direction rates, and under the Gaussian truth the false-positive rates;
  * parameter recovery where the truth model is fitted (the folds' median against the truth):
    divNorm-neural's x, y, centre and surround widths, gs/dc, ac/gc, normStrength, the surround /
    centre width ratio; CSS's x, y, rfWidth, exponent and size; the Gaussian's x, y, rfWidth --
    Pearson's r (of log10 for the positive ones), Spearman's rho, the median bias and absolute
    error (of log10 of the ratio for the positive ones) and the folds' median spread; and what
    each fitted model claims under the other truths (divNorm-neural's normStrength, CSS's exponent);
  * flags: per fitted model the held-out runs whose prediction crossval flagged 'extreme' (peak
    above EXTREME_FACTOR times the training peak) or 'nonfinite', voxels with a failed fold.

**Read only.** The session is opened with ``mlr.read_only`` set (prf_v1_truths.Scan) and closed
before anything is fitted; the voxels' series are read from the scan's time-series file through
a memory map (driver.read_voxels); the stimfiles (for the runs' labels) and the truths JSON are
only read. The session's file list with sizes and modification times is recorded before and after
(prf_v1_truths.snapshot) and the result stored ('dataUnchanged'); the tool exits with status 1 if
anything changed. It writes only the JSON (--out; default
validation/out/prf_model_comparison_sim_<host>_<time>.json, git-ignored) and, while it fits, the
worker pool's temporary folder (in TMPDIR; removed after each pool).

**Pieces.** The design is --n synthetic voxels per truth model, interleaved: synthetic voxel s
(0-based) has truth model truth_models[s mod T] and index k = s div T, so that any first s
synthetic voxels hold the truth models in equal numbers; --start / --count choose a piece, and
--only-truths restricts it to some truth models (their synthetic voxels in the range; the truths
file then needs fits of those only -- so that pieces can use the truths file of one
prf_v1_truths run before and after its fits of another model were merged in: a design is
identified by the truths' settings, stimulus and voxels, not by the file). A piece reports its
voxels without the ROI-level resampling; --merge joins pieces of one design (the same settings)
into one JSON and the full report.

**Run times** in the Claude sandbox (4 CPUs, OpenBLAS, his concatenation, quick prefit, 3
workers, 2026-12-04): see the README section "pRF model comparison: model recovery (simulation)".
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _load_truths_tool():
    """tools/prf_v1_truths.py as a module (tools/ is not a package): the session reader, the
    snapshot, pRFGUI's fit defaults -- and through it prf_elliptical_recovery's helpers."""
    spec = importlib.util.spec_from_file_location(
        "_prf_v1_truths_for_sim", os.path.join(HERE, "prf_v1_truths.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TR = _load_truths_tool()
ER = TR.ER

TOOL = "prf_model_comparison_sim"
VERSION = 1
LIBRARY = "GLMsingle library"
TRUTH_MODELS = ("gaussian", "gaussian-css", "divNorm-neural")
FIT_MODELS = ("gaussian-css", "divNorm-neural", "gaussian")
COMPARE = ("divNorm-neural", "gaussian-css")    # dcvR2 = cvR2(A) - cvR2(B)
NULL_TRUTH = "gaussian"                         # the truth both compared models nest
ALGORITHMS = ("levenberg-marquardt", "nelder-mead-bnd", "nelder-mead")
SHORT = {"gaussian": "G", "gaussian-css": "CSS", "divNorm-neural": "DNN", "divNorm": "DN"}
ROI_SIZES = (50, 100)
ROI_RESAMPLES = 1000
ALPHA = 0.05
NULL_TAIL_PERCENT = 2.5                         # each tail of the voxel-wise null cuts
STRENGTH_HALF = 0.5                             # normStrength: frames with centre drive >= this x max
STRENGTH_CLASSES = (0.1, 1.0)                   # its classes' edges
CSS_CLASSES = (0.5, 1.0)                        # the CSS exponent's classes' edges
DRIVE_BLOCK = 48                                # RFs per product in the drives
MIN_FREE_GB = 1.0                               # refuse a pool that would leave less in TMPDIR
#: divNorm's parameters (pRF_divNorm.m's names, divNorm-neural's too) beyond x, y
DN_NAMES = ("centerWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude", "actConst",
            "divConst")
#: what the parameter recovery compares, per truth model's parameter names: (name, scale) --
#: 'lin' (differences) or 'log' (log10 ratios; positive quantities)
RECOVERY = {"gaussian": (("x", "lin"), ("y", "lin"), ("rfWidth", "log")),
            "css": (("x", "lin"), ("y", "lin"), ("rfWidth", "log"), ("css", "log"),
                    ("effectiveSize", "log")),
            "divnorm": (("x", "lin"), ("y", "lin"), ("centerWidth", "log"),
                        ("surroundWidth", "log"), ("surroundRatio", "log"),
                        ("normWeight", "log"), ("actRatio", "log"), ("normStrength", "log"))}
RUN_KEYS = ("run", "fold", "label", "type", "n", "SSres", "SStot", "R2", "r", "peakRatio", "flag")
FOLD_KEYS = ("fold", "trainRuns", "testRuns", "hrfIndex", "beta", "offset", "trainR2", "failed")
#: the ROI-level tests: (name, the run_means fields it takes)
ROI_TESTS = (("signflip", ("dR2", "dR2w")), ("signflipFold", ("dR2", "dR2w")),
             ("correctedT", ("dR2Fold", "dR2wFold")))
ROI_STATS = ("mean", "median")


def _quiet(_msg):
    pass


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _jsonable(obj):
    """numpy scalars and arrays as plain Python (lists, floats, ints), recursively."""
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def fit_type_params(model, algorithm, quick):
    """pRFGUI's defaults with the GLMsingle library (prf_v1_truths.FIT_PARAMS) for rfType
    ``model``."""
    return dict(TR.FIT_PARAMS, rfType=model, algorithm=algorithm, quickPrefit=1 if quick else 0)


def model_kind(names) -> str | None:
    """'divnorm' (divNorm's eight parameters: divNorm, divNorm-neural), 'css', 'gaussian' (x, y,
    rfWidth) or None, from a model's parameter names."""
    names = list(names)
    if all(n in names for n in DN_NAMES):
        return "divnorm"
    if "css" in names and "rfWidth" in names:
        return "css"
    if names[:3] == ["x", "y", "rfWidth"] and len(names) == 3:
        return "gaussian"
    return None


# ----------------------------------------------------------------------------------------------
# the truths
# ----------------------------------------------------------------------------------------------
def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_problem(f, names) -> str | None:
    """Why a truth fit cannot make synthetic voxels (None: it can)."""
    if f is None:
        return "no fit"
    p = f.get("params")
    if p is None or len(p) != len(names) or not all(_finite(x) for x in p):
        return "parameters missing or not finite"
    h = f.get("hrfIndex")
    if not _finite(h) or not 1 <= int(h) <= 20:
        return "no library hrfIndex"
    for key in ("residualSD", "ar1BeforeFiltering"):
        if not _finite(f.get(key)):
            return "%s not finite" % key
    if f["residualSD"] <= 0:
        return "residualSD not positive"
    if not -1 < f["ar1BeforeFiltering"] < 1:
        return "ar1BeforeFiltering outside (-1, 1)"
    return None


def load_truths(path, truth_models) -> dict:
    """The truths JSON (prf_v1_truths.py's): {'path', 'sha256', 'key' (what identifies its
    sample: the hash of its settings, stimulus and selected voxels -- the same for the merged
    files of one prf_v1_truths run, whichever models they hold), 'doc', 'names' (per model),
    'voxels' (its voxels, in its order), 'usable' (per truth model the indices of the voxels with
    a usable fit of it), 'excluded' (per truth model why the others are not: counts)}."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise SystemExit("(%s) no truths file %s" % (TOOL, path))
    with open(path) as fh:
        doc = json.load(fh)
    if doc.get("tool") != TR.TOOL:
        raise SystemExit("(%s) %s is not a %s result" % (TOOL, path, TR.TOOL))
    st = doc.get("settings") or {}
    if st.get("hrfType") != LIBRARY:
        raise SystemExit("(%s) %s: its fits are not with hrfType '%s'" % (TOOL, path, LIBRARY))
    names = doc.get("paramNames") or {}
    missing = [m for m in truth_models if m not in names]
    if missing:
        raise SystemExit("(%s) %s has no fits of %s: run tools/prf_v1_truths.py --models %s on "
                         "the same sample (its --merge joins them)" % (
                             TOOL, path, ", ".join(missing), ",".join(missing)))
    voxels = doc.get("voxels", [])
    usable, excluded = {}, {}
    for m in truth_models:
        usable[m], excluded[m] = [], {}
        for i, v in enumerate(voxels):
            why = fit_problem((v.get("fits") or {}).get(m), names[m])
            if why is None:
                usable[m].append(i)
            else:
                excluded[m][why] = excluded[m].get(why, 0) + 1
        if not usable[m]:
            raise SystemExit("(%s) %s: no voxel has a usable fit of %s (%s)"
                             % (TOOL, path, m, excluded[m]))
    key = hashlib.sha256(json.dumps({"settings": st, "stimulus": doc.get("stimulus"),
                                     "sample": (doc.get("selection") or {}).get("sample")},
                                    sort_keys=True).encode()).hexdigest()
    return {"path": path, "sha256": _sha256(path), "key": key, "doc": doc, "names": names,
            "voxels": voxels, "usable": usable, "excluded": excluded}


class Design:
    """The synthetic voxels (module docstring, "Pieces"): s -> (truth model, k, source index).
    One permutation of the truths' voxels (from the seed and their number alone); truth model
    T's sources are the permutation's voxels with a usable fit of T, in its order -- the same
    source for every truth model at the same k wherever every fit is usable --, synthetic voxel
    k taking the (k mod their number)-th."""

    def __init__(self, truth_models, n, seed, n_voxels):
        import numpy as np
        self.truth_models = list(truth_models)
        self.n = int(n)
        self.seed = int(seed)
        self.perm = [int(i) for i in np.random.default_rng([self.seed, 1]).permutation(n_voxels)]
        self.order = {}

    def set_usable(self, model, indices):
        ok = set(int(i) for i in indices)
        self.order[model] = [i for i in self.perm if i in ok]

    @property
    def total(self) -> int:
        return len(self.truth_models) * self.n

    def truth_of(self, s):
        return self.truth_models[s % len(self.truth_models)]

    def voxel(self, s):
        T = self.truth_of(s)
        k = s // len(self.truth_models)
        seq = self.order.get(T, self.perm)
        return T, k, seq[k % len(seq)]


# ----------------------------------------------------------------------------------------------
# signals and noise
# ----------------------------------------------------------------------------------------------
def run_lengths(concat_info) -> list:
    import numpy as np
    rt = np.asarray(concat_info.runTransition, dtype=float).reshape(-1, 2)
    return [int(b - a + 1) for a, b in rt]


def pooled_sd(x, lengths) -> float:
    """The SD of ``x`` with each run's mean taken out, pooled over the runs (prf_v1_truths'
    residualSD before its percent: sqrt(mean of the squares))."""
    import numpy as np
    x = np.asarray(x, dtype=float).ravel()
    tot, start = 0.0, 0
    for n in lengths:
        seg = x[start:start + n]
        start += n
        seg = seg - seg.mean()
        tot += float(seg @ seg)
    return math.sqrt(tot / x.size)


def unit_noise(rng, ar, concat_info, lengths):
    """AR(1) noise with coefficient ``ar`` (unit innovations, stationary start), generated per run
    and filtered per run as concatTSeries filtered the data (models.apply_concat_filtering), the
    whole scaled to a pooled SD of 1 with each run's mean out (:func:`pooled_sd`)."""
    import numpy as np
    from mrpytools.analysis.prf import models as M
    c = math.sqrt(1.0 - ar * ar)
    pieces = []
    for i, n in enumerate(lengths, 1):
        e = rng.standard_normal(n)
        z = np.empty(n)
        z[0] = e[0]
        for t in range(1, n):
            z[t] = ar * z[t - 1] + c * e[t]
        pieces.append(np.asarray(M.apply_concat_filtering(z, concat_info, i), dtype=float))
    v = np.concatenate(pieces)
    sd = pooled_sd(v, lengths)
    return v / sd if sd > 0 else v


class Drives:
    """The drives divNorm's models compute (module docstring): the unnormalised Gaussians of
    (x, y, sd) times each frame of every run, summed over the pixels, on the first run's grid (as
    pRFFit) -- B x frames for B Gaussians."""

    def __init__(self, op):
        import numpy as np
        st0 = op.stim[0]
        self.X = np.asarray(st0["x"] if hasattr(st0, "__getitem__") else st0.x, dtype=float)
        self.Y = np.asarray(st0["y"] if hasattr(st0, "__getitem__") else st0.y, dtype=float)
        self.op = op

    def __call__(self, xs, ys, sds):
        import numpy as np
        from mrpytools.analysis.prf import models as M
        xs, ys, sds = (np.asarray(a, dtype=float).ravel() for a in (xs, ys, sds))
        out = []
        for b0 in range(0, xs.size, DRIVE_BLOCK):
            sl = slice(b0, b0 + DRIVE_BLOCK)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                rf = M.gaussian_rf(self.X, self.Y, xs[sl], ys[sl], sds[sl])
            rf = np.asarray(rf, dtype=float).reshape(-1, *self.X.shape)
            out.append(np.concatenate([self.op.response(i, rf) for i in range(1, len(self.op) + 1)],
                                      axis=1))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 0))

    def strengths(self, rows, names) -> list:
        """Per divNorm parameter vector of ``rows``: normStrength = (gs/dc) * the mean surround
        drive over the frames whose centre drive is at least STRENGTH_HALF of its largest, and
        actStrength = (ac/gc) / the mean centre drive over those frames (module docstring)."""
        import numpy as np
        if not rows:
            return []
        P = np.asarray(rows, dtype=float).reshape(len(rows), -1)
        ix = {n: names.index(n) for n in ("x", "y") + DN_NAMES}
        pc = self(P[:, ix["x"]], P[:, ix["y"]], P[:, ix["centerWidth"]])
        qs = self(P[:, ix["x"]], P[:, ix["y"]], P[:, ix["surroundWidth"]])
        out = []
        for b in range(P.shape[0]):
            p, q = pc[b], qs[b]
            pm = float(np.max(p)) if p.size and np.all(np.isfinite(p)) else float("nan")
            if not pm > 0:
                out.append({"normStrength": float("nan"), "actStrength": float("nan")})
                continue
            sel = p >= STRENGTH_HALF * pm
            q_typ, p_typ = float(np.mean(q[sel])), float(np.mean(p[sel]))
            w = TR._ratio(P[b, ix["surroundAmplitude"]], P[b, ix["divConst"]])
            a = TR._ratio(P[b, ix["actConst"]], P[b, ix["centerAmplitude"]])
            with np.errstate(invalid="ignore", over="ignore"):
                ns = 0.0 if P[b, ix["surroundAmplitude"]] == 0 else float(w * q_typ)
                ast = 0.0 if P[b, ix["actConst"]] == 0 else float(a / p_typ)
            out.append({"normStrength": ns, "actStrength": ast})
        return out


def derived(params, names, strength=None) -> dict:
    """What a parameter vector means: eccentricity, polarAngle, ``size`` (the Gaussian's rfWidth,
    CSS's rfWidth/sqrt(css) -- also ``effectiveSize`` -- divNorm's centerWidth); divNorm's
    ``surroundRatio`` (surround / centre width), ``normWeight`` = gs/dc, ``actRatio`` = ac/gc
    (prf_v1_truths.add_derived: the only combinations of its gains and constants the time course
    depends on) and ``strength`` (:meth:`Drives.strengths`' dict) merged in."""
    p = dict(zip(names, (float(x) for x in params)))
    out = {"eccentricity": math.hypot(p["x"], p["y"]), "polarAngle": math.atan2(p["y"], p["x"])}
    kind = model_kind(names)
    if kind == "gaussian":
        out["size"] = p["rfWidth"]
    elif kind == "css":
        out["effectiveSize"] = p["rfWidth"] / math.sqrt(p["css"]) if p["css"] > 0 \
            else float("nan")
        out["size"] = out["effectiveSize"]
    elif kind == "divnorm":
        out["size"] = p["centerWidth"]
        out["surroundRatio"] = TR._ratio(p["surroundWidth"], p["centerWidth"])
        out["normWeight"] = TR._ratio(p["surroundAmplitude"], p["divConst"])
        out["actRatio"] = TR._ratio(p["actConst"], p["centerAmplitude"])
        if strength is not None:
            out.update(strength)
    return out


def make_voxels(design, s_list, truths, plans, fulls, ci, lengths, noise_scale, series_of,
                drives):
    """The synthetic voxels ``s_list`` (module docstring): their records and series (rows)."""
    import numpy as np
    from mrpytools.analysis.prf import models as M
    recs, rows = [], []
    for s in s_list:
        T, k, src = design.voxel(s)
        v = truths["voxels"][src]
        f = v["fits"][T]
        names = truths["names"][T]
        y = series_of(v)
        m = plans[T].model_time_course(fulls[T], f["params"], f["hrfIndex"])
        true, resid = M.scale_and_offset(m, y)
        mean = float(np.mean(y))
        sd_signal = pooled_sd(true, lengths)
        noise_sd = noise_scale * f["residualSD"] / 100.0 * mean
        if noise_sd > 0:
            u = unit_noise(np.random.default_rng([design.seed, 2, int(k)]),
                           float(f["ar1BeforeFiltering"]), ci, lengths)
            noise = noise_sd * u
        else:
            noise = np.zeros_like(true)
        synth = true + noise
        tot = pooled_sd(synth, lengths) ** 2 * synth.size
        r2_true = 1.0 - float(noise @ noise) / tot if tot > 0 else float("nan")
        strength = None
        if model_kind(names) == "divnorm":
            strength = drives.strengths([f["params"]], names)[0]
        rows.append(synth)
        recs.append({
            "s": int(s), "truth": T, "k": int(k), "source": src,
            "voxel": {key: v.get(key) for key in ("hemi", "x", "y", "z", "linear", "index",
                                                   "prefitR2")},
            "truthParams": [float(x) for x in f["params"]],
            "truthHrfIndex": int(round(float(f["hrfIndex"]))),
            "truthDerived": derived(f["params"], names, strength),
            "truthFit": {key: f.get(key) for key in ("r2", "residualSD", "signalSD", "noiseRatio",
                                                      "ar1", "ar1BeforeFiltering")},
            "seriesMean": mean,
            "residualSDCheck": 100.0 * pooled_sd(resid, lengths) / mean - f["residualSD"],
            "signalSD": sd_signal, "noiseSD": noise_sd,
            "noiseRatio": noise_sd / sd_signal if sd_signal > 0 else float("nan"),
            "r2True": r2_true, "fits": {}})
    return recs, np.array(rows, dtype=float).reshape(len(rows), -1)


# ----------------------------------------------------------------------------------------------
# the cross-validation
# ----------------------------------------------------------------------------------------------
def cv_record(res, names, strengths=None) -> dict:
    """A combine_folds result as the JSON keeps it: the pooled scores, per stimulus type, the
    folds (parameters, hrfIndex, amplitude, and :func:`derived` of the parameters, with
    ``strengths`` -- per fold a :meth:`Drives.strengths` dict or None -- merged in), the held-out
    runs (crossval's run entries without the sums of cvr) and the flags -- everything
    crossval.run_differences needs."""
    folds = []
    for i, f in enumerate(res["folds"]):
        one = {key: f.get(key) for key in FOLD_KEYS}
        P = f.get("params")
        one["params"] = None if P is None else [float(x) for x in P]
        if P is not None and all(_finite(x) for x in P):
            one["derived"] = derived(P, names, strengths[i] if strengths else None)
        folds.append(one)
    return _jsonable({
        "cvR2": res["cvR2"], "cvr": res["cvr"], "nFrames": res["nFrames"],
        "failedFolds": list(res["failedFolds"]), "flaggedRuns": list(res["flaggedRuns"]),
        "nonFiniteRuns": list(res["nonFiniteRuns"]), "extremeRuns": list(res["extremeRuns"]),
        "nFlagged": res["nFlagged"],
        "byType": {t: {"cvR2": b["cvR2"], "cvr": b["cvr"], "runs": list(b["runs"])}
                   for t, b in res["byType"].items()},
        "folds": folds, "runs": [{key: r.get(key) for key in RUN_KEYS} for r in res["runs"]]})


def _free_gb(path) -> float:
    return shutil.disk_usage(path).free / 1e9


def _pool_bytes(static) -> int:
    """At most what a FitPool writes for ``static`` (driver._static_for_workers): each run's
    frames, their double copy for a double operator on single frames, the frames without the
    pixels that are 0 in every frame for the lean objective (at most the frames in double), and
    the prefit's model responses -- without making any of them."""
    import numpy as np
    op = static["stim"]
    n = 0
    for st in op.stim:
        im = np.asarray(st["im"])
        n += im.nbytes
        if op.double and im.dtype == np.float32:
            n += im.size * 8
        if static.get("lean") is not False:
            n += im.size * (8 if op.double else im.itemsize)
    pre = static.get("prefit")
    if pre is not None and "modelResponse" in pre:
        n += int(np.asarray(pre.modelResponse).nbytes)
    return n


def cross_validate(plans, fit_models, series, workers, warn, out=print, min_free_gb=MIN_FREE_GB,
                   drives=None, names=None):
    """Every voxel (rows of ``series``) cross-validated with every fitted model (module
    docstring): {model: [combine_folds result per voxel]}, {model: per-fold strengths or None},
    timings."""
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    from mrpytools.analysis.prf import driver as D
    n = series.shape[0]
    results, strengths, timings = {}, {}, []
    tmp = tempfile.gettempdir()
    for m in fit_models:
        plan = plans[m]
        per = [[] for _ in range(n)]
        for fold in plan.folds:
            t0 = time.time()
            fold.prepare()
            t1 = time.time()
            static = fold.static(n, group_name="simulation")
            tasks = fold.tasks(series, chunk=1)
            n_proc = min(int(workers), len(tasks))
            if n_proc > 1:
                need = _pool_bytes(static) / 1e9
                free = _free_gb(tmp)
                if free - need < min_free_gb:
                    raise SystemExit("(%s) the worker pool would write %.2f GB to %s, which has "
                                     "%.2f GB free: less than %.1f GB would be left (TMPDIR "
                                     "elsewhere, or fewer pieces running at once)"
                                     % (TOOL, need, tmp, free, min_free_gb))
            with D.FitPool(static, n_proc, len(tasks), blas_threads=1) as pool:
                done = pool.run(tasks, cancelled=lambda: False)
            t2 = time.time()
            fold.release()                  # (evaluate needs no prefit: crossval's docstring)
            for res_msgs in done:
                for kind, msg in res_msgs[1]:
                    if kind == "warn":
                        warn(msg)
            for i, one in enumerate(CV.fit_results(done)):
                per[i].append(fold.evaluate(series[i], *one) if one else fold.failed())
            t3 = time.time()
            timings.append({"model": m, "fold": fold.index, "voxels": n, "workers": n_proc,
                            "prepare": t1 - t0, "fits": t2 - t1, "evaluate": t3 - t2,
                            "msPerVoxelPerWorker": 1e3 * (t2 - t1) * n_proc / max(n, 1)})
            out("  %-15s fold %i: prefit %.1f s, %i fits %.1f s (%.0f ms per voxel per worker), "
                "evaluation %.1f s" % (m, fold.index, t1 - t0, n, t2 - t1,
                                       timings[-1]["msPerVoxelPerWorker"], t3 - t2), flush=True)
        results[m] = [CV.combine_folds(r) for r in per]
        strengths[m] = None
        if drives is not None and model_kind(names[m]) == "divnorm":
            rows, where = [], []
            for i, res in enumerate(results[m]):
                for j, f in enumerate(res["folds"]):
                    P = f.get("params")
                    if P is not None and np.all(np.isfinite(P)):
                        rows.append(P)
                        where.append((i, j))
            got = drives.strengths(rows, names[m])
            per_fold = [[None] * len(res["folds"]) for res in results[m]]
            for (i, j), g in zip(where, got):
                per_fold[i][j] = g
            strengths[m] = per_fold
    return results, strengths, timings


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def dist(values) -> dict:
    """n, mean, sd, min, 5/10/25/50/75/90/95th percentiles, max of the finite values."""
    import numpy as np
    v = np.asarray([x for x in values if _finite(x)], dtype=float)
    keys = ("q05", "q10", "q25", "median", "q75", "q90", "q95")
    if not v.size:
        out = {"n": 0, "mean": float("nan"), "sd": float("nan"), "min": float("nan"),
               "max": float("nan")}
        out.update({k: float("nan") for k in keys})
        return out
    qs = np.percentile(v, [5, 10, 25, 50, 75, 90, 95])
    out = {"n": int(v.size), "mean": float(v.mean()),
           "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
           "min": float(v.min()), "max": float(v.max())}
    out.update({k: float(q) for k, q in zip(keys, qs)})
    return out


def frac(k, n) -> dict:
    return {"k": int(k), "n": int(n), "fraction": k / n if n else float("nan"),
            "ci": list(ER.wilson(k, n))}


def _spearman(a, b) -> float:
    return TR.spearman(a, b)


def _pearson(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def null_cuts(null_values):
    """The voxel-wise cuts from the null truth's dcvR2 values ``null_values`` ({k: value}),
    leaving out k (module docstring): a function k -> (lower cut, upper cut, m) or None (too
    few values for NULL_TAIL_PERCENT in each tail)."""
    cache = {}

    def cut(k):
        if k not in cache:
            others = [x for kk, x in null_values.items() if kk != k]
            hi = ER.detection_cut(others, NULL_TAIL_PERCENT)
            lo = ER.detection_cut([-x for x in others], NULL_TAIL_PERCENT)
            cache[k] = None if hi is None or lo is None else (-lo[0], hi[0], len(others))
        return cache[k]
    return cut


def _values_of(v, names, key, fitted_model=None):
    """A voxel's true value of ``key`` (a parameter name or a derived quantity) and, with
    ``fitted_model``, the median over its non-failed folds of that model's fitted value."""
    import numpy as np

    def get(params, der):
        if key in names:
            return float(params[names.index(key)])
        return der.get(key, float("nan")) if der else float("nan")
    true = get(v["truthParams"], v["truthDerived"])
    if fitted_model is None:
        return true, None, None
    res = v["fits"].get(fitted_model)
    if res is None:
        return true, float("nan"), float("nan")
    vals = [get(f["params"], f.get("derived")) for f in res["folds"]
            if not f.get("failed") and f.get("params") is not None]
    vals = [x for x in vals if x == x]
    if not vals:
        return true, float("nan"), float("nan")
    return true, float(np.median(vals)), vals


def recovery(pool, T, names) -> dict | None:
    """Parameter recovery for truth model ``T``'s voxels ``pool`` by fits of ``T`` (module
    docstring)."""
    import numpy as np
    kind = model_kind(names)
    if kind is None:
        return None
    out = {}
    for key, scale in RECOVERY[kind]:
        t, f, spread = [], [], []
        for v in pool:
            if T not in v["fits"]:
                continue
            tv, fv, vals = _values_of(v, names, key, T)
            t.append(tv)
            f.append(fv)
            if vals and len(vals) > 1:
                if scale == "log":
                    pos = [x for x in vals if x > 0 and math.isfinite(x)]
                    spread.append(math.log10(max(pos) / min(pos)) if len(pos) == len(vals)
                                  else float("nan"))
                else:
                    spread.append(max(vals) - min(vals))
        t, f = np.asarray(t, float), np.asarray(f, float)
        rec = {"n": int(np.sum(np.isfinite(t) & np.isfinite(f))), "scale": scale,
               "trueMedian": float(np.nanmedian(t)) if np.isfinite(t).any() else float("nan"),
               "fittedMedian": float(np.nanmedian(f)) if np.isfinite(f).any() else float("nan"),
               "spearman": _spearman(t, f), "foldSpread": dist(spread)["median"]}
        with np.errstate(divide="ignore", invalid="ignore"):
            if scale == "log":
                ok = (t > 0) & (f > 0) & np.isfinite(t) & np.isfinite(f)
                e = np.log10(f[ok] / t[ok])
                rec.update(nLog=int(ok.sum()), pearson=_pearson(np.log10(t[ok]), np.log10(f[ok])),
                           bias=float(np.median(e)) if e.size else float("nan"),
                           absError=float(np.median(np.abs(e))) if e.size else float("nan"),
                           zeroTrue=int(np.sum(t == 0)), zeroFitted=int(np.sum(f == 0)),
                           infFitted=int(np.sum(np.isinf(f))))
            else:
                ok = np.isfinite(t) & np.isfinite(f)
                e = f[ok] - t[ok]
                rec.update(pearson=_pearson(t, f),
                           bias=float(np.median(e)) if e.size else float("nan"),
                           absError=float(np.median(np.abs(e))) if e.size else float("nan"))
        out[key] = rec
    return out


def _binned(ok, diffs, calls, value_fn, edges=None):
    """Per bin of ``value_fn``'s values (``edges``: fixed edges, else the terciles of ``ok``'s
    values): n, the values' range, dcvR2's median, P(dcvR2 > 0), the calls."""
    import numpy as np
    vals = np.array([value_fn(v) for v in ok], dtype=float)
    fin = vals[np.isfinite(vals)]
    if edges is None:
        if fin.size < 3:
            return None
        edges = [float(np.percentile(fin, 100 / 3)), float(np.percentile(fin, 200 / 3))]
    bounds = [-math.inf] + list(edges) + [math.inf]
    out = {"edges": list(edges), "bins": []}
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        members = [v for v, x in zip(ok, vals) if math.isfinite(x) and lo <= x < hi]
        d = [diffs[v["s"]]["dcvR2"] for v in members]
        c = [calls.get(v["s"]) for v in members]
        c = [x for x in c if x is not None]
        xs = [x for x in vals if math.isfinite(x) and lo <= x < hi]
        out["bins"].append({
            "lower": lo, "upper": hi, "n": len(members),
            "range": [min(xs), max(xs)] if xs else None,
            "dcvR2Median": dist(d)["median"],
            "positive": frac(sum(1 for x in d if x > 0), len(d)),
            "calledA": frac(sum(1 for x in c if x == "A"), len(c)),
            "calledB": frac(sum(1 for x in c if x == "B"), len(c))})
    return out


def _flags(pool, m) -> dict:
    runs = [r for v in pool if m in v["fits"] for r in v["fits"][m]["runs"]]
    peaks = [r["peakRatio"] for r in runs if _finite(r.get("peakRatio"))]
    with_m = [v for v in pool if m in v["fits"]]
    return {"runs": len(runs),
            "extreme": sum(1 for r in runs if r.get("flag") == "extreme"),
            "nonfinite": sum(1 for r in runs if r.get("flag") == "nonfinite"),
            "voxelsFlagged": sum(1 for v in with_m if v["fits"][m]["nFlagged"]),
            "voxelsFailed": sum(1 for v in with_m if v["fits"][m]["failedFolds"]),
            "voxels": len(with_m), "peakRatioMax": max(peaks) if peaks else float("nan"),
            "peakRatio95": dist(peaks)["q95"] if peaks else float("nan")}


def roi_level(pools, truths, sizes, resamples, seed, alpha=ALPHA) -> dict:
    """The ROI-level tests (module docstring) per truth model and ROI size: per test variant
    (test, field, stat) the share of ROIs with p <= alpha saying A better (statistic > 0) and B
    better, the per-fold sign flips also at their floor 2/2^k, the ROI statistic's distribution;
    ``pools``: {truth: [run_differences result per voxel]}."""
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    out = {}
    for ti, T in enumerate(truths):
        pool = pools.get(T) or []
        out[T] = {}
        if not pool:
            continue
        for n in sizes:
            rng = np.random.default_rng([int(seed), 3, ti, int(n)])
            acc = {}
            for _b in range(int(resamples)):
                idx = rng.integers(0, len(pool), int(n))
                sel = [pool[i] for i in idx]
                cache = {}
                for test, fields in ROI_TESTS:
                    for field in fields:
                        for stat in ROI_STATS:
                            key = "%s|%s|%s" % (test, field, stat)
                            a = acc.setdefault(key, {"p": [], "stat": [], "invalid": 0,
                                                     "nUsed": []})
                            if (field, stat) not in cache:
                                try:
                                    cache[(field, stat)] = CV.run_means(sel, field=field,
                                                                        stat=stat)
                                except ValueError:
                                    cache[(field, stat)] = None
                            rm = cache[(field, stat)]
                            if rm is None or not all(_finite(x) for x in rm["values"]):
                                a["invalid"] += 1
                                continue
                            if test == "correctedT":
                                t = CV.corrected_t_test(rm["values"])
                                p, st = t["p"], t["mean"]
                            else:
                                t = CV.sign_flip_test(
                                    rm["values"], blocks=rm["fold"] if test == "signflipFold"
                                    else None)
                                p, st = t["p"], t["statistic"]
                                a["pMin"] = t["pMin"]
                            a["p"].append(p)
                            a["stat"].append(st)
                            a["nUsed"].append(len(sel) - len(rm["excluded"]))
            res = {}
            for key, a in acc.items():
                p = np.asarray(a["p"], float)
                st = np.asarray(a["stat"], float)
                m = int(p.size)
                one = {"valid": m, "invalid": a["invalid"],
                       "A": frac(int(np.sum((p <= alpha) & (st > 0))), m),
                       "B": frac(int(np.sum((p <= alpha) & (st < 0))), m),
                       "statistic": dist(st), "voxelsUsed": dist(a["nUsed"])["median"]}
                if "pMin" in a and a["pMin"] > alpha:
                    floor = a["pMin"] * (1 + 1e-9)
                    one["pMin"] = a["pMin"]
                    one["floorA"] = frac(int(np.sum((p <= floor) & (st > 0))), m)
                    one["floorB"] = frac(int(np.sum((p <= floor) & (st < 0))), m)
                res[key] = one
            out[T][str(n)] = res
    return out


def _calls(voxels, diffs):
    """The voxel-wise calls beyond the null spread (module docstring): ({s: 'A', 'B' or '-'},
    the cuts' summary or None)."""
    def usable(v):
        d = diffs.get(v["s"])
        return d is not None and _finite(d["dcvR2"])
    null = {v["k"]: diffs[v["s"]]["dcvR2"] for v in voxels
            if v["truth"] == NULL_TRUTH and usable(v)}
    cut = null_cuts(null)
    calls = {}
    for v in voxels:
        if not usable(v):
            continue
        c = cut(v["k"])
        if c is not None:
            d = diffs[v["s"]]["dcvR2"]
            calls[v["s"]] = "A" if d > c[1] else "B" if d < c[0] else "-"
    used = [cut(k) for k in sorted({v["k"] for v in voxels if v["s"] in calls})]
    used = [c for c in used if c is not None]
    summary = None if not used else {
        "lower": dist([c[0] for c in used])["median"],
        "upper": dist([c[1] for c in used])["median"],
        "nullVoxels": len(null), "tailPercent": NULL_TAIL_PERCENT}
    return calls, summary


def _comparison(pool, diffs, calls) -> dict:
    """dcvR2's distribution, P(> 0), per stimulus type and the calls of one truth's voxels."""
    ok = [v for v in pool if diffs.get(v["s"]) is not None and _finite(diffs[v["s"]]["dcvR2"])]
    d = [diffs[v["s"]]["dcvR2"] for v in ok]
    rec = {"nUsable": len(ok), "dcvR2": dist(d),
           "positive": frac(sum(1 for x in d if x > 0), len(d)),
           "negative": frac(sum(1 for x in d if x < 0), len(d)), "byType": {}}
    for t in sorted({t for v in ok for t in diffs[v["s"]]["byType"]}):
        x = [diffs[v["s"]]["byType"].get(t) for v in ok]
        x = [y for y in x if _finite(y)]
        rec["byType"][t] = {"dcvR2": dist(x), "positive": frac(sum(1 for y in x if y > 0),
                                                                len(x))}
    c = [calls[v["s"]] for v in ok if v["s"] in calls]
    if c:
        rec["calls"] = {"A": frac(sum(1 for x in c if x == "A"), len(c)),
                        "B": frac(sum(1 for x in c if x == "B"), len(c)),
                        "undecided": frac(sum(1 for x in c if x == "-"), len(c))}
    return rec


def nests_null(names) -> bool:
    """Whether a model with these parameter names nests the null truth, the Gaussian (CSS at
    exponent 1, divNorm with a surround gain of 0), or is it."""
    return model_kind(names) in ("gaussian", "css", "divnorm")


def nested_fallback(res, g) -> dict:
    """A model's cross-validation result (:func:`cv_record`) with every fold whose training r2
    is below the Gaussian's fold fit (``g``, the same voxel's) replaced by that Gaussian fold: its
    held-out runs' scores (the nesting model reproduces the Gaussian's time course exactly --
    CSS at exponent 1, divNorm with gs = 0 -- so its predictions are the Gaussian's): a two-start
    fit (the default start and the Gaussian's fit, keeping the better training fit) with the
    optimizer assumed to stay at the Gaussian's start -- its training r2 is then at least the
    Gaussian's; its held-out score is the Gaussian's. cvr is not recomputed (NaN); ``replaced``
    lists the folds."""
    gf = {f["fold"]: f for f in g["folds"]}
    rep = [f["fold"] for f in res["folds"] if not f.get("failed")
           and not gf[f["fold"]].get("failed") and _finite(f.get("trainR2"))
           and _finite(gf[f["fold"]].get("trainR2"))
           and f["trainR2"] < gf[f["fold"]]["trainR2"]]
    g_runs = {r["run"]: r for r in g["runs"]}
    runs = [dict(g_runs[r["run"]]) if r["fold"] in rep else dict(r) for r in res["runs"]]
    failed = sorted(set(res.get("failedFolds") or ()))

    def pool(sel):
        if failed or not sel:
            return float("nan")
        num = sum(r["SSres"] for r in sel)
        den = sum(r["SStot"] for r in sel)
        return 1.0 - num / den if den > 0 else float("nan")
    by_type = {}
    for t in dict.fromkeys(r["type"] for r in runs):
        by_type[t] = {"cvR2": pool([r for r in runs if r["type"] == t]), "cvr": float("nan")}
    return {"cvR2": pool(runs), "cvr": float("nan"), "runs": runs, "byType": by_type,
            "failedFolds": failed, "replaced": rep}


def _nested_shortfall(pool, m) -> dict | None:
    """How often model ``m``'s training fit (per fold) ended below the Gaussian's -- which it
    nests -- by more than prf_v1_truths.NESTED_TOL: local optima of the fit."""
    short, vox, per_fold = [], 0, {}
    for v in pool:
        if m not in v["fits"] or "gaussian" not in v["fits"]:
            continue
        g = {f["fold"]: f.get("trainR2") for f in v["fits"]["gaussian"]["folds"]}
        below = False
        for f in v["fits"][m]["folds"]:
            if not (_finite(f.get("trainR2")) and _finite(g.get(f["fold"]))):
                continue
            x = f["trainR2"] - g[f["fold"]]
            short.append(x)
            if x < -TR.NESTED_TOL:
                below = True
                per_fold[str(f["fold"])] = per_fold.get(str(f["fold"]), 0) + 1
        vox += below
    if not short:
        return None
    return {"folds": len(short), "below": sum(1 for x in short if x < -TR.NESTED_TOL),
            "belowPerFold": per_fold, "voxelsBelow": vox, "tolerance": TR.NESTED_TOL,
            "difference": dist(short)}


def _roi_block(voxels, truths, diffs, settings) -> dict:
    pools = {T: [diffs[v["s"]] for v in voxels if v["truth"] == T and diffs.get(v["s"])
                 is not None] for T in truths}
    sizes = settings.get("roiSizes", ROI_SIZES)
    resamples = settings.get("roiResamples", ROI_RESAMPLES)
    return {"sizes": list(sizes), "resamples": int(resamples), "alpha": ALPHA,
            "results": roi_level(pools, truths, sizes, resamples, settings["seed"])}


def summarize(voxels, settings, roi=True) -> dict:
    """The report's numbers (module docstring) from the synthetic voxels' records."""
    from mrpytools.analysis.prf import crossval as CV
    A, B = settings["compare"]
    truths = [t for t in settings["truthModels"] if any(v["truth"] == t for v in voxels)]
    fits = settings["fitModels"]
    names = settings["paramNames"]
    diffs = {}
    for v in voxels:
        a, b = v["fits"].get(A), v["fits"].get(B)
        diffs[v["s"]] = CV.run_differences(a, b) if a is not None and b is not None else None
    calls, cuts = _calls(voxels, diffs)
    out = {"compare": [A, B], "nullTruth": NULL_TRUTH, "truths": {}, "nullCuts": cuts}
    for T in truths:
        pool = [v for v in voxels if v["truth"] == T]
        rec = {"n": len(pool),
               "cvR2": {m: dist(v["fits"][m]["cvR2"] for v in pool if m in v["fits"])
                        for m in fits},
               "cvr": {m: dist(v["fits"][m]["cvr"] for v in pool if m in v["fits"]) for m in fits},
               "r2True": dist(v["r2True"] for v in pool),
               "noiseRatio": dist(v["noiseRatio"] for v in pool),
               "flags": {m: _flags(pool, m) for m in fits}}
        rec.update(_comparison(pool, diffs, calls))
        ok = [v for v in pool if diffs.get(v["s"]) is not None
              and _finite(diffs[v["s"]]["dcvR2"])]
        rec["dcvr"] = dist(diffs[v["s"]]["dcvr"] for v in ok)
        rec["dcvrPositive"] = frac(sum(1 for v in ok if diffs[v["s"]]["dcvr"] > 0),
                                   sum(1 for v in ok if _finite(diffs[v["s"]]["dcvr"])))
        # in sample: the training r2 (each voxel's mean over its folds), A - B
        tr_d = []
        for v in ok:
            ta = [f["trainR2"] for f in v["fits"][A]["folds"] if _finite(f.get("trainR2"))]
            tb = [f["trainR2"] for f in v["fits"][B]["folds"] if _finite(f.get("trainR2"))]
            if ta and tb:
                tr_d.append(sum(ta) / len(ta) - sum(tb) / len(tb))
        rec["trainR2Difference"] = {"d": dist(tr_d),
                                    "positive": frac(sum(1 for x in tr_d if x > 0), len(tr_d))}
        if "gaussian" in fits:
            rec["vsGaussian"] = {}
            for m in (A, B):
                x = [v["fits"][m]["cvR2"] - v["fits"]["gaussian"]["cvR2"] for v in pool
                     if m in v["fits"] and "gaussian" in v["fits"]]
                x = [y for y in x if _finite(y)]
                rec["vsGaussian"][m] = {"d": dist(x), "positive": frac(sum(1 for y in x if y > 0),
                                                                        len(x))}
            rec["nested"] = {m: _nested_shortfall(pool, m) for m in fits
                             if m != "gaussian" and nests_null(names.get(m, []))}
        bins = {"noiseRatio": _binned(ok, diffs, calls, lambda v: v["noiseRatio"]),
                "size": _binned(ok, diffs, calls, lambda v: v["truthDerived"].get("size",
                                                                                 math.nan)),
                "eccentricity": _binned(ok, diffs, calls,
                                        lambda v: v["truthDerived"]["eccentricity"])}
        kind = model_kind(names.get(T, []))
        if kind == "css":
            k_css = names[T].index("css")
            bins["exponent"] = _binned(ok, diffs, calls, lambda v: v["truthParams"][k_css],
                                       list(CSS_CLASSES))
        if kind == "divnorm":
            bins["normStrength"] = _binned(
                ok, diffs, calls, lambda v: v["truthDerived"].get("normStrength", math.nan),
                list(STRENGTH_CLASSES))
        rec["bins"] = {k: b for k, b in bins.items() if b is not None}
        if T in fits:
            rec["recovery"] = recovery(pool, T, names[T])
        # what the fitted models claim under this truth
        claims = {}
        for m in fits:
            kind_m = model_kind(names.get(m, []))
            if kind_m == "divnorm":
                claims[m] = {key: dist(_fold_median(v, m, names[m], key) for v in pool)
                             for key in ("normStrength", "normWeight", "surroundRatio")}
            elif kind_m == "css":
                claims[m] = {"css": dist(_fold_median(v, m, names[m], "css") for v in pool)}
        rec["claims"] = claims
        out["truths"][T] = rec
    if roi:
        out["roi"] = _roi_block(voxels, truths, diffs, settings)
    # the nested fallback (nested_fallback): A and B never below the Gaussian in training
    if "gaussian" in fits and all(nests_null(names.get(m, [])) for m in (A, B)):
        fb, replaced = {}, {}
        for v in voxels:
            a, b, g = (v["fits"].get(m) for m in (A, B, "gaussian"))
            if a is None or b is None or g is None:
                fb[v["s"]] = None
                continue
            fa, fbb = nested_fallback(a, g), nested_fallback(b, g)
            replaced[v["s"]] = (len(fa["replaced"]), len(fbb["replaced"]))
            fb[v["s"]] = CV.run_differences(fa, fbb)
        fcalls, fcuts = _calls(voxels, fb)
        block = {"nullCuts": fcuts, "truths": {}}
        for T in truths:
            pool = [v for v in voxels if v["truth"] == T]
            rec = _comparison(pool, fb, fcalls)
            rp = [replaced[v["s"]] for v in pool if v["s"] in replaced]
            rec["replacedFolds"] = {A: sum(r[0] for r in rp), B: sum(r[1] for r in rp),
                                    "folds": len(rp) * int(settings["folds"])}
            block["truths"][T] = rec
        if roi:
            block["roi"] = _roi_block(voxels, truths, fb, settings)
        out["fallback"] = block
    return out


def _fold_median(v, m, names, key):
    _t, f, _vals = _values_of(dict(v, truthParams=[0.0] * len(names), truthDerived={}), names,
                              key, m)
    return f


# ----------------------------------------------------------------------------------------------
# the report
# ----------------------------------------------------------------------------------------------
def _f(v, fmt="%.3f"):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else fmt % v


def _pc(d):
    """A fraction dict as 'NN% (lo-hi)'."""
    if not d or not d["n"]:
        return "-"
    return "%3.0f%% (%.0f-%.0f)" % (100 * d["fraction"], 100 * d["ci"][0], 100 * d["ci"][1])


def _iqr(d, fmt="%.3f"):
    return "%s [%s %s]" % (_f(d["median"], fmt), _f(d["q25"], fmt), _f(d["q75"], fmt))


def _p0(d):
    """A fraction dict as 'NN%' ('-' without voxels)."""
    return "%.0f%%" % (100 * d["fraction"]) if d and d["n"] else "-"


def print_summary(summary, settings, out=print):
    A, B = summary["compare"]
    sa, sb = SHORT.get(A, A), SHORT.get(B, B)
    fits = settings["fitModels"]
    out("\nModel recovery: %s (%s) against %s (%s), dcvR2 = cvR2(%s) - cvR2(%s); %i-fold "
        "cross-validation across runs, hrfType '%s', %s, %s prefit, noise x %g" % (
            A, sa, B, sb, sa, sb, settings["folds"], LIBRARY, settings["algorithm"],
            "quick" if settings["quickPrefit"] else "full", settings["noiseScale"]))
    out("\nPer truth model: each fitted model's cvR2, median [IQR]; r2True: the truth's own r2 on "
        "the synthetic series (the oracle)")
    head = "  %-15s %4s  %-21s" % ("truth", "N", "r2True")
    for m in fits:
        head += " %-21s" % ("cvR2 " + SHORT.get(m, m))
    out(head)
    for T, r in summary["truths"].items():
        line = "  %-15s %4i  %-21s" % (T, r["n"], _iqr(r["r2True"]))
        for m in fits:
            line += " %-21s" % _iqr(r["cvR2"][m])
        out(line)
    out("\n%s: median [5%% 25%% 75%% 95%%]; P(%s better) = P(dcvR2 > 0) with 95%% Wilson interval; "
        "dcvr the same for cvr" % ("dcvR2", sa))
    for T, r in summary["truths"].items():
        d = r["dcvR2"]
        out("  %-15s n=%3i  %+.4f [%+.4f %+.4f %+.4f %+.4f]  P(%s better) %s   dcvr median %+.4f, "
            "P(>0) %s" % (T, d["n"], d["median"], d["q05"], d["q25"], d["q75"], d["q95"], sa,
                          _pc(r["positive"]), r["dcvr"]["median"], _pc(r["dcvrPositive"])))
    if any("vsGaussian" in r for r in summary["truths"].values()):
        out("\nAgainst the Gaussian: cvR2(model) - cvR2(G), median, and P(> 0)")
        for T, r in summary["truths"].items():
            if "vsGaussian" not in r:
                continue
            parts = ["%s %+.4f %s" % (SHORT.get(m, m), g["d"]["median"], _pc(g["positive"]))
                     for m, g in r["vsGaussian"].items()]
            out("  %-15s %s" % (T, "   ".join(parts)))
    out("\nIn sample (the folds' training r2, each voxel's mean over its folds): %s - %s, median "
        "[IQR], and P(> 0) -- what an r2 map would say" % (sa, sb))
    for T, r in summary["truths"].items():
        td = r.get("trainR2Difference")
        if td:
            out("  %-15s %+.4f [%+.4f %+.4f]  P(%s higher) %s" % (
                T, td["d"]["median"], td["d"]["q25"], td["d"]["q75"], sa, _pc(td["positive"])))
    if any(r.get("nested") for r in summary["truths"].values()):
        out("\nLocal optima: folds whose training fit ended more than %g below the nested "
            "Gaussian's training r2 (it nests the Gaussian: CSS at exponent 1, divNorm at gs = 0)"
            % TR.NESTED_TOL)
        for T, r in summary["truths"].items():
            parts = []
            for m, ns in (r.get("nested") or {}).items():
                if ns:
                    parts.append("%s %i of %i folds (per fold %s), %i voxels" % (
                        SHORT.get(m, m), ns["below"], ns["folds"],
                        "/".join(str(ns["belowPerFold"].get(str(f), 0)) for f in range(1, 5)),
                        ns["voxelsBelow"]))
            out("  %-15s %s" % (T, "; ".join(parts)))
    out("\nPer stimulus type: dcvR2 median (P > 0)")
    for T, r in summary["truths"].items():
        out("  %-15s %s" % (T, "   ".join("%s %+.4f %s" % (t, b["dcvR2"]["median"],
                                                          _pc(b["positive"]))
                                          for t, b in r["byType"].items())))
    nc = summary.get("nullCuts")
    if nc:
        out("\nVoxel-wise calls beyond the null spread: cuts from the %s truth's dcvR2 (%i voxels; "
            "a new null voxel lies above the upper cut with probability <= %g %%, below the lower "
            "<= %g %%; each voxel against the null voxels of the other k), median cuts %+.4f / "
            "%+.4f" % (summary["nullTruth"], nc["nullVoxels"], nc["tailPercent"],
                       nc["tailPercent"], nc["lower"], nc["upper"]))
        for T, r in summary["truths"].items():
            c = r.get("calls")
            if c:
                out("  %-15s called %s %s   called %s %s   undecided %s" % (
                    T, sa, _pc(c["A"]), sb, _pc(c["B"]), _pc(c["undecided"])))
    out("\nBy the effective noise ratio (noise SD / signal SD), pRF size, eccentricity (terciles of "
        "each truth's pool), CSS exponent, normStrength: n, dcvR2 median, P(dcvR2 > 0)%s" % (
            ", called %s / called %s" % (sa, sb) if nc else ""))
    for T, r in summary["truths"].items():
        for name, b in r["bins"].items():
            cells = []
            for one in b["bins"]:
                rng = one["range"]
                cell = "%s..%s n=%i %s %s" % (
                    _f(rng[0], "%.2g") if rng else "-", _f(rng[1], "%.2g") if rng else "-",
                    one["n"], _f(one["dcvR2Median"], "%+.4f"), _p0(one["positive"]))
                if nc:
                    cell += " %s/%s" % (_p0(one["calledA"]), _p0(one["calledB"]))
                cells.append(cell)
            out("  %-15s %-12s %s" % (T, name, " | ".join(cells)))
    roi = summary.get("roi")
    if roi:
        out("\nROI level: %i ROIs of n voxels drawn with replacement from each truth's pool; share "
            "with p <= %g saying %s better / %s better (the per-fold sign flips cannot reach %g: "
            "their floor p = 2/2^k in brackets)" % (roi["resamples"], roi["alpha"], sa, sb,
                                                     roi["alpha"]))
        truths = list(summary["truths"])
        head = "  %-34s %4s" % ("test (per-run/fold values, summary)", "n")
        for T in truths:
            head += "  %-27s" % ("truth " + SHORT.get(T, T))
        out(head)
        for test, fields in ROI_TESTS:
            for field in fields:
                for stat in ROI_STATS:
                    key = "%s|%s|%s" % (test, field, stat)
                    for n in roi["sizes"]:
                        line = "  %-34s %4i" % ("%s %s %s" % (test, field, stat), n)
                        for T in truths:
                            one = roi["results"].get(T, {}).get(str(n), {}).get(key)
                            if one is None:
                                line += "  %-27s" % "-"
                                continue
                            cell = "%4.1f%% / %4.1f%%" % (100 * one["A"]["fraction"],
                                                          100 * one["B"]["fraction"])
                            if "floorA" in one:
                                cell += " [%3.0f/%3.0f]" % (100 * one["floorA"]["fraction"],
                                                           100 * one["floorB"]["fraction"])
                            line += "  %-27s" % cell
                        out(line)
        out("  ROI statistic (dR2w mean over runs = the ROI's mean dcvR2), median [5% 95%] over "
            "the ROIs:")
        for T in truths:
            for n in roi["sizes"]:
                one = roi["results"].get(T, {}).get(str(n), {}).get("signflip|dR2w|mean")
                if one:
                    st = one["statistic"]
                    out("    truth %-15s n=%3i  %+.4f [%+.4f %+.4f]" % (
                        T, n, st["median"], st["q05"], st["q95"]))
    fb = summary.get("fallback")
    if fb:
        out("\nWith the nested fallback: every fold of %s or %s whose training r2 is below the "
            "Gaussian's takes the Gaussian's fold fit (both reproduce it exactly) -- a two-start "
            "fit with the optimizer assumed to stay at the Gaussian's start -- folds replaced, "
            "dcvR2, calls (null cuts from the Gaussian truth's fallback dcvR2%s)" % (
                sa, sb, ", median %+.4f / %+.4f" % (fb["nullCuts"]["lower"],
                                                    fb["nullCuts"]["upper"])
                if fb.get("nullCuts") else ""))
        for T, r in fb["truths"].items():
            d = r["dcvR2"]
            rep = r["replacedFolds"]
            c = r.get("calls")
            out("  %-15s replaced %s %i / %s %i of %i folds; dcvR2 %+.4f [%+.4f %+.4f %+.4f "
                "%+.4f]  P(%s better) %s%s" % (
                    T, sa, rep[A], sb, rep[B], rep["folds"], d["median"], d["q05"], d["q25"],
                    d["q75"], d["q95"], sa, _pc(r["positive"]),
                    ("   called %s %s, %s %s" % (sa, _p0(c["A"]), sb, _p0(c["B"]))) if c else ""))
        froi = fb.get("roi")
        if froi:
            out("  ROI level with the fallback (share with p <= %g saying %s / %s better):"
                % (froi["alpha"], sa, sb))
            for key in ("signflip|dR2w|mean", "signflip|dR2w|median", "signflipFold|dR2w|mean",
                        "correctedT|dR2wFold|mean", "correctedT|dR2wFold|median"):
                for n in froi["sizes"]:
                    line = "    %-30s %4i" % (key.replace("|", " "), n)
                    for T in froi["results"]:
                        one = froi["results"][T].get(str(n), {}).get(key)
                        if one is None:
                            continue
                        cell = "%s %4.1f%% / %4.1f%%" % (SHORT.get(T, T), 100 * one["A"]["fraction"],
                                                        100 * one["B"]["fraction"])
                        if "floorA" in one:
                            cell += " [%.0f/%.0f]" % (100 * one["floorA"]["fraction"],
                                                     100 * one["floorB"]["fraction"])
                        line += "   %-26s" % cell
                    out(line)
    out("\nParameter recovery (the truth model fitted; the folds' median against the truth): "
        "n, Pearson r (log10 for positive ones), Spearman, median bias and |error| (log10 ratio "
        "for positive ones), the folds' median spread")
    for T, r in summary["truths"].items():
        rec = r.get("recovery")
        if not rec:
            continue
        out("  truth %s:" % T)
        for key, q in rec.items():
            extra = ""
            if q["scale"] == "log" and (q.get("zeroTrue") or q.get("zeroFitted")
                                        or q.get("infFitted")):
                extra = "  (0 true %i, 0 fitted %i, inf fitted %i)" % (
                    q.get("zeroTrue", 0), q.get("zeroFitted", 0), q.get("infFitted", 0))
            out("    %-14s n=%3i  r %s  rho %s  bias %s  |err| %s  spread %s  (true median %s, "
                "fitted %s)%s" % (key, q["n"], _f(q["pearson"], "%.2f"), _f(q["spearman"], "%.2f"),
                                  _f(q["bias"], "%+.3f"), _f(q["absError"], "%.3f"),
                                  _f(q["foldSpread"], "%.3f"), _f(q["trueMedian"], "%.3g"),
                                  _f(q["fittedMedian"], "%.3g"), extra))
    out("\nWhat the fitted models claim (the folds' median per voxel; median [IQR] over the "
        "voxels):")
    for T, r in summary["truths"].items():
        parts = []
        for m, c in r.get("claims", {}).items():
            for key, d in c.items():
                parts.append("%s %s %s" % (SHORT.get(m, m), key, _iqr(d, "%.3g")))
        out("  truth %-15s %s" % (T, "; ".join(parts)))
    out("\nFlags (held-out runs: extreme = peak > %g x the training peak, nonfinite; voxels with "
        "a flagged run, with a failed fold):" % _extreme_factor())
    for T, r in summary["truths"].items():
        parts = []
        for m, fl in r["flags"].items():
            parts.append("%s %i/%i extreme, %i nonfinite, %i voxels flagged, %i failed" % (
                SHORT.get(m, m), fl["extreme"], fl["runs"], fl["nonfinite"],
                fl["voxelsFlagged"], fl["voxelsFailed"]))
        out("  truth %-15s %s" % (T, "; ".join(parts)))


def _extreme_factor():
    from mrpytools.analysis.prf import crossval as CV
    return CV.EXTREME_FACTOR


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def _models(text, name, allowed=None):
    vals = [m.strip() for m in str(text).split(",") if m.strip()]
    if not vals or len(set(vals)) != len(vals):
        raise SystemExit("--%s: a comma-separated list of models, each once (not %r)" % (name,
                                                                                         text))
    if allowed is not None:
        bad = [m for m in vals if m not in allowed]
        if bad:
            raise SystemExit("--%s: %s not among %s" % (name, ", ".join(bad), ", ".join(allowed)))
    return vals


def _check(args):
    args.truth_models = _models(args.truth_models, "truth-models")
    args.fit_models = _models(args.fit_models, "fit-models")
    args.compare = _models(args.compare, "compare")
    if args.only_truths is not None:
        args.only_truths = _models(args.only_truths, "only-truths", args.truth_models)
        args.only_truths = [m for m in args.truth_models if m in args.only_truths]
    if len(args.compare) != 2:
        raise SystemExit("--compare: two fitted models A,B (dcvR2 = cvR2(A) - cvR2(B))")
    for m in args.compare:
        if m not in args.fit_models:
            raise SystemExit("--compare: %s is not among --fit-models" % m)
    if args.algorithm not in ALGORITHMS:
        raise SystemExit("--algorithm: one of %s" % ", ".join(ALGORITHMS))
    if args.n < 1 or args.start < 0 or (args.count is not None and args.count < 1):
        raise SystemExit("--n >= 1, --start >= 0, --count >= 1")
    if args.workers is not None and args.workers < 1:
        raise SystemExit("--workers >= 1")
    if not args.noise_scale >= 0:
        raise SystemExit("--noise-scale >= 0")
    if args.folds < 2:
        raise SystemExit("--folds >= 2")
    args.roi_sizes = [int(x) for x in str(args.roi_sizes).split(",") if x.strip()]
    if not args.roi_sizes or any(n < 2 for n in args.roi_sizes):
        raise SystemExit("--roi-sizes: voxels per ROI, >= 2")
    if args.roi_resamples < 1:
        raise SystemExit("--roi-resamples >= 1")


def _default_out(prefix="prf_model_comparison_sim"):
    import socket
    return ER._default_out(prefix, socket.gethostname())


def _stim_double(stim):
    """The stim cell with each run's frames as float64 (module docstring, "The fits": exact for
    0/1 or any single values)."""
    import numpy as np
    out = []
    for st in stim:
        st2 = st.copy(deep=False)
        st2["im"] = np.asfortranarray(np.asarray(st["im"]), dtype=np.float64)
        out.append(st2)
    return out


def run(args) -> int:
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    t_start = time.time()
    info = ER.machine_info()
    workers = args.workers or ER._usable_cpus()
    piece_truths = args.only_truths or args.truth_models
    truths = load_truths(args.truths, piece_truths)
    tdoc = truths["doc"]
    session = args.session or tdoc["settings"].get("session")
    if not session or not os.path.isfile(os.path.join(os.path.expanduser(session),
                                                      "mrSession.mat")):
        session = TR.DEFAULT_SESSION if args.session is None else args.session
    session = os.path.abspath(os.path.expanduser(session))
    group = args.group or tdoc["settings"].get("group") or "Concatenation"
    scan_num = args.scan or int(tdoc["settings"].get("scan") or 1)
    before = TR.snapshot([session])
    warnings = {}

    def warn(msg):
        warnings[msg] = warnings.get(msg, 0) + 1

    t0 = time.time()
    scan = TR.Scan(session, group, scan_num, fit_type_params("gaussian", args.algorithm,
                                                             not args.full_prefit))
    for key in ("frames", "runs", "framesPerRun", "framePeriod", "grid", "field"):
        if scan.desc.get(key) != tdoc["stimulus"].get(key):
            raise SystemExit("(%s) the session's stimulus differs from the truths' (%s: %s "
                             "against %s): another session or scan?" % (
                                 TOOL, key, scan.desc.get(key), tdoc["stimulus"].get(key)))
    ci = scan.concat_info
    lengths = run_lengths(ci)
    labels = CV.run_labels(len(lengths), stimfiles=scan.desc["stimfile"]
                           if isinstance(scan.desc["stimfile"], list) else None, stim=scan.stim)
    ftps = {m: fit_type_params(m, args.algorithm, not args.full_prefit)
            for m in dict.fromkeys(args.truth_models + args.fit_models)}
    double = all(bool(F.fit_in_double(f)) for f in ftps.values())
    stim = _stim_double(scan.stim) if double else scan.stim
    scan.stim = None
    op = M.prepare_stim(stim, double=double)
    del stim
    plans = {m: CV.prepare_cv(op, ci, ftps[m], labels=labels, k=args.folds,
                              frame_period=scan.frame_period, junk_frames=scan.junk)
             for m in ftps}
    fold_sets = {m: [list(f.test_runs) for f in p.folds] for m, p in plans.items()}
    if len({json.dumps(v) for v in fold_sets.values()}) != 1:
        raise SystemExit("(%s) the models' fold plans differ: %s" % (TOOL, fold_sets))
    names = {m: [str(x) for x in plans[m].params_info.paramNames] for m in plans}
    for m in piece_truths:
        if list(truths["names"][m]) != names[m]:
            raise SystemExit("(%s) the truths' parameter names of %s (%s) are not the model's "
                             "(%s)" % (TOOL, m, truths["names"][m], names[m]))
    params_info = {m: {k: [float(x) for x in np.ravel(plans[m].params_info[k])]
                       for k in ("minParams", "maxParams", "initParams")} for m in plans}
    fulls = {m: plans[m].full() for m in piece_truths}
    t_setup = time.time() - t0
    design = Design(args.truth_models, args.n, args.seed, len(truths["voxels"]))
    for m in piece_truths:
        design.set_usable(m, truths["usable"][m])
    stop = design.total if args.count is None else min(design.total, args.start + args.count)
    s_list = [s for s in range(args.start, stop) if design.truth_of(s) in piece_truths]
    whole = args.start == 0 and stop == design.total and len(piece_truths) == \
        len(args.truth_models)
    plan0 = plans[args.fit_models[0]]
    print("pRF model recovery on %s (%s): %s %s:%i -- %i frames in %i runs, TR %g s; folds %s "
          "(%s)" % (info["host"], info.get("cpus", "%s CPUs" % info["cpu_count"]), session,
                    group, scan_num, sum(lengths), len(lengths), scan.frame_period,
                    fold_sets[args.fit_models[0]],
                    "balanced" if plan0.split["report"]["balanced"] else "NOT balanced"),
          flush=True)
    print("  truths %s: %i voxels; usable fits: %s" % (
        truths["path"], len(truths["voxels"]), "; ".join(
            "%s %i%s" % (m, len(truths["usable"][m]), (" (left out: %s)" % ", ".join(
                "%s %i" % kv for kv in truths["excluded"][m].items()))
                if truths["excluded"][m] else "") for m in piece_truths)))
    print("  synthetic voxels %i-%i of %i (%i per truth model: %s%s): %i; fitted: %s; %s, %s "
          "prefit, %i worker(s), noise x %g" % (
              args.start, stop - 1, design.total, args.n, ", ".join(args.truth_models),
              "; this piece only %s" % ", ".join(piece_truths) if args.only_truths else "",
              len(s_list), ", ".join(args.fit_models), args.algorithm,
              "full" if args.full_prefit else "quick", workers, args.noise_scale), flush=True)
    print("  " + plan0.memory_report()["text"].replace("\n", "\n  "), flush=True)

    # the synthetic voxels
    t0 = time.time()
    need = sorted({design.voxel(s)[2] for s in s_list})
    coords = np.array([[truths["voxels"][i][c] for c in ("x", "y", "z")] for i in need],
                      dtype=float).reshape(-1, 3)
    real = D.read_voxels(scan.tseries, coords[:, 0], coords[:, 1], coords[:, 2]) if need \
        else np.zeros((0, sum(lengths)))
    row_of = {src: r for r, src in enumerate(need)}
    src_index = {id(truths["voxels"][i]): i for i in need}

    def series_of(v):
        return np.asarray(real[row_of[src_index[id(v)]]], dtype=float)
    drives = Drives(op)
    voxels, series = make_voxels(design, s_list, truths, plans, fulls, ci, lengths,
                                 args.noise_scale, series_of, drives)
    t_make = time.time() - t0
    checks = [abs(v["residualSDCheck"]) / v["truthFit"]["residualSD"] for v in voxels]
    print("  %i synthetic voxels made in %.1f s (residual SD recomputed from the real series: "
          "largest relative difference from the truths' %.1e)" % (len(voxels), t_make,
                                                                   max(checks) if checks else 0),
          flush=True)

    # the cross-validation
    t0 = time.time()
    results, strengths, timings = cross_validate(plans, args.fit_models, series, workers, warn,
                                                 drives=drives, names=names)
    t_fit = time.time() - t0
    for m in args.fit_models:
        for v, res, st in zip(voxels, results[m], strengths[m] or [None] * len(voxels)):
            v["fits"][m] = cv_record(res, names[m], st)
    settings = {"truthsKey": truths["key"], "truthsVoxels": len(truths["voxels"]),
                "session": session, "group": group,
                "scan": scan_num, "truthModels": args.truth_models, "fitModels": args.fit_models,
                "compare": args.compare, "nullTruth": NULL_TRUTH, "n": args.n, "seed": args.seed,
                "noiseScale": args.noise_scale, "quickPrefit": not args.full_prefit,
                "algorithm": args.algorithm, "hrfType": LIBRARY, "folds": args.folds,
                "stimulusDouble": double, "roiSizes": args.roi_sizes,
                "roiResamples": args.roi_resamples, "paramNames": names,
                "fitTypeParams": {k: v for k, v in ftps[args.fit_models[0]].items()
                                  if k not in ("rfType",)}}
    voxels = _jsonable(voxels)
    summary = summarize(voxels, settings, roi=whole and not args.no_roi)
    print_summary(summary, settings)
    for msg, count in warnings.items():
        print("  (said %i times) %s" % (count, msg))
    after = TR.snapshot([session])
    changes = TR.snapshot_changes(before, after)
    print("\nThe session: %s" % (
        "unchanged (%i files and folders, sizes and modification times)" % len(after)
        if not changes else "CHANGED: " + "; ".join(changes[:20])), flush=True)
    doc = {"tool": TOOL, "version": VERSION, "machine": info,
           "argv": sys.argv[1:] if args.argv is None else args.argv,
           "truthsFile": truths["path"], "settings": settings,
           "piece": {"start": args.start, "count": len(s_list), "workers": workers,
                     "whole": whole, "truthModels": piece_truths, "s": s_list,
                     "truthsFile": truths["path"], "truthsSha256": truths["sha256"]},
           "stimulus": scan.desc, "labels": [CV.label_key(lab) for lab in labels],
           "folds": plan0.split["folds"], "foldReport": plan0.split["report"]["text"],
           "sources": {"perm": design.perm,
                       "usable": {m: len(truths["usable"][m]) for m in piece_truths},
                       "excluded": truths["excluded"]},
           "paramsInfo": params_info, "voxels": voxels, "summary": summary,
           "timings": {"setup": t_setup, "voxels": t_make, "fits": t_fit, "folds": timings},
           "seconds": time.time() - t_start, "warnings": warnings,
           "dataUnchanged": not changes, "dataChanges": changes}
    ER._save(_jsonable(doc), args.out or _default_out())
    return 1 if changes else 0


def merge(args) -> int:
    """Join the JSONs of pieces of one design (the same settings): their synthetic voxels (one
    record per s; a repeated one must be identical), one summary with the ROI level. A merged
    file may be given too (its pieces are listed as its own were): --merge of a merged file alone
    prints its report again."""
    docs = []
    for p in args.merge:
        with open(os.path.expanduser(p)) as f:
            docs.append((p, json.load(f)))
    if not docs:
        raise SystemExit("--merge: no files")
    ref_path, ref = docs[0]
    by_s, pieces, warnings, truth_files = {}, [], {}, set()
    sources = {"perm": (ref.get("sources") or {}).get("perm"), "usable": {}, "excluded": {}}
    for p, d in docs:
        if d.get("tool") != TOOL:
            raise SystemExit("%s: not a %s result" % (p, TOOL))
        for key in ("settings", "stimulus", "folds", "labels", "paramsInfo"):
            if d.get(key) != ref.get(key):
                raise SystemExit("%s: its %s differ from %s's" % (p, key, ref_path))
        src = d.get("sources") or {}
        if src.get("perm") != sources["perm"]:
            raise SystemExit("%s: its source permutation differs from %s's" % (p, ref_path))
        for m, n in (src.get("usable") or {}).items():
            if sources["usable"].setdefault(m, n) != n:
                raise SystemExit("%s: its truths have %i usable fits of %s, an earlier piece's %i"
                                 % (p, n, m, sources["usable"][m]))
            sources["excluded"][m] = (src.get("excluded") or {}).get(m)
        for v in d.get("voxels", []):
            if v["s"] in by_s and by_s[v["s"]] != v:
                raise SystemExit("%s: synthetic voxel %i differs from an earlier piece's"
                                 % (p, v["s"]))
            by_s[v["s"]] = v
        for msg, c in d.get("warnings", {}).items():
            warnings[msg] = warnings.get(msg, 0) + c
        tf = d.get("truthsFile")
        truth_files.update(f for f in (tf if isinstance(tf, list) else [tf]) if f)
        if d.get("merged"):
            pieces.extend(d["merged"])
        else:
            pieces.append({"file": os.path.abspath(p), "argv": d.get("argv"),
                           "piece": d.get("piece"), "seconds": d.get("seconds"),
                           "timings": d.get("timings"), "machine": d.get("machine"),
                           "dataUnchanged": d.get("dataUnchanged")})
    settings = ref["settings"]
    if args.roi_resamples is not None:
        settings = dict(settings, roiResamples=args.roi_resamples)
    voxels = [by_s[s] for s in sorted(by_s)]
    total = len(settings["truthModels"]) * settings["n"]
    missing = [s for s in range(total) if s not in by_s]
    summary = summarize(voxels, settings, roi=not args.no_roi)
    print("Merged %i files (%i pieces): %i of the design's %i synthetic voxels%s" % (
        len(docs), len(pieces), len(voxels), total, (" (missing %i: %s%s)" % (
            len(missing), missing[:10], " ..." if len(missing) > 10 else "")) if missing else ""))
    print(ref.get("foldReport", ""))
    print_summary(summary, settings)
    doc = {"tool": TOOL, "version": VERSION, "merged": pieces, "machine": ref.get("machine"),
           "argv": sys.argv[1:] if args.argv is None else args.argv,
           "truthsFile": sorted(truth_files),
           "settings": settings, "stimulus": ref["stimulus"],
           "labels": ref["labels"], "folds": ref["folds"], "foldReport": ref.get("foldReport"),
           "sources": sources, "paramsInfo": ref["paramsInfo"], "voxels": voxels,
           "missing": missing, "summary": summary, "warnings": warnings,
           "dataUnchanged": all(p["dataUnchanged"] for p in pieces)}
    ER._save(_jsonable(doc), args.out or _default_out("prf_model_comparison_sim_merged"))
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring "
                                        "(tools/prf_model_comparison_sim.py).")
    ap.add_argument("--truths", default=None,
                    help="tools/prf_v1_truths.py's JSON with fits of every truth model")
    ap.add_argument("--session", default=None,
                    help="the session folder (read only; default: the truths' session if it is "
                         "there, else %s)" % TR.DEFAULT_SESSION)
    ap.add_argument("--group", default=None, help="(default: the truths')")
    ap.add_argument("--scan", type=int, default=None, help="(default: the truths')")
    ap.add_argument("--truth-models", default=",".join(TRUTH_MODELS),
                    help="the models the synthetic voxels follow (default %s)"
                         % ",".join(TRUTH_MODELS))
    ap.add_argument("--only-truths", default=None,
                    help="a piece of only these of --truth-models (its synthetic voxels of the "
                         "others left to other pieces; the truths file then needs fits of these "
                         "only)")
    ap.add_argument("--fit-models", default=",".join(FIT_MODELS),
                    help="the models cross-validated (default %s)" % ",".join(FIT_MODELS))
    ap.add_argument("--compare", default=",".join(COMPARE),
                    help="A,B: dcvR2 = cvR2(A) - cvR2(B) (default %s)" % ",".join(COMPARE))
    ap.add_argument("--n", type=int, default=100,
                    help="synthetic voxels per truth model (default 100)")
    ap.add_argument("--start", type=int, default=0,
                    help="the piece's first synthetic voxel (default 0)")
    ap.add_argument("--count", type=int, default=None,
                    help="the piece's number of synthetic voxels (default: to the end)")
    ap.add_argument("--seed", type=int, default=1, help="(default 1)")
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="the noise SD times this (default 1: his residual SD; 0: noise-free)")
    ap.add_argument("--folds", type=int, default=4, help="(default 4)")
    ap.add_argument("--algorithm", default="levenberg-marquardt",
                    help="levenberg-marquardt (default), nelder-mead-bnd or nelder-mead")
    ap.add_argument("--full-prefit", action="store_true",
                    help="the full prefit (default: pRFGUI's quick one; the library's full joint "
                         "prefit takes 0.57 GB per fold of his session)")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: every usable core)")
    ap.add_argument("--roi-sizes", default=",".join(str(n) for n in ROI_SIZES),
                    help="voxels per resampled ROI (default %s)"
                         % ",".join(str(n) for n in ROI_SIZES))
    ap.add_argument("--roi-resamples", type=int, default=None,
                    help="ROIs drawn per truth model and size (default %i)" % ROI_RESAMPLES)
    ap.add_argument("--no-roi", action="store_true", help="no ROI-level resampling")
    ap.add_argument("--out", default=None,
                    help="the JSON file (default validation/out/%s_<host>_<time>.json)" % TOOL)
    ap.add_argument("--merge", nargs="+", default=None, metavar="JSON",
                    help="join the JSONs of pieces of one design (no fits)")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    args.argv = list(argv) if argv is not None else None
    if args.merge:
        return merge(args)
    if not args.truths:
        raise SystemExit("--truths: tools/prf_v1_truths.py's JSON (with fits of every truth "
                         "model) is needed")
    if args.roi_resamples is None:
        args.roi_resamples = ROI_RESAMPLES
    _check(args)
    return run(args)


if __name__ == "__main__":
    # one BLAS thread in this process too (the workers pin theirs themselves), set before numpy
    # is imported -- unless the environment says otherwise
    for _name in ER.BLAS_VARS:
        os.environ.setdefault(_name, "1")
    try:
        import mrpytools  # noqa: F401
    except ImportError:                 # (not installed: the checkout's own src)
        sys.path.insert(0, os.path.join(REPO, "src"))
    sys.exit(main())
