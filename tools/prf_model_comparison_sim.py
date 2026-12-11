#!/usr/bin/env python3
"""Can the user's stimulus tell 'gaussian-css' from 'divNorm-neural' by cross-validation? The
model-recovery simulation of notes/08 (section 5), on synthetic voxels made from fits to his own
V1 voxels, with his stimulus and his noise.

    python tools/prf_model_comparison_sim.py --truths TRUTHS.json
                                     100 synthetic voxels per truth model, every core, the
                                     quick prefit (the session from the truths' settings), both
                                     compared models with the nested start
    python tools/prf_model_comparison_sim.py --truths TRUTHS.json --full-prefit
    python tools/prf_model_comparison_sim.py --truths TRUTHS.json --nested-start off
                                     every model from its usual start only (the first run's)
    python tools/prf_model_comparison_sim.py --truths TRUTHS.json --workers 3 --start 0 \\
        --count 30 --out piece1.json       a piece: synthetic voxels 0-29 of the design
    python tools/prf_model_comparison_sim.py --merge piece1.json piece2.json ... --out sim.json
                                     pieces of one design: one JSON, one report (no fits)
    python tools/prf_model_comparison_sim.py --merge sim.json --compare-with previous.json
                                     the report again, and side by side with another run's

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

**The nested start** (--nested-start; default 'on', the setting the user chose for the
comparison: both compared models fitted with nestedStart 'on' -- fit.py, "The nested start";
docs/differences.md, "the port's own option nestedStart"): each fold's fit of a model that
contains the circular Gaussian (CSS at exponent 1, divNorm-neural at a surround gain of 0) also
starts from the model's nested point at the voxel's Gaussian fit on the fold's training runs, and
the end with the lower objective is kept. The Gaussian is the tool's reference fit ('gaussian'
must then be among --fit-models), fitted once per fold and given to every model with the nested
start: crossval's prepare_cv with ``gaussian=`` the Gaussian's plan (so its fold is prepared
once), per fold first the Gaussian's FitPool, then each such model's -- whose tasks carry the
voxels' Gaussian fold fits to the worker processes, which run :func:`_fit_nested`, the driver's
_fit_voxels with the Gaussian's fit given instead of fitted again (crossval's ``fold.fit(series,
nested=g)``, in a pool) --, then the other models; the fold's prefits released before the
evaluation as before. The Gaussian's constraints must be the models' own on x, y and the width
(fit.nested_params_info: with the default constraints they are), so that it is the nested start
the driver would fit. 'off': every model from its usual start only -- the fits of the first run
(notes/08, "Model-recovery simulation: results", 2026-12-04, before the option existed) bit for
bit; 'auto': as the driver (on for 'divNorm-neural' only). Recorded per fold of a model fitted
with the nested start: ``nestedStartWon`` (1 the nested start's end kept, 0 the usual start's,
NaN no nested point) and ``trainR2VsGaussian`` (its training r2 minus the Gaussian's on the same
fold: >= 0 to rounding). Cost: per voxel and fold a second fit of each such model (the Gaussian
is fitted anyway): in the sandbox 9.1 against 7.1 s per voxel (README); memory: a fold's
Gaussian and model prefits are held together until the fold's evaluation (with the full prefit
~1.7 GB on his folds). fit.py compares the two ends before the library's HRF re-check, so the
kept fit is at least the Gaussian's but can end below what the usual start alone reached after
its re-check (--compare-with counts such folds).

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
    above EXTREME_FACTOR times the training peak) or 'nonfinite', voxels with a failed fold;
  * the nested start (module docstring above): per model fitted with it and truth the share of
    folds whose kept end came from the nested start (per fold index), the voxels with such a
    fold, and the training r2 minus the Gaussian's (its minimum; the folds below by more than
    NESTED_TOL -- the local optima above, which it should leave none of -- and by more than
    rounding, BELOW_ROUNDING);
  * --compare-with PREVIOUS.json (a run's or merge's JSON of this tool -- the run without the
    nested start, say; --compare is taken: the two models of dcvR2): the two side by side on the
    synthetic voxels both hold with the same truth, source, parameters and noise (paired; the
    Gaussian's fits checked identical) -- per truth each model's cvR2, dcvR2, P(A better), the
    calls and their null cuts; per voxel the change of dcvR2 and the calls' transitions; the
    local optima; per model the folds whose fit changed (the training r2 gained or lost, the
    previous run's local optima fixed, and whether the folds whose usual start won equal the
    previous run's -- they must where the previous run had no nested start --; of the folds
    whose nested start won, how many end higher or lower than the usual start alone reached:
    fit.py compares the two ends before the library's HRF re-check, so a usual end whose
    prefit HRF was not the best can lose to the nested end and then miss the re-check's gain;
    and how many are the Gaussian itself); the ROI-level rates of the
    main tests next to the previous run's nested fallback (its proxy for a second start); the
    parameter recovery; what the models claim; the fits' time per voxel. The previous run's
    numbers are recomputed by this version of the summary on the common voxels (the ROIs drawn
    alike: paired).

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
VERSION = 2                                     # 2: the nested start, --compare-with
LIBRARY = "GLMsingle library"
TRUTH_MODELS = ("gaussian", "gaussian-css", "divNorm-neural")
FIT_MODELS = ("gaussian-css", "divNorm-neural", "gaussian")
COMPARE = ("divNorm-neural", "gaussian-css")    # dcvR2 = cvR2(A) - cvR2(B)
NULL_TRUTH = "gaussian"                         # the truth both compared models nest
GAUSSIAN = "gaussian"                           # the reference fit: the nested start's Gaussian
NESTED_VALUES = ("on", "off", "auto")           # --nested-start (fit.py's nestedStart)
NESTED_DEFAULT = "on"                           # the user's setting for the comparison
BELOW_ROUNDING = 1e-9                           # a training r2 below the Gaussian's by more
AT_GAUSSIAN = 1e-6                              # a kept fit whose r2 is the Gaussian's to this
CHANGE_TOL = 1e-4                               # a fold's training r2 changed by more (compare)
#: the ROI-level tests --compare-with shows (crossval's run_means fields and summaries)
COMPARE_ROI_KEYS = ("signflip|dR2w|mean", "signflip|dR2w|median", "signflip|dR2|mean",
                    "signflipFold|dR2w|mean", "correctedT|dR2wFold|mean",
                    "correctedT|dR2wFold|median")
#: what makes two runs' synthetic voxel s the same voxel (--compare-with: paired)
SAME_VOXEL_KEYS = ("truth", "k", "source", "truthParams", "truthHrfIndex", "seriesMean",
                   "signalSD", "noiseSD", "r2True")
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


def fit_type_params(model, algorithm, quick, nested_start=None):
    """pRFGUI's defaults with the GLMsingle library (prf_v1_truths.FIT_PARAMS) for rfType
    ``model``; ``nested_start``: its nestedStart ('on', 'off' or 'auto'; None: no such field,
    which the driver and crossval read as 'auto' -- on for 'divNorm-neural')."""
    out = dict(TR.FIT_PARAMS, rfType=model, algorithm=algorithm, quickPrefit=1 if quick else 0)
    if nested_start is not None:
        out["nestedStart"] = nested_start
    return out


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


def _fit_nested(static, task):
    """The fits of one task of a model fitted with the nested start (module docstring, "The
    nested start"): driver._fit_voxels' fits with the fold's static data ``static`` (its
    :meth:`CVFold.static` without 'nested'), each voxel's model fitted by pRFFit with ``nested``
    its Gaussian fold fit -- ``task`` = (indices, x, y, z, training series rows, per voxel the
    Gaussian's fit: a dict of params, hrfIndex and r2, or None) -- instead of _fit_voxels'
    Gaussian fitted again from static['nested'] (the same numbers: the Gaussian's fit is the
    same pRFFit call, made once). The same (results, messages) as _fit_voxels: per voxel None or
    (r2, polarAngle, eccentricity, std, params, r, hrfIndex -- NaN with the canonical HRF --,
    nestedStartWon) -- without a Gaussian fit (None) the model from its usual start only, as
    _fit_voxels where the Gaussian's fit gives nothing (hrfIndex seventh with the library)."""
    import numpy as np
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf.fit import pRFFit
    idx, xs, ys, zs, ts, gauss = task
    msgs, out = [], []
    for k in range(len(idx)):
        fit = pRFFit(None, static["scan"], float(xs[k]), float(ys[k]), float(zs[k]),
                     stim=static["stim"], concatInfo=static["concatInfo"],
                     prefit=static["prefit"], fitTypeParams=static["fitTypeParams"],
                     dispIndex=float(idx[k] + 1), dispN=float(static["n"]),
                     tSeries=np.asarray(ts[k], dtype=float).reshape(-1, 1),
                     framePeriod=static["framePeriod"], junkFrames=static["junkFrames"],
                     paramsInfo=static["paramsInfo"], matlab=static["matlab"],
                     model=static.get("model"), literal_power=static.get("literalPower"),
                     double=static.get("double"), lean=static.get("lean"), nested=gauss[k],
                     disp=lambda m: msgs.append(("disp", m)),
                     warn=lambda m: msgs.append(("warn", m)))
        if fit is None:
            out.append(None)
            continue
        one = (float(fit.r2), float(np.ravel(fit.polarAngle)[0]),
               float(np.ravel(fit.eccentricity)[0]), float(np.ravel(fit.std)[0]),
               np.asarray(fit.params, dtype=float).ravel(),
               np.asarray(fit.r, dtype=float).ravel())
        if D.NESTED_WON_FIELD in fit:
            one += (float(np.ravel(fit.hrfIndex)[0]) if "hrfIndex" in fit else float("nan"),
                    float(np.ravel(fit[D.NESTED_WON_FIELD])[0]))
        elif "hrfIndex" in fit:
            one += (float(np.ravel(fit.hrfIndex)[0]),)
        out.append(one)
    return out, msgs


def _nested_worker_fit(task):
    """:func:`_fit_nested` in a worker process, whose static data the driver's initializer
    loaded into driver._WORKER (the stimulus and the prefit memory-mapped from the pool's
    folder)."""
    from mrpytools.analysis.prf import driver as D
    return _fit_nested(D._WORKER, task)


def _worker_module():
    """This tool as a module of its own name: the worker processes ('spawn') import a task's
    function by its module's name -- tools/ put on sys.path (at its end: nothing else is
    shadowed), which each process gets from this one as it starts (multiprocessing's
    preparation data)."""
    import importlib
    if HERE not in sys.path:
        sys.path.append(HERE)
    return importlib.import_module(TOOL)


def _run_tasks(static, tasks, n_proc):
    """The fits of ``tasks`` in the driver's FitPool (``n_proc`` worker processes; one: this
    process) -- driver._fit_voxels' tasks, or tasks that carry the voxels' Gaussian fits (six
    entries: the nested start), which the same pool's processes fit by
    :func:`_nested_worker_fit` (this process by :func:`_fit_nested` for one worker). Their
    (results, messages) in the tasks' order."""
    from mrpytools.analysis.prf import driver as D
    nested = bool(tasks) and len(tasks[0]) == 6
    fn = _worker_module()._nested_worker_fit if nested and n_proc > 1 else None
    with D.FitPool(static, n_proc, len(tasks), blas_threads=1) as pool:
        if not nested:
            return pool.run(tasks, cancelled=lambda: False)
        if pool.executor is None:
            return [_fit_nested(static, task) for task in tasks]
        with pool._spawning():          # (processes start as tasks are queued: __main__ hidden)
            futures = [pool.executor.submit(fn, task) for task in tasks]
        return [f.result() for f in futures]


def cross_validate(plans, fit_models, series, workers, warn, out=print, min_free_gb=MIN_FREE_GB,
                   drives=None, names=None):
    """Every voxel (rows of ``series``) cross-validated with every fitted model (module
    docstring): {model: [combine_folds result per voxel]}, {model: per-fold strengths or None},
    timings, {model fitted with the nested start: per voxel {fold: nestedStartWon}}. Without a
    model with the nested start (``plan.nested``) each model's folds one after the other:
    prepare, fit, release, evaluate. With one (module docstring, "The nested start") fold by
    fold: the Gaussian's fold (shared by those models' plans) prepared and its voxels fitted
    once, each model with the nested start fitted from it (the Gaussian's fold fits given with
    the tasks), the other models as before; the Gaussian's and those models' folds released,
    then evaluated."""
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    n = series.shape[0]
    tmp = tempfile.gettempdir()
    nested = [m for m in fit_models if plans[m].nested]
    per = {m: [[] for _ in range(n)] for m in fit_models}
    won = {m: [{} for _ in range(n)] for m in nested}
    timings = []

    def fit(m, fold, gauss=None):
        t0 = time.time()
        fold.prepare()
        t1 = time.time()
        static = fold.static(n, group_name="simulation")
        tasks = fold.tasks(series, chunk=1)
        if gauss is not None:
            static.pop("nested", None)      # (the Gaussian's fits come with the tasks)
            tasks = [t + ([gauss[int(j)] for j in t[0]],) for t in tasks]
        n_proc = min(int(workers), len(tasks))
        if n_proc > 1:
            need = _pool_bytes(static) / 1e9
            free = _free_gb(tmp)
            if free - need < min_free_gb:
                raise SystemExit("(%s) the worker pool would write %.2f GB to %s, which has "
                                 "%.2f GB free: less than %.1f GB would be left (TMPDIR "
                                 "elsewhere, or fewer pieces running at once)"
                                 % (TOOL, need, tmp, free, min_free_gb))
        done = _run_tasks(static, tasks, n_proc)
        t2 = time.time()
        for res_msgs in done:
            for kind, msg in res_msgs[1]:
                if kind == "warn":
                    warn(msg)
        return done, {"model": m, "fold": fold.index, "voxels": n, "workers": n_proc,
                      "prepare": t1 - t0, "fits": t2 - t1, "nested": gauss is not None}

    def evaluate(m, fold, done, timing):
        t2 = time.time()
        for i, one in enumerate(CV.fit_results(done)):
            per[m][i].append(fold.evaluate(series[i], *one) if one else fold.failed())
        if m in won:
            w = [float(one[7]) if one is not None and len(one) > 7 else float("nan")
                 for res, _msgs in done for one in res]
            for i in range(n):
                won[m][i][fold.index] = w[i]
        t3 = time.time()
        timing.update(evaluate=t3 - t2,
                      msPerVoxelPerWorker=1e3 * timing["fits"] * timing["workers"] / max(n, 1))
        timings.append(timing)
        out("  %-15s fold %i: prefit %.1f s, %i fits %.1f s (%.0f ms per voxel per worker)%s, "
            "evaluation %.1f s" % (m, fold.index, timing["prepare"], n, timing["fits"],
                                   timing["msPerVoxelPerWorker"],
                                   " with the nested start" if timing["nested"] else "",
                                   t3 - t2), flush=True)

    if not nested:
        for m in fit_models:
            for fold in plans[m].folds:
                done, timing = fit(m, fold)
                fold.release()              # (evaluate needs no prefit: crossval's docstring)
                evaluate(m, fold, done, timing)
    else:
        for i, gfold in enumerate(plans[GAUSSIAN].folds):
            done, timing = fit(GAUSSIAN, gfold)
            gauss = [None if one is None else {"params": one[0], "hrfIndex": one[1], "r2": one[2]}
                     for one in CV.fit_results(done)]
            held = [(GAUSSIAN, gfold, done, timing)]
            for m in fit_models:
                if m == GAUSSIAN:
                    continue
                fold = plans[m].folds[i]
                if m in nested:
                    done, timing = fit(m, fold, gauss)
                    held.append((m, fold, done, timing))
                else:
                    done, timing = fit(m, fold)
                    fold.release()
                    evaluate(m, fold, done, timing)
            for _m, fold, _done, _timing in held:
                fold.release()              # (a model's release frees the Gaussian's fold too)
            for m, fold, done, timing in held:
                evaluate(m, fold, done, timing)
    results, strengths = {}, {}
    for m in fit_models:
        results[m] = [CV.combine_folds(r) for r in per[m]]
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
    return results, strengths, timings, won


def record_nested(voxels, won):
    """Per fold of each model fitted with the nested start (``won``: :func:`cross_validate`'s)
    its ``nestedStartWon`` and ``trainR2VsGaussian`` (the training r2 minus the Gaussian's on the
    same fold), in the voxels' records (:func:`cv_record`'s)."""
    for m, per_voxel in won.items():
        for v, w in zip(voxels, per_voxel):
            g = {f["fold"]: f for f in v["fits"][GAUSSIAN]["folds"]}
            for f in v["fits"][m]["folds"]:
                f["nestedStartWon"] = w.get(f["fold"], float("nan"))
                gf = g.get(f["fold"])
                f["trainR2VsGaussian"] = f["trainR2"] - gf["trainR2"] \
                    if gf is not None and _finite(f.get("trainR2")) and \
                    _finite(gf.get("trainR2")) else float("nan")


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


def _nested_start_stats(pool, m) -> dict | None:
    """Model ``m``'s nested start under one truth (module docstring, "The nested start"): the
    folds fitted with it, the share whose kept end came from it (``won``, of the folds with a
    nested point; per fold index), the folds without a nested point, the voxels with a fold won,
    the training r2 minus the Gaussian's (``trainR2VsGaussian``), the folds below it by more
    than NESTED_TOL and by more than BELOW_ROUNDING, and the folds whose kept fit has the
    Gaussian's r2 to AT_GAUSSIAN (``atGaussian``: the fit stayed at the nested point -- the
    model reduced to the Gaussian); None where ``m`` was not fitted with it."""
    won = lost = none = vox = 0
    per_fold, d = {}, []
    for v in pool:
        r = v["fits"].get(m)
        if not r:
            continue
        any_won = False
        for f in r["folds"]:
            if "nestedStartWon" not in f:
                continue
            w = f["nestedStartWon"]
            pf = per_fold.setdefault(str(f["fold"]), [0, 0])
            if _finite(w):
                pf[1] += 1
                if w == 1:
                    won += 1
                    pf[0] += 1
                    any_won = True
                else:
                    lost += 1
            else:
                none += 1
            if _finite(f.get("trainR2VsGaussian")):
                d.append(float(f["trainR2VsGaussian"]))
        vox += any_won
    if won + lost + none == 0:
        return None
    return {"folds": won + lost + none, "won": frac(won, won + lost), "noPoint": none,
            "wonPerFold": {k: frac(a, b) for k, (a, b) in sorted(per_fold.items())},
            "voxelsWon": vox, "vsGaussian": dist(d),
            "below": sum(1 for x in d if x < -TR.NESTED_TOL),
            "belowRounding": sum(1 for x in d if x < -BELOW_ROUNDING),
            "atGaussian": sum(1 for x in d if abs(x) <= AT_GAUSSIAN),
            "tolerance": TR.NESTED_TOL}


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
        ns = {m: _nested_start_stats(pool, m) for m in fits if m != GAUSSIAN}
        ns = {m: x for m, x in ns.items() if x is not None}
        if ns:
            rec["nestedStart"] = ns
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
        "cross-validation across runs, hrfType '%s', %s, %s prefit, noise x %g, %s" % (
            A, sa, B, sb, sa, sb, settings["folds"], LIBRARY, settings["algorithm"],
            "quick" if settings["quickPrefit"] else "full", settings["noiseScale"],
            nested_text(settings)))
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
    if any(r.get("nestedStart") for r in summary["truths"].values()):
        out("\nNested start (%s): the share of folds whose kept end came from the nested start -- "
            "the model at the Gaussian's fold fit -- with 95%% Wilson interval, per fold; the "
            "voxels with such a fold; the training r2 minus the Gaussian's: min, 5%%, median; "
            "folds below it by > %g / by > %g; folds whose kept fit is the Gaussian (its r2 to "
            "%g)" % (nested_text(settings), TR.NESTED_TOL, BELOW_ROUNDING, AT_GAUSSIAN))
        for T, r in summary["truths"].items():
            parts = []
            for m, ns in (r.get("nestedStart") or {}).items():
                vg = ns["vsGaussian"]
                parts.append("%s won %s of %i folds (per fold %s), %i voxels; r2 - G %s, %s, %s; "
                             "below %i / %i; at G %i%s" % (
                                 SHORT.get(m, m), _pc(ns["won"]), ns["folds"],
                                 "/".join(_p0(x) for x in ns["wonPerFold"].values()),
                                 ns["voxelsWon"], _f(vg["min"], "%+.4f"), _f(vg["q05"], "%+.4f"),
                                 _f(vg["median"], "%+.4f"), ns["below"], ns["belowRounding"],
                                 ns.get("atGaussian", 0),
                                 ", no nested point %i" % ns["noPoint"] if ns["noPoint"] else ""))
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


def nested_text(settings) -> str:
    """A run's nested start in words (its settings): 'nested start on (CSS, DNN)'; a run from
    before the option (no such setting) fitted every model from its usual start."""
    s = settings.get("nestedStart")
    models = settings.get("nestedModels") or []
    if s is None:
        return "no nested start (a run from before the option)"
    if not models:
        return "nested start %s%s" % (s, "" if s == "off" else " (no model fitted with it)")
    return "nested start %s (%s)" % (s, ", ".join(SHORT.get(m, m) for m in models))


# ----------------------------------------------------------------------------------------------
# two runs side by side (--compare-with)
# ----------------------------------------------------------------------------------------------
def load_previous(path) -> tuple:
    """--compare-with's file: (its absolute path, its JSON) -- a run's or merge's of this tool."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(p):
        raise SystemExit("--compare-with: no file %s" % p)
    with open(p) as fh:
        doc = json.load(fh)
    if doc.get("tool") != TOOL or not doc.get("voxels") or not doc.get("settings"):
        raise SystemExit("--compare-with: %s is not a %s result with synthetic voxels"
                         % (p, TOOL))
    return p, doc


def run_time(doc) -> dict:
    """The fits' time of a run's JSON (a merged one: its pieces'): per fitted model the wall
    seconds of its fits per voxel (all folds, the run's workers at once), the milliseconds per
    voxel, fold and worker and its prefits' seconds; the run's (pieces') whole seconds, per
    voxel too, and its workers."""
    pieces = doc.get("merged") or [{"timings": doc.get("timings"), "seconds": doc.get("seconds"),
                                    "piece": doc.get("piece")}]
    rows = [t for p in pieces for t in (((p.get("timings") or {}).get("folds")) or [])]
    folds = int(doc["settings"]["folds"])
    per = {}
    for t in rows:
        r = per.setdefault(t["model"], {"fits": 0.0, "prepare": 0.0, "voxelFolds": 0,
                                        "workerSeconds": 0.0, "nested": False})
        r["fits"] += float(t["fits"])
        r["prepare"] += float(t["prepare"])
        r["voxelFolds"] += int(t["voxels"])
        r["workerSeconds"] += float(t["fits"]) * int(t["workers"])
        r["nested"] = r["nested"] or bool(t.get("nested"))
    for r in per.values():
        nv = r["voxelFolds"] / folds
        r["secondsPerVoxel"] = r["fits"] / nv if nv else float("nan")
        r["msPerVoxelFoldWorker"] = 1e3 * r["workerSeconds"] / r["voxelFolds"] \
            if r["voxelFolds"] else float("nan")
    n = len(doc.get("voxels") or [])
    seconds = sum(float(p.get("seconds") or 0.0) for p in pieces)
    fit_s = sum(r["fits"] + r["prepare"] for r in per.values())
    return {"models": per, "voxels": n, "seconds": seconds,
            "workers": sorted({int((p.get("piece") or {}).get("workers") or 0) for p in pieces}),
            "secondsPerVoxel": seconds / n if n else float("nan"),
            "fitSecondsPerVoxel": fit_s / n if n else float("nan")}


def _diffs_calls(voxels, settings):
    """Per voxel crossval's run_differences of the compared models, and the calls beyond the
    null spread (:func:`_calls`)."""
    from mrpytools.analysis.prf import crossval as CV
    A, B = settings["compare"]
    diffs = {}
    for v in voxels:
        a, b = v["fits"].get(A), v["fits"].get(B)
        diffs[v["s"]] = CV.run_differences(a, b) if a is not None and b is not None else None
    return diffs, _calls(voxels, diffs)[0]


def _fold_changes(va, vb, ss, m) -> dict:
    """Model ``m``'s folds in two runs' records of the same synthetic voxels ``ss`` (``va``,
    ``vb``: {s: record} of this run and the previous): identical (params, hrfIndex and training
    r2 equal) or changed, the training r2 gained where changed (higher / lower by more than
    CHANGE_TOL), each run's local optima (more than NESTED_TOL below its Gaussian's training
    r2) -- the previous run's fixed, new ones --, and of the folds this run fitted with the
    nested start those whose usual start's end was kept (nestedStartWon 0) and whose nested
    start's (1): identical to the previous run's or not, and for the latter higher / lower than
    the previous run's by more than CHANGE_TOL (fit.py compares the two ends before the
    library's HRF re-check, so the kept end can finish below what the usual start reached after
    its re-check) and at the Gaussian (its r2 to AT_GAUSSIAN)."""
    nf = ident = prev_below = this_below = fixed = new_below = 0
    usual = usual_ident = nested = nested_ident = n_hi = n_lo = n_at = 0
    gains = []
    for s in ss:
        a, b = va[s]["fits"].get(m), vb[s]["fits"].get(m)
        if a is None or b is None:
            continue
        ga = {f["fold"]: f for f in (va[s]["fits"].get(GAUSSIAN) or {}).get("folds", [])}
        gb = {f["fold"]: f for f in (vb[s]["fits"].get(GAUSSIAN) or {}).get("folds", [])}
        fbs = {f["fold"]: f for f in b["folds"]}
        for fa in a["folds"]:
            fb = fbs.get(fa["fold"])
            if fb is None:
                continue
            nf += 1
            same = fa.get("params") == fb.get("params") and \
                fa.get("hrfIndex") == fb.get("hrfIndex") and fa.get("trainR2") == fb.get("trainR2")
            ident += same
            gain = fa["trainR2"] - fb["trainR2"] if not same and _finite(fa.get("trainR2")) \
                and _finite(fb.get("trainR2")) else None
            if gain is not None:
                gains.append(gain)
            k = fa["fold"]
            if m != GAUSSIAN and k in ga and k in gb:
                pa = _finite(fa.get("trainR2")) and _finite(ga[k].get("trainR2")) and \
                    fa["trainR2"] - ga[k]["trainR2"] < -TR.NESTED_TOL
                pb = _finite(fb.get("trainR2")) and _finite(gb[k].get("trainR2")) and \
                    fb["trainR2"] - gb[k]["trainR2"] < -TR.NESTED_TOL
                this_below += pa
                prev_below += pb
                fixed += pb and not pa
                new_below += pa and not pb
            w = fa.get("nestedStartWon")
            if w == 0:
                usual += 1
                usual_ident += same
            elif w == 1:
                nested += 1
                nested_ident += same
                n_hi += gain is not None and gain > CHANGE_TOL
                n_lo += gain is not None and gain < -CHANGE_TOL
                n_at += _finite(fa.get("trainR2VsGaussian")) and \
                    abs(fa["trainR2VsGaussian"]) <= AT_GAUSSIAN
    return {"folds": nf, "identical": ident, "changed": nf - ident, "gain": dist(gains),
            "higher": sum(1 for g in gains if g > CHANGE_TOL),
            "lower": sum(1 for g in gains if g < -CHANGE_TOL), "changeTolerance": CHANGE_TOL,
            "previousBelow": prev_below, "thisBelow": this_below, "fixed": fixed,
            "newBelow": new_below, "usualKept": usual, "usualKeptIdentical": usual_ident,
            "nestedKept": nested, "nestedKeptIdentical": nested_ident,
            "nestedKeptHigher": n_hi, "nestedKeptLower": n_lo, "nestedKeptAtGaussian": n_at}


def _ab(one) -> dict | None:
    """A ROI-level result (:func:`roi_level`'s) as the shares saying A and B better (at the
    per-fold sign flips' floor too) and the ROI statistic's median."""
    if one is None:
        return None
    out = {"A": one["A"]["fraction"], "B": one["B"]["fraction"],
           "statistic": one["statistic"]["median"]}
    if "floorA" in one:
        out.update(floorA=one["floorA"]["fraction"], floorB=one["floorB"]["fraction"])
    return out


def compare_runs(doc, prev, prev_path, roi=True) -> dict:
    """--compare-with (module docstring, "The report"): this run's JSON ``doc`` side by side
    with a previous run's ``prev`` -- on the synthetic voxels both hold with the same truth,
    source, parameters and noise (SAME_VOXEL_KEYS: paired), each run summarized by this version
    of :func:`summarize` (the previous run's recomputed on those voxels; with ``roi`` the ROI
    level too, its ROIs drawn alike), or, where no voxel is the same, on all of each run's
    (unpaired)."""
    st_a, st_b = doc["settings"], prev["settings"]
    va = {v["s"]: v for v in doc["voxels"]}
    vb = {v["s"]: v for v in prev["voxels"]}
    common = sorted(set(va) & set(vb))
    same = [s for s in common if all(va[s].get(k) == vb[s].get(k) for k in SAME_VOXEL_KEYS)]
    same_set = set(same)
    paired = bool(same)
    pool_a = [va[s] for s in same] if paired else list(va.values())
    pool_b = [vb[s] for s in same] if paired else list(vb.values())
    sa = doc.get("summary")
    if sa is None or len(pool_a) != len(va) or ("roi" in sa) != bool(roi):
        sa = summarize(pool_a, st_a, roi=roi)
    sb = summarize(pool_b, st_b, roi=roi)
    A, B = st_a["compare"]
    truths = [t for t in st_a["truthModels"] if t in sa["truths"] and t in sb["truths"]]
    fits = [m for m in st_a["fitModels"] if m in st_b["fitModels"]]
    comp = {"previous": {"file": prev_path, "sha256": _sha256(prev_path),
                         "argv": prev.get("argv"), "nestedStart": nested_text(st_b)},
            "this": {"nestedStart": nested_text(st_a)},
            "compare": [A, B], "previousCompare": list(st_b["compare"]),
            "settingsDiffer": {k: [st_b.get(k), st_a.get(k)]
                               for k in sorted(set(st_a) | set(st_b))
                               if st_a.get(k) != st_b.get(k) and k != "paramNames"},
            "voxels": {"this": len(va), "previous": len(vb), "common": len(common),
                       "same": len(same), "paired": paired,
                       "notSame": [s for s in common if s not in same_set][:20]},
            "nullCuts": [sb.get("nullCuts"), sa.get("nullCuts")],
            "truths": {}, "time": {"previous": run_time(prev), "this": run_time(doc)}}
    if paired and GAUSSIAN in fits:
        comp["gaussianIdentical"] = {
            "voxels": sum(1 for s in same if va[s]["fits"].get(GAUSSIAN) ==
                          vb[s]["fits"].get(GAUSSIAN)), "of": len(same)}
    if paired:
        da, ca = _diffs_calls(pool_a, st_a)
        db, cb = _diffs_calls(pool_b, st_b)
    for T in truths:
        ra, rb = sa["truths"][T], sb["truths"][T]
        pick = ("n", "median", "q05", "q25", "q75", "q95")
        rec = {"n": [rb["n"], ra["n"]],
               "cvR2": {m: [rb["cvR2"][m]["median"], ra["cvR2"][m]["median"]] for m in fits
                        if m in ra["cvR2"] and m in rb["cvR2"]},
               "dcvR2": [{k: rb["dcvR2"][k] for k in pick}, {k: ra["dcvR2"][k] for k in pick}],
               "positive": [rb["positive"], ra["positive"]],
               "calls": [rb.get("calls"), ra.get("calls")],
               "trainR2Difference": [rb["trainR2Difference"]["d"]["median"],
                                     ra["trainR2Difference"]["d"]["median"]],
               "localOptima": {}, "nestedStart": ra.get("nestedStart"),
               "recovery": {}, "claims": {}}
        if "vsGaussian" in ra and "vsGaussian" in rb:
            rec["vsGaussian"] = {m: [rb["vsGaussian"][m]["d"]["median"],
                                     ra["vsGaussian"][m]["d"]["median"]]
                                 for m in ra["vsGaussian"] if m in rb["vsGaussian"]}
        for m in fits:
            na, nb = (ra.get("nested") or {}).get(m), (rb.get("nested") or {}).get(m)
            if na and nb:
                rec["localOptima"][m] = {"folds": [nb["folds"], na["folds"]],
                                         "below": [nb["below"], na["below"]],
                                         "voxelsBelow": [nb["voxelsBelow"], na["voxelsBelow"]]}
        fb = ((sb.get("fallback") or {}).get("truths") or {}).get(T)
        if fb:
            rec["previousFallback"] = {"dcvR2": fb["dcvR2"]["median"], "positive": fb["positive"],
                                       "calls": fb.get("calls")}
        reca, recb = ra.get("recovery") or {}, rb.get("recovery") or {}
        for k, q in reca.items():
            if k in recb:
                rec["recovery"][k] = {
                    run: {"pearson": x["pearson"], "absError": x["absError"], "bias": x["bias"],
                          "foldSpread": x["foldSpread"], "n": x["n"]}
                    for run, x in (("previous", recb[k]), ("this", q))}
        for m, c in (ra.get("claims") or {}).items():
            c_b = (rb.get("claims") or {}).get(m) or {}
            for k, d in c.items():
                if k in c_b:
                    rec["claims"]["%s %s" % (m, k)] = [c_b[k]["median"], d["median"]]
        if paired:
            ss = [s for s in same if va[s]["truth"] == T]
            ch = [da[s]["dcvR2"] - db[s]["dcvR2"] for s in ss
                  if da.get(s) is not None and db.get(s) is not None
                  and _finite(da[s]["dcvR2"]) and _finite(db[s]["dcvR2"])]
            trans = {}
            for s in ss:
                if s in ca and s in cb:
                    key = "%s>%s" % (cb[s], ca[s])
                    trans[key] = trans.get(key, 0) + 1
            rec["dcvR2Change"] = dist(ch)
            rec["dcvR2Changed"] = sum(1 for x in ch if x != 0)
            rec["callTransitions"] = trans
            rec["cvR2Change"] = {}
            for m in fits:
                x = [va[s]["fits"][m]["cvR2"] - vb[s]["fits"][m]["cvR2"] for s in ss
                     if m in va[s]["fits"] and m in vb[s]["fits"]
                     and _finite(va[s]["fits"][m]["cvR2"]) and _finite(vb[s]["fits"][m]["cvR2"])]
                rec["cvR2Change"][m] = {"d": dist(x), "changed": sum(1 for y in x if y != 0),
                                        "higher": sum(1 for y in x if y > 0)}
            rec["folds"] = {m: _fold_changes(va, vb, ss, m) for m in fits}
        comp["truths"][T] = rec
    if roi and sa.get("roi") and sb.get("roi"):
        sizes = [n for n in sa["roi"]["sizes"] if n in sb["roi"]["sizes"]]
        proxy = (sb.get("fallback") or {}).get("roi")
        rr = {}
        for key in COMPARE_ROI_KEYS:
            for n in sizes:
                for T in truths:
                    a = sa["roi"]["results"].get(T, {}).get(str(n), {}).get(key)
                    b = sb["roi"]["results"].get(T, {}).get(str(n), {}).get(key)
                    p = proxy["results"].get(T, {}).get(str(n), {}).get(key) if proxy else None
                    rr.setdefault(key, {}).setdefault(str(n), {})[T] = {
                        "previous": _ab(b), "this": _ab(a), "previousFallback": _ab(p)}
        comp["roi"] = {"sizes": sizes, "alpha": sa["roi"]["alpha"],
                       "resamples": [sb["roi"]["resamples"], sa["roi"]["resamples"]],
                       "results": rr}
    return comp


def _arrow(pair, fmt="%.3f"):
    return "%s -> %s" % (_f(pair[0], fmt), _f(pair[1], fmt))


def _short_value(v):
    text = json.dumps(v) if not isinstance(v, str) else v
    return text if len(text) <= 60 else text[:57] + "..."


def print_comparison(comp, out=print):
    """--compare-with's report (:func:`compare_runs`)."""
    A, B = comp["compare"]
    sa, sb = SHORT.get(A, A), SHORT.get(B, B)
    vx = comp["voxels"]
    out("\nCompared with the previous run %s -- there %s, here %s" % (
        comp["previous"]["file"], comp["previous"]["nestedStart"], comp["this"]["nestedStart"]))
    if comp["settingsDiffer"]:
        out("  settings that differ (previous -> this): %s" % "; ".join(
            "%s %s -> %s" % (k, _short_value(v[0]), _short_value(v[1]))
            for k, v in comp["settingsDiffer"].items()))
    if comp["previousCompare"] != comp["compare"]:
        out("  (the previous run's dcvR2 was %s - %s; both summarized with its own)"
            % tuple(comp["previousCompare"]))
    out("  synthetic voxels: %i here, %i there, %i in both, %i of them the same voxel (truth, "
        "source, parameters, noise)%s" % (
            vx["this"], vx["previous"], vx["common"], vx["same"],
            "" if vx["paired"] else " -- none: each run's own voxels compared, unpaired"))
    gi = comp.get("gaussianIdentical")
    if gi:
        out("  the Gaussian's fits (every fold, every held-out run) identical in %i of %i voxels"
            % (gi["voxels"], gi["of"]))
    out("\nPer truth, previous -> this: each model's median cvR2; dcvR2 = cvR2(%s) - cvR2(%s) "
        "median [5%% 95%%]; P(%s better); voxels called %s / %s beyond the null spread"
        % (sa, sb, sa, sa, sb))
    for T, r in comp["truths"].items():
        out("  %-15s cvR2 %s" % (T, ", ".join("%s %s" % (SHORT.get(m, m), _arrow(x))
                                              for m, x in r["cvR2"].items())))
        d0, d1 = r["dcvR2"]
        c0, c1 = r["calls"]
        calls = ""
        if c0 and c1:
            calls = "; called %s %s -> %s, %s %s -> %s" % (
                sa, _p0(c0["A"]), _p0(c1["A"]), sb, _p0(c0["B"]), _p0(c1["B"]))
        out("  %-15s dcvR2 %+.4f [%+.4f %+.4f] -> %+.4f [%+.4f %+.4f]; P(%s better) %s -> %s%s"
            % ("", d0["median"], d0["q05"], d0["q95"], d1["median"], d1["q05"], d1["q95"], sa,
               _p0(r["positive"][0]), _p0(r["positive"][1]), calls))
        pf = r.get("previousFallback")
        if pf:
            out("  %-15s (the previous run's nested fallback, its proxy: dcvR2 %+.4f, P(%s "
                "better) %s%s)" % ("", pf["dcvR2"], sa, _p0(pf["positive"]),
                                   ", called %s %s, %s %s" % (sa, _p0(pf["calls"]["A"]), sb,
                                                              _p0(pf["calls"]["B"]))
                                   if pf.get("calls") else ""))
    nc0, nc1 = comp["nullCuts"]
    if nc0 and nc1:
        out("  the null cuts (the Gaussian truth's dcvR2 spread): %+.4f / %+.4f -> %+.4f / %+.4f"
            % (nc0["lower"], nc0["upper"], nc1["lower"], nc1["upper"]))
    if vx["paired"]:
        out("\nPer voxel (paired): dcvR2 here minus there, median [5%% 95%%], voxels changed; "
            "each model's cvR2 here minus there, median, voxels changed / higher; calls there > "
            "here (A = %s, B = %s, - undecided), only the changed ones" % (sa, sb))
        for T, r in comp["truths"].items():
            if "dcvR2Change" not in r:
                continue
            d = r["dcvR2Change"]
            cv = ", ".join("%s %+.4f %i/%i" % (SHORT.get(m, m), c["d"]["median"], c["changed"],
                                               c["higher"]) for m, c in r["cvR2Change"].items())
            tr = ", ".join("%s %i" % (k, n) for k, n in sorted(r["callTransitions"].items())
                           if k[0] != k[-1]) or "none"
            out("  %-15s dcvR2 %+.4f [%+.4f %+.4f], %i of %i changed; cvR2 %s; calls changed: %s"
                % (T, d["median"], d["q05"], d["q95"], r["dcvR2Changed"], d["n"], cv, tr))
    if any(r["localOptima"] for r in comp["truths"].values()):
        out("\nLocal optima (a fold's training fit more than %g below the Gaussian's on the same "
            "fold), previous -> this: folds (voxels)" % TR.NESTED_TOL)
        for T, r in comp["truths"].items():
            out("  %-15s %s" % (T, "; ".join(
                "%s %i (%i) -> %i (%i) of %i" % (SHORT.get(m, m), x["below"][0],
                                                 x["voxelsBelow"][0], x["below"][1],
                                                 x["voxelsBelow"][1], x["folds"][1])
                for m, x in r["localOptima"].items())))
    if any(r.get("folds") for r in comp["truths"].values()):
        out("\nFolds per model (paired): changed of all, the training r2 here minus there where "
            "changed (median, min, max; higher / lower by > %g); the previous run's local optima "
            "fixed / left / new; folds whose usual start's end was kept here (nestedStartWon 0): "
            "identical to the previous run's; folds whose nested start's end was kept (1): "
            "identical, higher / lower than the previous run's by > %g (the ends are compared "
            "before the library's HRF re-check), the Gaussian itself" % (CHANGE_TOL, CHANGE_TOL))
        for T, r in comp["truths"].items():
            for m, f in (r.get("folds") or {}).items():
                if not f["folds"]:
                    continue
                g = f["gain"]
                text = "%i of %i changed" % (f["changed"], f["folds"])
                if f["changed"]:
                    text += " (r2 %+.4f, %+.4f..%+.4f; %i higher / %i lower)" % (
                        g["median"], g["min"], g["max"], f["higher"], f["lower"])
                if m != GAUSSIAN:
                    text += "; local optima fixed %i, left %i, new %i" % (
                        f["fixed"], f["previousBelow"] - f["fixed"], f["newBelow"])
                if f["usualKept"] or f["nestedKept"]:
                    text += "; usual start kept %i: identical %i; nested start kept %i: " \
                            "identical %i, %i higher / %i lower, at G %i" % (
                                f["usualKept"], f["usualKeptIdentical"], f["nestedKept"],
                                f["nestedKeptIdentical"], f.get("nestedKeptHigher", 0),
                                f.get("nestedKeptLower", 0), f.get("nestedKeptAtGaussian", 0))
                out("  %-15s %-4s %s" % (T, SHORT.get(m, m), text))
    roi = comp.get("roi")
    if roi:
        out("\nROI level (share of the ROIs with p <= %g saying %s better / %s better), previous "
            "-> this [the previous run's nested fallback]; per-fold sign flips at their floor"
            % (roi["alpha"], sa, sb))
        for key, by_n in roi["results"].items():
            for n, by_t in by_n.items():
                cells = []
                for T, x in by_t.items():
                    if x["previous"] is None or x["this"] is None:
                        continue
                    fl = "floorA" in x["this"]
                    ka, kb = ("floorA", "floorB") if fl else ("A", "B")

                    def ab(y):
                        return "-" if y is None else "%.0f/%.0f" % (100 * y[ka], 100 * y[kb])
                    cells.append("%s %s -> %s [%s]" % (SHORT.get(T, T), ab(x["previous"]),
                                                      ab(x["this"]), ab(x["previousFallback"])))
                out("  %-27s %4s  %s" % (key.replace("|", " "), n, "   ".join(cells)))
        out("  ROI statistic (signflip dR2w mean: the ROI's mean dcvR2), median over the ROIs, "
            "previous -> this:")
        by_n = roi["results"].get("signflip|dR2w|mean", {})
        for n, by_t in by_n.items():
            out("    n=%-4s %s" % (n, "   ".join(
                "%s %s" % (SHORT.get(T, T), _arrow((x["previous"]["statistic"],
                                                    x["this"]["statistic"]), "%+.4f"))
                for T, x in by_t.items() if x["previous"] and x["this"])))
    if any(r["recovery"] for r in comp["truths"].values()):
        out("\nParameter recovery (the truth model fitted), previous -> this: Pearson r, median "
            "|error| (log10 ratio for positive ones)")
        for T, r in comp["truths"].items():
            if not r["recovery"]:
                continue
            out("  truth %s: %s" % (T, "; ".join(
                "%s r %s, |err| %s" % (k, _arrow((q["previous"]["pearson"], q["this"]["pearson"]),
                                                 "%.2f"),
                                       _arrow((q["previous"]["absError"], q["this"]["absError"])))
                for k, q in r["recovery"].items())))
    if any(r["claims"] for r in comp["truths"].values()):
        out("\nWhat the fitted models claim (median of the folds' medians), previous -> this")
        for T, r in comp["truths"].items():
            out("  truth %-15s %s" % (T, "; ".join(
                "%s %s %s" % (SHORT.get(k.split(" ")[0], k.split(" ")[0]), k.split(" ", 1)[1],
                              _arrow(x, "%.3g")) for k, x in r["claims"].items())))
    out("\nRun time (the fits: wall seconds per voxel, all folds, with the run's workers; ms per "
        "voxel, fold and worker in brackets; the whole run's seconds per voxel)")
    for run in ("previous", "this"):
        t = comp["time"][run]
        out("  %-8s %s worker(s): %s; whole %.1f s per voxel (%.1f min for %i voxels)" % (
            run, "/".join(str(w) for w in t["workers"]) or "?", ", ".join(
                "%s %.2f s [%.0f]%s" % (SHORT.get(m, m), x["secondsPerVoxel"],
                                        x["msPerVoxelFoldWorker"],
                                        " (nested start)" if x["nested"] else "")
                for m, x in t["models"].items()),
            t["secondsPerVoxel"], t["seconds"] / 60.0, t["voxels"]))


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


def _check_nested_constraints(plans, nested_models):
    """The Gaussian's plan -- the reference fit, given to ``nested_models`` as their nested
    start -- must have the constraints the driver gives a model's nested Gaussian
    (fit.nested_params_info: the model's own on x, y and the width; with the default
    constraints pRF_gaussian's own), so that its fold fits are the nested starts the driver
    would fit (SystemExit otherwise)."""
    import numpy as np
    from mrpytools.analysis.prf import fit as F
    for m in nested_models:
        want = F.nested_params_info(plans[m].params_info)
        for key in ("minParams", "maxParams", "initParams"):
            a = np.ravel(np.asarray(plans[GAUSSIAN].params_info[key], dtype=float))
            b = np.ravel(np.asarray(want[key], dtype=float))
            if a.shape != b.shape or not np.array_equal(a, b):
                raise SystemExit("(%s) the Gaussian's %s (%s) are not %s's on x, y and the "
                                 "width (%s): it would not be the nested Gaussian the driver "
                                 "fits for %s" % (TOOL, key, a.tolist(), m, b.tolist(), m))


def run(args) -> int:
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    t_start = time.time()
    info = ER.machine_info()
    workers = args.workers or ER._usable_cpus()
    previous = load_previous(args.compare_with) if args.compare_with else None
    piece_truths = args.only_truths or args.truth_models
    truths = load_truths(args.truths, piece_truths)
    tdoc = truths["doc"]
    session = args.session or tdoc["settings"].get("session")
    if not session or not os.path.isfile(os.path.join(os.path.expanduser(session),
                                                      "mrSession.mat")):
        session = TR.DEFAULT_SESSION if args.session is None else args.session
    if not session:
        raise SystemExit("(%s) --session: the truths' session is not there; give the session "
                         "folder (or set %s, or give it in tests/local_data_paths.json)"
                         % (TOOL, TR.SESSION_ENV))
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
    ftps = {m: fit_type_params(m, args.algorithm, not args.full_prefit,
                               None if m == GAUSSIAN else
                               args.nested_start if m in args.fit_models else "off")
            for m in dict.fromkeys(args.truth_models + args.fit_models)}
    double = all(bool(F.fit_in_double(f)) for f in ftps.values())
    stim = _stim_double(scan.stim) if double else scan.stim
    scan.stim = None
    op = M.prepare_stim(stim, double=double)
    del stim
    # (the nested start: the models whose fits start from the Gaussian's fold fit too; the
    # Gaussian's plan -- the reference fit -- then shared by their plans, prepared and fitted
    # once per fold: module docstring, "The nested start")
    nested_models = [m for m in args.fit_models if m != GAUSSIAN and F.nested_start_applies(
        ftps[m], M.prf_model_name(m), op, ci, 0)]
    if nested_models and GAUSSIAN not in args.fit_models:
        raise SystemExit("(%s) --nested-start %s fits %s from the Gaussian's fold fit too: "
                         "'%s' must be among --fit-models (it is that Gaussian)"
                         % (TOOL, args.nested_start, ", ".join(nested_models), GAUSSIAN))
    plans = {}
    for m in sorted(ftps, key=lambda m: m != GAUSSIAN):
        plans[m] = CV.prepare_cv(op, ci, ftps[m], labels=labels, k=args.folds,
                                 frame_period=scan.frame_period, junk_frames=scan.junk,
                                 **({"model": M.GAUSSIAN_MODEL} if m == GAUSSIAN and nested_models
                                    else {"gaussian": plans[GAUSSIAN]} if m in nested_models
                                    else {}))
    plans = {m: plans[m] for m in ftps}
    if [m for m in args.fit_models if plans[m].nested] != nested_models:
        raise SystemExit("(%s) the nested start applies to %s, the plans say %s" % (
            TOOL, nested_models, [m for m in args.fit_models if plans[m].nested]))
    _check_nested_constraints(plans, nested_models)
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
          "prefit, %i worker(s), noise x %g; %s" % (
              args.start, stop - 1, design.total, args.n, ", ".join(args.truth_models),
              "; this piece only %s" % ", ".join(piece_truths) if args.only_truths else "",
              len(s_list), ", ".join(args.fit_models), args.algorithm,
              "full" if args.full_prefit else "quick", workers, args.noise_scale,
              nested_text({"nestedStart": args.nested_start, "nestedModels": nested_models})),
          flush=True)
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
    results, strengths, timings, won = cross_validate(plans, args.fit_models, series, workers,
                                                      warn, drives=drives, names=names)
    t_fit = time.time() - t0
    for m in args.fit_models:
        for v, res, st in zip(voxels, results[m], strengths[m] or [None] * len(voxels)):
            v["fits"][m] = cv_record(res, names[m], st)
    record_nested(voxels, won)
    settings = {"truthsKey": truths["key"], "truthsVoxels": len(truths["voxels"]),
                "session": session, "group": group,
                "scan": scan_num, "truthModels": args.truth_models, "fitModels": args.fit_models,
                "compare": args.compare, "nullTruth": NULL_TRUTH, "n": args.n, "seed": args.seed,
                "noiseScale": args.noise_scale, "quickPrefit": not args.full_prefit,
                "algorithm": args.algorithm, "hrfType": LIBRARY, "folds": args.folds,
                "stimulusDouble": double, "roiSizes": args.roi_sizes,
                "roiResamples": args.roi_resamples, "paramNames": names,
                "nestedStart": args.nested_start, "nestedModels": nested_models,
                "fitTypeParams": {k: v for k, v in ftps[args.fit_models[0]].items()
                                  if k not in ("rfType",)}}
    voxels = _jsonable(voxels)
    summary = summarize(voxels, settings, roi=whole and not args.no_roi)
    print_summary(summary, settings)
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
           "seconds": time.time() - t_start, "warnings": warnings}
    if previous is not None:
        doc["comparison"] = compare_runs(doc, previous[1], previous[0], roi="roi" in summary)
        print_comparison(doc["comparison"])
    for msg, count in warnings.items():
        print("  (said %i times) %s" % (count, msg))
    after = TR.snapshot([session])
    changes = TR.snapshot_changes(before, after)
    print("\nThe session: %s" % (
        "unchanged (%i files and folders, sizes and modification times)" % len(after)
        if not changes else "CHANGED: " + "; ".join(changes[:20])), flush=True)
    doc.update(dataUnchanged=not changes, dataChanges=changes)
    ER._save(_jsonable(doc), args.out or _default_out())
    return 1 if changes else 0


def merge(args) -> int:
    """Join the JSONs of pieces of one design (the same settings): their synthetic voxels (one
    record per s; a repeated one must be identical), one summary with the ROI level. A merged
    file may be given too (its pieces are listed as its own were): --merge of a merged file alone
    prints its report again."""
    docs = []
    previous = load_previous(args.compare_with) if args.compare_with else None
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
    if previous is not None:
        doc["comparison"] = compare_runs(doc, previous[1], previous[0], roi=not args.no_roi)
        print_comparison(doc["comparison"])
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
                         "there, else the folder the environment variable %s or "
                         "tests/local_data_paths.json names)" % TR.SESSION_ENV)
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
    ap.add_argument("--nested-start", default=NESTED_DEFAULT, choices=NESTED_VALUES,
                    help="the fitted models' nestedStart (default %s: every model that contains "
                         "the Gaussian also fitted from the Gaussian's fold fit, the better end "
                         "kept -- the setting of the comparison; off: the usual start only, as "
                         "the first run; auto: as the driver, on for divNorm-neural only)"
                         % NESTED_DEFAULT)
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
    ap.add_argument("--compare-with", default=None, metavar="JSON",
                    help="another run's or merge's JSON of this tool: the two side by side on "
                         "the synthetic voxels both hold (with a run or with --merge)")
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
