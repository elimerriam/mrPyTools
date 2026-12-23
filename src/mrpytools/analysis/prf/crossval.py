"""Cross-validation of pRF models across runs -- the machinery of notes/08_prf_model_comparison.md
(the user's decisions of 2026-12-04: cross-validation across runs as the primary criterion, 4
stratified folds, the score cvR2 with the training amplitude and cvr next to it, a model-recovery
simulation first). Library code: the model-recovery simulation (tools/) and the pRF driver's
cross-validated mode (driver.py, pRFGUI's crossval) use it; nothing here touches ``mlr``, a view
or Qt except :func:`scan_run_labels`, which reads a view.

**The design.** The runs of a concatenation are the independent units: each fold holds out some
runs, fits every voxel on the other runs -- the whole of a pRF run's fit, pRFFit as the driver
calls it: the prefit (with hrfType 'GLMsingle library' the joint prefit over the 20 HRFs), the
shape grid where the model has one, the nonlinear fit, the HRF re-check -- and predicts the
held-out runs with the fold's parameters and HRF. Per voxel and fold:

* ``beta`` -- the training amplitude: scaleAndOffset's slope (``pinv([m 1])*y``, clipped at 0 as
  pRFv2's ``max(beta(1),0)``) of the training series ``y`` on the training model time course
  ``m`` (the unscaled model of the training sub-concatenation, with the fold's params and
  hrfIndex): the same numbers as getModelResidual's scaleAndOffset at the fitted parameters
  (tests/test_prf_crossval.py checks ``beta*m + offset`` against pRFFit's getModelResponse, bit
  for bit);
* per held-out run ``yhat = beta*m_run + mean(y_run)`` -- ``m_run`` the run's unscaled model
  time course as pRFv2 makes it (the run's own stimulus, its concatenation filtering --
  applyConcatFiltering with its hipassfilter / projection -- or, with applyFiltering off, its
  mean removed), ``y_run`` the run's series as pRFFit treats it; ``SSres = sum((y-yhat)^2)``,
  ``SStot = sum((y-mean(y))^2)``, ``n``, the run's correlation ``r = corr(y, m)`` (of the
  unscaled m: independent of beta, so negative where the slope was clipped at 0); and a flag
  for a prediction that is not finite or explodes ("Exploding predictions" below);
* pooled over all held-out frames of all folds (each run is held out once): ``cvR2 = 1 - sum
  SSres / sum SStot`` -- the primary score, which can be negative and charges a model whose
  amplitude does not generalize -- and ``cvr``, the correlation of the held-out frames after each
  run's own demeaning with their predictions ``beta*m``. Within one fold beta cancels: there cvr
  is the pooled within-run correlation of the fold's held-out runs (his folds hold out two: both
  runs' demeaned frames against their m, pooled -- not the mean of the runs' r), scale-free;
  across folds the training amplitude puts each fold's model in the data's units (each fold's
  parameters give its model time courses their own scale -- a CSS exponent by orders of
  magnitude: one of his voxels' four CSS folds had models of RMS 1 to 8.5 --, so the raw models
  pooled would mix scales: there CSS's cvr came out 0.74 against 0.89 with beta*m and per-run r
  of 0.84 to 0.94); a scale error common to all folds is cvR2's to charge. cvr is NaN where every
  prediction pooled is 0 -- beta 0 in every fold pooled (training series that anti-correlate
  with the model: the slope clipped at 0), where cvR2 is 0 (each run's mean predicted) -- as a
  correlation with a constant is undefined; kept so (cvR2 scores such a voxel; a 0 would claim
  a correlation that was never computed). Per stimulus type and per label the same pooled over
  their runs.

**Run labels and stratified folds** (:func:`run_labels`, :func:`scan_run_labels`,
:func:`stratified_folds`). His sessions mix wedges, rings and bars: each run's label says its
stimulus type and direction group -- from its stimfile where it says it (mglRetinotopy's
``stimulus.stimulusType``: 1 wedges, 2 rings, 3 bars, 4 barsTask, 5 barsFix; for wedges and rings
``stimulus.direction``, +1 or -1; for bars the directions its trials swept, the task's barAngle
values without the blanks, -1, and the bar width where the stimfile records stimulus.barWidth:
runs of bars of different widths get different labels), else from the stimulus images (the frame
count: runs of one protocol have one length; runs with equal image sequences always share a
label), labels given by
the caller taking precedence. The folds spread each label's runs over the folds as evenly as
possible, and within that each stimulus type's, so that every training set holds every label
wherever the label has two runs or more (a label with one run is missing from exactly one
training set, the fold that holds it out), every stimulus type with two runs or more even where
its runs carry different labels (wedges(+1) and wedges(-1) are never held out together), and
every test set the same mix; a balance report says where that does not hold (explicit folds). His
session (Concatenation 1 = Raw 1-8): wedges(+1), wedges(-1), rings(+1), rings(-1) and four bar
runs that each swept 0, 45, ..., 315 degrees (in different orders) -> the folds {1, 5}, {2, 6},
{3, 7}, {4, 8}: each holds out one wedge/ring run and one bar run.

**Sub-concatenations** (:func:`sub_concatenation`): a subset of a concatenation's runs as a
concatenation of its own -- the stimulus operator of those runs (sharing the full operator's
frames, no copy), pRFFit's concatInfo (``n``, ``runTransition`` renumbered; the per-run
``hipassfilter``, ``projection``, ``junkFrames``, ``totalJunkedFrames``, ``filename``, ``path``,
``nifti`` of the chosen runs; ``whichScan`` renumbered to the new run numbers, ``whichVolume``
kept; ``isConcat``, ``filterType`` kept; ``cvRuns``, the runs' numbers in the full concatenation,
added) and the runs' frame indices. Every step of a model time course is per run (the run's
stimulus products, the HRF convolution, the junk frames the model drops, the run's filter and
mean), so the full concatenation's model time course restricted to the runs equals the
sub-concatenation's **bit for bit when the runs share pRFFit's stimulus grid and time step**:
pRFFit computes every run with the FIRST run's stimX / stimY and samples the HRF at the first
run's stimDeltaT = median(diff(stim{1}.t)). His runs share the grid (192 x 108) but their time
steps -- from the frame grabs -- differ (1.49996954 to 1.49997193 s), so a sub-concatenation that
does not start with run 1 samples the HRF at another step. Measured on his stimulus, relative to
the model's scale, its model time courses differ from the full concatenation's restricted ones
by 4.7e-7 to 6.7e-7 for a training sub-concatenation (his fold 1's, runs 2-4 and 6-8) and by
1.9e-6 to 2.6e-6 for a held-out run (each predicted alone, with its own time step) -- the order
of single-precision rounding of the stimulus products; a sub-concatenation that starts with run
1 (the training runs of his folds 2-4, held-out run 1) is equal bit for bit. A ``SubConcat``
records the step it uses.

**The plan** (:func:`prepare_cv` -> :class:`CVPlan`, one :class:`CVFold` per fold): the full
concatenation's stimulus operator (models.prepare_stim, in double for 'levenberg-marquardt' as
the driver's), the folds' training and held-out sub-concatenations, and per fold -- once for all
voxels, computed by :meth:`CVFold.prepare` and released by :meth:`CVFold.release`, one fold at a
time if the caller wants -- pRFFit's first call on the training sub-concatenation (returnPrefit:
the prefit computed from the training runs alone, the paramsInfo, the concatInfo the voxels' calls
get). Memory: the prefit dominates -- canonical: grid points x training frames float64; the
GLMsingle library's joint prefit 20 x grid points x training frames float32 (his session's folds:
7623 x 933 frames -> 0.57 GB each, against 0.76 GB for the full concatenation's 1244 frames; with
quickPrefit 196 points, 15 MB). :meth:`CVFold.memory` and :meth:`CVPlan.memory_report` say it
before anything is computed.

**Fitting** in this process (:meth:`CVFold.fit`, :func:`cv_voxel`), or in the worker processes
of a :class:`~mrpytools.analysis.prf.pool.FitPool` (many voxels: :func:`cross_validate` does all
of the following for several models)::

    plan = prepare_cv(stim, concat_info, fit_type_params, labels=labels, k=4, frame_period=1.5)
    per_voxel = [[] for _ in series]                      # series: voxels x the full frames
    for fold in plan.folds:
        fold.prepare()                                    # the training prefit (0.57 GB: above)
        with FitPool(fold.static(len(series)), n_workers) as pool:
            done = pool.run(fold.tasks(series), cancelled=lambda: False)
        fold.release()                                    # (evaluate needs no prefit: below)
        for k, one in enumerate(fit_results(done)):       # (params, hrfIndex, r2) per voxel
            per_voxel[k].append(fold.evaluate(series[k], *one) if one else fold.failed())
    scores = [combine_folds(r) for r in per_voxel]        # cvR2, cvr, per run, per type

``fold.static(n)`` is the static data the workers fit with (a pool.FitStatic, as the driver's:
the training sub-concatenation's operator, concatInfo, prefit, paramsInfo, the run's choices --
model, power, precision, lean objective -- and the module switches), ``fold.tasks(series)`` the
workers' tasks (the training frames of each voxel's series); the evaluation needs only the
fitted parameters and is cheap (model time courses, no fit). (With the nested start each voxel's
result also has its nestedStartWon, which :func:`fit_results` passes on as a fourth value and
evaluate keeps in the fold's result.)

**The port's nested start** (fit.py, "The nested start"; :func:`prepare_cv`): where the
fitTypeParams' nestedStart turns it on (as the driver reads it: 'on', or 'auto' for
'divNorm-neural' with levenberg-marquardt or nelder-mead-bnd), each fold also fits the voxel's
circular Gaussian on its training runs and the model from the Gaussian's point as well as from
its usual start, keeping the better end -- the plan's ``gaussian`` (a plan of rfType 'gaussian'
with the same folds) prepares the Gaussian's training prefit with the fold, ``fold.static``
carries it to the workers, ``fold.release`` frees it. Two models on the same voxels share one
Gaussian per fold::

    css = prepare_cv(op, ci, ftp_css, labels=labels, frame_period=1.5)       # nestedStart 'on'
    dnn = prepare_cv(op, ci, ftp_dnn, labels=labels, frame_period=1.5, gaussian=css.gaussian)
    for fa, fb in zip(css.folds, dnn.folds):
        fa.prepare(); fb.prepare()                        # the Gaussian's prefit computed once
        g = fa.gaussian_fit(series)                       # the Gaussian, once per fold
        a, b = fa.fit(series, nested=g), fb.fit(series, nested=g)
        fa.release(); fb.release()

(In a FitPool, through ``fold.static()``, the Gaussian's prefit is still computed once per fold,
but each model's workers fit every voxel's Gaussian again -- the same pRFFit call, the same
numbers, its cost once per model; :func:`cross_validate` gives the workers the Gaussian's fold
fits with the tasks instead.) No leakage there either: the Gaussian's fold fit sees the fold's
training runs only, and a fold refuses a Gaussian fit made on other runs.

**What the scores are computed from** -- no leakage of held-out data: the training call sees the
training frames only (its prefit is computed from the training runs' stimulus, its series from
the training frames, its concatInfo has the training runs' entries only; the HRF is chosen on
them, the amplitude beta fitted on them); a held-out run enters only its own prediction.
tests/test_prf_crossval.py changes a held-out run's data, its stimulus, and its concatInfo
entries (hipassfilter, projection, junkFrames, totalJunkedFrames) and checks that every trained
parameter, hrfIndex, beta and the training prefit stay the same bit for bit; and it checks each
held-out run's prediction against pRFFit's getModelResponse on that run alone (with its junk
frames, filter and projection), bit for bit.

**The series** as pRFFit treats it (:func:`treated_series`): a concatenation's (its concatInfo has
hipassfilter) as it is; one without hipassfilter divided by its mean, its linear trend and mean
taken out, times 100 (pRFFit's percentTSeries) -- of the frames pRFFit is given: the training
frames in the training call, each held-out run's frames alone for its prediction. A
concatenation's own junk frames are 0 (concatTSeries removes the component scans' junk frames and
records them per run in concatInfo.junkFrames / totalJunkedFrames, which the models use per run:
totalJunkedFrames by default, each model file's own rule with ``matlab=True``).

**Exploding predictions** (:data:`EXTREME_FACTOR`): R2 has no lower bound, so one held-out run
whose prediction explodes can dominate an ROI mean (one voxel of 100 at R2 = -250 on one run
moves that run's ROI mean by 2.5) -- and divNorm with the GLMsingle library has poles (notes/08,
"divNorm with the HRF library"): a fold's parameters can be pole-free on its training runs and
not on a held-out run. :meth:`CVFold.evaluate` flags each held-out run whose prediction beta*m is
not finite ('nonfinite') or peaks above EXTREME_FACTOR times the training prediction's peak
('extreme'; its ``peakRatio`` is kept); :func:`combine_folds` lists a voxel's flagged runs;
:func:`run_means` gives robust ROI summaries (median, trimmed mean) and leaves out voxels with a
failed fold or a non-finite prediction by default. Which summary to use -- and whether to leave
out flagged voxels, which favours the model whose predictions explode -- is the simulation's
question.

**Statistics** (:func:`run_differences`, :func:`run_means`, :func:`sign_flip_test`,
:func:`corrected_t_test`): per held-out run the difference of two models' scores
``dR2 = R2_A - R2_B`` (each from the run's SSres / SStot) and its SStot-weighted form
``dR2w = n_runs * (SSres_B - SSres_A) / S`` (S: the sum of SStot over all runs), whose mean over
a voxel's runs is the pooled ``dcvR2`` exactly (the mean of the unweighted dR2 is not, and can
differ from it in sign: a run with little variance weighs as much as one with much); per fold
the same pooled over the fold's held-out runs; ROI summaries per run (or fold) over voxels; the
exact two-sided sign-flip test of the runs' mean -- per run (2^n sign flips: 8 runs 256, smallest
p 2/256 = 1/128) or per block of runs, each run's fold (a fold's runs flipped together: 4 folds
16 sign patterns, smallest p 2/16 = 0.125, so it can never reach 0.05) --; and Nadeau &
Bengio's corrected resampled t test of the folds' differences (variance factor 1/k +
n_test/n_train, k - 1 df: Nadeau & Bengio 2003, Mach Learn 52:239-281, as Bouckaert & Frank 2004
use it for k-fold cross-validation).

**Caveat: the held-out runs are not independent replications**, for two reasons: the runs a fold
holds out (two in his folds) share that fold's fitted parameters, HRF and amplitude (within-fold
pairing: whatever a fold's fit got wrong, it got wrong for all of its runs), and the folds'
training sets overlap (each run is in k-1 of them); there is no unbiased estimator of a
cross-validation score's variance (Bengio & Grandvalet 2004, J Mach Learn Res 5:1089-1105). Both
make the per-run sign-flip test anti-conservative: in a toy null of his layout (8 runs, 4 folds,
per-run differences = a fold effect + run noise) its false-positive rate at p <= 0.05 was 0.045
without fold effects, 0.07 / 0.11 / 0.16 with fold-effect SDs of 0.5 / 1 / 2 times the run noise,
and 0.16 / 0.33 with fold effects of SD 0.5 / 1 correlated 2/3 (the share of training runs two of
his folds have in common). The fold-level flips respect the pairing, not the overlap; the
corrected t test's correction is a heuristic for the overlap (derived for random subsampling)
with k - 1 = 3 df; in the same toy with correlated fold effects of SD 1 both still rejected more
often than their level (0.36 at the floor 0.125, 0.10 at 0.05). **So the nominal p of the per-run
test is not to be reported as such**, nor are the others' without their measured calibration:
the model-recovery simulation (notes/08, section 5) measures the actual error rates of each test
at the ROI level through the full pipeline, and across-subject tests remain the primary
inference.

**For the model-recovery simulation**: (1) :func:`treated_series` passes a concatenation's series
(its concatInfo has hipassfilter) through as they are -- pRFFit takes them as concatTSeries
detrended and high-pass filtered them, run by run --, so synthetic series must be made like the
real ones: each run's noise (whatever is not the model, which pRFFit filters itself) detrended
and high-pass filtered as concatTSeries did, e.g. with models.apply_concat_filtering(noise,
concat_info, run) -- pRFFit's filtering of the model: the linear trend, the run's hipassfilter
and projection, the mean --, or the noise keeps slow drifts the real data do not have. (2) In the
FitPool loop above, release the fold before evaluating its voxels: :meth:`CVFold.evaluate` needs
only the fitted parameters, not the prefit (the same results, bit for bit: tested), which frees
the prefit (0.57 GB with the library's full grid) a voxel loop sooner.

**The driver's cross-validated mode** (driver.py, "Cross-validation"; pRFGUI's crossval box with
the port's rows crossvalFolds and crossvalFullFit): per scan :func:`prepare_cv` of the scan's
stimulus operator, concatInfo, fitTypeParams and constraints, the labels its stimfiles give
(:func:`scan_run_labels`) and the folds prepare made (and said, with :func:`memory_report`'s
numbers); per fold :meth:`CVFold.prepare`, the voxels' training frames fitted through the
driver's blocks and pool (pool.fit_voxels' ``rows`` hook, :meth:`CVFold.static`; with the nested
start the Gaussian's fold first -- prepared, its voxels fitted, released --, its fits carried to
the model's workers by the tasks, as :func:`cross_validate` does, the model's fold prepared
without it: ``gaussian=False``), :meth:`CVFold.evaluate` of each voxel's held-out runs from the
block's full series, written into the scan's :class:`CVStore` as each block comes in,
:meth:`CVFold.release`; then :meth:`CVStore.record` -- the folds pooled per voxel as
:func:`combine_folds` pools them -- into the scan's d: the same numbers as :func:`cv_voxel` and
:func:`cross_validate` (through :func:`cv_store`) for the same voxels and plan, bit for bit.
:func:`check_scan` says before any plan is made what :func:`prepare_cv` would refuse. The
model-recovery simulation (tools/prf_model_comparison_sim.py) runs :func:`cross_validate`.

**The record** (:func:`cv_store`, :func:`cv_load`): a cross-validated scan's d keeps its plan and
its voxels' results in one field, ``d.crossValidation`` (signature.CV_FIELD) -- plain arrays and
cells only, no struct-valued field (MATLAB loads it; its mrParamsDisp would break on structs of
structs), voxels along the second axis in d.linearCoords' order, as d.params (parameters x
voxels): the plan's fields (:data:`CV_PLAN_FIELDS`), which signature.py compares (k, folds,
planVersion, fullDataFit; the labels are information only), then the per-voxel arrays of fields.py's
table CV_VOXEL_FIELDS, which saveAnalysis' Merge joins along the voxels (merge.py). A gaussian
analysis of 6 voxels of a concatenation of four runs -- wedges clockwise and counter-clockwise,
rings expanding and contracting -- in 2 folds (tests/test_prf_cv_app.py's session)::

    planVersion           1.0
    k                     2.0
    folds                 1 x 2 cell of 1 x m double: [1 3], [2 4]
    labels                1 x 4 cell: 'wedges(-1)' 'wedges(+1)' 'rings(+1)' 'rings(-1)'
    runType               1 x 4 cell: 'wedges' 'wedges' 'rings' 'rings'
    foldOfRun             [1 2 1 2]
    fullDataFit           True (logical)
    cvR2                  1 x 6   [0.408 0.419 0.362 0.433 0.424 0.352]
    cvr                   1 x 6   [0.639 0.647 0.602 0.658 0.651 0.594]
    SSres, SStot, R2, r   4 x 6   (row i: run i, held out by fold foldOfRun(i))
    flagged               4 x 6   0 (FLAG_CODES: 1 'nonfinite', 2 'extreme')
    foldParams            3 x 6 x 2   (x, y, rfWidth of each fold's fit)
    foldHrfIndex          2 x 6   NaN (the canonical HRF; with the library 1-20)
    foldBeta, foldOffset  2 x 6
    foldTrainR2           2 x 6
    foldFailed            2 x 6   logical
    foldNestedStartWon    2 x 6   NaN (no nested start; with it 1 / 0)

:func:`cv_load` gives back per voxel the dicts :func:`run_differences` and :func:`run_means`
take (the runs with their SSres, SStot, R2, r, fold, type and flag; cvR2; cvr; the folds;
failedFolds; the flagged runs; cvR2 per stimulus type and label; given the scan's d, each voxel's
linear coordinate, to line up two analyses' voxels) -- :func:`run_differences` of two scans'
loaded records gives what it gives for their :func:`combine_folds` results, bit for bit, also
through a MAT file.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from ...io.matfile import MatStruct, MatStructArray, is_empty
from . import fit as F
from . import hrflibrary as HL
from . import models as M
from .pool import FitPool, FitStatic, NestedGaussian, first_call, fit_voxel

__all__ = ["STIMULUS_TYPES", "BAR_TYPES", "PER_RUN_FIELDS", "PER_FRAME_FIELDS", "run_labels",
           "stimfile_label", "image_labels", "scan_run_labels", "label_key", "label_type",
           "stratified_folds", "check_folds", "balance_report", "SubConcat",
           "sub_concatenation", "run_frames", "treated_series", "check_scan", "prepare_cv",
           "CVPlan", "CVFold", "memory_report", "fit_results", "combine_folds", "cv_voxel",
           "cross_validate", "cv_store", "CVStore", "cv_load", "cv_plan_fields", "run_differences",
           "run_means", "sign_flip_test", "corrected_t_test", "MAX_SIGN_FLIP_RUNS",
           "CHUNK_VOXELS", "EXTREME_FACTOR", "CV_PLAN_VERSION", "CV_PLAN_FIELDS", "FLAG_CODES",
           "RUN_FIELDS", "FOLD_FIELDS", "RUN_MEAN_STATS"]

_log = logging.getLogger(__name__)

#: mglRetinotopy's ``stimulus.stimulusType`` (mglRetinotopy.m: wedges=1, rings=2, bars=3,
#: barsTask=4, barsFix=5)
STIMULUS_TYPES = {1: "wedges", 2: "rings", 3: "bars", 4: "barsTask", 5: "barsFix"}

#: The types whose trials sweep bars in directions (the task's parameter.barAngle).
BAR_TYPES = ("bars", "barsTask", "barsFix")

#: concatInfo's fields with one entry per run (concatTSeries: filename, path, nifti, junkFrames,
#: hipassfilter, projection; first_fit_concat_info / pRFFit: totalJunkedFrames), which a
#: sub-concatenation keeps for its runs.
PER_RUN_FIELDS = ("hipassfilter", "projection", "junkFrames", "totalJunkedFrames", "filename",
                  "path", "nifti")

#: concatInfo's fields with one entry per frame (whichScan renumbered, whichVolume kept).
PER_FRAME_FIELDS = ("whichScan", "whichVolume")

#: Voxels per worker task of :meth:`CVFold.tasks` (the driver's CHUNK_VOXELS).
CHUNK_VOXELS = 4

#: The most runs :func:`sign_flip_test` enumerates (2^24 sign flips, in chunks).
MAX_SIGN_FLIP_RUNS = 24

#: A held-out run's prediction beta*m is flagged 'extreme' (:meth:`CVFold.evaluate`) where its
#: largest |value| exceeds this many times the training prediction's largest |value|. One order
#: of magnitude: with stratified folds every training set holds the held-out run's stimulus type,
#: so a model that generalizes peaks on a held-out run near its training peak (the training peak
#: is a maximum over several runs; the tests' synthetic experiment gives ratios of 0.4 to 1.03);
#: a ratio of 10 means a response no training frame came near -- a pole (divNorm's denominator
#: crossing 0 with an undershooting HRF) or a nonlinearity running away -- and an R2 of that run
#: far below 0. The flag only reports (``peakRatio`` is kept for a threshold of the simulation's
#: own).
EXTREME_FACTOR = 10.0

#: The version of a cross-validated scan's plan and record (:func:`cv_store`: d.crossValidation's
#: ``planVersion``): the rules its folds follow (:func:`stratified_folds`, the scores of
#: :meth:`CVFold.evaluate`, the pooling of :func:`combine_folds`) and its layout. signature.py
#: compares it -- fits of two versions are not joined in one analysis.
CV_PLAN_VERSION = 1

#: d.crossValidation.flagged's codes of :meth:`CVFold.evaluate`'s flags (0: not flagged)
FLAG_CODES = {"nonfinite": 1, "extreme": 2}
_FLAG_NAMES = {code: name for name, code in FLAG_CODES.items()}

#: d.crossValidation's plan fields (:func:`cv_store`), in its order; its per-voxel arrays follow
#: them (fields.py CV_VOXEL_FIELDS)
CV_PLAN_FIELDS = ("planVersion", "k", "folds", "labels", "runType", "foldOfRun", "fullDataFit")

#: How many sub-concatenations' call contexts a plan keeps (its folds' training and held-out
#: ones, and a few made ad hoc; beyond it the kept ones are dropped and made again as needed).
_MAX_CONTEXTS = 64


def _quiet(_msg):
    pass


def _size_text(nbytes) -> str:
    """Bytes as '0.57 GB' (from 1 GB / 10**9 down to 0.1 GB) or '14.6 MB'."""
    return "%.2f GB" % (nbytes / 1e9) if nbytes >= 1e8 else "%.1f MB" % (nbytes / 1e6)


def _num(x, default=None):
    if x is None:
        return default
    try:
        a = np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        return default
    return float(a[0]) if a.size else default


def _rows(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


# ==============================================================================================
# 1. run labels
# ==============================================================================================
def label_key(label) -> str:
    """The stratification label of a run label (a :func:`run_labels` dict: its ``key``; a string:
    itself)."""
    if isinstance(label, dict):
        return str(label["key"])
    return str(label)


def label_type(label) -> str:
    """The stimulus type of a run label (a dict's ``type``; a string: its text before the first
    '(' -- 'bars(0,90)' -> 'bars' --, or all of it)."""
    if isinstance(label, dict):
        return str(label["type"])
    text = str(label)
    head = text.split("(", 1)[0].strip()
    return head or text


def _directions_text(angles) -> str:
    return ",".join("%g" % a for a in angles)


def _task_phase(task, i):
    from ...mlab import as_cell_items
    tasks = as_cell_items(task) if task is not None else []
    if i > len(tasks) or tasks[i - 1] is None:
        return None, tasks
    phases = as_cell_items(tasks[i - 1])
    return (phases[0] if phases else None), tasks


def stimfile_label(stimfile, *, disp=None):
    """What a stimfile says about its run, or None when it does not say: a dict with ``type``
    (:data:`STIMULUS_TYPES` of mglRetinotopy's ``stimulus.stimulusType``), ``directions`` (wedges
    and rings: their ``stimulus.direction``, '+1' or '-1'; bars: the directions their trials
    swept -- the task's barAngle values (getTaskParameters' per-trial values, else the task's
    parameter) without the blanks (-1), sorted, comma-separated), ``sequence`` (bars: the trials'
    barAngles in order, blanks included), ``barWidth`` (bars: ``stimulus.barWidth`` in degrees,
    None where the stimfile has none), ``key`` ('wedges(+1)', 'bars(0,45,90)', and with a bar
    width 'bars(0,45,90; width 1.25)': runs of bars of different widths are different stimuli, so
    that stratified folds spread each width) and
    ``stimfile`` (its file name). ``stimfile``: a path, or a loaded stimfile (a struct with
    myscreen, task, stimulus: viewGet 'stimfile''s). The task is the stimfile's task made by one of
    stimulus.PRF_TASK_NAMES (mglRetinotopy and its relatives), as pRFFit's checkStimfile finds it;
    a stimfile with no such task or no stimulusType says nothing."""
    import os

    from .stimulus import PRF_TASK_NAMES, getStimfile
    disp = disp or _quiet
    try:
        s = getStimfile(stimfile, disp=disp)
    except Exception as e:  # noqa: BLE001  (an unreadable file says nothing)
        disp("(crossval) could not read stimfile %s: %s" % (stimfile, e))
        return None
    if s is None or "stimulus" not in s or "task" not in s:
        return None
    task_num = None
    for i_task in (1, 2):
        phase, _ = _task_phase(s.task, i_task)
        fname = phase.get("taskFilename") if phase is not None and hasattr(phase, "get") else None
        if isinstance(fname, str) and fname in PRF_TASK_NAMES:
            task_num = i_task
    stimulus = s.stimulus
    stype = _num(stimulus.get("stimulusType") if hasattr(stimulus, "get") else None)
    if task_num is None or stype is None or int(stype) not in STIMULUS_TYPES:
        return None
    kind = STIMULUS_TYPES[int(stype)]
    name = ""
    ms = s.get("myscreen")
    if isinstance(stimfile, (str, os.PathLike)):
        name = os.path.basename(os.fspath(stimfile))
    elif ms is not None and hasattr(ms, "get") and ms.get("stimfile") is not None:
        name = os.path.basename(str(ms.get("stimfile")))
    out = {"type": kind, "directions": "", "sequence": None, "stimfile": name}
    if kind in BAR_TYPES:
        seq = None
        try:
            from ...analysis.stimvol import get_task_parameters
            from ...mlab import as_cell_items
            e = get_task_parameters(ms, as_cell_items(s.task)[task_num - 1])
            e = e[0] if isinstance(e, list) else e
            par = e.get("parameter")
            if par is not None and "barAngle" in par:
                seq = _rows(par.barAngle)
        except Exception:  # noqa: BLE001  (the task's own parameter below)
            seq = None
        if seq is None:
            phase, _ = _task_phase(s.task, task_num)
            par = phase.get("parameter") if phase is not None else None
            if par is not None and "barAngle" in par:
                seq = _rows(par.barAngle)
        if seq is None or seq.size == 0:
            return None
        angles = sorted({float(a) for a in seq if a >= 0})
        out["directions"] = _directions_text(angles)
        out["sequence"] = [float(a) for a in seq]
        width = _num(stimulus.get("barWidth") if hasattr(stimulus, "get") else None)
        out["barWidth"] = float(width) if width is not None and math.isfinite(width) else None
    else:
        direction = _num(stimulus.get("direction"), 1.0)
        out["directions"] = "%+d" % int(direction)
    if out.get("barWidth") is not None:
        out["key"] = "%s(%s; width %g)" % (kind, out["directions"], out["barWidth"])
    else:
        out["key"] = "%s(%s)" % (kind, out["directions"])
    return out


def image_labels(stim) -> list:
    """The fallback labels from the stimulus images (the stim cell: one struct with ``im`` per
    run): per run a dict with ``type`` 'unknown', ``directions`` its frame count ('168 frames'),
    ``key`` 'unknown(168 frames)' -- runs of one protocol have one length -- and ``imageClass``
    (1-based: runs whose image sequences are equal share it; equal sequences have equal frame
    counts, so they always share the key)."""
    runs = M._cell_list(stim.stim if isinstance(stim, M.StimOperator) else stim)
    classes = []
    out = []
    for st in runs:
        im = np.asarray(st["im"] if hasattr(st, "__getitem__") else st.im)
        n = int(im.shape[2]) if im.ndim >= 3 else 1
        cls = None
        for j, ref in enumerate(classes):
            if ref.shape == im.shape and np.array_equal(ref, im, equal_nan=True):
                cls = j + 1
                break
        if cls is None:
            classes.append(im)
            cls = len(classes)
        out.append({"type": "unknown", "directions": "%i frames" % n,
                    "key": "unknown(%i frames)" % n, "imageClass": cls, "frames": n})
    return out


def run_labels(n_runs=None, *, stimfiles=None, stim=None, labels=None, disp=None) -> list:
    """Per run (1-based, in the concatenation's order) its label, a dict: ``run``, ``type``,
    ``directions``, ``key`` (what :func:`stratified_folds` groups by), ``source`` ('explicit',
    'stimfile' or 'images'), and where known ``sequence`` (bars), ``stimfile``, ``frames``,
    ``imageClass``. In order of precedence: ``labels`` given by the caller (a list with one string
    or None per run, or a dict {run: string}: the string is the key, its type the text before its
    first '(', :func:`label_type`); what the run's stimfile says (``stimfiles``: one path or
    loaded stimfile -- or None -- per run, :func:`stimfile_label`); the fallback from the stimulus
    images (``stim``: the stim cell or a StimOperator, :func:`image_labels`). A run that none of
    them labels gets 'unknown'."""
    disp = disp or _quiet
    files = list(stimfiles) if stimfiles is not None else None
    stims = M._cell_list(stim.stim if isinstance(stim, M.StimOperator) else stim) \
        if stim is not None else None
    n = n_runs
    if n is None:
        for seq in (files, stims, labels if isinstance(labels, (list, tuple)) else None):
            if seq is not None:
                n = len(seq)
                break
    if n is None:
        raise ValueError("(crossval) run_labels needs n_runs, stimfiles, stim or labels")
    n = int(n)
    for name, seq in (("stimfiles", files), ("stim", stims)):
        if seq is not None and len(seq) != n:
            raise ValueError("(crossval) %i runs, but %i %s" % (n, len(seq), name))
    given = {}
    if isinstance(labels, dict):
        given = {int(k): v for k, v in labels.items()}
    elif labels is not None:
        if len(labels) != n:
            raise ValueError("(crossval) %i runs, but %i labels" % (n, len(labels)))
        given = {i + 1: v for i, v in enumerate(labels)}
    fallback = image_labels(stims) if stims is not None else None
    out = []
    for i in range(1, n + 1):
        lab = None
        if given.get(i) is not None:
            text = label_key(given[i])
            lab = {"type": label_type(text), "directions": "", "key": text, "source": "explicit"}
        if lab is None and files is not None and files[i - 1] is not None:
            got = stimfile_label(files[i - 1], disp=disp)
            if got is not None:
                lab = dict(got, source="stimfile")
        if lab is None and fallback is not None:
            lab = dict(fallback[i - 1], source="images")
        if lab is None:
            lab = {"type": "unknown", "directions": "", "key": "unknown", "source": "none"}
        lab["run"] = i
        if fallback is not None:
            lab.setdefault("frames", fallback[i - 1]["frames"])
            lab.setdefault("imageClass", fallback[i - 1]["imageClass"])
        out.append(lab)
    return out


def scan_run_labels(v, scan_num, group_num=None, *, stim=None, labels=None, disp=None) -> list:
    """:func:`run_labels` of a scan of a view: its runs (concatInfo.n; one for a scan that is not a
    concatenation) and their stimfiles (viewGet 'stimFileName': one per run of a concatenation;
    an average's first, as pRFFit's checkStimForAverages keeps the first scan's stimulus).
    ``stim``: the scan's stim cell for the image fallback (optional). Reads only."""
    from ...core.view import view_get
    if group_num is None:
        group_num = view_get(v, "curGroup")
    ci = view_get(v, "concatInfo", scan_num, group_num)
    n = int(_num(ci.get("n"), 1)) if ci is not None and not is_empty(ci) else 1
    names = view_get(v, "stimFileName", scan_num, group_num)
    if names is None:
        names = []
    elif isinstance(names, str):
        names = [names]
    names = list(names)
    if len(names) == n:
        files = names
    elif n == 1 and names:
        files = names[:1]
    else:
        (disp or _log.warning)("(crossval) scan %s has %i runs and %i stimfiles: the stimfiles are "
                               "not used for its labels" % (scan_num, n, len(names)))
        files = [None] * n
    return run_labels(n, stimfiles=files, stim=stim, labels=labels, disp=disp)


# ==============================================================================================
# 2. stratified folds
# ==============================================================================================
def check_folds(folds, n_runs) -> list:
    """Explicit folds validated: ``folds`` a list of k >= 2 lists of runs (1-based) held out --
    together a partition of 1..n_runs (every run in exactly one fold), every fold holding out at
    least one run, every training set (the runs a fold does not hold out) non-empty. Returns them
    as sorted lists of ints, in the order given. ValueError otherwise (also for a run that is not
    a finite whole number)."""
    n = int(n_runs)
    out = []
    for f in folds:
        try:
            vals = np.ravel(np.asarray(f, dtype=float))
        except (TypeError, ValueError):
            raise ValueError("(crossval) fold %r: runs must be whole numbers" % (f,)) from None
        if not np.all(np.isfinite(vals)) or np.any(vals != np.round(vals)):
            raise ValueError("(crossval) fold %r: runs must be whole numbers" % (f,))
        out.append(sorted(int(r) for r in vals))
    if len(out) < 2:
        raise ValueError("(crossval) cross-validation needs at least 2 folds, not %i" % len(out))
    seen = [r for f in out for r in f]
    if sorted(seen) != list(range(1, n + 1)):
        dup = sorted({r for r in seen if seen.count(r) > 1})
        missing = sorted(set(range(1, n + 1)) - set(seen))
        extra = sorted({r for r in seen if not 1 <= r <= n})
        raise ValueError("(crossval) the folds are no partition of runs 1-%i (repeated: %s, "
                         "missing: %s, out of range: %s)" % (n, dup, missing, extra))
    for k, f in enumerate(out, 1):
        if not f:
            raise ValueError("(crossval) fold %i holds out no run" % k)
        if len(f) >= n:
            raise ValueError("(crossval) fold %i holds out every run: its training set is empty"
                             % k)
    return out


def balance_report(labels, folds) -> dict:
    """How balanced folds are: ``folds`` (lists of held-out runs, 1-based) of runs labelled
    ``labels`` (one per run: :func:`run_labels` dicts or strings). Returns a dict: ``folds`` -- per
    fold ``fold`` (1-based), ``test`` (its held-out runs), ``testLabels``, ``train`` --;
    ``groups`` -- per label key ``runs``, ``type``, ``perFold`` (how many of its runs each fold
    holds out), ``missingFromTraining`` (the folds whose training set lacks it: all of its runs
    held out there) --; ``types`` -- the same per stimulus type (``runs``, ``perFold``,
    ``missingFromTraining``); ``even`` (every label's runs spread as evenly as possible: its
    per-fold counts differ by at most 1), ``complete`` (no label with two runs or more missing
    from any training set; a label with one run is missing from one), ``typeComplete`` (no
    stimulus type with two runs or more missing from any training set -- always possible together
    with ``even``: a label with two runs or more spread evenly is never held out whole, and the
    single-run labels of one type can go to different folds; a type with one run is missing from
    one training set, unavoidably), ``balanced`` (all three) and ``text`` (a printable summary,
    its last line saying whether the folds are balanced and if not why)."""
    keys = [label_key(lab) for lab in labels]
    types = [label_type(lab) for lab in labels]
    n = len(keys)
    k = len(folds)
    all_runs = set(range(1, n + 1))
    fold_rows = []
    for f, test in enumerate(folds, 1):
        fold_rows.append({"fold": f, "test": list(test),
                          "testLabels": [keys[r - 1] for r in test],
                          "train": sorted(all_runs - set(test))})
    groups = {}
    for r, key in enumerate(keys, 1):
        groups.setdefault(key, {"runs": [], "type": types[r - 1]})["runs"].append(r)
    even = True
    complete = True
    for key, g in groups.items():
        per = [sum(1 for r in test if keys[r - 1] == key) for test in folds]
        g["perFold"] = per
        g["missingFromTraining"] = [f + 1 for f, test in enumerate(folds)
                                    if all(r in test for r in g["runs"])]
        if max(per) - min(per) > 1:
            even = False
        if len(g["runs"]) >= 2 and g["missingFromTraining"]:
            complete = False
        if len(g["runs"]) == 1 and len(g["missingFromTraining"]) > 1:
            complete = False                  # (cannot happen for a partition; kept explicit)
    tgroups = {}
    for r, t in enumerate(types, 1):
        tgroups.setdefault(t, {"runs": []})["runs"].append(r)
    type_complete = True
    for t, g in tgroups.items():
        g["perFold"] = [sum(1 for r in test if types[r - 1] == t) for test in folds]
        g["missingFromTraining"] = [f + 1 for f, test in enumerate(folds)
                                    if all(r in test for r in g["runs"])]
        if len(g["runs"]) >= 2 and g["missingFromTraining"]:
            type_complete = False
    lines = ["%i folds of %i runs (%i labels):" % (k, n, len(groups))]
    for row in fold_rows:
        lines.append("  fold %i holds out run%s %s: %s" % (
            row["fold"], "s" if len(row["test"]) > 1 else "",
            ", ".join(str(r) for r in row["test"]), "; ".join(row["testLabels"])))
    for key, g in groups.items():
        miss = g["missingFromTraining"]
        lines.append("  %s: run%s %s%s" % (
            key, "s" if len(g["runs"]) > 1 else "", ", ".join(str(r) for r in g["runs"]),
            (" -- missing from the training set of fold%s %s" % (
                "s" if len(miss) > 1 else "", ", ".join(str(f) for f in miss))) if miss else
            " -- in every training set"))
    lost = {t: g["missingFromTraining"] for t, g in tgroups.items() if g["missingFromTraining"]}
    lines.append("  every stimulus type in every training set" if not lost else
                 "  stimulus types missing from training sets: " + "; ".join(
                     "%s (fold %s%s)" % (t, ", ".join(str(f) for f in fs),
                                         "; its only run" if len(tgroups[t]["runs"]) == 1
                                         else "") for t, fs in lost.items()))
    balanced = even and complete and type_complete
    why = [text for ok, text in ((even, "a label's runs not spread evenly"),
                                 (complete, "a label with two runs or more missing from a "
                                            "training set"),
                                 (type_complete, "a stimulus type with two runs or more missing "
                                                 "from a training set")) if not ok]
    lines.append("  balanced: every label spread evenly, every label and stimulus type with two "
                 "runs or more in every training set" if balanced else
                 "  not balanced: " + "; ".join(why))
    return {"folds": fold_rows, "groups": groups, "types": tgroups, "even": even,
            "complete": complete, "typeComplete": type_complete, "balanced": balanced,
            "text": "\n".join(lines)}


def stratified_folds(labels, k=4, *, folds=None) -> dict:
    """Deterministic folds over runs, stratified by label and stimulus type: ``labels`` one per
    run (1-based order; :func:`run_labels` dicts -- their ``key`` and ``type`` -- or strings, whose
    type is :func:`label_type`'s). Each label's runs are spread over the folds as evenly as
    possible -- the labels with the most runs first (then by their first run), each run to the
    fold that holds out the fewest of its label's runs so far, then the fewest of its stimulus
    type's runs, then the fewest runs, then the lowest number -- so that a label with two runs or
    more is in every training set, a label with fewer runs than folds is held out by some folds
    only (missing from exactly one training set when it has one run), and a stimulus type with
    two runs or more is in every training set even where its runs carry different labels (the
    type's count breaks the ties among the folds its label leaves open: wedges(+1) and
    wedges(-1), one run each, go to different folds); the folds are numbered by their first run.
    The report's ``balanced`` holds for every plan made here (label-level evenness and
    completeness by the first key, type completeness by the second). ``folds``: explicit folds
    instead (validated, :func:`check_folds`; ``k`` is then their number; the report says how
    balanced they are). Returns a dict: ``k``, ``folds`` (per fold its held-out runs, sorted),
    ``train`` (per fold its training runs), ``labels`` (the keys), ``report``
    (:func:`balance_report`)."""
    keys = [label_key(lab) for lab in labels]
    types = [label_type(lab) for lab in labels]
    n = len(keys)
    if folds is not None:
        out = check_folds(folds, n)
    else:
        k = int(k)
        if k < 2:
            raise ValueError("(crossval) cross-validation needs at least 2 folds, not %i" % k)
        if n < k:
            raise ValueError("(crossval) %i folds need at least %i runs; this scan has %i"
                             % (k, k, n))
        groups = {}
        for r, key in enumerate(keys, 1):
            groups.setdefault(key, []).append(r)
        order = sorted(groups.values(), key=lambda runs: (-len(runs), runs[0]))
        assign = [[] for _ in range(k)]
        for runs in order:
            for r in runs:
                key = keys[r - 1]
                typ = types[r - 1]
                f = min(range(k), key=lambda j: (sum(1 for q in assign[j] if keys[q - 1] == key),
                                                 sum(1 for q in assign[j] if types[q - 1] == typ),
                                                 len(assign[j]), j))
                assign[f].append(r)
        out = sorted((sorted(a) for a in assign), key=lambda a: a[0])
        out = check_folds(out, n)
    all_runs = set(range(1, n + 1))
    return {"k": len(out), "folds": out, "train": [sorted(all_runs - set(f)) for f in out],
            "labels": keys, "report": balance_report(labels, out)}


# ==============================================================================================
# 3. sub-concatenations
# ==============================================================================================
def run_frames(concat_info) -> list:
    """Each run's frames in the concatenation (0-based index arrays) from its runTransition."""
    rt = np.asarray(concat_info.get("runTransition"), dtype=float).reshape(-1, 2)
    return [np.arange(int(a) - 1, int(b), dtype=np.int64) for a, b in rt]


class SubConcat:
    """Some runs of a concatenation as a concatenation of their own (:func:`sub_concatenation`):
    ``runs`` (1-based run numbers in the full concatenation, ascending), ``stim`` (their
    StimOperator, sharing the full operator's frames), ``concat_info`` (pRFFit's concatInfo of the
    runs), ``frames`` (0-based indices of their frames in the full concatenation), ``time_step``
    (the stimDeltaT pRFFit uses for it: median(diff(t)) of its first run's stimulus times) and
    ``same_grid`` (its first run's stimulus grid -- the one pRFFit computes every run with -- is
    the full concatenation's first run's)."""

    __slots__ = ("runs", "stim", "concat_info", "frames", "time_step", "same_grid")

    def __init__(self, runs, stim, concat_info, frames, time_step, same_grid):
        self.runs = tuple(runs)
        self.stim = stim
        self.concat_info = concat_info
        self.frames = frames
        self.time_step = time_step
        self.same_grid = same_grid

    @property
    def n_frames(self) -> int:
        return int(self.frames.size)

    def __repr__(self):
        return "SubConcat(runs=%s, frames=%i)" % (list(self.runs), self.n_frames)


def _take_runs(value, idx0, n_runs):
    """A per-run field's entries of the runs ``idx0`` (0-based), in their order: a cell (object
    array, kept 1 x m), a list, a struct array (a 1 x 1 struct for one run) or a numeric array
    with one value per run (kept a row); a value that is not one per run is kept as it is (one
    value for every run)."""
    if isinstance(value, MatStructArray):
        if len(value) != n_runs:
            return value
        elems = [value[i] for i in idx0]
        return elems[0] if len(elems) == 1 else MatStructArray(elems, value.fieldnames)
    if isinstance(value, (list, tuple)):
        return [value[i] for i in idx0] if len(value) == n_runs else value
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            items = list(value.ravel(order="F"))
            if len(items) != n_runs:
                return value
            out = np.empty((1, len(idx0)), dtype=object)
            for j, i in enumerate(idx0):
                out[0, j] = items[i]
            return out
        if value.size == n_runs and n_runs > 1:
            return value.ravel(order="F")[list(idx0)].reshape(1, -1).copy()
    return value


def _sub_operator(op, runs):
    """The StimOperator of the runs (1-based) of ``op``, sharing its arrays: each run's x, y, t
    and frames, and for a double operator on single frames its double copies (the operator's
    matrices, made once on ``op``) -- StimOperator.from_arrays, no copy."""
    d = {}
    for j, i in enumerate(runs, 1):
        st = op.stim[i - 1]
        for name in ("x", "y", "t", "im"):
            d["%s%i" % (name, j)] = st[name]
        if op.double and np.asarray(st["im"]).dtype == np.float32:
            d["mat%i" % j] = op.matrix(i)
    return M.StimOperator.from_arrays(d)


def sub_concatenation(stim, concat_info, runs) -> SubConcat:
    """The runs ``runs`` (1-based, any order: taken ascending) of a concatenation as a
    concatenation of their own (module docstring, "Sub-concatenations"): ``stim`` the full
    concatenation's stim cell or StimOperator (one stimulus per run), ``concat_info`` its pRFFit
    concatInfo (driver.first_fit_concat_info's: with isConcat and totalJunkedFrames). The
    concatInfo's per-run fields (:data:`PER_RUN_FIELDS`) are taken for the runs, ``whichScan``
    renumbered, ``whichVolume`` kept for their frames, ``n`` and ``runTransition`` renumbered,
    every other field kept; ``cvRuns`` (1 x m, the runs' numbers in the full concatenation) is
    added. ValueError for a run out of range, a repeated run, runs whose stimulus grids differ in
    shape from the first run's (pRFFit computes every run with its first run's grid)."""
    op = stim if isinstance(stim, M.StimOperator) else M.prepare_stim(stim)
    ci = concat_info
    n_runs = int(_num(ci.get("n"), 1))
    rt = np.asarray(ci.get("runTransition"), dtype=float).reshape(-1, 2)
    if rt.shape[0] != n_runs or len(op) != n_runs:
        raise ValueError("(crossval) the concatInfo has %i runs (runTransition %i rows), the "
                         "stimulus %i" % (n_runs, rt.shape[0], len(op)))
    sel = sorted(int(r) for r in runs)
    if not sel or len(set(sel)) != len(sel) or sel[0] < 1 or sel[-1] > n_runs:
        raise ValueError("(crossval) runs %s: each of 1-%i at most once" % (list(runs), n_runs))
    idx0 = [r - 1 for r in sel]
    lens = (rt[:, 1] - rt[:, 0] + 1).astype(np.int64)
    frames_all = run_frames(ci)
    frames = np.concatenate([frames_all[i] for i in idx0])
    total = int(rt[-1, 1]) if rt.size else 0
    x0 = np.asarray(op.stim[0]["x"])
    y0 = np.asarray(op.stim[0]["y"])
    for i in idx0:
        if np.shape(op.stim[i]["x"]) != x0.shape or np.shape(op.stim[i]["y"]) != y0.shape:
            raise ValueError("(crossval) run %i's stimulus grid (%s) is not run 1's (%s): pRFFit "
                             "computes every run of a concatenation with its first run's grid"
                             % (i + 1, np.shape(op.stim[i]["x"]), x0.shape))
    first = op.stim[idx0[0]]
    same_grid = bool(np.array_equal(np.asarray(first["x"]), x0)
                     and np.array_equal(np.asarray(first["y"]), y0))
    out = MatStruct()
    for key, value in ci.items():
        if key == "n":
            out.n = float(len(sel))
        elif key == "runTransition":
            ends = np.cumsum(lens[idx0])
            out.runTransition = np.column_stack([ends - lens[idx0] + 1, ends]).astype(float)
        elif key == "whichScan":
            out.whichScan = np.concatenate(
                [np.full(int(lens[i]), j + 1.0) for j, i in enumerate(idx0)]).reshape(1, -1)
        elif key == "whichVolume":
            wv = np.asarray(value, dtype=float).ravel()
            out.whichVolume = wv[frames].reshape(1, -1) if wv.size == total else value
        elif key in PER_RUN_FIELDS:
            out[key] = _take_runs(value, idx0, n_runs)
        else:
            out[key] = value
    out.cvRuns = np.asarray(sel, dtype=float).reshape(1, -1)
    time_step = M.median(np.diff(_rows(first["t"])))
    return SubConcat(sel, _sub_operator(op, sel), out, frames, time_step, same_grid)


def treated_series(series, concat_info, junk_frames=0, *, warn=None) -> np.ndarray:
    """A voxel's series as pRFFit treats it (fit.py's pRFFit): a concatenation's -- its concatInfo
    has hipassfilter -- as it is; otherwise pRFFit's percentTSeries (fit.percent_tseries_linear:
    divided by its mean, the linear trend and the mean taken out, times 100); then the first
    ``junk_frames`` frames dropped (a concatenation's are 0)."""
    ts = np.asarray(series, dtype=float).ravel()
    if "hipassfilter" not in concat_info:
        ts = F.percent_tseries_linear(ts, warn=warn or _quiet)
    nj = int(_num(junk_frames, 0) or 0)
    return ts[nj:] if nj else ts


# ==============================================================================================
# 4. the plan: the folds' sub-concatenations and first calls
# ==============================================================================================
def _scale_coefficients(m, y):
    """scaleAndOffset's coefficients of ``y`` on the model ``m`` (models.scale_and_offset, the same
    operations): ``pinv([m 1])*y``, the slope clipped at 0 (NaN -> 0) -- (slope, offset); (NaN,
    NaN) for a model with NaN or Inf (which scaleAndOffset leaves unscaled)."""
    m = np.asarray(m, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if np.any(np.isnan(m)) or np.any(np.isinf(m)):
        return float("nan"), float("nan")
    design = np.column_stack([m, np.ones(m.size)])
    beta = M.pinv(design) @ y
    b0 = beta[0]
    b0 = 0.0 if b0 != b0 else max(b0, 0.0)
    return float(b0), float(beta[1])


def fit_results(task_results) -> list:
    """The pool's worker results as :meth:`CVFold.evaluate`'s arguments: ``task_results`` what
    pool.FitPool.run returns for :meth:`CVFold.tasks` -- per task pool.fit_task's (results,
    messages), each voxel's result None or a pool.VoxelFit -- flattened to one entry per voxel,
    in the tasks' order: None or (params, hrfIndex or None, r2), with the nested start (params,
    hrfIndex or None, r2, nestedStartWon: 1.0 / 0.0 / NaN), which ``fold.evaluate(series, *one)``
    keeps in the fold's result."""
    out = []
    for res, _msgs in task_results:
        for one in res:
            if one is None:
                out.append(None)
                continue
            k = one.hrf_index
            if k is not None and k != k:
                k = None                            # (no library HRF)
            got = (np.asarray(one.params, dtype=float).ravel(), k, float(one.r2))
            if one.nested_start_won is not None:
                got += (float(one.nested_start_won),)   # (the nested start's nestedStartWon)
            out.append(got)
    return out


def _memory_row(fold, train_frames, fit_type_params, nested) -> dict:
    """One fold's row of a memory report, before its prefit is computed (:meth:`CVFold.memory`
    adds what it knows once computed): its training frames, the prefit grid (7623 points, 196
    with quickPrefit), with hrfType 'GLMsingle library' 20 HRFs in float32, else float64, the
    prefit's bytes and -- with the nested start -- the Gaussian's prefit of the same size."""
    quick = fit_type_params.get("quickPrefit")
    n_grid = int(_num(F.prefit_grid(quick if quick is not None else 0).n))
    T = int(train_frames)
    lib = HL.hrf_type(fit_type_params) == HL.LIBRARY
    prefit_bytes = (HL.LIBRARY_SIZE * n_grid * T * 4) if lib else n_grid * T * 8
    return {"fold": int(fold), "trainFrames": T, "gridPoints": n_grid,
            "hrfs": HL.LIBRARY_SIZE if lib else None, "dtype": "float32" if lib else "float64",
            "prefitBytes": prefit_bytes, "nestedBytes": prefit_bytes if nested else 0,
            "computed": False}


def _memory_summary(rows, hrf_type, sequential=False) -> dict:
    """A memory report of the folds' ``rows`` (:func:`_memory_row`'s): the largest prefit (one
    fold at a time), all folds' together and a printable ``text``. ``sequential``: the nested
    start's Gaussian prefit of a fold is let go before the fold's own is computed (the driver's
    cross-validated mode: the model's workers get the Gaussian's fits with their tasks), so one
    fold's peak is the larger of the two, not their sum."""
    def peak(r):
        return max(r["prefitBytes"], r["nestedBytes"]) if sequential else \
            r["prefitBytes"] + r["nestedBytes"]
    big = max(peak(r) for r in rows)
    tot = sum(r["prefitBytes"] + r["nestedBytes"] for r in rows)
    lines = ["prefit per fold (%s, %i grid points%s):" % (
        hrf_type, rows[0]["gridPoints"],
        ", %i HRFs, float32" % HL.LIBRARY_SIZE if rows[0]["hrfs"] else ", float64")]
    gauss = ("before it the nested start's Gaussian prefit, %s, let go before it is computed"
             if sequential else "+ %s: the nested start's Gaussian prefit")
    for r in rows:
        lines.append("  fold %i: %i training frames, %s%s" % (
            r["fold"], r["trainFrames"], _size_text(r["prefitBytes"]),
            " (%s)" % (gauss % _size_text(r["nestedBytes"])) if r["nestedBytes"] else ""))
    lines.append("  one fold at a time: %s; all folds at once: %s" % (_size_text(big),
                                                                     _size_text(tot)))
    return {"folds": rows, "maxBytes": big, "totalBytes": tot, "text": "\n".join(lines)}


def memory_report(concat_info, folds, fit_type_params, *, nested=False, sequential=False) -> dict:
    """:meth:`CVPlan.memory_report`'s numbers and text before any plan is made -- no stimulus
    operator, no prefit: what the driver's prepare says before anything is computed --, for the
    folds ``folds`` (per fold the runs it holds out, 1-based) of a concatenation
    (``concat_info``: its runTransition) fitted with ``fit_type_params`` (hrfType, quickPrefit);
    ``nested``: with the nested start's Gaussian prefit of each fold; ``sequential``: that prefit
    let go before the fold's own is computed (the driver's mode; :func:`_memory_summary`)."""
    frames = [int(f.size) for f in run_frames(concat_info)]
    rows = []
    for i, test in enumerate(folds, 1):
        held = {int(r) for r in test}
        train = sum(n for r, n in enumerate(frames, 1) if r not in held)
        rows.append(_memory_row(i, train, fit_type_params, nested))
    return _memory_summary(rows, HL.hrf_type(fit_type_params), sequential)


class CVFold:
    """One fold of a :class:`CVPlan`: ``index`` (1-based), ``test_runs`` (held out), ``train_runs``,
    ``train`` (the training runs' :class:`SubConcat`), ``tests`` (one SubConcat per held-out run),
    ``first`` (pRFFit's first call on the training runs once :meth:`prepare` ran: its prefit,
    paramsInfo, concatInfo; None after :meth:`release`)."""

    def __init__(self, plan, index, test_runs, train_runs):
        self.plan = plan
        self.index = int(index)
        self.test_runs = tuple(int(r) for r in test_runs)
        self.train_runs = tuple(int(r) for r in train_runs)
        self.train = sub_concatenation(plan.op, plan.concat_info, self.train_runs)
        self.tests = [sub_concatenation(plan.op, plan.concat_info, (r,)) for r in self.test_runs]
        self.first = None

    def __repr__(self):
        return "CVFold(%i: test %s, train %s%s)" % (self.index, list(self.test_runs),
                                                    list(self.train_runs),
                                                    ", prepared" if self.prepared else "")

    @property
    def prepared(self) -> bool:
        return self.first is not None

    @property
    def gaussian(self):
        """The fold of the plan's circular Gaussian (:attr:`CVPlan.gaussian`: the port's nested
        start) with this fold's runs, or None when the plan's nested start is off."""
        g = self.plan.gaussian
        return None if g is None else g.folds[self.index - 1]

    # -- the training first call -----------------------------------------------------------------
    def prepare(self, *, progress=None, gaussian=True):
        """pRFFit's first call on the training sub-concatenation, as the driver's per scan
        (returnPrefit; concatInfoIsOwn): the prefit computed from the training runs' stimulus
        alone -- with hrfType 'GLMsingle library' the joint prefit --, the paramsInfo (the plan's)
        and the concatInfo the voxels' calls get; with the nested start on also the circular
        Gaussian's on the same runs (its fold's :meth:`prepare`: once, also when another plan
        shares the Gaussian). Once; returns the fold. ``progress``: pRFFit's (called while the
        prefit computes; raise there to cancel). ``gaussian`` False: this fold's own first call
        only, not the Gaussian's -- for a caller that fitted the voxels' Gaussians first and
        released the Gaussian's fold, and gives this fold's fits the Gaussian's fits with the
        tasks (:meth:`static` with ``gaussian`` False; the driver's cross-validated mode)."""
        g = self.gaussian
        if g is not None and gaussian:
            g.prepare(progress=progress)
        if self.first is not None:
            return self
        p = self.plan
        first = first_call(self.train.stim, self.train.concat_info, p.fit_type_params,
                           p.params_info, scan=p.scan, frame_period=p.frame_period,
                           junk_frames=0.0, matlab=p.matlab, model=p.model,
                           literal_power=p.literal_power, double=p.double, disp=p.disp,
                           warn=p.warn, progress=progress or p.progress)
        if first is None:
            raise RuntimeError("(crossval) pRFFit's first call on fold %i's training runs gave "
                               "nothing (no stimulus)" % self.index)
        self.first = first
        return self

    def release(self):
        """Let the fold's first call go (its prefit: the bulk of a fold's memory) and the training
        operator's per-fit constants of the lean objective (a fresh operator over the same
        frames) -- with the nested start the Gaussian's fold's too (shared with another plan:
        release after both plans' fits, or give their folds' fits the Gaussian's fit).
        :meth:`prepare` computes them again."""
        self.first = None
        self.plan._contexts.pop(id(self.train), None)
        self.train = sub_concatenation(self.plan.op, self.plan.concat_info, self.train_runs)
        g = self.gaussian
        if g is not None:
            g.release()

    def _need(self):
        if self.first is None:
            raise RuntimeError("(crossval) fold %i is not prepared: call fold.prepare() first"
                               % self.index)
        return self.first

    def memory(self) -> dict:
        """The fold's memory, before or after :meth:`prepare`: ``trainFrames``, ``gridPoints``
        (7623, or 196 with quickPrefit), ``hrfs`` (20 with the library, else None), ``dtype``,
        ``prefitBytes`` (the prefit's model responses: 20 x grid points x frames float32 with the
        library, grid points x frames float64 otherwise), ``nestedBytes`` (with the nested start
        the circular Gaussian's prefit, of the same size; else 0), ``computed`` and, once
        computed, ``actualBytes`` (the prefit's own size, the Gaussian's included). The stimulus
        operators share the full concatenation's frames (no copy)."""
        p = self.plan
        g = self.gaussian
        out = _memory_row(self.index, self.train.n_frames, p.fit_type_params, g is not None)
        out["computed"] = self.first is not None
        if self.first is not None:
            got = 0
            for first in (self.first, None if g is None else g.first):
                mr = first.prefit.get("modelResponse") if first is not None and \
                    first.get("prefit") is not None else None
                got += int(np.asarray(mr).nbytes) if mr is not None else 0
            out["actualBytes"] = got
        return out

    # -- the worker pool ---------------------------------------------------------------------------
    def _fit_static(self, first, n_voxels=1, group_name="", nested=None) -> FitStatic:
        """The pool.FitStatic of this fold's voxels' calls (``first``: its first call)."""
        p = self.plan
        return FitStatic(stim=self.train.stim, concat_info=first.concatInfo, prefit=first.prefit,
                         params_info=first.paramsInfo, fit_type_params=p.fit_type_params,
                         frame_period=p.frame_period, junk_frames=0.0, scan=p.scan,
                         group_name=group_name, n=int(n_voxels), matlab=p.matlab,
                         model=p.model, literal_power=bool(p.literal_power),
                         double=bool(p.double), lean=bool(p.lean), nested=nested)

    def static(self, n_voxels=1, *, group_name="", gaussian=True) -> FitStatic:
        """The static data of a pool.FitPool for this fold (a pool.FitStatic, as driver.py's per
        scan: the training operator, concatInfo, prefit and paramsInfo of :meth:`prepare`, the
        plan's fitTypeParams, frame period, model, power, precision and lean objective, the
        module switches as they are now; junk frames 0; with the nested start ``nested``: the
        Gaussian's fold's fitTypeParams, prefit, paramsInfo, concatInfo and model, from which each
        worker fits the voxel's Gaussian first). ``gaussian`` False: ``nested`` None also with
        the nested start -- the tasks carry the voxels' Gaussian fits (pool.fit_task's sixth
        entry), so the Gaussian's fold need not be prepared (:meth:`prepare`)."""
        first = self._need()
        g = self.gaussian
        nested = None
        if g is not None and gaussian:
            gf = g._need()
            nested = NestedGaussian(g.plan.fit_type_params, gf.prefit, gf.paramsInfo,
                                    gf.concatInfo, M.GAUSSIAN_MODEL)
        return self._fit_static(first, n_voxels, group_name, nested)

    def train_series(self, series) -> np.ndarray:
        """The training frames of a voxel's full series (1-D), or of several (voxels x frames)."""
        a = np.asarray(series, dtype=float)
        return a[..., self.train.frames]

    def tasks(self, series, *, coords=None, chunk=CHUNK_VOXELS) -> list:
        """The pool.FitPool tasks of voxels ``series`` (voxels x the full concatenation's frames):
        pool.fit_task's (indices, x, y, z, training series rows), ``chunk`` voxels each.
        ``coords``: (x, y, z) arrays for pRFFit's messages (default 1, 1, 1)."""
        a = np.atleast_2d(np.asarray(series, dtype=float))
        n = a.shape[0]
        if coords is None:
            xs = ys = zs = np.ones(n)
        else:
            xs, ys, zs = (np.asarray(c, dtype=float).ravel() for c in coords)
        rows = a[:, self.train.frames]
        out = []
        for c in range(0, n, int(chunk)):
            sl = slice(c, min(c + int(chunk), n))
            out.append((np.arange(n)[sl], xs[sl], ys[sl], zs[sl], rows[sl]))
        return out

    # -- one voxel ---------------------------------------------------------------------------------
    def gaussian_fit(self, series, *, voxel=None, optim_info=None):
        """The circular Gaussian's fit of a voxel on this fold's training frames -- the nested
        start's (:meth:`fit`'s ``nested``): the fold of the plan's Gaussian (:attr:`gaussian`)
        fits it as :meth:`fit` does, from the training runs alone. A caller fitting two models
        (gaussian-css and divNorm-neural) on the same voxel fits the Gaussian once per fold and
        gives it to both models' folds. RuntimeError when the plan's nested start is off."""
        g = self.gaussian
        if g is None:
            raise RuntimeError("(crossval) fold %i: the plan's nested start is off (no Gaussian "
                               "to fit)" % self.index)
        return g.fit(series, voxel=voxel, optim_info=optim_info)

    def fit(self, series, *, voxel=None, optim_info=None, disp=None, nested=None):
        """pRFFit on the training frames of a voxel's full series (1-D, the full concatenation's
        frames as read from its file), as the driver fits a voxel (pool.fit_voxel with the
        fold's static data): the prefit, the shape grid, the nonlinear fit, the HRF
        re-check -- and with the nested start the fit from the nested Gaussian's point too, the
        better end kept. Returns None when pRFFit gives nothing (a NaN in the series), else a dict:
        ``params`` (1-D), ``hrfIndex`` (the library's 1-20, None with 'canonical'), ``r2`` (the
        fit's in-sample r2), ``r`` (its per-run correlations), ``trainRuns`` and, with a nested
        start, ``nestedStartWon`` (1.0 the nested start's end kept, 0.0 the usual's, NaN no nested
        point) and ``gaussian`` (the Gaussian's fit used). ``nested``: None -- the plan's nested
        start (:attr:`CVPlan.nested`: the Gaussian fitted here by :meth:`gaussian_fit`, or none
        when it is off) --, False -- none --, or the Gaussian's fit of this voxel on this fold's
        training runs (:meth:`gaussian_fit`'s, of this plan or of another plan with the same
        folds: ValueError for one fitted on other runs). ``voxel``: (x, y, z) for its messages;
        ``optim_info``: pRFFit's."""
        first = self._need()
        p = self.plan
        gauss = None
        if nested is None:
            if self.gaussian is not None:
                gauss = self.gaussian_fit(series, voxel=voxel)
                if gauss is None:
                    return None                     # (the same series: a NaN in it)
        elif nested is not False:
            gauss = nested
            runs = gauss.get("trainRuns") if isinstance(gauss, dict) else None
            if runs is not None and [int(r) for r in runs] != list(self.train_runs):
                raise ValueError("(crossval) fold %i trains on runs %s; the Gaussian's fit given "
                                 "as its nested start was fitted on runs %s"
                                 % (self.index, list(self.train_runs), list(runs)))
        x, y, z = (1.0, 1.0, 1.0) if voxel is None else (float(c) for c in voxel)
        one = fit_voxel(self._fit_static(first), self.train_series(series), x, y, z,
                        nested=gauss, disp=disp or p.disp, warn=p.warn, optim_info=optim_info)
        if one is None:
            return None
        got = {"params": one.params, "hrfIndex": one.hrf_index, "r2": one.r2, "r": one.r,
               "trainRuns": list(self.train_runs)}
        if gauss is not None:
            got["nestedStartWon"] = float(one.nested_start_won)
            got["gaussian"] = gauss
        return got

    def failed(self) -> dict:
        """The fold's result for a voxel whose fit gave nothing: its held-out runs listed with NaN
        scores (so that two models' results hold the same runs: :func:`run_differences`), beta
        NaN, ``failed`` true."""
        nan = float("nan")
        runs = []
        for sub in self.tests:
            r = sub.runs[0]
            lab = self.plan.labels[r - 1]
            runs.append({"run": r, "label": label_key(lab), "type": label_type(lab),
                         "n": sub.n_frames, "SSres": nan, "SStot": nan, "R2": nan, "r": nan,
                         "Sy": nan, "Sm": nan, "Smm": nan, "Sym": nan, "peakRatio": nan,
                         "flag": None})
        return self._result(None, None, None, nan, nan, runs)

    def _result(self, params, hrf_index, r2, beta, offset, runs, nested_start_won=None):
        out = {"fold": self.index, "trainRuns": list(self.train_runs),
               "testRuns": list(self.test_runs),
               "params": None if params is None else np.asarray(params, dtype=float).ravel(),
               "hrfIndex": hrf_index, "trainR2": r2, "beta": beta, "offset": offset,
               "failed": params is None, "runs": runs}
        if nested_start_won is not None:
            out["nestedStartWon"] = float(nested_start_won)
        return out

    def evaluate(self, series, params, hrf_index=None, r2=None, nested_start_won=None, *,
                 return_series=False) -> dict:
        """The fold's scores for one voxel fitted with ``params`` (and ``hrf_index``, the library
        HRF: required with hrfType 'GLMsingle library'): the training amplitude ``beta`` and
        ``offset`` (scaleAndOffset of the training series on the training model time course, the
        slope clipped at 0), and per held-out run ``run``, ``label``, ``type``, ``n``, ``SSres``
        (of ``yhat = beta*m + mean(y)``), ``SStot``, ``R2`` (1 - SSres/SStot), ``r`` (corr(y, m),
        of the unscaled m), the sums :func:`combine_folds` pools for cvr (``Sy``: of the demeaned
        y; ``Sm``, ``Smm``, ``Sym``: of the prediction less the run's mean, beta*m; ``SStot`` is the
        sum of the demeaned y squared), ``peakRatio`` (max|beta*m| on the run over max|beta*m| on
        the training runs; NaN where the training prediction is 0 -- beta 0 -- or the prediction
        is not finite) and ``flag``: 'nonfinite' (a NaN or Inf in the run's prediction: SSres and
        R2 are then NaN or infinite), 'extreme' (peakRatio above :data:`EXTREME_FACTOR`: module
        docstring, "Exploding predictions") or None; the scores are kept as computed either way.
        Needs no prefit: a released fold evaluates the same. ``series``: the voxel's full series
        (the full concatenation's frames as read). ``r2``: the fit's in-sample r2, carried along;
        ``nested_start_won``: with the nested start which end the fit kept (:func:`fit_results`'
        fourth value, :meth:`fit`'s 'nestedStartWon'), carried along as the result's
        'nestedStartWon' (absent without it). ``return_series``: each run's ``y`` (as pRFFit
        treats it), ``m`` (unscaled) and ``yhat`` too."""
        p = self.plan
        P = np.asarray(params, dtype=float).ravel()
        k = _hrf_arg(p, hrf_index)
        full = np.asarray(series, dtype=float).ravel()
        y_train = treated_series(full[self.train.frames], self.train.concat_info)
        m_train = p.model_time_course(self.train, P, k)
        beta, offset = _scale_coefficients(m_train, y_train)
        with np.errstate(invalid="ignore", over="ignore"):
            peak_train = float(np.max(np.abs(beta * m_train))) if m_train.size else 0.0
        runs = []
        for sub in self.tests:
            r = sub.runs[0]
            y = treated_series(full[sub.frames], sub.concat_info)
            m = p.model_time_course(sub, P, k)
            yc = y - np.mean(y)
            # (the prediction less the run's mean: also cvr's model -- each fold's model time
            # courses in the data's units through its training amplitude; pooled raw, the folds'
            # parameters would give them different scales, a CSS exponent by orders of magnitude)
            with np.errstate(invalid="ignore", over="ignore"):
                pred = beta * m
                res = yc - pred
                ss_res = float(res @ res)
                ss_tot = float(yc @ yc)
                sm = float(np.sum(pred))
                smm = float(pred @ pred)
                sym = float(yc @ pred)
            with np.errstate(invalid="ignore", divide="ignore"):
                r2_run = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            with np.errstate(invalid="ignore", over="ignore"):
                r_run = float(M.corr(y, m))
            ratio, flag = _peak_flag(pred, peak_train)
            lab = p.labels[r - 1]
            one = {"run": r, "label": label_key(lab), "type": label_type(lab), "n": int(y.size),
                   "SSres": ss_res, "SStot": ss_tot, "R2": float(r2_run),
                   "r": r_run, "Sy": float(np.sum(yc)), "Sm": sm, "Smm": smm,
                   "Sym": sym, "peakRatio": ratio, "flag": flag}
            if return_series:
                one["y"] = y
                one["m"] = m
                one["yhat"] = pred + np.mean(y)
            runs.append(one)
        return self._result(P, None if k is None else float(k), r2, beta, offset, runs,
                            nested_start_won)

    def voxel(self, series, *, voxel=None, return_series=False, optim_info=None, nested=None) \
            -> dict:
        """:meth:`fit` (its ``nested``) then :meth:`evaluate` of one voxel (:meth:`failed` when
        the fit gives nothing)."""
        got = self.fit(series, voxel=voxel, optim_info=optim_info, nested=nested)
        if got is None:
            return self.failed()
        return self.evaluate(series, got["params"], got["hrfIndex"], got["r2"],
                             got.get("nestedStartWon"), return_series=return_series)


def _hrf_arg(plan, hrf_index):
    """The library HRF of an evaluation (1-based int), None with 'canonical'."""
    if plan.hrf_type != HL.LIBRARY:
        if hrf_index is not None and not (isinstance(hrf_index, float) and hrf_index != hrf_index):
            raise ValueError("(crossval) hrfIndex %r given, but the plan's hrfType is 'canonical'"
                             % (hrf_index,))
        return None
    k = HL.check_hrf_index(hrf_index)
    if k is None:
        raise ValueError("(crossval) hrfType 'GLMsingle library': the voxel's hrfIndex (1-%i) is "
                         "needed for its model time courses" % HL.LIBRARY_SIZE)
    return k


def _peak_flag(pred, peak_train) -> tuple:
    """(peakRatio, flag) of a held-out run's prediction ``pred`` (beta*m) against the training
    prediction's largest |value| ``peak_train``: the ratio of the largest |values| (NaN where the
    training peak is 0 or not finite, or the prediction not finite) and the flag -- 'nonfinite'
    (a NaN or Inf in the prediction), 'extreme' (ratio > :data:`EXTREME_FACTOR`) or None."""
    if not np.all(np.isfinite(pred)):
        return float("nan"), "nonfinite"
    peak = float(np.max(np.abs(pred))) if pred.size else 0.0
    if not (peak_train > 0 and math.isfinite(peak_train)):
        return float("nan"), None
    ratio = peak / peak_train
    return ratio, ("extreme" if ratio > EXTREME_FACTOR else None)


class CVPlan:
    """The cross-validation of one scan (:func:`prepare_cv`): ``op`` (the full concatenation's
    StimOperator), ``concat_info``, ``fit_type_params`` (dispFit off), ``params_info``,
    ``frame_period``, ``model``, ``matlab``, ``literal_power``, ``double``, ``lean``,
    ``hrf_type``, ``labels`` (one :func:`run_labels` dict per run), ``split`` (the
    :func:`stratified_folds` dict: folds, balance report), ``folds`` (:class:`CVFold`),
    ``n_runs``, ``n_frames``, ``run_frames``; ``nested`` (the port's nested start: the folds'
    fits also start from the circular Gaussian's fit) and ``gaussian`` (then the CVPlan of
    rfType 'gaussian' with the same folds that fits it -- its own, or one shared with another
    model's plan --; else None)."""

    def __init__(self, op, concat_info, fit_type_params, params_info, split, labels, *,
                 frame_period, scan, model, matlab, literal_power, double, lean, disp, warn,
                 progress, gaussian=None):
        self.op = op
        self.concat_info = concat_info
        self.fit_type_params = fit_type_params
        self.params_info = params_info
        self.split = split
        self.labels = labels
        self.frame_period = frame_period
        self.scan = scan
        self.model = model
        self.matlab = matlab
        self.literal_power = literal_power
        self.double = double
        self.lean = lean
        self.disp = disp
        self.warn = warn
        self.progress = progress
        self.hrf_type = HL.hrf_type(fit_type_params)
        self.run_frames = run_frames(concat_info)
        self.n_runs = len(self.run_frames)
        self.n_frames = int(sum(f.size for f in self.run_frames))
        self._contexts = {}
        self.gaussian = gaussian
        self.nested = gaussian is not None
        self.folds = [CVFold(self, f + 1, test, train)
                      for f, (test, train) in enumerate(zip(split["folds"], split["train"]))]

    def __repr__(self):
        return "CVPlan(%i runs, %i folds: %s%s)" % (self.n_runs, len(self.folds),
                                                    [list(f.test_runs) for f in self.folds],
                                                    ", nested start" if self.nested else "")

    def prepare_all(self):
        """Every fold's first call (:meth:`CVFold.prepare`) -- all prefits in memory at once
        (:meth:`memory_report`)."""
        for f in self.folds:
            f.prepare()
        return self

    def release_all(self):
        for f in self.folds:
            f.release()

    def memory_report(self) -> dict:
        """Per fold :meth:`CVFold.memory`, the largest prefit (one fold at a time) and all folds'
        together -- with the nested start the Gaussian's prefit of each fold included -- with a
        printable ``text`` (the numbers :func:`memory_report` gives before a plan is made)."""
        return _memory_summary([f.memory() for f in self.folds], self.hrf_type)

    # -- model time courses ----------------------------------------------------------------------
    def _context(self, sub):
        """The model time courses' context of ``sub`` (fit.model_context: fitParams as pRFFit's
        parse step and setFitParams make them with the plan's fitTypeParams and paramsInfo, the
        sub-concatenation's concatInfo passed in -- isConcat true --; the stimulus operator, model,
        power and precision of the plan), made once per sub-concatenation."""
        got = self._contexts.get(id(sub))
        if got is not None and got[0] is sub:
            return got[1]
        mc = F.model_context(sub.stim, sub.concat_info, self.fit_type_params, self.params_info,
                             frame_period=self.frame_period, model=self.model,
                             matlab=self.matlab, double=self.double,
                             literal_power=self.literal_power)
        if len(self._contexts) >= _MAX_CONTEXTS:           # (sub-concatenations made ad hoc)
            self._contexts.clear()
        self._contexts[id(sub)] = (sub, mc)
        return mc

    def model_time_course(self, sub, params, hrf_index=None) -> np.ndarray:
        """The model time course of the sub-concatenation ``sub`` (a :class:`SubConcat` of this
        plan) for ``params`` -- unscaled: what pRFFit's getModelResidual computes before
        scaleAndOffset (justGetModel; each run's model resampled where its length is not the
        run's, its concatenation filtering or its mean removed), with the library HRF
        ``hrf_index`` (1-based; required with 'GLMsingle library'), the stimulus products in the
        plan's precision (pRFFit's getModelResponse's: double for 'levenberg-marquardt'). 1-D,
        the sub-concatenation's frames (fit.model_time_course)."""
        k = _hrf_arg(self, hrf_index)
        return F.model_time_course(self._context(sub), params, k)

    def full(self) -> SubConcat:
        """The whole concatenation as a SubConcat (every run): for checks."""
        return sub_concatenation(self.op, self.concat_info, range(1, self.n_runs + 1))


def _check_inputs(ftp, ci, junk_frames) -> int:
    """:func:`prepare_cv`'s refusals of a scan and its settings, in their order (ValueError):
    an invalid nestedStart, betaEachScan on, the scan's own junk frames, a concatInfo that is no
    concatenation's (no runTransition), without totalJunkedFrames, of fewer than 2 runs. Returns
    the number of runs."""
    F.nested_start_setting(ftp)                 # (an invalid nestedStart: ValueError)
    if bool(_num(ftp.get("betaEachScan"), 0)):
        raise ValueError("(crossval) betaEachScan must be off for cross-validation: the training "
                         "amplitude is one scaleAndOffset across the training runs")
    nj = int(_num(junk_frames, 0) or 0)
    if nj:
        raise ValueError("(crossval) the scan has %i junk frames of its own; a concatenation has "
                         "none (concatTSeries records its runs' junk frames per run in its "
                         "concatInfo), and pRFFit would drop them from the start of the whole "
                         "series, not of each run" % nj)
    if ci is None or is_empty(ci) or "runTransition" not in ci:
        raise ValueError("(crossval) cross-validation across runs needs the concatInfo of a "
                         "concatenation (driver.first_fit_concat_info)")
    if "totalJunkedFrames" not in ci:
        raise ValueError("(crossval) the concatInfo has no totalJunkedFrames: pass pRFFit's "
                         "(driver.first_fit_concat_info adds it from the scan's parameters)")
    n_runs = int(_num(ci.get("n"), 1))
    if n_runs < 2:
        raise ValueError("(crossval) cross-validation across runs needs a scan of at least 2 runs "
                         "(a concatenation); this one has %i" % n_runs)
    return n_runs


def check_scan(concat_info, fit_type_params, *, junk_frames=0, k=None, folds=None) -> int:
    """What :func:`prepare_cv` would refuse about a scan and its settings, said before any plan
    is made (the driver's prepare, before anything is computed): ValueError -- its message
    '(crossval) ...' says why -- for fitTypeParams' invalid nestedStart or betaEachScan on, the
    scan's own junk frames, a concatInfo that is no concatenation of at least 2 runs (with
    runTransition and totalJunkedFrames: driver.first_fit_concat_info's), ``k`` folds that are
    fewer than 2 or more than the runs, explicit ``folds`` that are no partition of the runs
    (:func:`check_folds`). Returns the number of runs."""
    ftp = MatStruct()
    for key, value in (fit_type_params.items() if hasattr(fit_type_params, "items") else []):
        ftp[key] = value
    n_runs = _check_inputs(ftp, concat_info, junk_frames)
    if folds is not None:
        check_folds(folds, n_runs)
    elif k is not None:
        k = int(k)
        if k < 2:
            raise ValueError("(crossval) cross-validation needs at least 2 folds, not %i" % k)
        if n_runs < k:
            raise ValueError("(crossval) %i folds need at least %i runs; this scan has %i"
                             % (k, k, n_runs))
    return n_runs


def prepare_cv(stim, concat_info, fit_type_params, folds=None, *, labels=None, k=4,
               frame_period, junk_frames=0, params_info=None, model=None, scan=1, matlab=False,
               literal_power=None, double=None, lean=None, disp=None, warn=None,
               progress=None, gaussian=None, nested=None) -> CVPlan:
    """The cross-validation of a concatenation's voxels (module docstring): per fold its training
    sub-concatenation (operator, concatInfo) and its held-out runs' sub-concatenations; per fold's
    first call (the training prefit) on demand -- :meth:`CVFold.prepare`, released by
    :meth:`CVFold.release`, one fold at a time if wanted (:meth:`CVPlan.memory_report`).

    ``stim``: the concatenation's stim cell (stimulus.get_stim: one stimulus per run) or a
    StimOperator; ``concat_info``: its pRFFit concatInfo (driver.first_fit_concat_info: isConcat,
    totalJunkedFrames); ``fit_type_params``: the run's pRFFit parameters (pRFGUI's params.pRFFit:
    rfType, algorithm, hrfType, quickPrefit, prefitOnly, the HRF and filtering settings; dispFit is
    forced off as the driver's; betaEachScan must be off: one amplitude across the training runs);
    ``folds``: explicit folds (lists of held-out runs, :func:`check_folds`) or a
    :func:`stratified_folds` dict; else stratified by ``labels`` (one per run: :func:`run_labels`
    dicts or strings; default: the image fallback, :func:`image_labels`) into ``k`` folds.
    ``frame_period``: the scan's (viewGet framePeriod); ``junk_frames``: the scan's own (a
    concatenation's are 0; anything else is refused: pRFFit drops them from the start of the whole
    series, not of each run). ``params_info``: the run's constraints (fit.prepare_fit_constraints;
    default: made here once, on the full concatenation, without a dialog -- every fold fits with
    the same constraints). ``model``, ``matlab``, ``literal_power`` (None:
    models.DOG_CSS_LITERAL_POWER, read here), ``double`` (None: fit.fit_in_double), ``lean`` (None:
    fit.LEAN_OBJECTIVE, read here), ``disp``, ``warn``, ``progress``: as the driver's pRFFit
    calls. ``scan``: the scan number pRFFit's messages name. ValueError for a scan with fewer runs
    than folds (a single scan: one run), betaEachScan on, junk frames, hrfType 'GLMsingle
    library' with gaussian-hdr (fit.check_hrf_type), a concatInfo without totalJunkedFrames, an
    invalid nestedStart.

    **The port's nested start** (fit.py, "The nested start"; the driver's option): where
    ``fit_type_params``' nestedStart turns it on -- 'on', or 'auto' (also a missing field, as the
    driver reads it) for 'divNorm-neural' with levenberg-marquardt or nelder-mead-bnd -- and the
    model contains the circular Gaussian in this concatenation's frames
    (fit.nested_start_applies), the plan's ``gaussian`` is a plan of rfType 'gaussian' with the
    same folds (fit.nested_fit_type_params -- the model's HRF --; the model's constraints on x, y
    and the width, fit.nested_params_info): each fold's :meth:`CVFold.prepare` makes its
    training first call too (its prefit: the memory report counts it), :meth:`CVFold.fit` fits
    the voxel's Gaussian on the training runs first (:meth:`CVFold.gaussian_fit`) and the model
    from its usual start and from the Gaussian's point, and :meth:`CVFold.release` frees both.
    ``gaussian``: such a plan to share -- a caller fitting two models on the same voxels (the
    comparison of gaussian-css and divNorm-neural, both with nestedStart 'on') makes the second
    plan with ``gaussian=first_plan.gaussian`` and gives both folds' fits the Gaussian's fit of
    the fold (``fold.fit(series, nested=g)``): the Gaussian is then prepared and fitted once per
    fold (through ``fold.static()`` in a FitPool the prefit is shared, but each model's
    workers fit the voxels' Gaussian again). It must fit the Gaussian this plan's own would: the
    same folds, frames, frame period, constraints on x, y and the width, algorithm, prefit grid,
    prefitOnly, hrfType, HRF parameters (canonicalFunction / canonicalParams as the model uses
    them), applyFiltering, MATLAB mode, precision and lean objective -- ValueError otherwise
    (:func:`_check_gaussian_plan`); ignored where the nested start is off. ``nested``: None -- the
    nested start as fitTypeParams' nestedStart has it (above) --, True -- on whatever nestedStart
    says (ValueError where the model does not contain the Gaussian in these frames) -- or False
    -- off: the driver's continued run, whose fits follow the analysis' nested start
    (signature.Continuation.nested), gives its decision so."""
    disp = disp or _quiet
    warn = warn or _log.warning
    ftp = MatStruct()
    if fit_type_params is not None:
        for key, value in (fit_type_params.items() if hasattr(fit_type_params, "items") else []):
            ftp[key] = value
    ftp.dispFit = 0.0
    ci = concat_info
    n_runs = _check_inputs(ftp, ci, junk_frames)
    model = None if model is None or (isinstance(model, str) and not model) else str(model)
    F.check_hrf_type(ftp, model, matlab=matlab)
    double = bool(F.fit_in_double(ftp, matlab=matlab)) if double is None else bool(double)
    literal_power = bool(M.DOG_CSS_LITERAL_POWER) if literal_power is None else bool(literal_power)
    lean = bool(F.LEAN_OBJECTIVE) if lean is None else bool(lean)
    op = M.prepare_stim(stim, double=double)
    if len(op) != n_runs:
        raise ValueError("(crossval) the concatInfo has %i runs, the stimulus %i" % (n_runs,
                                                                                    len(op)))
    if params_info is None:
        params_info = F.prepare_fit_constraints(None, scan, ftp, op, concatInfo=ci, matlab=matlab,
                                                disp=_quiet, model=model)
        if params_info is None:
            raise ValueError("(crossval) no stimulus")
    if labels is None:
        labels = run_labels(n_runs, stim=op)
    elif len(labels) != n_runs:
        raise ValueError("(crossval) %i runs, but %i labels" % (n_runs, len(labels)))
    else:
        labels = [dict(lab, run=i + 1) if isinstance(lab, dict) else
                  {"type": label_type(lab), "directions": "", "key": label_key(lab),
                   "source": "explicit", "run": i + 1}
                  for i, lab in enumerate(labels)]
    if folds is None:
        split = stratified_folds(labels, k)
    elif isinstance(folds, dict):
        split = stratified_folds(labels, folds=folds["folds"])
    else:
        split = stratified_folds(labels, folds=folds)
    # (the port's nested start: the circular Gaussian's plan, with the same folds)
    name = model if model is not None else M.prf_model_name(str(ftp.get("rfType") or "gaussian"),
                                                            matlab)
    if nested is None:
        applies = F.nested_start_applies(ftp, name, op, ci, 0, matlab=matlab)
    elif nested:
        on = ftp.copy(deep=False)
        on.nestedStart = "on"
        applies = F.nested_start_applies(on, name, op, ci, 0, matlab=matlab)
        if not applies:
            raise ValueError("(crossval) nested=True, but %s.m does not contain the circular "
                             "Gaussian in this concatenation's frames (or the run is "
                             "prefit-only): no nested start to fit from" % name)
    else:
        applies = False
    if applies:
        if gaussian is None:
            gaussian = prepare_cv(op, ci, F.nested_fit_type_params(ftp, name), split,
                                  labels=labels, frame_period=frame_period,
                                  params_info=F.nested_params_info(params_info),
                                  model=M.GAUSSIAN_MODEL, scan=scan, matlab=matlab,
                                  literal_power=literal_power, double=double, lean=lean,
                                  disp=disp, warn=warn, progress=progress)
        else:
            _check_gaussian_plan(gaussian, split, ci, ftp, params_info=params_info, model=name,
                                 frame_period=frame_period, matlab=matlab, double=double,
                                 lean=lean)
    else:
        gaussian = None
    return CVPlan(op, ci, ftp, params_info, split, labels, frame_period=float(frame_period),
                  scan=scan, model=model, matlab=bool(matlab), literal_power=literal_power,
                  double=double, lean=lean, disp=disp, warn=warn, progress=progress,
                  gaussian=gaussian)


#: the Gaussian's fitTypeParams a shared Gaussian plan must have as this plan's own would
#: (:func:`_check_gaussian_plan`): the HRF's parameters (canonicalFunction and canonicalParams as
#: fit.nested_fit_type_params keeps them: only for a model that uses them)
_GAUSSIAN_HRF_FIELDS = ("timelag", "tau", "exponent", "diffOfGamma", "amplitudeRatio",
                        "timelag2", "tau2", "exponent2", "canonicalFunction", "canonicalParams")


def _same_setting(a, b) -> bool:
    """Whether two settings of fitTypeParams are the same: both missing or empty ([] / None /
    ''), equal texts, or equal numbers (any shape; NaN equal to NaN)."""
    ea = a is None or (not isinstance(a, (int, float)) and is_empty(a))
    eb = b is None or (not isinstance(b, (int, float)) and is_empty(b))
    if ea or eb:
        return ea and eb
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    try:
        return bool(np.array_equal(np.asarray(a, dtype=float).ravel(),
                                   np.asarray(b, dtype=float).ravel(), equal_nan=True))
    except (TypeError, ValueError):
        return repr(a) == repr(b)


def _check_gaussian_plan(gaussian, split, ci, ftp, *, params_info, model, frame_period,
                         matlab=False, double=None, lean=None):
    """A Gaussian plan given to :func:`prepare_cv` (``gaussian``) must fit the circular Gaussian
    this plan's own would (ValueError otherwise, naming the difference): the model pRF_gaussian;
    the same training runs -- the same folds --, frames and frame period; the same constraints on
    x, y and the width (fit.nested_params_info of this plan's ``params_info``: an elliptical plan
    needs its floor of one stimulus pixel); the same algorithm, prefit grid (quickPrefit),
    prefitOnly, hrfType, HRF parameters (fit.nested_fit_type_params of ``ftp`` for ``model``: the
    model's HRF) and applyFiltering; the same MATLAB mode, precision of the fit's model
    (``double``) and lean objective; and with a positive width floor its start off the floor
    (fit.nested_fit_type_params' nestedGaussian)."""
    if not isinstance(gaussian, CVPlan) or gaussian.model != M.GAUSSIAN_MODEL:
        raise ValueError("(crossval) gaussian: the plan of the circular Gaussian (another plan's "
                         ".gaussian), not %r" % (gaussian,))
    mine = [list(t) for t in split["folds"]]
    theirs = [list(f.test_runs) for f in gaussian.folds]
    if mine != theirs:
        raise ValueError("(crossval) the Gaussian's plan holds out runs %s, this plan %s: the "
                         "nested start's Gaussian must be fitted on each fold's own training "
                         "runs" % (theirs, mine))
    frames = [f.size for f in run_frames(ci)]
    if [f.size for f in gaussian.run_frames] != frames:
        raise ValueError("(crossval) the Gaussian's plan is of another concatenation (runs of %s "
                         "frames, this plan's %s)" % ([f.size for f in gaussian.run_frames],
                                                      frames))
    if float(gaussian.frame_period) != float(frame_period):
        raise ValueError("(crossval) the Gaussian's plan has frame period %r, this plan %r"
                         % (gaussian.frame_period, float(frame_period)))
    g = gaussian.fit_type_params
    if str(g.get("algorithm")) != str(ftp.get("algorithm")):
        raise ValueError("(crossval) the Gaussian's plan has algorithm %r, this plan %r"
                         % (g.get("algorithm"), ftp.get("algorithm")))
    for key in ("quickPrefit", "prefitOnly", "applyFiltering"):
        if bool(_num(g.get(key), 0)) != bool(_num(ftp.get(key), 0)):
            raise ValueError("(crossval) the Gaussian's plan has %s %r, this plan %r"
                             % (key, g.get(key), ftp.get(key)))
    if gaussian.hrf_type != HL.hrf_type(ftp):
        raise ValueError("(crossval) the Gaussian's plan has hrfType %r, this plan %r"
                         % (gaussian.hrf_type, HL.hrf_type(ftp)))
    want = F.nested_fit_type_params(ftp, model)
    for key in _GAUSSIAN_HRF_FIELDS:
        if not _same_setting(g.get(key), want.get(key)):
            raise ValueError("(crossval) the Gaussian's plan has %s %r, the Gaussian of this "
                             "plan's model %r (its HRF must be the model's)"
                             % (key, g.get(key), want.get(key)))
    own = F.nested_params_info(params_info)
    for key in ("minParams", "maxParams"):
        a = np.asarray(gaussian.params_info[key], dtype=float).ravel()[:3]
        b = np.asarray(own[key], dtype=float).ravel()[:3]
        if not np.array_equal(a, b, equal_nan=True):
            raise ValueError("(crossval) the Gaussian's plan has the constraints %s %s on x, y "
                             "and the width, this plan's model %s: the nested start's Gaussian is "
                             "fitted within the model's own" % (key, list(a), list(b)))
    lo = np.asarray(own["minParams"], dtype=float).ravel()
    if lo.size > 2 and np.isfinite(lo[2]) and lo[2] > 0 \
            and not bool(_num(g.get("nestedGaussian"), 0)):
        raise ValueError("(crossval) the Gaussian's plan does not start its fits off the width's "
                         "floor of %g (fit.nested_fit_type_params' nestedGaussian)" % lo[2])
    for what, a, b in (("matlab", bool(gaussian.matlab), bool(matlab)),
                       ("double", bool(gaussian.double), bool(double)),
                       ("lean", bool(gaussian.lean), bool(lean))):
        if a != b:
            raise ValueError("(crossval) the Gaussian's plan has %s=%r, this plan %r"
                             % (what, a, b))


# ==============================================================================================
# 5. one voxel: the folds pooled
# ==============================================================================================
def _pool(runs) -> tuple:
    """cvR2 and cvr of held-out runs' entries (module docstring): 1 - sum SSres / sum SStot, and
    the correlation of the held-out frames (each run demeaned) with their predictions (beta*m) --
    from the runs' sums, centred over all their frames as corr() centres; cvr NaN where the
    predictions pooled are constant (every one 0: beta 0 in every fold pooled)."""
    if not runs:
        return float("nan"), float("nan"), 0
    ss_res = sum(r["SSres"] for r in runs)
    ss_tot = sum(r["SStot"] for r in runs)
    n = sum(r["n"] for r in runs)
    sy = sum(r["Sy"] for r in runs)
    sm = sum(r["Sm"] for r in runs)
    syy = ss_tot
    smm = sum(r["Smm"] for r in runs)
    sym = sum(r["Sym"] for r in runs)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        cv_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        cov = sym - sy * sm / n
        vy = syy - sy * sy / n
        vm = smm - sm * sm / n
        cvr = float(np.float64(cov) / np.sqrt(np.float64(vy)) / np.sqrt(np.float64(vm)))
    if cvr == cvr and abs(cvr) > 1:
        cvr = cvr / abs(cvr)
    return float(cv_r2), cvr, int(n)


def _check_fold_results(fold_results):
    """:func:`combine_folds`' consistency check: the results of one plan's folds, each fold once,
    every run held out by exactly one of them (each result's ``runs`` its ``testRuns``, its
    ``trainRuns`` and ``testRuns`` together the same runs as every other result's). ValueError
    otherwise."""
    if not fold_results:
        raise ValueError("(crossval) combine_folds of no fold results")
    universe = None
    held = {}
    seen = []
    for res in fold_results:
        f = res.get("fold")
        test = sorted(int(r) for r in res.get("testRuns") or ())
        train = sorted(int(r) for r in res.get("trainRuns") or ())
        listed = sorted(int(one["run"]) for one in res["runs"])
        if listed != test:
            raise ValueError("(crossval) fold %s's result lists runs %s, but the fold holds out "
                             "runs %s" % (f, listed, test))
        both = sorted(set(test) & set(train))
        if both:
            raise ValueError("(crossval) fold %s both trains on and holds out run(s) %s"
                             % (f, both))
        here = set(test) | set(train)
        if universe is None:
            universe = here
        elif here != universe:
            raise ValueError("(crossval) fold %s is of another plan: its runs are %s, the first "
                             "fold's %s" % (f, sorted(here), sorted(universe)))
        if f in seen:
            raise ValueError("(crossval) fold %s is given twice: each fold's result once" % (f,))
        seen.append(f)
        for r in test:
            if r in held:
                raise ValueError("(crossval) run %i is held out twice (folds %s and %s): each run "
                                 "must be held out exactly once" % (r, held[r], f))
            held[r] = f
    missing = sorted(universe - set(held))
    if missing:
        raise ValueError("(crossval) run%s %s held out by none of the folds given (a fold "
                         "missing?): each run must be held out exactly once"
                         % ("s" if len(missing) > 1 else "", ", ".join(str(r) for r in missing)))


def combine_folds(fold_results) -> dict:
    """One voxel's folds pooled (:meth:`CVFold.evaluate` / :meth:`CVFold.voxel` /
    :meth:`CVFold.failed` results, one per fold of one plan): ``cvR2`` (1 - sum SSres / sum SStot
    over every held-out frame, each fold's runs predicted with that fold's beta; NaN when any fold
    failed or a score is NaN), ``cvr`` (the correlation of the held-out frames, each run demeaned,
    with their predictions beta*m -- the training amplitude puts each fold's model time courses in
    the data's units, so that folds whose parameters give the model another scale pool as one; it
    ignores a scale error common to all folds, which cvR2 charges; within one fold the pooled
    within-run correlation of its held-out runs, not the mean of their r; NaN where every
    prediction pooled is 0: module docstring), ``nFrames``; ``runs`` (each held-out run's entry
    with its ``fold``, by run); ``byType`` and ``byLabel`` (per stimulus type / label: ``cvR2``,
    ``cvr``, ``runs``, ``nFrames``); ``folds`` (per fold ``fold``, ``trainRuns``, ``testRuns``,
    ``params``, ``hrfIndex``, ``beta``, ``offset``, ``trainR2``, ``failed``, and with the nested
    start ``nestedStartWon``); ``failedFolds``;
    the held-out runs whose prediction :meth:`CVFold.evaluate` flagged -- ``flaggedRuns``
    (either flag), ``nonFiniteRuns``, ``extremeRuns`` -- and ``nFlagged`` (their count). A plain
    dict (numpy arrays: the params, and the series when evaluated with return_series).
    ValueError unless every run is held out by exactly one of the results given (a fold given
    twice, a fold missing, folds of different plans)."""
    _check_fold_results(fold_results)
    runs = []
    folds = []
    failed = []
    for res in fold_results:
        folds.append({key: res.get(key) for key in ("fold", "trainRuns", "testRuns", "params",
                                                    "hrfIndex", "beta", "offset", "trainR2",
                                                    "failed")})
        if "nestedStartWon" in res:
            folds[-1]["nestedStartWon"] = res["nestedStartWon"]
        if res["failed"]:
            failed.append(res["fold"])
        for one in res["runs"]:
            runs.append(dict(one, fold=res["fold"]))
    runs.sort(key=lambda r: r["run"])
    if failed:
        cv_r2 = cvr = float("nan")
        n = sum(r["n"] for r in runs)
    else:
        cv_r2, cvr, n = _pool(runs)
    flagged = [r["run"] for r in runs if r.get("flag")]
    out = {"cvR2": cv_r2, "cvr": cvr, "nFrames": n, "runs": runs, "folds": folds,
           "failedFolds": failed, "byType": {}, "byLabel": {}, "flaggedRuns": flagged,
           "nonFiniteRuns": [r["run"] for r in runs if r.get("flag") == "nonfinite"],
           "extremeRuns": [r["run"] for r in runs if r.get("flag") == "extreme"],
           "nFlagged": len(flagged)}
    for field, name in (("type", "byType"), ("label", "byLabel")):
        for value in dict.fromkeys(r[field] for r in runs):
            sel = [r for r in runs if r[field] == value]
            if failed:
                c2 = cr = float("nan")
                nn = sum(r["n"] for r in sel)
            else:
                c2, cr, nn = _pool(sel)
            out[name][value] = {"cvR2": c2, "cvr": cr, "runs": [r["run"] for r in sel],
                                "nFrames": nn}
    return out


def cv_voxel(plan, series, *, voxel=None, release=False, return_series=False) -> dict:
    """One voxel cross-validated: per fold of ``plan`` pRFFit on the training frames of its full
    series (:meth:`CVFold.fit`: everything as a pRF run fits a voxel) -> params, hrfIndex; the
    training amplitude, the held-out runs' predictions and scores (:meth:`CVFold.evaluate`);
    pooled by :func:`combine_folds`. A fold not prepared is prepared here (its prefit); with
    ``release`` such a fold is released again after the voxel (for one voxel at a time with
    little memory -- a caller with many voxels processes fold by fold instead: module
    docstring). ``series``: the voxel's series over the full concatenation's frames, as read from
    its file."""
    results = []
    for fold in plan.folds:
        was = fold.prepared
        fold.prepare()
        try:
            results.append(fold.voxel(series, voxel=voxel, return_series=return_series))
        finally:
            if release and not was:
                fold.release()
    return combine_folds(results)


def _fold_layout(plan) -> tuple:
    """A plan's folds as :func:`cross_validate` compares them: each fold's held-out and training
    runs, in order, and the frames of each run of the concatenation."""
    return ([(list(f.test_runs), list(f.train_runs)) for f in plan.folds],
            [int(f.size) for f in plan.run_frames])


def _check_same_folds(plans, models, series):
    """:func:`cross_validate`'s plans must share one fold plan -- every model's fold i holds out
    the runs the first model's fold i holds out, of a concatenation with the same runs (the
    nested start fits each model's fold i from the Gaussian's fold i, and the models' results
    are compared fold by fold) -- and ``series`` must have that concatenation's frames: ValueError
    otherwise, naming the difference, before anything is computed."""
    if not models:
        return
    first = models[0]
    folds, frames = _fold_layout(plans[first])
    for m in models[1:]:
        f2, fr2 = _fold_layout(plans[m])
        if fr2 != frames:
            raise ValueError("(crossval) cross_validate: the plans must be of one concatenation -- "
                             "the runs of model %r have %s frames, of model %r %s"
                             % (first, frames, m, fr2))
        if f2 != folds:
            raise ValueError("(crossval) cross_validate: the plans must share their folds, each "
                             "fold holding out the same runs, in the same order (prepare_cv's "
                             "folds=) -- the folds of model %r hold out %s, of model %r %s"
                             % (first, [t for t, _ in folds], m, [t for t, _ in f2]))
    n_frames = int(sum(frames))
    if np.ndim(series) != 2 or np.shape(series)[1] != n_frames:
        raise ValueError("(crossval) cross_validate: series must hold one row per voxel of the "
                         "concatenation's %i frames (as read); it is %s"
                         % (n_frames, "x".join(str(s) for s in np.shape(series))))


def cross_validate(plans, models, series, *, workers=1, warn=None, check_pool=None,
                   on_fold=None, group_name="", chunk=1):
    """Many voxels cross-validated with several models in worker processes (pool.FitPool):
    ``plans`` {model: :class:`CVPlan`} of the same folds, ``models`` the models to fit (keys of
    ``plans``, in order), ``series`` the voxels' series (rows; the full concatenation's frames
    as read). Returns (results, timings, won): {model: per voxel its :func:`combine_folds`
    result}, per (model, fold) a timing dict -- ``model``, ``fold``, ``voxels``, ``workers``,
    ``prepare`` (the fold's first call), ``fits``, ``evaluate`` (seconds), ``nested``,
    ``msPerVoxelPerWorker`` --, and for each model fitted with the nested start per voxel
    {fold: nestedStartWon}. Plans whose folds differ (each fold's held-out runs, in order), of
    different concatenations, or series without the concatenation's frames are refused before
    anything is computed (ValueError); whatever ends the call -- an error, an interrupt, a
    ``check_pool`` refusal -- every fold of the models' plans still prepared is released.

    Without a model with the nested start (``plan.nested``) each model's folds one after the
    other: :meth:`CVFold.prepare`, the voxels' fits in a pool (:meth:`CVFold.static`,
    :meth:`CVFold.tasks`), :meth:`CVFold.release` (the evaluation needs no prefit), then
    :meth:`CVFold.evaluate` of every voxel (:meth:`CVFold.failed` where the fit gave nothing).
    With models fitted with the nested start -- whose plans share one Gaussian plan, which must be
    one of ``models`` (prepare_cv's ``gaussian``: ValueError otherwise) -- fold by fold: the
    Gaussian's fold prepared and its voxels fitted once, each model with the nested start fitted
    from it (its tasks carry the voxels' Gaussian fold fits to the workers, pool.fit_task: the
    same numbers as fitting the Gaussian again in each model's workers, without the cost), the
    other models as before; then the Gaussian's and those models' folds released, and
    evaluated.

    ``workers``: the processes of each pool (one: this process; never more than the tasks);
    ``warn``: gets each worker warning (pRFFit's; its other messages are not relayed);
    ``check_pool(static, n_processes)``: called before each pool of more than one process (a
    caller's check of the disk the pool writes: pool.pool_bytes); ``on_fold(timing)``: after
    each (model, fold) is evaluated; ``group_name``: the static data's (pRFFit's NaN message);
    ``chunk``: voxels a task (default 1: the workers share the slow fits evenly)."""
    n = series.shape[0]
    nested = [m for m in models if plans[m].nested]
    gaussian = None
    if nested:
        shared = plans[nested[0]].gaussian
        gaussian = next((m for m in models if plans[m] is shared), None)
        if gaussian is None or any(plans[m].gaussian is not shared for m in nested):
            raise ValueError("(crossval) cross_validate: the models fitted with the nested start "
                             "(%s) must share one Gaussian plan, which must be one of the models "
                             "fitted (prepare_cv's gaussian=)" % ", ".join(nested))
    _check_same_folds(plans, models, series)
    per = {m: [[] for _ in range(n)] for m in models}
    won = {m: [{} for _ in range(n)] for m in nested}
    timings = []

    def fit(m, fold, gauss=None):
        t0 = time.time()
        fold.prepare()
        t1 = time.time()
        static = fold.static(n, group_name=group_name)
        tasks = fold.tasks(series, chunk=chunk)
        if gauss is not None:
            static = static.replace(nested=None)    # (the Gaussian's fits come with the tasks)
            tasks = [t + ([gauss[int(j)] for j in t[0]],) for t in tasks]
        n_proc = min(int(workers), len(tasks))
        if n_proc > 1 and check_pool is not None:
            check_pool(static, n_proc)
        with FitPool(static, n_proc, len(tasks), blas_threads=1) as pool:
            done = pool.run(tasks, cancelled=lambda: False)
        t2 = time.time()
        if warn is not None:
            for res_msgs in done:
                for kind, msg in res_msgs[1]:
                    if kind == "warn":
                        warn(msg)
        return done, {"model": m, "fold": fold.index, "voxels": n, "workers": n_proc,
                      "prepare": t1 - t0, "fits": t2 - t1, "nested": gauss is not None}

    def evaluate(m, fold, done, timing):
        t2 = time.time()
        for i, one in enumerate(fit_results(done)):
            per[m][i].append(fold.evaluate(series[i], *one) if one else fold.failed())
        if m in won:
            w = [one.nested_start_won if one is not None and one.nested_start_won is not None
                 else float("nan") for res, _msgs in done for one in res]
            for i in range(n):
                won[m][i][fold.index] = w[i]
        t3 = time.time()
        timing.update(evaluate=t3 - t2,
                      msPerVoxelPerWorker=1e3 * timing["fits"] * timing["workers"] / max(n, 1))
        timings.append(timing)
        if on_fold is not None:
            on_fold(timing)

    try:
        if not nested:
            for m in models:
                for fold in plans[m].folds:
                    done, timing = fit(m, fold)
                    fold.release()          # (evaluate needs no prefit: module docstring)
                    evaluate(m, fold, done, timing)
        else:
            for i, gfold in enumerate(plans[gaussian].folds):
                done, timing = fit(gaussian, gfold)
                gauss = [None if one is None else {"params": one[0], "hrfIndex": one[1],
                                                   "r2": one[2]}
                         for one in fit_results(done)]
                held = [(gaussian, gfold, done, timing)]
                for m in models:
                    if m == gaussian:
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
                    fold.release()          # (a model's release frees the Gaussian's fold too)
                for m, fold, done, timing in held:
                    evaluate(m, fold, done, timing)
    finally:
        # (the prefits of folds left prepared -- by an error, an interrupt, a check_pool refusal
        # -- let go: the loop above releases each fold once it is fitted)
        for m in models:
            for fold in plans[m].folds:
                if fold.prepared:
                    fold.release()
    return {m: [combine_folds(r) for r in per[m]] for m in models}, timings, won


# ==============================================================================================
# 6. the record of a cross-validated scan: d.crossValidation
# ==============================================================================================
def _float_or_nan(x) -> float:
    """A float of a fold result's value (None -> NaN)."""
    return float("nan") if x is None else float(x)


def _plan_params(plan, results) -> int:
    """The number of the model's parameters of ``plan``'s fits: its paramsInfo's initParams,
    else the first fold's params any result has (0 when none has any)."""
    info = plan.params_info
    try:
        n = int(np.size(info["initParams"])) if info is not None else 0
    except (KeyError, TypeError, IndexError):
        n = 0
    if n:
        return n
    for res in results:
        for f in res["folds"]:
            if f.get("params") is not None:
                return int(np.size(f["params"]))
    return 0


def _cv_array(field, n_runs, n, k, n_params) -> np.ndarray:
    """An array of d.crossValidation (``field``: fields.CVField) for n voxels, filled with its
    fill value -- logical for a logical fill."""
    shape = {"row": (1, n), "runs": (n_runs, n), "folds": (k, n),
             "params": (n_params, n, k)}[field.shape]
    if isinstance(field.fill, bool):
        return np.full(shape, field.fill, dtype=bool)
    return np.full(shape, field.fill, dtype=float)


def _record_plan(plan, full_data_fit) -> MatStruct:
    """The plan's fields of d.crossValidation (:data:`CV_PLAN_FIELDS`, :func:`cv_store`'s
    docstring), in their order, of ``plan``'s folds and labels."""
    from ...mlab import cell_row
    fold_of_run = np.zeros(plan.n_runs)
    for f in plan.folds:
        for r in f.test_runs:
            fold_of_run[r - 1] = f.index
    out = MatStruct()
    out.planVersion = float(CV_PLAN_VERSION)
    out.k = float(len(plan.folds))
    out.folds = cell_row([np.asarray(f.test_runs, dtype=float).reshape(1, -1)
                          for f in plan.folds])
    out.labels = cell_row([label_key(lab) for lab in plan.labels])
    out.runType = cell_row([label_type(lab) for lab in plan.labels])
    out.foldOfRun = fold_of_run.reshape(1, -1)
    out.fullDataFit = bool(full_data_fit)
    return out


def _put_runs(arrays, j, runs):
    """Voxel ``j``'s held-out runs' scores (``runs``: :meth:`CVFold.evaluate`'s entries, of one
    fold or of all) into the record's arrays: SSres, SStot, R2, r and the flag's code."""
    for one in runs:
        i = int(one["run"]) - 1
        for name in ("SSres", "SStot", "R2", "r"):
            arrays[name][i, j] = one[name]
        arrays["flagged"][i, j] = FLAG_CODES.get(one.get("flag"), 0)


def _put_fold(arrays, j, fold, tests, n_params, who):
    """Voxel ``j``'s values of one fold (``fold``: a :func:`combine_folds` fold entry, or a
    :meth:`CVFold.evaluate` / :meth:`CVFold.failed` result -- the same keys) into the record's
    k x n arrays and foldParams. ValueError for a fold that holds out other runs than the plan's
    (``tests``: {fold: its held-out runs}) or parameters that are not ``n_params``."""
    f = int(fold["fold"])
    if list(fold.get("testRuns") or ()) != tests.get(f):
        raise ValueError("(crossval) %s: voxel %i's fold %i holds out runs %s, the plan's %s"
                         % (who, j, f, fold.get("testRuns"), tests.get(f)))
    c = f - 1
    if fold.get("params") is not None:
        p = np.asarray(fold["params"], dtype=float).ravel()
        if p.size != n_params:
            raise ValueError("(crossval) %s: voxel %i's fold %i has %i parameters, the plan's "
                             "model %i" % (who, j, f, p.size, n_params))
        arrays["foldParams"][:, j, c] = p
    arrays["foldHrfIndex"][c, j] = _float_or_nan(fold.get("hrfIndex"))
    arrays["foldBeta"][c, j] = _float_or_nan(fold.get("beta"))
    arrays["foldOffset"][c, j] = _float_or_nan(fold.get("offset"))
    arrays["foldTrainR2"][c, j] = _float_or_nan(fold.get("trainR2"))
    arrays["foldFailed"][c, j] = bool(fold.get("failed"))
    arrays["foldNestedStartWon"][c, j] = _float_or_nan(fold.get("nestedStartWon"))


def cv_store(results, plan, *, full_data_fit=False) -> MatStruct:
    """The record of a scan's cross-validation -- a cross-validated scan's d.crossValidation
    (signature.CV_FIELD; the layout of fields.py's table CV_VOXEL_FIELDS, module docstring "The
    record") -- from its voxels' :func:`combine_folds` results (``results``, in the order the
    record's columns take: the driver's d.linearCoords) of ``plan``'s folds (a
    :class:`CVPlan`); ``full_data_fit``: the scan's d also holds the fit of all runs (the
    driver's crossvalFullFit). Plain arrays and cells only (MATLAB loads it; no struct-valued
    field): the plan -- ``planVersion`` (:data:`CV_PLAN_VERSION`), ``k``, ``folds`` (1 x k cell of
    1 x m double: each fold's held-out runs, 1-based, ascending), ``labels`` and ``runType`` (1 x
    runs cells of char: each run's label and stimulus type), ``foldOfRun`` (1 x runs double: the
    fold that holds each run out), ``fullDataFit`` (logical) -- then per voxel, its column: cvR2,
    cvr (1 x n), SSres, SStot, R2, r (runs x n: each held-out run's scores), flagged (runs x n:
    :data:`FLAG_CODES`, 0 none), foldParams (parameters x n x k), foldHrfIndex, foldBeta,
    foldOffset, foldTrainR2 (k x n; NaN where a fold failed, and foldHrfIndex with the canonical
    HRF), foldFailed (k x n logical), foldNestedStartWon (k x n; NaN without the nested start).
    :func:`cv_load` reads it back. ValueError for a result of another plan (other runs, or folds
    that hold out other runs) or with parameters of another length. (:class:`CVStore` makes the
    same record from the folds' results as they come in, without keeping them.)"""
    from . import fields as FLD
    results = list(results)
    n = len(results)
    k = len(plan.folds)
    n_runs = plan.n_runs
    n_params = _plan_params(plan, results)
    tests = {f.index: list(f.test_runs) for f in plan.folds}
    out = _record_plan(plan, full_data_fit)
    arrays = {f.name: _cv_array(f, n_runs, n, k, n_params) for f in FLD.CV_VOXEL_FIELDS}
    for j, res in enumerate(results):
        runs = sorted(int(one["run"]) for one in res["runs"])
        if runs != list(range(1, n_runs + 1)):
            raise ValueError("(crossval) cv_store: voxel %i's result holds out runs %s, the plan "
                             "runs 1-%i" % (j, runs, n_runs))
        arrays["cvR2"][0, j] = res["cvR2"]
        arrays["cvr"][0, j] = res["cvr"]
        _put_runs(arrays, j, res["runs"])
        for fold in res["folds"]:
            _put_fold(arrays, j, fold, tests, n_params, "cv_store")
    for f in FLD.CV_VOXEL_FIELDS:
        out[f.name] = arrays[f.name]
    return out


#: the sums of a held-out run that :class:`CVStore` keeps until the folds are pooled (cvr's:
#: :func:`_pool`), runs x voxels
_POOL_SUMS = ("Sy", "Sm", "Smm", "Sym")


class CVStore:
    """d.crossValidation (:func:`cv_store`'s record, bit for bit) made from the folds' results as
    they come in, without keeping them: ``CVStore(plan, n, full_data_fit=...)`` preallocates the
    record's arrays for ``n`` voxels (the columns in d.linearCoords' order) of ``plan``'s folds;
    :meth:`put` writes one fold's result of one voxel (:meth:`CVFold.evaluate` or
    :meth:`CVFold.failed`) into its column -- its held-out runs' scores and flags, the fold's
    parameters, HRF, amplitude, offset, training r2, failure and nested start, and the sums cvr
    pools (``Sy``, ``Sm``, ``Smm``, ``Sym``: runs x voxels, kept apart) --; :meth:`record` pools
    each voxel's folds as :func:`combine_folds` does (cvR2 and cvr from the same sums in the same
    order, :func:`_pool`; NaN where a fold failed) and returns the record. The driver's
    cross-validated mode fills one per scan block by block: about 1 KB per voxel (8 runs, 4
    folds, 8 parameters) instead of each voxel's results as dicts until the end. ValueError for a
    result of another plan, a fold of a voxel given twice, and at :meth:`record` a fold missing."""

    def __init__(self, plan, n, *, full_data_fit=False):
        from . import fields as FLD
        self.plan = plan
        self.n = int(n)
        self.k = len(plan.folds)
        self.n_runs = plan.n_runs
        self.full_data_fit = bool(full_data_fit)
        self.n_params = _plan_params(plan, [])
        self._tests = {f.index: list(f.test_runs) for f in plan.folds}
        self._fields = FLD.CV_VOXEL_FIELDS
        self.arrays = {f.name: _cv_array(f, self.n_runs, self.n, self.k, self.n_params)
                       for f in self._fields}
        self._sums = {name: np.full((self.n_runs, self.n), np.nan) for name in _POOL_SUMS}
        self._frames = [None] * self.n_runs
        self._seen = np.zeros((self.k, self.n), dtype=bool)

    def put(self, j, result):
        """Voxel ``j``'s (0-based column) result of one fold: :meth:`CVFold.evaluate`'s or
        :meth:`CVFold.failed`'s (its ``fold``, ``testRuns``, ``runs``, ``params``, ...)."""
        j = int(j)
        f = int(result["fold"])
        if not 1 <= f <= self.k:
            raise ValueError("(crossval) CVStore: fold %i of a plan of %i folds" % (f, self.k))
        if self._seen[f - 1, j]:
            raise ValueError("(crossval) CVStore: voxel %i's fold %i is given twice" % (j, f))
        runs = sorted(int(one["run"]) for one in result["runs"])
        if runs != self._tests[f]:
            raise ValueError("(crossval) CVStore: voxel %i's fold %i lists runs %s, but the fold "
                             "holds out runs %s" % (j, f, runs, self._tests[f]))
        if self.n_params == 0 and result.get("params") is not None:
            # (a plan without initParams: the first fit's parameters give their number)
            self.n_params = int(np.size(result["params"]))
            self.arrays["foldParams"] = np.full((self.n_params, self.n, self.k), np.nan)
        _put_fold(self.arrays, j, result, self._tests, self.n_params, "CVStore")
        _put_runs(self.arrays, j, result["runs"])
        for one in result["runs"]:
            i = int(one["run"]) - 1
            if self._frames[i] is None:
                self._frames[i] = int(one["n"])
            elif self._frames[i] != int(one["n"]):
                raise ValueError("(crossval) CVStore: run %i has %i frames in voxel %i's result, "
                                 "%i in another's" % (i + 1, int(one["n"]), j, self._frames[i]))
            for name in _POOL_SUMS:
                self._sums[name][i, j] = one[name]
        self._seen[f - 1, j] = True

    def record(self) -> MatStruct:
        """The record (:func:`cv_store`'s layout): each voxel's folds pooled -- cvR2 and cvr as
        :func:`combine_folds` gives them, NaN where a fold failed. ValueError where a voxel lacks
        a fold's result."""
        if not self._seen.all():
            c, j = (int(a[0]) for a in np.nonzero(~self._seen))
            raise ValueError("(crossval) CVStore: voxel %i has no result of fold %i" % (j, c + 1))
        a = self.arrays
        for j in range(self.n):
            if a["foldFailed"][:, j].any():
                continue                     # (combine_folds: NaN with a failed fold -- the fill)
            runs = [{"SSres": float(a["SSres"][i, j]), "SStot": float(a["SStot"][i, j]),
                     "n": self._frames[i],
                     **{name: float(self._sums[name][i, j]) for name in _POOL_SUMS}}
                    for i in range(self.n_runs)]
            a["cvR2"][0, j], a["cvr"][0, j], _n = _pool(runs)
        out = _record_plan(self.plan, self.full_data_fit)
        for f in self._fields:
            out[f.name] = a[f.name]
        return out


def _cv_items(x) -> list:
    """A cell of d.crossValidation (folds, labels, runType) as a list."""
    from ...mlab import as_cell_items
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return list(as_cell_items(x))


def cv_plan_fields(dcv) -> dict:
    """The plan of a d.crossValidation (:func:`cv_store`'s record) as Python values: ``k``,
    ``folds`` (per fold its held-out runs, 1-based), ``labels``, ``runType`` (per run),
    ``foldOfRun`` (per run, 1-based), ``fullDataFit``, ``planVersion``, ``nRuns``."""
    folds = [[int(r) for r in np.ravel(np.asarray(f, dtype=float))] for f in _cv_items(dcv.folds)]
    labels = [str(s) for s in _cv_items(dcv.labels)]
    types = [str(s) for s in _cv_items(dcv.runType)]
    fold_of_run = [int(f) for f in np.ravel(np.asarray(dcv.foldOfRun, dtype=float))]
    full = dcv.get("fullDataFit")
    return {"k": int(_num(dcv.k)), "folds": folds, "labels": labels, "runType": types,
            "foldOfRun": fold_of_run, "nRuns": len(fold_of_run),
            "fullDataFit": bool(np.all(np.asarray(full) != 0)) if full is not None else None,
            "planVersion": _num(dcv.get("planVersion"))}


def _pooled_r2(runs) -> float:
    """1 - sum SSres / sum SStot of held-out runs' entries -- :func:`_pool`'s cvR2, the same sums
    in the same order (NaN where sum SStot is not positive)."""
    ss_res = sum(r["SSres"] for r in runs)
    ss_tot = sum(r["SStot"] for r in runs)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return float(1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


def cv_load(dcv, voxels=None, *, linear_coords=None) -> list:
    """A cross-validated scan's record (d.crossValidation, :func:`cv_store`'s -- also as a MAT
    file gives it back) as per-voxel results that :func:`run_differences` and :func:`run_means`
    take as they take :func:`combine_folds`' -- for ``voxels`` (0-based columns: indices or a
    logical mask; None: every voxel, in d.linearCoords' order). ``dcv``: the record, or the
    scan's d that holds it -- whose d.linearCoords then give each result's ``linear`` --;
    ``linear_coords``: the voxels' linear coordinates in the record's column order (the scan's
    d.linearCoords) where ``dcv`` is the record alone. Each a dict: ``voxel`` (its column),
    ``linear`` (its linear coordinate in the scan, 1-based as d.linearCoords holds it -- MATLAB's
    sub2ind of the scan's dimensions --; None where neither ``dcv`` nor ``linear_coords`` gives
    them), ``cvR2``, ``cvr``, ``runs`` (per held-out run, ascending: ``run``, ``label``,
    ``type``, ``fold``, ``SSres``, ``SStot``, ``R2``, ``r``, ``flag`` -- 'nonfinite',
    'extreme' or None), ``folds`` (per fold ``fold``, ``trainRuns``, ``testRuns``, ``params``
    (None where the fold failed), ``hrfIndex`` (None: the canonical HRF, or a failed fold),
    ``beta``, ``offset``, ``trainR2`` (None where failed), ``failed``, and ``nestedStartWon``
    where it is a number), ``failedFolds``, ``byType`` and ``byLabel`` (per stimulus type / label
    its runs and the cvR2 pooled over them, computed as combine_folds computes it -- NaN with a
    failed fold --; not its cvr, which needs sums the record does not keep), ``flaggedRuns``,
    ``nonFiniteRuns``, ``extremeRuns``, ``nFlagged``. ``run_differences`` of two scans' loaded
    results gives the numbers it gives for their combine_folds results, bit for bit (the record
    keeps every value it reads: tests/test_prf_cv_app.py). Two analyses' results are lined up
    by ``linear`` -- run_differences' check that two results hold the same held-out data skips
    every run whose SStot is NaN (a failed fold's), so it cannot tell a voxel whose folds all
    failed from another. ValueError for linear coordinates of another number of voxels than the
    record's."""
    from .signature import CV_FIELD
    if isinstance(dcv, MatStruct) and CV_FIELD in dcv:
        if linear_coords is None:
            linear_coords = dcv.get("linearCoords")
        dcv = dcv[CV_FIELD]
    plan = cv_plan_fields(dcv)
    k, folds, labels, types = plan["k"], plan["folds"], plan["labels"], plan["runType"]
    fold_of_run, n_runs = plan["foldOfRun"], plan["nRuns"]
    all_runs = list(range(1, n_runs + 1))
    cv_r2 = np.ravel(np.asarray(dcv.cvR2, dtype=float))
    n = cv_r2.size
    cvr = np.ravel(np.asarray(dcv.cvr, dtype=float))
    lin = None
    if linear_coords is not None and not is_empty(linear_coords):
        lin = np.ravel(np.asarray(linear_coords, dtype=float))
        if lin.size != n:
            raise ValueError("(crossval) cv_load: %i linear coordinates for a record of %i voxels"
                             % (lin.size, n))

    def runs_by(name):
        return np.asarray(dcv[name], dtype=float).reshape(n_runs, n)

    ss_res, ss_tot, r2, rr, flagged = (runs_by(x) for x in ("SSres", "SStot", "R2", "r",
                                                           "flagged"))
    params = np.asarray(dcv.foldParams, dtype=float)
    params = params.reshape(params.shape[0], n, k) if params.size else np.zeros((0, n, k))

    def by_fold(name, dtype=float):
        return np.asarray(dcv[name], dtype=dtype).reshape(k, n)

    hrf, beta, offset, train_r2 = (by_fold(x) for x in ("foldHrfIndex", "foldBeta",
                                                        "foldOffset", "foldTrainR2"))
    failed_folds = by_fold("foldFailed", dtype=bool)
    won = by_fold("foldNestedStartWon")
    if voxels is None:
        columns = range(n)
    else:
        sel = np.asarray(voxels)
        columns = np.flatnonzero(sel) if sel.dtype == bool else [int(c) for c in np.ravel(sel)]
    out = []
    for j in columns:
        runs = []
        for i in range(n_runs):
            code = flagged[i, j]
            flag = _FLAG_NAMES.get(int(code)) if np.isfinite(code) else None
            runs.append({"run": i + 1, "label": labels[i], "type": types[i],
                         "fold": fold_of_run[i], "SSres": float(ss_res[i, j]),
                         "SStot": float(ss_tot[i, j]), "R2": float(r2[i, j]),
                         "r": float(rr[i, j]), "flag": flag})
        failed = [c + 1 for c in range(k) if failed_folds[c, j]]
        fold_rows = []
        for c in range(k):
            gone = bool(failed_folds[c, j])
            h = hrf[c, j]
            row = {"fold": c + 1, "trainRuns": [r for r in all_runs if r not in folds[c]],
                   "testRuns": list(folds[c]),
                   "params": None if gone else params[:, j, c].copy(),
                   "hrfIndex": float(h) if np.isfinite(h) else None,
                   "beta": float(beta[c, j]), "offset": float(offset[c, j]),
                   "trainR2": None if gone else float(train_r2[c, j]), "failed": gone}
            if np.isfinite(won[c, j]):
                row["nestedStartWon"] = float(won[c, j])
            fold_rows.append(row)
        one = {"voxel": int(j), "linear": None if lin is None else int(lin[j]),
               "cvR2": float(cv_r2[j]), "cvr": float(cvr[j]), "runs": runs,
               "folds": fold_rows, "failedFolds": failed, "byType": {}, "byLabel": {},
               "flaggedRuns": [r["run"] for r in runs if r["flag"]],
               "nonFiniteRuns": [r["run"] for r in runs if r["flag"] == "nonfinite"],
               "extremeRuns": [r["run"] for r in runs if r["flag"] == "extreme"]}
        one["nFlagged"] = len(one["flaggedRuns"])
        for field, name in (("type", "byType"), ("label", "byLabel")):
            for value in dict.fromkeys(r[field] for r in runs):
                sel_runs = [r for r in runs if r[field] == value]
                one[name][value] = {"cvR2": float("nan") if failed else _pooled_r2(sel_runs),
                                    "runs": [r["run"] for r in sel_runs]}
        out.append(one)
    return out


# ==============================================================================================
# 7. statistics
# ==============================================================================================
def _value(x) -> float:
    """A float; NaN for None or anything that is not a number."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _ratio(num, den) -> float:
    """num / den, NaN unless den is finite and positive."""
    if not (math.isfinite(den) and den > 0):
        return float("nan")
    return num / den


def run_differences(a, b) -> dict:
    """Two models' scores of one voxel compared (:func:`combine_folds` results of the same plan's
    folds, model A first): per held-out run ``dR2`` = R2_A - R2_B (each from the run's SSres /
    SStot) and ``dR2w`` = n_runs * (SSres_B - SSres_A) / S, S the sum of SStot over all runs --
    dR2 weighted by the run's share of S, times n_runs, so that its mean over the runs is the
    pooled dcvR2: (1 - sum SSres_A / S) - (1 - sum SSres_B / S) = sum (SSres_B - SSres_A) / S
    (defined also for a run with SStot 0, whose R2 is NaN) --; the pooled ``dcvR2`` = cvR2_A -
    cvR2_B and ``dcvr``; per fold (``folds``, ascending) ``dR2Fold`` -- the pooled R2 difference
    of the fold's held-out runs, (sum SSres_B - sum SSres_A) / sum SStot over them -- and
    ``dR2wFold`` -- k * sum (SSres_B - SSres_A) / S over them, whose mean over the folds is dcvR2
    --; per stimulus type ``byType`` (the pooled difference of that type's runs). Also ``runs``
    (the held-out runs, ascending), ``fold`` (each run's fold), ``types``, ``failedFolds`` (the
    folds whose fit failed in either result), ``flagged`` (per run: either model's prediction
    flagged, 'nonfinite' or 'extreme': :meth:`CVFold.evaluate`) and ``nonFinite`` (per run:
    either model's prediction not finite).

    The mean of dR2 over the runs is not dcvR2: dR2 weighs every run alike, dcvR2 weighs each by
    its SStot, and the two can differ in sign (a run of little variance with a large dR2 against
    a run of much variance with a small one of the other sign). Where a test should be about
    dcvR2, test dR2w (:func:`run_means` with field 'dR2w', :func:`sign_flip_test`).

    ValueError when the two results are not comparable: other held-out runs, a run listed twice,
    another run -> fold mapping (results of different fold plans: each run's fold must be the
    same in both), or other data -- a run's SStot (its held-out series' own sum of squares)
    differing by more than 1e-9 relative where both results have one (another voxel, or another
    treatment of its series): the weights of dR2w need one S."""
    def by_run(res, which):
        out = {}
        for one in res["runs"]:
            r = int(one["run"])
            if r in out:
                raise ValueError("(crossval) the %s result lists run %i twice" % (which, r))
            out[r] = one
        return out

    ra = by_run(a, "first")
    rb = by_run(b, "second")
    if sorted(ra) != sorted(rb):
        raise ValueError("(crossval) the two results hold out other runs (%s and %s)"
                         % (sorted(ra), sorted(rb)))
    runs = sorted(ra)
    fold_a = [ra[r].get("fold") for r in runs]
    fold_b = [rb[r].get("fold") for r in runs]
    if fold_a != fold_b:
        raise ValueError("(crossval) the two results come from different fold plans (run -> fold "
                         "%s and %s): compare the results of one plan's folds"
                         % (dict(zip(runs, fold_a)), dict(zip(runs, fold_b))))
    tot_a = [_value(ra[r].get("SStot")) for r in runs]
    tot_b = [_value(rb[r].get("SStot")) for r in runs]
    for r, sa, sb in zip(runs, tot_a, tot_b):
        if math.isfinite(sa) and math.isfinite(sb) and abs(sa - sb) > 1e-9 * max(abs(sa),
                                                                                 abs(sb)):
            raise ValueError("(crossval) run %i's held-out data differ between the two results "
                             "(SStot %.10g and %.10g): another voxel, or another treatment of "
                             "its series" % (r, sa, sb))
    ss_tot = [sa if math.isfinite(sa) else sb for sa, sb in zip(tot_a, tot_b)]
    dres = [_value(rb[r].get("SSres")) - _value(ra[r].get("SSres")) for r in runs]
    n_runs = len(runs)
    S = sum(ss_tot)
    d = [_value(ra[r].get("R2")) - _value(rb[r].get("R2")) for r in runs]
    dw = [_ratio(n_runs * x, S) for x in dres]
    if runs and all(f is not None for f in fold_a):
        folds = sorted(set(fold_a))
        k = len(folds)
        d_fold, dw_fold = [], []
        for f in folds:
            idx = [i for i, g in enumerate(fold_a) if g == f]
            num = sum(dres[i] for i in idx)
            d_fold.append(_ratio(num, sum(ss_tot[i] for i in idx)))
            dw_fold.append(_ratio(k * num, S))
    else:
        folds = d_fold = dw_fold = None
    bt_a = a.get("byType") or {}
    bt_b = b.get("byType") or {}
    by_type = {t: _value(bt_a[t].get("cvR2")) - _value(bt_b[t].get("cvR2"))
               for t in bt_a if t in bt_b}
    return {"runs": runs, "fold": fold_a, "dR2": d, "dR2w": dw,
            "dcvR2": _value(a.get("cvR2")) - _value(b.get("cvR2")),
            "dcvr": _value(a.get("cvr")) - _value(b.get("cvr")), "byType": by_type,
            "types": [ra[r].get("type") for r in runs], "folds": folds, "dR2Fold": d_fold,
            "dR2wFold": dw_fold,
            "failedFolds": sorted(set(a.get("failedFolds") or ()) | set(b.get("failedFolds")
                                                                         or ())),
            "flagged": [bool(ra[r].get("flag") or rb[r].get("flag")) for r in runs],
            "nonFinite": [ra[r].get("flag") == "nonfinite" or rb[r].get("flag") == "nonfinite"
                          for r in runs]}


#: The fields of :func:`run_differences` that :func:`run_means` summarizes: per run, per fold.
RUN_FIELDS = ("dR2", "dR2w")
FOLD_FIELDS = ("dR2Fold", "dR2wFold")

#: :func:`run_means`' summaries over voxels.
RUN_MEAN_STATS = ("mean", "median", "trimmed")


def _summary(v, stat, trim) -> float:
    if stat == "mean":
        return float(np.mean(v))
    if stat == "median":
        return float(np.median(v))
    s = np.sort(v)
    g = int(trim * s.size)                      # (scipy.stats.trim_mean's cut: int(p * n))
    return float(np.mean(s[g:s.size - g]))


def run_means(differences, *, field="dR2", stat="mean", trim=0.2, exclude_failed=True,
              exclude_flagged=False) -> dict:
    """ROI summaries of the per-run (or per-fold) differences over voxels: the values
    :func:`sign_flip_test` (per run, with its ``fold`` as blocks or not) and
    :func:`corrected_t_test` (per fold) take. ``differences``: a list of :func:`run_differences`
    results (one per voxel, the same runs and fold plan) or a voxels x runs array of values.
    ``field`` (for :func:`run_differences` results): 'dR2' (per run, unweighted), 'dR2w' (per run,
    SStot-weighted: a voxel's mean over its runs is its dcvR2), 'dR2Fold' or 'dR2wFold' (per
    fold). ``stat``: the summary over voxels -- 'mean', 'median', or 'trimmed' (the mean after
    cutting int(trim * n) of the n values from each end, scipy.stats.trim_mean's convention; 0 <=
    ``trim`` < 0.5, default 0.2); the median and the trimmed mean bound the weight of a voxel
    whose held-out prediction exploded (module docstring, "Exploding predictions"), the mean
    does not. Which summary the analysis uses is the simulation's question.

    Voxels left out: a value that is not finite never enters a summary; with ``exclude_failed``
    (default) a voxel with a failed fold in either model, a non-finite prediction (flag
    'nonfinite') or any non-finite value of ``field`` is left out of every run's summary, so that
    every run's summary has the same voxels (without it such a voxel's other runs still count);
    with ``exclude_flagged`` also a voxel with any flagged prediction ('extreme' included) -- off
    by default: leaving out the voxels whose predictions exploded favours the model that made
    them explode (an array carries no flags: ValueError with exclude_flagged).

    Returns ``runs`` (the runs, 1-based; for a fold field the folds; for an array 1..n), ``unit``
    ('run' or 'fold'), ``field``, ``stat``, ``trim``, ``values`` (the summary per run), ``mean``
    (the plain mean of the same values, for reference), ``n`` (the voxels each summary has),
    ``fold`` (each run's fold -- :func:`sign_flip_test`'s blocks; for a fold field the folds;
    None for an array), ``flagged`` (per run, how many of the voxels kept have a flagged
    prediction there), ``excluded`` (the indices of the voxels left out) and ``nVoxels``.
    ValueError for no voxels, voxels with other runs or another fold plan, an unknown field or
    stat, a trim outside [0, 0.5)."""
    if stat not in RUN_MEAN_STATS:
        raise ValueError("(crossval) run_means: stat %r is none of %s" % (stat, RUN_MEAN_STATS))
    trim = float(trim)
    if not 0.0 <= trim < 0.5:
        raise ValueError("(crossval) run_means: trim %g is not in [0, 0.5)" % trim)
    if differences is None or len(differences) == 0:
        raise ValueError("(crossval) run_means of no voxels")
    first = differences[0]
    if isinstance(differences, np.ndarray) or not isinstance(first, dict):
        if exclude_flagged:
            raise ValueError("(crossval) run_means: exclude_flagged needs run_differences "
                             "results (an array carries no flags)")
        A = np.atleast_2d(np.asarray(differences, dtype=float))
        units = list(range(1, A.shape[1] + 1))
        unit, fold, field = "run", None, None
        failed = np.zeros(A.shape[0], dtype=bool)
        flags = np.zeros(A.shape, dtype=bool)
    else:
        if field in RUN_FIELDS:
            unit, key = "run", "runs"
        elif field in FOLD_FIELDS:
            unit, key = "fold", "folds"
        else:
            raise ValueError("(crossval) run_means: field %r is none of %s" % (
                field, RUN_FIELDS + FOLD_FIELDS))
        runs0 = list(first["runs"])
        fold0 = list(first.get("fold") or [None] * len(runs0))
        if first.get(key) is None:
            raise ValueError("(crossval) run_means: field %r needs each run's fold "
                             "(combine_folds results)" % field)
        units = list(first[key])
        fold = units if unit == "fold" else (fold0 if all(f is not None for f in fold0)
                                             else None)
        rows, failed, flags = [], [], []
        for i, d in enumerate(differences):
            runs_i = list(d["runs"])
            fold_i = list(d.get("fold") or [None] * len(runs_i))
            if runs_i != runs0 or fold_i != fold0:
                raise ValueError("(crossval) voxel %i's differences hold other runs or another "
                                 "fold plan (runs %s, folds %s; voxel 0: %s, %s)"
                                 % (i, runs_i, fold_i, runs0, fold0))
            rows.append(d[field])
            failed.append(bool(d.get("failedFolds")) or any(d.get("nonFinite") or ()))
            fl = [bool(x) for x in (d.get("flagged") or [False] * len(runs_i))]
            if unit == "run":
                flags.append(fl)
            else:
                flags.append([any(x for x, g in zip(fl, fold_i) if g == u) for u in units])
        A = np.array(rows, dtype=float).reshape(len(rows), len(units))
        failed = np.array(failed, dtype=bool)
        flags = np.array(flags, dtype=bool).reshape(A.shape)
    finite = np.isfinite(A)
    excluded = np.zeros(A.shape[0], dtype=bool)
    if exclude_failed:
        excluded |= failed | ~finite.all(axis=1)
    if exclude_flagged:
        excluded |= flags.any(axis=1)
    keep = finite & ~excluded[:, None]
    values, means, ns, n_flag = [], [], [], []
    for j in range(A.shape[1]):
        v = A[keep[:, j], j]
        ns.append(int(v.size))
        n_flag.append(int(np.sum(flags[~excluded, j])))
        if v.size:
            means.append(float(np.mean(v)))
            values.append(_summary(v, stat, trim))
        else:
            means.append(float("nan"))
            values.append(float("nan"))
    return {"runs": units, "unit": unit, "field": field, "stat": stat, "trim": trim,
            "values": values, "mean": means, "n": ns, "fold": fold, "flagged": n_flag,
            "excluded": [int(i) for i in np.flatnonzero(excluded)], "nVoxels": int(A.shape[0])}


def sign_flip_test(values, blocks=None) -> dict:
    """The exact two-sided sign-flip permutation test of the mean of ``values`` against 0 -- one
    value per held-out run, e.g. :func:`run_means`' ``values``. Under the null each value's sign
    -- with ``blocks`` (one label per value, e.g. :func:`run_means`' ``fold``) each block's: the
    values of a block flip together -- is as likely flipped, so the observed mean is compared with
    the means of all 2^B sign patterns of the B blocks (B = n without blocks), the observed one
    and its negation included: p = #{patterns with |mean| >= |observed mean|} / 2^B, ties within
    the rounding of the sums (4 n eps sum|v|) counted as extreme. The patterns are enumerated
    over the half that keeps the first block's sign and counted twice (the other half are their
    negations, exactly as extreme), so the observed signs and their negation always count: p >=
    ``pMin`` = 2/2^B -- 8 runs: 1/128; blocks per fold, 4 folds: 2/16 = 0.125, so that test can
    never give p < 0.05.

    Returns ``statistic`` (the mean of the values), ``p``, ``n``, ``nBlocks`` (B),
    ``blockLabels`` (the blocks in order of their first value; None without blocks),
    ``nPermutations`` (2^B), ``nAsExtreme``, ``pMin``. ValueError for no values, a NaN or an
    infinite value, values whose sum overflows, blocks of another length or with a missing label
    (None or NaN), more than :data:`MAX_SIGN_FLIP_RUNS` blocks.

    The statistic is the plain mean of the values given: for :func:`run_differences`' dR2
    (unweighted) it can differ from the pooled dcvR2, even in sign; for dR2w (SStot-weighted) a
    voxel's mean over its runs is its dcvR2, so with run_means(field='dR2w', stat='mean') -- the
    same voxels in every run, as the default exclusions make it -- the statistic is the ROI mean
    of dcvR2.

    **Not calibrated** (module docstring, "Caveat"): the runs a fold holds out share its fitted
    parameters, HRF and amplitude, and the folds' training sets overlap, so the per-run values
    are not independent and the per-run test (no blocks) is anti-conservative: its nominal p is
    not to be reported as such. Blocks per fold respect the pairing, not the overlap (and cannot
    reach 0.05 with 4 folds). The model-recovery simulation measures each test's actual error
    rates at the ROI level through the full pipeline; across-subject tests remain the primary
    inference."""
    v = np.asarray(values, dtype=float).ravel()
    n = v.size
    if n == 0:
        raise ValueError("(crossval) sign_flip_test of no values")
    if np.any(np.isnan(v)):
        raise ValueError("(crossval) sign_flip_test: a value is NaN (leave such runs out first)")
    if not np.all(np.isfinite(v)):
        raise ValueError("(crossval) sign_flip_test: a value is infinite (a held-out prediction "
                         "that exploded? run_means' median or trimmed mean bounds such values)")
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.sum(np.abs(v)))
        total_sum = float(np.sum(v))
    if not (math.isfinite(scale) and math.isfinite(total_sum)):
        raise ValueError("(crossval) sign_flip_test: the values' sum overflows (their magnitudes "
                         "sum to more than the largest float)")
    if blocks is None:
        sums = v
        labels = None
    else:
        bl = list(blocks) if not isinstance(blocks, np.ndarray) else list(blocks.ravel())
        if len(bl) != n:
            raise ValueError("(crossval) sign_flip_test: %i values, but %i blocks" % (n, len(bl)))
        index = {}
        idx = []
        for b in bl:
            if b is None or (isinstance(b, (float, np.floating)) and b != b):
                raise ValueError("(crossval) sign_flip_test: a value has no block (None or NaN)")
            key = b.item() if isinstance(b, np.generic) else b
            idx.append(index.setdefault(key, len(index)))
        labels = list(index)
        sums = np.zeros(len(index))
        np.add.at(sums, np.asarray(idx, dtype=np.int64), v)
    B = int(sums.size)
    if B > MAX_SIGN_FLIP_RUNS:
        raise ValueError("(crossval) sign_flip_test enumerates 2^B sign patterns: at most %i "
                         "values (or blocks), not %i" % (MAX_SIGN_FLIP_RUNS, B))
    total = 1 << B
    half = total >> 1
    target = abs(total_sum) - 4.0 * n * np.finfo(float).eps * scale
    count = 1                                  # the observed signs (code 0), always as extreme
    bits = np.arange(B - 1, dtype=np.int64)
    chunk = 1 << 16
    for start in range(1, half, chunk):
        codes = np.arange(start, min(start + chunk, half), dtype=np.int64)
        signs = 1.0 - 2.0 * ((codes[:, None] >> bits[None, :]) & 1)
        s = sums[0] + signs @ sums[1:]
        count += int(np.sum(np.abs(s) >= target))
    n_extreme = 2 * count                      # (and their negations)
    return {"statistic": total_sum / n, "p": n_extreme / total, "n": int(n), "nBlocks": B,
            "blockLabels": labels, "nPermutations": int(total), "nAsExtreme": int(n_extreme),
            "pMin": 2.0 / total}


def _t_two_sided_p(t, df) -> tuple:
    """(p, method): the two-sided p of Student's t with ``df`` > 0 degrees of freedom, 2 P(T > |t|)
    -- specfun.t_upper_tail, the cancellation-free tail through the regularized incomplete beta
    function (mrpytools needs only numpy), which specfun.tcdf takes for any df but 1: 2 tcdf(-|t|,
    df) to the bit there; for df = 1 tcdf is MATLAB's Cauchy formula 0.5 + atan(x)/pi, which
    cancels in the far tail (2e-7 relative at t = 1e10), the tail does not -- and the method's
    name, 'specfun.t_upper_tail'."""
    from ...specfun import t_upper_tail
    return float(min(1.0, 2.0 * t_upper_tail(abs(float(t)), df))), "specfun.t_upper_tail"


def corrected_t_test(differences, n_test=None, n_train=None) -> dict:
    """Nadeau & Bengio's corrected resampled t test (2003, Mach Learn 52:239-281) applied to one
    k-fold cross-validation, as Bouckaert & Frank (2004, PAKDD, LNCS 3056:3-12) apply it to
    (repeated) k-fold cross-validation: ``differences`` one value per fold -- the two models'
    score difference on that fold's held-out data, e.g. the ROI summary of each fold's pooled
    difference (:func:`run_means` with field 'dR2Fold' or 'dR2wFold') --; t = mean / sqrt((1/k +
    n_test/n_train) * s^2), s^2 the folds' sample variance (k - 1 in its denominator), with k - 1
    degrees of freedom; two-sided p. The term n_test/n_train inflates the plain t test's 1/k for
    the overlap of the training sets. ``n_test`` / ``n_train``: the folds' test and training set
    sizes (scalars, or one per fold; runs or frames -- only the ratio mean(n_test) /
    mean(n_train) enters); neither given: 1/(k-1), a partition into k folds of equal size (his
    folds: 2 of 8 runs held out, 2/6; by frames 311/933 -- also 1/3).

    The p: 2 P(T > |t|) by specfun.t_upper_tail (the regularized incomplete beta function; within
    about 1e-13 of closed forms of the t distribution, tested) -- ``pMethod``
    'specfun.t_upper_tail'.

    **A heuristic**: the correction assumes the folds' estimates correlate by n_test/(n_test +
    n_train), which Nadeau & Bengio derived for random train/test subsampling, not for k-fold;
    in Bouckaert & Frank's experiments it brought the uncorrected test's Type I error down
    toward the nominal level. With k = 4 it has 3 degrees of freedom and little power, and in
    the module docstring's toy null with correlated fold effects it still rejected too often.
    The model-recovery simulation calibrates it (its actual false-positive rate at the ROI level
    through the full pipeline); across-subject tests remain the primary inference.

    Returns ``t``, ``df``, ``p``, ``mean``, ``sd`` (the folds' sample SD), ``k``, ``ratio``
    (n_test/n_train), ``varianceFactor`` (1/k + ratio) and ``pMethod`` ('specfun.t_upper_tail',
    or 'zero variance').
    With zero variance: t = 0 and p = 1 for a zero mean, else t = +-inf and p = 0. ValueError for
    fewer than 2 folds, a difference that is not finite, sizes that are not positive and finite
    (or not one per fold), one of n_test / n_train without the other."""
    d = np.asarray(differences, dtype=float).ravel()
    k = int(d.size)
    if k < 2:
        raise ValueError("(crossval) corrected_t_test needs at least 2 folds' differences, not %i"
                         % k)
    if not np.all(np.isfinite(d)):
        raise ValueError("(crossval) corrected_t_test: a difference is not finite")
    if n_test is None and n_train is None:
        ratio = 1.0 / (k - 1)
    elif n_test is None or n_train is None:
        raise ValueError("(crossval) corrected_t_test: give both n_test and n_train, or neither "
                         "(then 1/(k-1))")
    else:
        nt = np.asarray(n_test, dtype=float).ravel()
        nr = np.asarray(n_train, dtype=float).ravel()
        if nt.size not in (1, k) or nr.size not in (1, k):
            raise ValueError("(crossval) corrected_t_test: n_test / n_train must be one value or "
                             "one per fold (%i)" % k)
        if not (np.all(np.isfinite(nt)) and np.all(np.isfinite(nr)) and np.all(nt > 0)
                and np.all(nr > 0)):
            raise ValueError("(crossval) corrected_t_test: n_test / n_train must be positive and "
                             "finite")
        ratio = float(np.mean(nt) / np.mean(nr))
    mean = float(np.mean(d))
    var = float(np.var(d, ddof=1))
    factor = 1.0 / k + ratio
    df = k - 1
    if var > 0:
        t = mean / math.sqrt(factor * var)
        p, method = _t_two_sided_p(t, df)
    else:
        t = 0.0 if mean == 0 else math.copysign(math.inf, mean)
        p, method = (1.0 if mean == 0 else 0.0), "zero variance"
    return {"t": float(t), "df": df, "p": float(p), "mean": mean, "sd": math.sqrt(var), "k": k,
            "ratio": ratio, "varianceFactor": factor, "pMethod": method}
