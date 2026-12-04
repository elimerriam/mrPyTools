"""Cross-validation of pRF models across runs -- the machinery of notes/08_prf_model_comparison.md
(the user's decisions of 2026-12-04: cross-validation across runs as the primary criterion, 4
stratified folds, the score cvR2 with the training amplitude and cvr next to it, a model-recovery
simulation first). Library code: the model-recovery simulation (tools/) uses it first, the pRF
driver later; nothing here touches ``mlr``, a view or Qt except :func:`scan_run_labels`, which
reads a view.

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
  ``SStot = sum((y-mean(y))^2)``, ``n``, the run's correlation ``r = corr(y, m)``;
* pooled over all held-out frames of all folds (each run is held out once): ``cvR2 = 1 - sum
  SSres / sum SStot`` -- the primary score, which can be negative and charges a model whose
  amplitude does not generalize -- and ``cvr``, the correlation of the held-out frames after each
  run's own demeaning with their predictions ``beta*m``: within a fold corr(y, m), scale-free;
  across folds the training amplitude puts each fold's model in the data's units (each fold's
  parameters give its model time courses their own scale -- a CSS exponent by orders of
  magnitude: one of his voxels' four CSS folds had models of RMS 1 to 8.5 --, so the raw models
  pooled would mix scales: there CSS's cvr came out 0.74 against 0.89 with beta*m and per-run r
  of 0.84 to 0.94); a scale error common to all folds is cvR2's to charge. Per stimulus type the
  same pooled over that type's runs.

**Run labels and stratified folds** (:func:`run_labels`, :func:`scan_run_labels`,
:func:`stratified_folds`). His sessions mix wedges, rings and bars: each run's label says its
stimulus type and direction group -- from its stimfile where it says it (mglRetinotopy's
``stimulus.stimulusType``: 1 wedges, 2 rings, 3 bars, 4 barsTask, 5 barsFix; for wedges and rings
``stimulus.direction``, +1 or -1; for bars the directions its trials swept, the task's barAngle
values without the blanks, -1), else from the stimulus images (the frame count: runs of one
protocol have one length; runs with equal image sequences always share a label), labels given by
the caller taking precedence. The folds spread each label's runs over the folds as evenly as
possible, so that every training set holds every label wherever the label has two runs or more
(a label with one run is missing from exactly one training set, the fold that holds it out) and
every test set the same mix; a balance report says where that cannot hold. His session
(Concatenation 1 = Raw 1-8): wedges(+1), wedges(-1), rings(+1), rings(-1) and four bar runs that
each swept 0, 45, ..., 315 degrees (in different orders) -> the folds {1, 5}, {2, 6}, {3, 7},
{4, 8}: each holds out one wedge/ring run and one bar run.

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
does not start with run 1 samples the HRF at another step: its model time courses differ from the
full concatenation's restricted ones by up to 2e-6 of their scale (measured: 1.7e-6 to 1.9e-6 for
three pRFs over every fold's sub-concatenations), the order of single-precision rounding of the
stimulus products; each held-out run is predicted with its own time step. A ``SubConcat`` records
the step it uses.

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

**Fitting** in this process (:meth:`CVFold.fit`, :func:`cv_voxel`), or in the driver's
:class:`~mrpytools.analysis.prf.driver.FitPool` (a simulation's many voxels)::

    plan = prepare_cv(stim, concat_info, fit_type_params, labels=labels, k=4, frame_period=1.5)
    per_voxel = [[] for _ in series]                      # series: voxels x the full frames
    for fold in plan.folds:
        fold.prepare()                                    # the training prefit (0.57 GB: above)
        with FitPool(fold.static(len(series)), n_workers) as pool:
            done = pool.run(fold.tasks(series), cancelled=lambda: False)
        for k, one in enumerate(fit_results(done)):       # (params, hrfIndex, r2) per voxel
            per_voxel[k].append(fold.evaluate(series[k], *one) if one else fold.failed())
        fold.release()
    scores = [combine_folds(r) for r in per_voxel]        # cvR2, cvr, per run, per type

``fold.static(n)`` is the static dict the driver's workers fit with (the training
sub-concatenation's operator, concatInfo, prefit, paramsInfo and the run's choices: model, power,
precision, lean objective), ``fold.tasks(series)`` the workers' tasks (the training frames of each
voxel's series); the evaluation needs only the fitted parameters and is cheap (model time courses,
no fit).

**What the scores are computed from** -- no leakage of held-out data: the training call sees the
training frames only (its prefit is computed from the training runs' stimulus, its series from
the training frames; the HRF is chosen on them, the amplitude beta fitted on them); a held-out
run enters only its own prediction. tests/test_prf_crossval.py changes a held-out run's data and
stimulus and checks that every trained parameter, hrfIndex, beta and the training prefit stay
the same bit for bit.

**The series** as pRFFit treats it (:func:`treated_series`): a concatenation's (its concatInfo has
hipassfilter) as it is; one without hipassfilter divided by its mean, its linear trend and mean
taken out, times 100 (pRFFit's percentTSeries) -- of the frames pRFFit is given: the training
frames in the training call, each held-out run's frames alone for its prediction. A
concatenation's own junk frames are 0 (concatTSeries removes the component scans' junk frames and
records them per run in concatInfo.junkFrames / totalJunkedFrames, which the models use per run).

**Statistics** (:func:`run_differences`, :func:`run_means`, :func:`sign_flip_test`): per held-out
run the difference of two models' scores ``d_run = R2_A - R2_B`` (each from the run's SSres /
SStot), the pooled ``dcvR2``; the ROI mean of d_run per held-out run over voxels; the exact
two-sided sign-flip permutation test over runs (2^n sign flips: for n = 8 runs 256, smallest
two-sided p 1/128). **Caveat**: the folds' training sets overlap (each run is in k-1 of them), so
the held-out runs' scores are not independent replications of the whole procedure; there is no
unbiased estimator of a cross-validation score's variance (Bengio & Grandvalet 2004, J Mach
Learn Res 5:1089-1105), and the sign-flip p is approximate -- the model-recovery simulation
calibrates its false-positive rate (notes/08, section 5).

Not here yet (notes/08, "Implementation status"): the driver's cross-validated analysis (folds
fitted as sub-concatenations in its FitPool, cvR2 / cvr overlays, each fold's parameters and HRF
index), a comparison tool and the recovery simulation.
"""

from __future__ import annotations

import logging

import numpy as np

from ...io.matfile import MatStruct, MatStructArray, is_empty
from . import fit as F
from . import hrflibrary as HL
from . import models as M

__all__ = ["STIMULUS_TYPES", "BAR_TYPES", "PER_RUN_FIELDS", "PER_FRAME_FIELDS", "run_labels",
           "stimfile_label", "image_labels", "scan_run_labels", "label_key", "label_type",
           "stratified_folds", "check_folds", "balance_report", "SubConcat",
           "sub_concatenation", "run_frames", "treated_series", "prepare_cv", "CVPlan",
           "CVFold", "fit_results", "combine_folds", "cv_voxel", "run_differences",
           "run_means", "sign_flip_test", "MAX_SIGN_FLIP_RUNS", "CHUNK_VOXELS"]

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
    barAngles in order, blanks included), ``key`` ('wedges(+1)', 'bars(0,45,90)') and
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
    else:
        direction = _num(stimulus.get("direction"), 1.0)
        out["directions"] = "%+d" % int(direction)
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
    as sorted lists of ints, in the order given. ValueError otherwise."""
    n = int(n_runs)
    out = []
    for f in folds:
        runs = [int(r) for r in np.ravel(np.asarray(f, dtype=float))]
        if any(float(r) != float(x) for r, x in zip(runs, np.ravel(np.asarray(f, dtype=float)))):
            raise ValueError("(crossval) fold %r: runs must be whole numbers" % (f,))
        out.append(sorted(runs))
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
    held out there) --; ``types`` -- the same per stimulus type (``missingFromTraining``); ``even``
    (every label's runs spread as evenly as possible: its per-fold counts differ by at most 1),
    ``complete`` (no label with two runs or more missing from any training set; a label with one
    run is missing from one), ``balanced`` (both) and ``text`` (a printable summary)."""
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
    for t, g in tgroups.items():
        g["missingFromTraining"] = [f + 1 for f, test in enumerate(folds)
                                    if all(r in test for r in g["runs"])]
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
                     "%s (fold %s)" % (t, ", ".join(str(f) for f in fs)) for t, fs in lost.items()))
    return {"folds": fold_rows, "groups": groups, "types": tgroups, "even": even,
            "complete": complete, "balanced": even and complete, "text": "\n".join(lines)}


def stratified_folds(labels, k=4, *, folds=None) -> dict:
    """Deterministic folds over runs, stratified by label: ``labels`` one per run (1-based order;
    :func:`run_labels` dicts -- their ``key`` -- or strings). Each label's runs are spread over the
    folds as evenly as possible -- the labels with the most runs first (then by their first run),
    each run to the fold that holds out the fewest of its label's runs so far, then the fewest
    runs, then the lowest number -- so that a label with two runs or more is in every training
    set and a label with fewer runs than folds is held out by some folds only (missing from
    exactly one training set when it has one run); the folds are numbered by their first run.
    ``folds``: explicit folds instead (validated, :func:`check_folds`; ``k`` is then their
    number). Returns a dict: ``k``, ``folds`` (per fold its held-out runs, sorted), ``train``
    (per fold its training runs), ``labels`` (the keys), ``report`` (:func:`balance_report`)."""
    keys = [label_key(lab) for lab in labels]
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
                f = min(range(k), key=lambda j: (sum(1 for q in assign[j] if keys[q - 1] == key),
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
    """The driver's worker results as :meth:`CVFold.evaluate`'s arguments: ``task_results`` what
    FitPool.run returns for :meth:`CVFold.tasks` -- per task driver._fit_voxels' (results,
    messages), each voxel's result None or (r2, polarAngle, eccentricity, std, params, r[,
    hrfIndex]) -- flattened to one entry per voxel, in the tasks' order: None or (params, hrfIndex
    or None, r2)."""
    out = []
    for res, _msgs in task_results:
        for one in res:
            if one is None:
                out.append(None)
                continue
            k = float(one[6]) if len(one) > 6 else None
            out.append((np.asarray(one[4], dtype=float).ravel(), k, float(one[0])))
    return out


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

    # -- the training first call -----------------------------------------------------------------
    def prepare(self, *, progress=None):
        """pRFFit's first call on the training sub-concatenation, as the driver's per scan
        (returnPrefit; concatInfoIsOwn): the prefit computed from the training runs' stimulus
        alone -- with hrfType 'GLMsingle library' the joint prefit --, the paramsInfo (the plan's)
        and the concatInfo the voxels' calls get. Once; returns the fold. ``progress``: pRFFit's
        (called while the prefit computes; raise there to cancel)."""
        if self.first is not None:
            return self
        p = self.plan
        first = F.pRFFit(None, p.scan, [], [], [], stim=self.train.stim,
                         concatInfo=self.train.concat_info, concatInfoIsOwn=True,
                         fitTypeParams=p.fit_type_params, returnPrefit=True,
                         framePeriod=p.frame_period, junkFrames=0.0, paramsInfo=p.params_info,
                         matlab=p.matlab, model=p.model, literal_power=p.literal_power,
                         double=p.double, disp=p.disp, warn=p.warn,
                         progress=progress or p.progress)
        if first is None:
            raise RuntimeError("(crossval) pRFFit's first call on fold %i's training runs gave "
                               "nothing (no stimulus)" % self.index)
        self.first = first
        return self

    def release(self):
        """Let the fold's first call go (its prefit: the bulk of a fold's memory) and the training
        operator's per-fit constants of the lean objective (a fresh operator over the same
        frames). :meth:`prepare` computes them again."""
        self.first = None
        self.plan._contexts.pop(id(self.train), None)
        self.train = sub_concatenation(self.plan.op, self.plan.concat_info, self.train_runs)

    def _need(self):
        if self.first is None:
            raise RuntimeError("(crossval) fold %i is not prepared: call fold.prepare() first"
                               % self.index)
        return self.first

    def memory(self) -> dict:
        """The fold's memory, before or after :meth:`prepare`: ``trainFrames``, ``gridPoints``
        (7623, or 196 with quickPrefit), ``hrfs`` (20 with the library, else None), ``dtype``,
        ``prefitBytes`` (the prefit's model responses: 20 x grid points x frames float32 with the
        library, grid points x frames float64 otherwise), ``computed`` and, once computed,
        ``actualBytes`` (the prefit's own size). The stimulus operators share the full
        concatenation's frames (no copy)."""
        p = self.plan
        quick = p.fit_type_params.get("quickPrefit")
        n_grid = int(_num(F.prefit_grid(quick if quick is not None else 0).n))
        T = self.train.n_frames
        lib = p.hrf_type == HL.LIBRARY
        out = {"fold": self.index, "trainFrames": T, "gridPoints": n_grid,
               "hrfs": HL.LIBRARY_SIZE if lib else None,
               "dtype": "float32" if lib else "float64",
               "prefitBytes": (HL.LIBRARY_SIZE * n_grid * T * 4) if lib else n_grid * T * 8,
               "computed": self.first is not None}
        if self.first is not None:
            mr = self.first.prefit.get("modelResponse") if self.first.get("prefit") is not None \
                else None
            out["actualBytes"] = int(np.asarray(mr).nbytes) if mr is not None else 0
        return out

    # -- the driver's worker pool ----------------------------------------------------------------
    def static(self, n_voxels=1, *, group_name="") -> dict:
        """The static dict of the driver's FitPool for this fold (driver.compute_prf's: the
        training operator, concatInfo, prefit and paramsInfo of :meth:`prepare`, the plan's
        fitTypeParams, frame period, model, power, precision and lean objective; junk frames 0)."""
        first = self._need()
        p = self.plan
        return {"scan": p.scan, "groupName": group_name, "stim": self.train.stim,
                "concatInfo": first.concatInfo, "prefit": first.prefit,
                "fitTypeParams": p.fit_type_params, "n": int(n_voxels),
                "framePeriod": p.frame_period, "junkFrames": 0.0,
                "paramsInfo": first.paramsInfo, "matlab": p.matlab, "model": p.model,
                "literalPower": bool(p.literal_power), "double": bool(p.double),
                "lean": bool(p.lean)}

    def train_series(self, series) -> np.ndarray:
        """The training frames of a voxel's full series (1-D), or of several (voxels x frames)."""
        a = np.asarray(series, dtype=float)
        return a[..., self.train.frames]

    def tasks(self, series, *, coords=None, chunk=CHUNK_VOXELS) -> list:
        """The FitPool tasks of voxels ``series`` (voxels x the full concatenation's frames):
        driver._fit_voxels' (indices, x, y, z, training series rows), ``chunk`` voxels each.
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
    def fit(self, series, *, voxel=None, optim_info=None, disp=None):
        """pRFFit on the training frames of a voxel's full series (1-D, the full concatenation's
        frames as read from its file), as the driver fits a voxel (driver._fit_voxels' call with
        the fold's :meth:`static`): the prefit, the shape grid, the nonlinear fit, the HRF
        re-check. Returns None when pRFFit gives nothing (a NaN in the series), else a dict:
        ``params`` (1-D), ``hrfIndex`` (the library's 1-20, None with 'canonical'), ``r2`` (the
        fit's in-sample r2) and ``r`` (its per-run correlations). ``voxel``: (x, y, z) for its
        messages; ``optim_info``: pRFFit's."""
        first = self._need()
        p = self.plan
        x, y, z = (1.0, 1.0, 1.0) if voxel is None else (float(c) for c in voxel)
        ts = self.train_series(series)
        out = F.pRFFit(None, p.scan, x, y, z, stim=self.train.stim, concatInfo=first.concatInfo,
                       prefit=first.prefit, fitTypeParams=p.fit_type_params,
                       tSeries=np.asarray(ts, dtype=float).reshape(-1, 1),
                       framePeriod=p.frame_period, junkFrames=0.0, paramsInfo=first.paramsInfo,
                       matlab=p.matlab, model=p.model, literal_power=p.literal_power,
                       double=p.double, lean=p.lean, disp=disp or p.disp, warn=p.warn,
                       optim_info=optim_info)
        if out is None:
            return None
        k = float(np.ravel(out.hrfIndex)[0]) if "hrfIndex" in out else None
        return {"params": np.asarray(out.params, dtype=float).ravel(), "hrfIndex": k,
                "r2": float(out.r2), "r": np.asarray(out.r, dtype=float).ravel()}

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
                         "Sy": nan, "Sm": nan, "Smm": nan, "Sym": nan})
        return self._result(None, None, None, nan, nan, runs)

    def _result(self, params, hrf_index, r2, beta, offset, runs):
        return {"fold": self.index, "trainRuns": list(self.train_runs),
                "testRuns": list(self.test_runs),
                "params": None if params is None else np.asarray(params, dtype=float).ravel(),
                "hrfIndex": hrf_index, "trainR2": r2, "beta": beta, "offset": offset,
                "failed": params is None, "runs": runs}

    def evaluate(self, series, params, hrf_index=None, r2=None, *, return_series=False) -> dict:
        """The fold's scores for one voxel fitted with ``params`` (and ``hrf_index``, the library
        HRF: required with hrfType 'GLMsingle library'): the training amplitude ``beta`` and
        ``offset`` (scaleAndOffset of the training series on the training model time course, the
        slope clipped at 0), and per held-out run ``run``, ``label``, ``type``, ``n``, ``SSres``
        (of ``yhat = beta*m + mean(y)``), ``SStot``, ``R2`` (1 - SSres/SStot), ``r`` (corr(y, m))
        and the sums :func:`combine_folds` pools for cvr (``Sy``: of the demeaned y; ``Sm``,
        ``Smm``, ``Sym``: of the prediction less the run's mean, beta*m; ``SStot`` is the sum of
        the demeaned y squared). ``series``: the voxel's full series (the full concatenation's
        frames as read). ``r2``: the fit's in-sample r2, carried along. ``return_series``: each
        run's ``y`` (as pRFFit treats it), ``m`` (unscaled) and ``yhat`` too."""
        p = self.plan
        P = np.asarray(params, dtype=float).ravel()
        k = _hrf_arg(p, hrf_index)
        full = np.asarray(series, dtype=float).ravel()
        y_train = treated_series(full[self.train.frames], self.train.concat_info)
        m_train = p.model_time_course(self.train, P, k)
        beta, offset = _scale_coefficients(m_train, y_train)
        runs = []
        for sub in self.tests:
            r = sub.runs[0]
            y = treated_series(full[sub.frames], sub.concat_info)
            m = p.model_time_course(sub, P, k)
            yc = y - np.mean(y)
            # (the prediction less the run's mean: also cvr's model -- each fold's model time
            # courses in the data's units through its training amplitude; pooled raw, the folds'
            # parameters would give them different scales, a CSS exponent by orders of magnitude)
            pred = beta * m
            res = yc - pred
            ss_res = float(res @ res)
            ss_tot = float(yc @ yc)
            with np.errstate(invalid="ignore", divide="ignore"):
                r2_run = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            lab = p.labels[r - 1]
            one = {"run": r, "label": label_key(lab), "type": label_type(lab), "n": int(y.size),
                   "SSres": ss_res, "SStot": ss_tot, "R2": float(r2_run),
                   "r": float(M.corr(y, m)), "Sy": float(np.sum(yc)), "Sm": float(np.sum(pred)),
                   "Smm": float(pred @ pred), "Sym": float(yc @ pred)}
            if return_series:
                one["y"] = y
                one["m"] = m
                one["yhat"] = pred + np.mean(y)
            runs.append(one)
        return self._result(P, None if k is None else float(k), r2, beta, offset, runs)

    def voxel(self, series, *, voxel=None, return_series=False, optim_info=None) -> dict:
        """:meth:`fit` then :meth:`evaluate` of one voxel (:meth:`failed` when the fit gives
        nothing)."""
        got = self.fit(series, voxel=voxel, optim_info=optim_info)
        if got is None:
            return self.failed()
        return self.evaluate(series, got["params"], got["hrfIndex"], got["r2"],
                             return_series=return_series)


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


class CVPlan:
    """The cross-validation of one scan (:func:`prepare_cv`): ``op`` (the full concatenation's
    StimOperator), ``concat_info``, ``fit_type_params`` (dispFit off), ``params_info``,
    ``frame_period``, ``model``, ``matlab``, ``literal_power``, ``double``, ``lean``,
    ``hrf_type``, ``labels`` (one :func:`run_labels` dict per run), ``split`` (the
    :func:`stratified_folds` dict: folds, balance report), ``folds`` (:class:`CVFold`),
    ``n_runs``, ``n_frames``, ``run_frames``."""

    def __init__(self, op, concat_info, fit_type_params, params_info, split, labels, *,
                 frame_period, scan, model, matlab, literal_power, double, lean, disp, warn,
                 progress):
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
        self.folds = [CVFold(self, f + 1, test, train)
                      for f, (test, train) in enumerate(zip(split["folds"], split["train"]))]

    def __repr__(self):
        return "CVPlan(%i runs, %i folds: %s)" % (self.n_runs, len(self.folds),
                                                  [list(f.test_runs) for f in self.folds])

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
        together, with a printable ``text``."""
        rows = [f.memory() for f in self.folds]
        big = max(r["prefitBytes"] for r in rows)
        tot = sum(r["prefitBytes"] for r in rows)
        lines = ["prefit per fold (%s, %i grid points%s):" % (
            self.hrf_type, rows[0]["gridPoints"],
            ", %i HRFs, float32" % HL.LIBRARY_SIZE if rows[0]["hrfs"] else ", float64")]
        for r in rows:
            lines.append("  fold %i: %i training frames, %s" % (r["fold"], r["trainFrames"],
                                                               _size_text(r["prefitBytes"])))
        lines.append("  one fold at a time: %s; all folds at once: %s" % (_size_text(big),
                                                                         _size_text(tot)))
        return {"folds": rows, "maxBytes": big, "totalBytes": tot, "text": "\n".join(lines)}

    # -- model time courses ----------------------------------------------------------------------
    def _context(self, sub):
        """fitParams and a call context as pRFFit has them for a getModelResponse call on ``sub``
        (pRFFit's parseArgs with the plan's fitTypeParams and paramsInfo, its copy of the
        concatInfo passed in -- isConcat true --, setFitParams; the stimulus operator, model,
        power and precision of the plan), made once per sub-concatenation."""
        got = self._contexts.get(id(sub))
        if got is not None and got[0] is sub:
            return got[1], got[2]
        fp = MatStruct()
        fp.dispFit = 0.0
        fp.stim = list(sub.stim.stim)
        fp.optimDisplay = "off"
        fp.getModelResponse = 1.0
        fp.params = None
        ci = sub.concat_info.copy(deep=False)
        ci.isConcat = True                      # (pRFFit's copy of a concatInfo passed in)
        fp.concatInfo = ci
        fp.prefit = None
        fp.xFlipStimulus = 0.0
        fp.yFlipStimulus = 0.0
        fp.timeShiftStimulus = 0.0
        fp.rfType = "gaussian"
        fp.betaEachScan = 0.0
        fp.justGetStimImage = None
        fp.verbose = 1.0
        fp.returnPrefit = 0.0
        fp.junkFrames = 0.0
        fp.framePeriod = self.frame_period
        for key, value in self.params_info.items():
            fp[key] = value
        for key, value in self.fit_type_params.items():
            fp[key] = value
        if fp.get("prefitOnly") is None or (isinstance(fp.prefitOnly, np.ndarray)
                                            and fp.prefitOnly.size == 0):
            fp.prefitOnly = False
        fp.dispstr = ""
        if fp.get("quickPrefit") is None:
            fp.quickPrefit = False
        F.set_fit_params(fp, matlab=self.matlab, disp=_quiet, allow_dialog=False,
                         model=self.model)
        ctx = F._Ctx(self.matlab, _quiet, _quiet, None)
        ctx.given_op = sub.stim
        ctx.model_name = self.model
        ctx.literal_power = bool(self.literal_power)
        ctx.double = bool(self.double)
        ctx.hrf_type = self.hrf_type
        if len(self._contexts) >= _MAX_CONTEXTS:           # (sub-concatenations made ad hoc)
            self._contexts.clear()
        self._contexts[id(sub)] = (sub, fp, ctx)
        return fp, ctx

    def model_time_course(self, sub, params, hrf_index=None) -> np.ndarray:
        """The model time course of the sub-concatenation ``sub`` (a :class:`SubConcat` of this
        plan) for ``params`` -- unscaled: what pRFFit's getModelResidual computes before
        scaleAndOffset (justGetModel; each run's model resampled where its length is not the
        run's, its concatenation filtering or its mean removed), with the library HRF
        ``hrf_index`` (1-based; required with 'GLMsingle library'), the stimulus products in the
        plan's precision (pRFFit's getModelResponse's: double for 'levenberg-marquardt'). 1-D,
        the sub-concatenation's frames."""
        k = _hrf_arg(self, hrf_index)
        fp, ctx = self._context(sub)
        ctx.hrf_index = k
        _res, m, _rf, _r = F.get_model_residual(np.asarray(params, dtype=float).ravel(), None, fp,
                                                True, ctx=ctx, hrf_index=k)
        return np.asarray(m, dtype=float).ravel()

    def full(self) -> SubConcat:
        """The whole concatenation as a SubConcat (every run): for checks."""
        return sub_concatenation(self.op, self.concat_info, range(1, self.n_runs + 1))


def prepare_cv(stim, concat_info, fit_type_params, folds=None, *, labels=None, k=4,
               frame_period, junk_frames=0, params_info=None, model=None, scan=1, matlab=False,
               literal_power=None, double=None, lean=None, disp=None, warn=None,
               progress=None) -> CVPlan:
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
    library' with gaussian-hdr (fit.check_hrf_type), a concatInfo without totalJunkedFrames."""
    disp = disp or _quiet
    warn = warn or _log.warning
    ftp = MatStruct()
    if fit_type_params is not None:
        for key, value in (fit_type_params.items() if hasattr(fit_type_params, "items") else []):
            ftp[key] = value
    ftp.dispFit = 0.0
    if bool(_num(ftp.get("betaEachScan"), 0)):
        raise ValueError("(crossval) betaEachScan must be off for cross-validation: the training "
                         "amplitude is one scaleAndOffset across the training runs")
    nj = int(_num(junk_frames, 0) or 0)
    if nj:
        raise ValueError("(crossval) the scan has %i junk frames of its own; a concatenation has "
                         "none (concatTSeries records its runs' junk frames per run in its "
                         "concatInfo), and pRFFit would drop them from the start of the whole "
                         "series, not of each run" % nj)
    ci = concat_info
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
    return CVPlan(op, ci, ftp, params_info, split, labels, frame_period=float(frame_period),
                  scan=scan, model=model, matlab=bool(matlab), literal_power=literal_power,
                  double=double, lean=lean, disp=disp, warn=warn, progress=progress)


# ==============================================================================================
# 5. one voxel: the folds pooled
# ==============================================================================================
def _pool(runs) -> tuple:
    """cvR2 and cvr of held-out runs' entries (module docstring): 1 - sum SSres / sum SStot, and
    the correlation of the held-out frames (each run demeaned) with their predictions (beta*m) --
    from the runs' sums, centred over all their frames as corr() centres."""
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
    with np.errstate(invalid="ignore", divide="ignore"):
        cv_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        cov = sym - sy * sm / n
        vy = syy - sy * sy / n
        vm = smm - sm * sm / n
        cvr = float(np.float64(cov) / np.sqrt(np.float64(vy)) / np.sqrt(np.float64(vm)))
    if cvr == cvr and abs(cvr) > 1:
        cvr = cvr / abs(cvr)
    return float(cv_r2), cvr, int(n)


def combine_folds(fold_results) -> dict:
    """One voxel's folds pooled (:meth:`CVFold.evaluate` / :meth:`CVFold.voxel` results, one per
    fold): ``cvR2`` (1 - sum SSres / sum SStot over every held-out frame, each fold's runs
    predicted with that fold's beta; NaN when any fold failed or a score is NaN), ``cvr`` (the
    correlation of the held-out frames, each run demeaned, with their predictions beta*m -- the
    training amplitude puts each fold's model time courses in the data's units, so that folds
    whose parameters give the model another scale pool as one; it ignores a scale error common to
    all folds, which cvR2 charges; within one fold it is corr(y, m)), ``nFrames``; ``runs`` (each
    held-out run's entry with its ``fold``, by run); ``byType`` and ``byLabel`` (per stimulus type
    / label: ``cvR2``, ``cvr``, ``runs``, ``nFrames``); ``folds`` (per fold ``fold``,
    ``trainRuns``, ``testRuns``, ``params``, ``hrfIndex``, ``beta``, ``offset``, ``trainR2``,
    ``failed``); ``failedFolds``. A plain dict (numpy arrays: the params, and the series when
    evaluated with return_series)."""
    runs = []
    folds = []
    failed = []
    for res in fold_results:
        folds.append({key: res.get(key) for key in ("fold", "trainRuns", "testRuns", "params",
                                                    "hrfIndex", "beta", "offset", "trainR2",
                                                    "failed")})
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
    out = {"cvR2": cv_r2, "cvr": cvr, "nFrames": n, "runs": runs, "folds": folds,
           "failedFolds": failed, "byType": {}, "byLabel": {}}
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


# ==============================================================================================
# 6. statistics
# ==============================================================================================
def run_differences(a, b) -> dict:
    """Two models' scores of one voxel compared (:func:`combine_folds` results of the same plan's
    folds): per held-out run ``dR2`` = R2_A - R2_B (each from the run's SSres / SStot), the pooled
    ``dcvR2`` = cvR2_A - cvR2_B and ``dcvr``, and per stimulus type ``byType`` (the pooled
    difference of that type's runs). ``runs``: the held-out runs, in order."""
    ra = {r["run"]: r for r in a["runs"]}
    rb = {r["run"]: r for r in b["runs"]}
    if sorted(ra) != sorted(rb):
        raise ValueError("(crossval) the two results hold out other runs (%s and %s)"
                         % (sorted(ra), sorted(rb)))
    runs = sorted(ra)
    d = [float(ra[r]["R2"] - rb[r]["R2"]) for r in runs]
    by_type = {t: float(a["byType"][t]["cvR2"] - b["byType"][t]["cvR2"])
               for t in a["byType"] if t in b["byType"]}
    return {"runs": runs, "dR2": d, "dcvR2": float(a["cvR2"] - b["cvR2"]),
            "dcvr": float(a["cvr"] - b["cvr"]), "byType": by_type,
            "types": [ra[r]["type"] for r in runs]}


def run_means(differences) -> dict:
    """The ROI mean of the per-run differences over voxels: ``differences`` a list of
    :func:`run_differences` results (one per voxel, the same runs) or a voxels x runs array of
    d_run values. Voxels whose d_run is NaN for a run are left out of that run's mean (``n``: how
    many each run's mean has). Returns ``runs`` (1-based; for an array 1..n), ``mean``, ``n``:
    the values :func:`sign_flip_test` takes."""
    if isinstance(differences, np.ndarray) or (differences and not isinstance(differences[0],
                                                                              dict)):
        A = np.atleast_2d(np.asarray(differences, dtype=float))
        runs = list(range(1, A.shape[1] + 1))
    else:
        runs = list(differences[0]["runs"])
        for d in differences:
            if list(d["runs"]) != runs:
                raise ValueError("(crossval) the voxels' differences hold other runs")
        A = np.array([d["dR2"] for d in differences], dtype=float)
    ok = ~np.isnan(A)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.where(ok, A, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)
    return {"runs": runs, "mean": [float(v) for v in mean], "n": [int(v) for v in n]}


def sign_flip_test(values) -> dict:
    """The exact two-sided sign-flip permutation test of the mean of ``values`` (one per held-out
    run: e.g. the ROI mean of d_run, :func:`run_means`) against 0: under the null each value's sign
    is as likely flipped, so the mean is compared with the means of all 2^n sign flips (the
    observed one included) -- p = #{flips with |mean| >= |observed mean|} / 2^n, ties within the
    rounding of the sums (4 n eps sum|v|) counted as extreme. For n = 8 runs 256 flips: the
    smallest two-sided p is 2/256 = 1/128 (all values of one sign: only the observed signs and
    their negation are as extreme). Returns ``statistic`` (the mean), ``p``, ``n``,
    ``nPermutations``, ``nAsExtreme``, ``pMin`` (2 / 2^n). ValueError for NaN values or more than
    :data:`MAX_SIGN_FLIP_RUNS` of them.

    Caveat (module docstring): the folds' training sets overlap, so the runs' scores are not
    independent replications of the whole procedure (no unbiased variance estimator: Bengio &
    Grandvalet 2004) and this p is approximate; the model-recovery simulation calibrates it."""
    v = np.asarray(values, dtype=float).ravel()
    n = v.size
    if n == 0:
        raise ValueError("(crossval) sign_flip_test of no values")
    if np.any(np.isnan(v)):
        raise ValueError("(crossval) sign_flip_test: a value is NaN (leave such runs out first)")
    if n > MAX_SIGN_FLIP_RUNS:
        raise ValueError("(crossval) sign_flip_test enumerates 2^n sign flips: at most %i values, "
                         "not %i" % (MAX_SIGN_FLIP_RUNS, n))
    observed = float(np.sum(v) / n)
    total = 1 << n
    tol = 4.0 * n * np.finfo(float).eps * float(np.sum(np.abs(v))) / n
    target = abs(observed) - tol
    bits = np.arange(n, dtype=np.int64)
    count = 0
    chunk = 1 << 16
    for start in range(0, total, chunk):
        codes = np.arange(start, min(start + chunk, total), dtype=np.int64)
        signs = 1.0 - 2.0 * ((codes[:, None] >> bits[None, :]) & 1)
        means = (signs @ v) / n
        count += int(np.sum(np.abs(means) >= target))
    return {"statistic": observed, "p": count / total, "n": int(n), "nPermutations": int(total),
            "nAsExtreme": int(count), "pMin": 2.0 / total}
