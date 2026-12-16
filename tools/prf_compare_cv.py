#!/usr/bin/env python3
"""Compare two cross-validated pRF analyses of the same voxels -- e.g. 'gaussian-css' against the
port's 'divNorm-neural', both with hrfType 'GLMsingle library' -- by how well each predicts the
runs its folds held out: the comparison tool of notes/08_prf_model_comparison.md (section 7, item
2; the user's decisions of 2026-12-04: cross-validation across runs as the primary criterion, 4
folds stratified by stimulus type, cvR2 with the training amplitude and cvr next to it, the ROIs
lV1 and rV1, per-run tests within a subject, random effects across subjects).

    python tools/prf_compare_cv.py SESSION --a pRF_css --b pRF_dnn --roi lV1 --roi rV1 \\
        --select-by pRF_gauss --threshold 0.1 --json out.json --map dcvR2.nii
                                     one subject: Concatenation scan 1 (--group, --scan)
    python tools/prf_compare_cv.py --session S1 --session S2 --session S3 --a pRF_css \\
        --b pRF_dnn --roi lV1 --roi rV1 --select-by pRF_gauss --threshold 0.1 --map MAPS
                                     several subjects: each as above, then across subjects;
                                     --map a folder (one map per subject)
    python tools/prf_compare_cv.py --sessions subjects.json --roi lV1 --roi rV1 ...
                                     the subjects listed in a JSON file (below)

**Inputs.** The analyses are cross-validated pRF analyses (pRFGUI's crossval box: each scan's
fold plan and per-voxel results in d.crossValidation, analysis/prf/crossval.py cv_store) of one
scan, named as File > Analysis > Load finds them in the group's folder -- ``<group>/<name>.mat``,
``<group>/<name>/<name>.mat`` -- or in the folder pRF saves them in, ``<group>/pRFAnal/<name>.mat``
(``pRFAnal/<name>`` and absolute paths work too). ``--a`` and ``--b`` are the two models compared:
dcvR2 = cvR2(A) - cvR2(B), positive where A predicts the held-out runs better. ``--roi`` (any
number): an ROI of the session's ROIs folder (File > ROI > Import Freesurfer Label then Save: lV1,
rV1), or an ROI file; its voxels in the scan as pRF's 'ROI:' restriction takes them
(core/roi_coords.py get_roi_coordinates with straightXform; --partial-volume: getROICoordinates'
default, xformROIcoords). Without --roi: every voxel both analyses fitted, as one set.
``--select-by``: a third cross-validated analysis (e.g. the Gaussian, which CSS and
divNorm-neural both nest) and ``--threshold``: the voxels kept are those whose cvR2 in it is >=
the threshold -- a selection independent of the two models compared (notes/08 section 3).

Several subjects: ``--session`` repeated (with the positional SESSION, if given), or ``--sessions
LIST.json``: a list -- or {"sessions": [...]} -- of {"session": folder, "group", "scan", "a", "b",
"selectBy", "label"}, each but "session" optional (the command line's values; "label" names the
subject in the report, the session folder's name by default); a relative folder is taken relative
to the list's own folder. Every subject has the same ROIs (by name, from its own ROIs folder) and
the same threshold.

**Checks** (nothing is computed when one fails; exit status 1): both analyses are pRF analyses of
the group with fits of the scan, both cross-validated there; analysis/prf/signature.py's
``compare(a, b, ignore=("model", "paramNames"))`` finds no difference that refuses -- the two may
differ in the model alone: the same hrfType, stimulus grid, nested start and fold plan (k, the runs
each fold holds out, the plan version, fullDataFit) -- and its warnings (the provenance records:
fits made with other settings or versions) are printed; crossval.run_differences then also checks
per voxel that both hold the same held-out data (each run's SStot). The selecting analysis must be
cross-validated in the scan and neither A nor B; its differences from A are printed, not refused
(its cvR2 only chooses voxels); one fitting A's or B's model is warned about.

**Voxels** (each step's counts printed): those both analyses fitted (d.linearCoords), within each
ROI, with the selecting analysis' cvR2 >= the threshold (it must have fitted them), then left out:
a failed fold (a fit that gave nothing: cvR2 NaN) or a flagged held-out prediction (crossval's
'nonfinite' or 'extreme': a peak above EXTREME_FACTOR = 10 times the training peak) in either
analysis, or a difference that is not finite -- counted per reason and per model.

**The numbers** (per subject and ROI; every one also in --json, per voxel too):

* per voxel crossval.run_differences(A, B): dcvR2 = cvR2_A - cvR2_B, dcvr, per held-out run dR2
  and the SStot-weighted dR2w (whose mean over a voxel's runs is its dcvR2), per fold dR2Fold and
  dR2wFold, per stimulus type the difference of the cvR2 pooled over the type's runs;
* n voxels; mean and median cvR2 of A and of B, mean cvr; mean, median and SD of dcvR2, the mean
  dcvr; how many voxels have dcvR2 > 0 (any positive difference: a call "beyond the null spread"
  needs the simulation's null distribution, notes/08 section 5, and is not made here);
* per held-out run the ROI's mean dR2w -- crossval.run_means(field='dR2w', stat='mean') --, whose
  mean over the runs is the ROI's mean dcvR2;
* the sign-flip test of those per-run means (crossval.sign_flip_test, 2^runs patterns): printed
  as uncalibrated and anti-conservative, its p "nominal" -- not a p value to report (notes/08);
* the same flipping each fold's runs together (blocks = the runs' folds: 2^k patterns, p >= 2/2^k
  -- 0.125 with 4 folds);
* Nadeau & Bengio's corrected resampled t over the folds (crossval.corrected_t_test of
  run_means(field='dR2wFold'), each fold's held-out and training run counts): a heuristic;
* per stimulus type the ROI mean and median of each voxel's per-type difference.

**Across subjects** (two subjects or more; the primary inference, notes/08): per ROI the subjects'
mean dcvR2, a one-sample t test against 0 (Student's t through specfun.t_upper_tail: the package
uses numpy only) and the exact Wilcoxon signed-rank test (zero values dropped, ties as midranks,
the null distribution of W+ enumerated exactly; with n subjects its p is at least 2/2^n). Subjects
are independent replications: these p values are calibrated, unlike the within-subject ones.

**Outputs**: the report on stdout, each caveat once (its notes); ``--json``: every number (the
settings, per subject the analyses, the plan, the checks' texts, the counts, per ROI the summary
with crossval's own return values, per voxel its records; across subjects the tests); ``--map``:
the per-voxel dcvR2 of every voxel both analyses fitted (not only the ROIs' or the selected ones;
NaN elsewhere and where dcvR2 is not finite) as a float32 NIfTI file with the scan's header --
the scan's size and transforms --, which ``mrpytools disp-overlay --read-only SESSION MAP --group
G --scan S`` shows in the mrLoadRet window. With several subjects --map names a folder (made if
needed): ``<label>_dcvR2.nii`` per subject. No plots (matplotlib is not needed).

**Read only.** Each session is opened with ``open_session(folder, read_only=True)`` -- every
writer of mrPyTools then refuses it (io/writeguard.py) -- and closed again before anything is
computed; the analyses are installed in that session's view in memory (File > Analysis > Load's
loadAnalysis, which reconciles them with the group's scans), the ROIs read as structs and never
installed. --json and --map are refused inside a session's folder (before anything is read). Each
session's files and folders (sizes, modification times) are recorded before and after: a change
is said and the exit status is 1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

TOOL = "prf_compare_cv"
VERSION = 1
GROUP = "Concatenation"                        # --group's default (the concatenation of the runs)
PRF_FOLDER = "pRFAnal"                         # pRF's analysis type: <group>/pRFAnal/<name>.mat
ALL_VOXELS = "all voxels"                      # the one set of voxels without --roi
ROLES = ("a", "b", "selectBy")
ROLE_NAMES = {"a": "A", "b": "B", "selectBy": "the selecting analysis"}
MAP_SUFFIX = "_dcvR2.nii"                      # a subject's map in --map's folder
#: the caveats of the report (notes/08), each said once where first needed: key -> text
CAVEATS = {
    "noselect": "No voxel selection (--select-by): every voxel both analyses fitted is used. A "
                "threshold on either compared model's cvR2 would favour that model; select with a "
                "third analysis -- e.g. the Gaussian, which both models nest (notes/08 section 3).",
    "select": "The voxels were chosen by a third analysis' cvR2 (--select-by), independent of A "
              "and B unless it fits one of their models (notes/08 section 3).",
    "leftout": "Left out: voxels with a failed fold or a flagged held-out prediction in either "
               "analysis ('nonfinite', or 'extreme': a peak above 10 times the training peak). "
               "Leaving out exploding predictions favours the model that made them "
               "(crossval.py, 'Exploding predictions'): mind the counts per model.",
    "positive": "dcvR2 > 0 counts any positive difference; a voxel called beyond the null spread "
                "of dcvR2 needs the null from the model-recovery simulation (notes/08 section 5) "
                "and is not computed here.",
    "perrun": "Per-run sign flips: the runs a fold holds out share its fit and the folds' "
              "training sets overlap, so the held-out runs are not independent; the test is "
              "uncalibrated and anti-conservative and its nominal p is not to be reported as a "
              "p value (notes/08 section 3).",
    "perfold": "Per-fold sign flips: exact over 2^k sign patterns, so p >= 2/2^k (0.125 with 4 "
               "folds: never below 0.05); they respect the within-fold pairing, not the overlap "
               "of the training sets.",
    "tcorr": "Nadeau & Bengio's corrected resampled t (variance factor 1/k + n_test/n_train, k-1 "
             "df): a heuristic for the overlapping training sets, not calibrated for k-fold "
             "cross-validation.",
    "calibration": "The within-subject tests' actual error rates come from the model-recovery "
                   "simulation (tools/prf_model_comparison_sim.py, notes/08 section 5); across "
                   "subjects is the primary inference.",
    "nested": "Two models that both nest the Gaussian: the better predictor need not have its "
              "nonlinearity -- 'CSS better' also appeared under a Gaussian truth in the "
              "simulation (notes/08) --, so compare each with the Gaussian too.",
    "across": "Across subjects each subject's ROI mean dcvR2 is one value: the one-sample t test "
              "assumes them normal, the exact Wilcoxon signed-rank test (zeros dropped, ties as "
              "midranks) symmetric about their median; subjects are independent, so these p "
              "values are calibrated.",
    "single": "The primary inference is across subjects (notes/08 section 3): give several "
              "subjects (--session repeated, or --sessions).",
}


class Refused(Exception):
    """A comparison the tool does not make: the message says why. Nothing is written."""


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _jsonable(obj):
    """numpy scalars and arrays as plain Python (lists, floats, ints, bools), recursively."""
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


def _stats(values) -> dict:
    """mean, median, SD (n - 1 in its denominator; NaN for fewer than 2) and n of the finite
    values."""
    import numpy as np
    v = np.asarray([x for x in values if _finite(x)], dtype=float)
    n = int(v.size)
    return {"n": n, "mean": float(np.mean(v)) if n else float("nan"),
            "median": float(np.median(v)) if n else float("nan"),
            "sd": float(np.std(v, ddof=1)) if n > 1 else float("nan")}


# ==============================================================================================
# the tests across subjects
# ==============================================================================================
def one_sample_t(values) -> dict:
    """The two-sided one-sample t test of ``values`` (one per subject) against 0: t = mean / (sd /
    sqrt(n)), sd with n - 1 in its denominator, n - 1 degrees of freedom, p = 2 P(T > |t|) by
    specfun.t_upper_tail (the package's Student t: numpy only). Fewer than 2 values: no test (t,
    df, p None); zero variance: t = 0 and p = 1 for a zero mean, else t = +-inf and p = 0 (as
    crossval.corrected_t_test). Returns ``n``, ``mean``, ``sd``, ``t``, ``df``, ``p``."""
    import numpy as np
    from mrpytools.specfun import t_upper_tail
    x = np.asarray(values, dtype=float).ravel()
    n = int(x.size)
    out = {"n": n, "mean": float(np.mean(x)) if n else float("nan"), "sd": float("nan"),
           "t": None, "df": None, "p": None}
    if n < 2:
        return out
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    out.update(sd=sd, df=n - 1)
    if sd == 0:
        out.update(t=0.0 if m == 0 else math.copysign(math.inf, m), p=1.0 if m == 0 else 0.0)
        return out
    t = m / (sd / math.sqrt(n))
    out.update(t=t, p=float(min(1.0, 2.0 * t_upper_tail(abs(t), n - 1))))
    return out


def _midranks(a):
    """The 1-based ranks of ``a``, tied values given the mean of the ranks they span."""
    import numpy as np
    a = np.asarray(a, dtype=float).ravel()
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(a.size)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def wilcoxon_signed_rank(values) -> dict:
    """The exact two-sided Wilcoxon signed-rank test of ``values`` (one per subject) against 0.
    Zero values are dropped (Wilcoxon's convention, MATLAB's signrank's); the others are ranked
    by their absolute value, ties given midranks; W+ is the sum of the positive values' ranks.
    Under the null every sign is equally likely flipped: the distribution of W+ over the 2^n sign
    patterns of these ranks is counted exactly (midranks are multiples of 1/2), and p = 2 min(P(W+
    <= w), P(W+ >= w)), at most 1 -- at least ``pMin`` = 2/2^n (every value of one sign). No value
    left: p = 1. Returns ``n`` (the values ranked), ``nZero``, ``Wplus``, ``Wminus``, ``p``,
    ``pMin``, ``ties`` (whether any absolute values tie)."""
    import numpy as np
    x = np.asarray(values, dtype=float).ravel()
    if not np.all(np.isfinite(x)):
        raise ValueError("(%s) wilcoxon_signed_rank: a value is not finite" % TOOL)
    nz = x[x != 0]
    n = int(nz.size)
    out = {"n": n, "nZero": int(x.size - n), "Wplus": 0.0, "Wminus": 0.0, "p": 1.0,
           "pMin": 1.0, "ties": False}
    if n == 0:
        return out
    r = _midranks(np.abs(nz))
    out["ties"] = bool(np.unique(np.abs(nz)).size < n)
    wplus = float(np.sum(r[nz > 0]))
    out["Wplus"] = wplus
    out["Wminus"] = float(np.sum(r[nz < 0]))
    r2 = np.rint(2.0 * r).astype(np.int64)          # (midranks: exact multiples of 1/2)
    dist = np.zeros(int(r2.sum()) + 1)
    dist[0] = 1.0
    for k in r2:                                    # each rank's sign: + (adds it) or -
        shifted = np.zeros_like(dist)
        shifted[k:] = dist[:dist.size - k]
        dist = 0.5 * (dist + shifted)
    w2 = int(np.rint(2.0 * wplus))
    lower = float(np.sum(dist[:w2 + 1]))
    upper = float(np.sum(dist[w2:]))
    out["p"] = float(min(1.0, 2.0 * min(lower, upper)))
    out["pMin"] = float(min(1.0, 2.0 * dist[-1]))
    return out


# ==============================================================================================
# the sessions, read only
# ==============================================================================================
def snapshot(folder) -> dict:
    """Every file and folder under ``folder`` with its size and modification time (ns)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(folder):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            out[p] = (st.st_size, st.st_mtime_ns)
    return out


def snapshot_changes(before, after) -> list:
    out = []
    for p in sorted(set(before) | set(after)):
        b, a = before.get(p), after.get(p)
        if b != a:
            out.append("%s: %s" % ("added" if b is None else "removed" if a is None else
                                   "changed", p))
    return out


def _with_mat(path) -> str:
    return path if path.lower().endswith(".mat") else path + ".mat"


def analysis_file(group_dir, name) -> str:
    """The file of the analysis ``name`` (module docstring, "Inputs"): an absolute path or one
    starting with '~' as it is; else, as File > Analysis > Load takes a name in the group's
    folder, ``<group>/<name>.mat`` or ``<group>/<name>/<name>.mat``, then pRF's own folder
    ``<group>/pRFAnal/<name>.mat``. Refused when none exists (the pRF analyses there listed)."""
    p = os.path.expanduser(str(name))
    if os.path.isabs(p):
        tried = [_with_mat(p)]
    else:
        stem = p[:-4] if p.lower().endswith(".mat") else p
        tried = [os.path.join(group_dir, stem + ".mat"),
                 os.path.join(group_dir, stem, os.path.basename(stem) + ".mat")]
        if os.path.dirname(stem) == "":
            tried.append(os.path.join(group_dir, PRF_FOLDER, stem + ".mat"))
    for f in tried:
        if os.path.isfile(f):
            return os.path.abspath(f)
    there = sorted(f[:-4] for f in os.listdir(os.path.join(group_dir, PRF_FOLDER))
                   if f.endswith(".mat")) if os.path.isdir(os.path.join(group_dir,
                                                                       PRF_FOLDER)) else []
    raise Refused("no analysis %r: looked for %s (the pRF analyses of %s: %s)" % (
        name, ", ".join(tried), os.path.join(group_dir, PRF_FOLDER),
        ", ".join(there) if there else "none"))


def roi_file(session, name) -> str:
    """The file of the ROI ``name``: an absolute path (or '~') as it is, else
    ``<session>/ROIs/<name>.mat``. Refused when it does not exist."""
    p = os.path.expanduser(str(name))
    f = _with_mat(p if os.path.isabs(p) else os.path.join(session, "ROIs", p))
    if not os.path.isfile(f):
        folder = os.path.join(session, "ROIs")
        there = sorted(x[:-4] for x in os.listdir(folder) if x.endswith(".mat")) \
            if os.path.isdir(folder) else []
        raise Refused("no ROI %r: %s does not exist (the session's ROIs: %s)" % (
            name, f, ", ".join(there) if there else "none"))
    return os.path.abspath(f)


def _quiet_ui():
    """A recording interface that shows nothing: the session's messages while it is read are
    kept (``warnings``) for the report."""
    from mrpytools.core.ui import HeadlessUI

    class QuietUI(HeadlessUI):
        def _show_warning(self, msg):
            pass

        def _show_error(self, title, text, details):
            self.errors.append((title, text, details))

    return QuietUI()


def _scan_d(analysis, scan):
    """The analysis' d of ``scan`` (1-based; its d cell's entry), or None."""
    from mrpytools.io.matfile import MatStruct
    from mrpytools.mlab import as_cell_items
    d = analysis.get("d")
    items = [d] if isinstance(d, MatStruct) else as_cell_items(d)
    one = items[scan - 1] if len(items) >= scan else None
    return one if isinstance(one, MatStruct) else None


def _read_analysis(v, group_dir, group_name, scan, role, name):
    """Load one analysis into the view (File > Analysis > Load: loadAnalysis, which reconciles it
    with the group's scans) under a name of its own, and take what the comparison needs."""
    import numpy as np
    from mrpytools.analysis.prf import signature as SG
    from mrpytools.core.view import view_get
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.io.matfile import is_empty
    path = analysis_file(group_dir, name)
    who = "%s (%s)" % (ROLE_NAMES[role], name)
    view_name = "%s %s" % (TOOL, role)
    load_analysis(v, path=path, name=view_name)
    num = view_get(v, "analysisNum", view_name)
    if num is None or is_empty(num):
        raise Refused("%s: %s could not be loaded as an analysis" % (who, path))
    an = view_get(v, "analysis", int(np.ravel(np.asarray(num, dtype=float))[0]))
    if str(an.get("type")) != PRF_FOLDER:
        raise Refused("%s: %s is not a pRF analysis (its type is %r, pRF's %r)"
                      % (who, path, an.get("type"), PRF_FOLDER))
    if str(an.get("groupName")) != group_name:
        raise Refused("%s: %s is an analysis of group %r, not %r"
                      % (who, path, an.get("groupName"), group_name))
    d = _scan_d(an, scan)
    entry = next((e for e in SG.fits_of(who, an.params, an.d) if e[1] == scan), None)
    if d is None or entry is None:
        raise Refused("%s: %s holds no fits of %s scan %i (File > Analysis > Load matches an "
                      "analysis with the group's scans by their time-series files: was it made "
                      "on another scan?)" % (who, path, group_name, scan))
    plan = SG.cv_plan_of(d)
    if plan is None:
        raise Refused("%s: %s holds ordinary fits of %s scan %i, not cross-validated ones -- run "
                      "it with pRFGUI's crossval box (cross-validation across runs)"
                      % (who, path, group_name, scan))
    if plan.raw or plan.k is None:
        raise Refused("%s: %s's d.crossValidation of scan %i is not a fold plan this tool reads "
                      "(%s)" % (who, path, scan, plan.text()))
    lin = np.ravel(np.asarray(d.linearCoords, dtype=float))
    if lin.size and np.unique(lin).size != lin.size:
        raise Refused("%s: %s lists a voxel twice in d.linearCoords of scan %i"
                      % (who, path, scan))
    _model, names, n_params = entry[3]
    return {"role": role, "name": str(name), "who": who, "file": path, "analysis": an, "d": d,
            "dcv": d.crossValidation, "lin": lin.astype(np.int64),
            "info": {"name": str(name), "file": path, "rfType": SG.rf_type_of(an.params),
                     "model": _model, "paramNames": list(names), "nParams": n_params,
                     "hrfType": SG.analysis_hrf_type(an.params),
                     "nestedStart": SG.nested_start_used(d),
                     "stimGrid": SG.stim_grid_used(d), "plan": plan.text(),
                     "voxels": int(lin.size)}}


def read_subject(spec, roi_names, *, partial_volume=False) -> dict:
    """What the comparison needs of one session (``spec``: session, group, scan, a, b, selectBy,
    label), read with the session open read-only and closed again: the analyses (installed in
    the view in memory: File > Analysis > Load), each ROI's voxels in the scan (linear indices,
    1-based), the scan's size and NIfTI header, the session's messages. Refused (Refused, with
    what the session said) when anything is missing."""
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.ui import use_ui
    from mrpytools.plugins import pRFv2
    pRFv2.register()                        # (the pRF analysis type, as the window loads it)
    folder = spec["session"]
    if not os.path.isfile(os.path.join(folder, "mrSession.mat")):
        raise Refused("no mrSession.mat in %s" % folder)
    ui = _quiet_ui()
    out = {"spec": spec, "analyses": {}, "rois": {}}
    with use_ui(ui):
        open_session(folder, read_only=True)
        try:
            _read_scan(out, spec, roi_names, partial_volume)
        except Refused as e:
            said = [str(w) for w in ui.warnings]
            raise Refused(str(e) + (" (the session said: %s)" % " / ".join(said) if said
                                    else "")) from None
        finally:
            close_session()
    out["messages"] = [str(w) for w in ui.warnings] + ["error: %s" % e[1] for e in ui.errors]
    return out


def _read_scan(out, spec, roi_names, partial_volume):
    """:func:`read_subject`'s reading, with the session open read-only: into ``out``."""
    import numpy as np
    from mrpytools.core.roi_coords import get_roi_coordinates
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.io import session as session_io
    from mrpytools.io.matfile import is_empty
    from mrpytools.io.nifti import read_header
    folder, group, scan = spec["session"], spec["group"], int(spec["scan"])
    v = new_view()
    g = view_get(v, "groupNum", group)
    if g is None or is_empty(g):
        raise Refused("%s has no group %r" % (folder, group))
    g = int(np.ravel(np.asarray(g, dtype=float))[0])
    group_name = str(view_get(v, "groupName", g))
    n_scans = int(view_get(v, "nScans", g) or 0)
    if not 1 <= scan <= n_scans:
        raise Refused("group %s of %s has scans 1-%i, not %i" % (group_name, folder, n_scans,
                                                                 scan))
    view_set(v, "curGroup", g)
    dims = [int(x) for x in np.ravel(view_get(v, "scanDims", scan, g))][:3]
    dims += [1] * (3 - len(dims))
    out.update(group=group_name, scan=scan, dims=dims,
               tseries=str(view_get(v, "tseriesPath", scan, g)))
    out["header"] = read_header(out["tseries"])
    group_dir = view_get(v, "dataDir", g)
    for role in ROLES:
        if spec.get(role):
            out["analyses"][role] = _read_analysis(v, group_dir, group_name, scan, role,
                                                   spec[role])
    for name in roi_names:
        path = roi_file(folder, name)
        roi = session_io.load_roi_file(path)
        coords, _x = get_roi_coordinates(v, roi, scan, g, straight_xform=not partial_volume)
        if coords is None or np.size(coords) == 0:
            lin = np.zeros(0, dtype=np.int64)
        else:
            c = np.asarray(coords, dtype=float)[:3].astype(np.int64) - 1
            lin = np.ravel_multi_index((c[0], c[1], c[2]), dims, order="F") + 1
        out["rois"][name] = {"file": path, "lin": np.unique(lin)}


# ==============================================================================================
# one subject
# ==============================================================================================
def check_pair(sub) -> dict:
    """analysis/prf/signature.py's checks of A against B (refused: Refused) and of the selecting
    analysis against A (said only): ``{'warnings': [...], 'selectBy': [...]}`` -- the texts."""
    from mrpytools.analysis.prf import signature as SG
    a, b = sub["analyses"]["a"], sub["analyses"]["b"]
    s = sub["analyses"].get("selectBy")
    scan = sub["scan"]
    for x, y in ((a, b), (a, s), (b, s)):
        if y is not None and x["file"] == y["file"]:
            raise Refused("%s and %s are the same analysis (%s): %s" % (
                x["who"], y["who"], x["file"],
                "nothing to compare" if y is b else
                "selecting voxels by a compared model's cvR2 favours that model (notes/08 "
                "section 3) -- select by a third analysis, e.g. the Gaussian"))
    sig = {r: SG.fit_signature(x["analysis"].params, x["analysis"].d, who=x["who"])
           for r, x in sub["analyses"].items()}
    diffs = SG.compare(sig["a"], sig["b"], ignore=("model", "paramNames"), scans=[scan])
    refused = [SG.difference_text(x) for x in diffs if x.action == "refuse"]
    if refused:
        raise Refused("%s and %s are not comparable: %s -- cross-validated fits are compared "
                      "only where they differ in the model alone (signature.compare)"
                      % (a["who"], b["who"], "; ".join(refused)))
    out = {"warnings": [SG.difference_text(x) for x in diffs], "selectBy": []}
    if s is not None:
        out["selectBy"] = [SG.difference_text(x) for x in
                           SG.compare(sig["a"], sig["selectBy"], ignore=("model", "paramNames"),
                                      scans=[scan])]
        for x in (a, b):
            if s["info"]["model"] is not None and s["info"]["model"] == x["info"]["model"]:
                out["selectBy"].insert(0, "WARNING: %s fits %s's model (%s.m): a threshold on its "
                                          "cvR2 favours %s (notes/08 section 3)"
                                       % (s["who"], x["who"], s["info"]["model"], x["who"]))
    return out


def _columns(lin):
    return {int(x): j for j, x in enumerate(lin)}


def _plan(dcv) -> dict:
    from mrpytools.analysis.prf import crossval as CV
    from mrpytools.analysis.prf import signature as SG
    plan = CV.cv_plan_fields(dcv)
    plan["text"] = SG.CVPlan(plan["k"], tuple(tuple(f) for f in plan["folds"]),
                             tuple(plan["labels"]), plan["planVersion"],
                             plan["fullDataFit"]).text()
    return plan


def _voxel_record(lin, dims, rois, sel_value, res_a, res_b, diff):
    import numpy as np
    x, y, z = (int(c) + 1 for c in np.unravel_index(int(lin) - 1, dims, order="F"))
    rec = {"linear": int(lin), "x": x, "y": y, "z": z, "rois": rois, "selectValue": sel_value,
           "cvR2A": res_a["cvR2"], "cvR2B": res_b["cvR2"], "cvrA": res_a["cvr"],
           "cvrB": res_b["cvr"], "failedFoldsA": res_a["failedFolds"],
           "failedFoldsB": res_b["failedFolds"], "nonFiniteRunsA": res_a["nonFiniteRuns"],
           "nonFiniteRunsB": res_b["nonFiniteRuns"], "extremeRunsA": res_a["extremeRuns"],
           "extremeRunsB": res_b["extremeRuns"]}
    for key in ("dcvR2", "dcvr", "dR2", "dR2w", "dR2Fold", "dR2wFold", "byType"):
        rec[key] = diff[key]
    return rec


def _left_out(res_a, res_b, diff) -> list:
    """Why a voxel is left out (module docstring, "Voxels"): reasons, [] to keep it."""
    why = []
    for tag, res in (("A", res_a), ("B", res_b)):
        if res["failedFolds"] or not _finite(res["cvR2"]):
            why.append("failedFold" + tag)
        if res["nonFiniteRuns"]:
            why.append("nonFinite" + tag)
        if res["extremeRuns"]:
            why.append("extreme" + tag)
    if not why and not all(_finite(x) for x in [diff["dcvR2"]] + list(diff["dR2w"])
                           + list(diff["dR2wFold"] or [])):
        why.append("nonFiniteDifference")
    return why


LEFT_OUT_REASONS = ("failedFoldA", "failedFoldB", "nonFiniteA", "nonFiniteB", "extremeA",
                    "extremeB", "nonFiniteDifference")


def _test(fn, *args, **kwargs) -> dict:
    """A crossval test's result, or {'error': why} where it refuses its input (more than
    crossval.MAX_SIGN_FLIP_RUNS runs, say)."""
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        return {"error": str(e)}


def roi_summary(kept, plan) -> dict:
    """The numbers of one ROI (module docstring, "The numbers") from its voxels left in --
    ``kept``: (res_a, res_b, run_differences) per voxel -- and the scan's ``plan`` (cv_plan_fields):
    crossval.run_means, sign_flip_test and corrected_t_test as they return them."""
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    n = len(kept)
    out = {"n": n}
    if n == 0:
        return out
    res_a = [k[0] for k in kept]
    res_b = [k[1] for k in kept]
    diffs = [k[2] for k in kept]
    dcv = np.array([d["dcvR2"] for d in diffs], dtype=float)
    out.update(cvR2A=_stats(r["cvR2"] for r in res_a), cvR2B=_stats(r["cvR2"] for r in res_b),
               cvrA=_stats(r["cvr"] for r in res_a), cvrB=_stats(r["cvr"] for r in res_b),
               dcvR2=_stats(dcv), dcvr=_stats(d["dcvr"] for d in diffs),
               nPositive=int(np.sum(dcv > 0)), nNegative=int(np.sum(dcv < 0)),
               nZero=int(np.sum(dcv == 0)))
    out["fractionPositive"] = out["nPositive"] / n
    rm = CV.run_means(diffs, field="dR2w", stat="mean")
    labels = plan["labels"]
    out["perRun"] = dict(rm, labels=[labels[r - 1] if r - 1 < len(labels) else None
                                     for r in rm["runs"]],
                         types=list(diffs[0]["types"]),
                         meanOverRuns=float(np.mean(rm["values"])))
    out["signFlipRuns"] = _test(CV.sign_flip_test, rm["values"])
    out["signFlipFolds"] = _test(CV.sign_flip_test, rm["values"], blocks=rm["fold"])
    rmf = CV.run_means(diffs, field="dR2wFold", stat="mean")
    out["perFold"] = rmf
    folds = plan["folds"]
    n_test = [len(folds[f - 1]) for f in rmf["runs"]]
    n_train = [plan["nRuns"] - t for t in n_test]
    out["correctedT"] = dict(_test(CV.corrected_t_test, rmf["values"], n_test=n_test,
                                   n_train=n_train), nTest=n_test, nTrain=n_train)
    types = list(dict.fromkeys(t for d in diffs for t in d["byType"]))
    out["byType"] = {t: _stats(d["byType"].get(t) for d in diffs) for t in types}
    return out


def compare_subject(sub, roi_names, threshold=None) -> dict:
    """One subject's comparison (module docstring): the checks, the voxels and their counts, per
    ROI its numbers, per voxel its records, the map's values. Refused (Refused) when the analyses
    cannot be compared."""
    import numpy as np
    from mrpytools.analysis.prf import crossval as CV
    checks = check_pair(sub)
    an = sub["analyses"]
    a, b, s = an["a"], an["b"], an.get("selectBy")
    plan = _plan(a["dcv"])
    dims = sub["dims"]
    col_a, col_b = _columns(a["lin"]), _columns(b["lin"])
    common = sorted(set(col_a) & set(col_b))
    cv_a = np.ravel(np.asarray(a["dcv"].cvR2, dtype=float))
    cv_b = np.ravel(np.asarray(b["dcv"].cvR2, dtype=float))
    map_lin = np.asarray(common, dtype=np.int64)
    map_values = np.array([cv_a[col_a[x]] - cv_b[col_b[x]] for x in common], dtype=float)
    sel = None
    if s is not None:
        cv_s = np.ravel(np.asarray(s["dcv"].cvR2, dtype=float))
        col_s = _columns(s["lin"])
        sel = {x: (float(cv_s[col_s[x]]) if x in col_s else None) for x in common}
    if roi_names:
        sets = {name: sorted(set(sub["rois"][name]["lin"].tolist()) & set(common))
                for name in roi_names}
        roi_voxels = {name: int(sub["rois"][name]["lin"].size) for name in roi_names}
    else:
        sets = {ALL_VOXELS: list(common)}
        roi_voxels = {ALL_VOXELS: None}
    wanted = sorted(set(x for members in sets.values() for x in members))
    member_sets = {name: set(members) for name, members in sets.items()}
    # (each analysis' records of the voxels, from its scan's d: crossval.cv_load gives each
    # voxel's linear coordinate with it -- the two lined up by it, not by run_differences' check
    # of the held-out data, which skips a failed fold's runs)
    loaded_a = CV.cv_load(a["d"], [col_a[x] for x in wanted])
    loaded_b = CV.cv_load(b["d"], [col_b[x] for x in wanted])
    records, per_voxel = [], {}
    for x, ra, rb in zip(wanted, loaded_a, loaded_b):
        if ra["linear"] != x or rb["linear"] != x:
            raise Refused("voxel %i (linear index in the scan): %s's record gives voxel %s, %s's "
                          "%s -- d.crossValidation and d.linearCoords disagree"
                          % (x, a["who"], ra["linear"], b["who"], rb["linear"]))
        try:
            diff = CV.run_differences(ra, rb)
        except ValueError as e:
            raise Refused("voxel %i (linear index in the scan) of %s and %s: %s -- the two "
                          "analyses did not fit the same data" % (x, a["who"], b["who"], e))
        selected = None if sel is None else (sel[x] is not None and sel[x] >= threshold)
        why = _left_out(ra, rb, diff)
        rois = [name for name, members in member_sets.items() if x in members]
        rec = _voxel_record(x, dims, rois, None if sel is None else sel[x], ra, rb, diff)
        rec["selected"] = selected
        rec["leftOut"] = why
        rec["used"] = selected is not False and not why
        records.append(rec)
        per_voxel[x] = (ra, rb, diff, rec)
    rois_out = {}
    for name, members in sets.items():
        info = {"roiVoxels": roi_voxels[name], "fitted": len(members)}
        pool = members
        if sel is not None:
            info["notFittedBySelect"] = sum(1 for x in members if sel[x] is None)
            info["belowThreshold"] = sum(1 for x in members
                                         if sel[x] is not None and not sel[x] >= threshold)
            pool = [x for x in members if per_voxel[x][3]["selected"]]
            info["selected"] = len(pool)
        counts = {r: sum(1 for x in pool if r in per_voxel[x][3]["leftOut"])
                  for r in LEFT_OUT_REASONS}
        kept = [x for x in pool if not per_voxel[x][3]["leftOut"]]
        counts["total"] = len(pool) - len(kept)
        info["leftOut"] = counts
        info["voxels"] = kept
        info["summary"] = roi_summary([per_voxel[x][:3] for x in kept], plan)
        rois_out[name] = info
    overlap = sum(1 for r in records if len(r["rois"]) > 1) if roi_names else 0
    return {"label": sub["spec"]["label"], "session": sub["spec"]["session"],
            "group": sub["group"], "scan": sub["scan"], "dims": dims, "tseries": sub["tseries"],
            "analyses": {r: x["info"] for r, x in an.items()}, "plan": plan, "checks": checks,
            "messages": sub["messages"], "threshold": threshold if s is not None else None,
            "counts": {"a": int(a["lin"].size), "b": int(b["lin"].size), "both": len(common),
                       "onlyA": int(a["lin"].size) - len(common),
                       "onlyB": int(b["lin"].size) - len(common),
                       "selectBy": None if s is None else int(s["lin"].size),
                       "inSeveralRois": overlap},
            "rois": rois_out, "voxels": records, "mapLinear": map_lin, "mapValues": map_values}


# ==============================================================================================
# across subjects
# ==============================================================================================
def across_subjects(subjects, roi_names) -> dict:
    """Per ROI the subjects' mean dcvR2 (those with voxels left in), the one-sample t test and
    the exact Wilcoxon signed-rank test of them against 0."""
    import numpy as np
    out = {}
    for name in (roi_names or [ALL_VOXELS]):
        labels, values, missing = [], [], []
        for s in subjects:
            summ = s["rois"][name]["summary"]
            m = summ["dcvR2"]["mean"] if summ.get("n") else None
            if _finite(m):
                labels.append(s["label"])
                values.append(float(m))
            else:
                missing.append(s["label"])
        one = {"subjects": labels, "values": values, "leftOut": missing, "n": len(values),
               "mean": float(np.mean(values)) if values else float("nan"),
               "sd": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
               "tTest": one_sample_t(values)}
        one["wilcoxon"] = wilcoxon_signed_rank(values) if values else None
        out[name] = one
    return out


# ==============================================================================================
# the outputs
# ==============================================================================================
def write_map(path, header, dims, linear, values, description="") -> str:
    """The per-voxel values in the scan's space (NaN elsewhere and where not finite), float32,
    with the scan's NIfTI header (its transforms; the data scaling reset): io/nifti.py
    write_nifti. Returns the path."""
    import numpy as np
    from mrpytools.io.nifti import write_nifti
    vol = np.full(tuple(int(d) for d in dims), np.nan, dtype=np.float32)
    lin = np.asarray(linear, dtype=np.int64)
    vals = np.asarray(values, dtype=float)
    vals = np.where(np.isfinite(vals), vals, np.nan)
    if lin.size:
        vol[np.unravel_index(lin - 1, vol.shape, order="F")] = vals
    h = header.copy()
    h.scl_slope, h.scl_inter = 1.0, 0.0
    h.cal_min, h.cal_max = 0.0, 0.0
    h.descrip = str(description)[:80]
    write_nifti(path, vol, h, "float32")
    return path


def _d(x, fmt="%+.4f") -> str:
    """A number for the report: ``fmt``, or '-' (None), 'NaN', '+inf' / '-inf'."""
    if x is None:
        return "-"
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return fmt % x


def _p(x) -> str:
    return _d(x, "%.3g")


def _short(info) -> str:
    return "%s (rfType '%s'%s, hrfType '%s')" % (
        info["name"], info["rfType"], ", %s.m" % info["model"] if info["model"] else "",
        info["hrfType"])


def report_text(doc) -> str:
    """The report (module docstring, "Outputs"): each caveat once, as numbered notes."""
    notes = []

    def note(key):
        if key not in notes:
            notes.append(key)
        return "[%i]" % (notes.index(key) + 1)

    lines = []
    st = doc["settings"]
    first = doc["subjects"][0]["analyses"]
    lines.append("pRF model comparison of cross-validated analyses (%s)" % TOOL)
    lines.append("  A = %s" % _short(first["a"]))
    lines.append("  B = %s" % _short(first["b"]))
    lines.append("  dcvR2 = cvR2(A) - cvR2(B) per voxel (crossval.run_differences): > 0 where A "
                 "predicts the held-out runs better; cvR2 pools a voxel's held-out runs, each "
                 "fold's runs predicted with its training amplitude")
    if "selectBy" in first:
        lines.append("  Voxels selected by %s: cvR2 >= %g %s" % (
            _short(first["selectBy"]), st["threshold"], note("select")))
    else:
        lines.append("  WARNING: no voxel selection %s" % note("noselect"))
    if first["a"]["rfType"] != "gaussian" and first["b"]["rfType"] != "gaussian":
        lines.append("  Both models nest the Gaussian %s" % note("nested"))
    for sub in doc["subjects"]:
        lines.append("")
        lines.append("Subject %s: %s, %s scan %i (%s)" % (
            sub["label"], sub["session"], sub["group"], sub["scan"],
            " x ".join(str(d) for d in sub["dims"])))
        p = sub["plan"]
        names = sub["analyses"]
        lines.append("  Analyses: A %s, B %s%s" % (
            names["a"]["file"], names["b"]["file"],
            ", selecting %s" % names["selectBy"]["file"] if "selectBy" in names else ""))
        lines.append("  Fold plan: %s" % p["text"])
        if sub["checks"]["warnings"]:
            lines.append("  Compatibility (signature.compare, the model ignored): warnings:")
            lines.extend("    %s" % w for w in sub["checks"]["warnings"])
        else:
            lines.append("  Compatibility (signature.compare, the model ignored): no difference")
        for w in sub["checks"]["selectBy"]:
            lines.append("  Selecting analysis: %s" % w)
        for m in sub["messages"]:
            lines.append("  (session message) %s" % m)
        c = sub["counts"]
        lines.append("  Voxels: A fitted %i, B %i, both %i%s%s" % (
            c["a"], c["b"], c["both"],
            "; the selecting analysis %i" % c["selectBy"] if c["selectBy"] is not None else "",
            "; %i voxel(s) in more than one ROI (counted in each)" % c["inSeveralRois"]
            if c["inSeveralRois"] else ""))
        for name, r in sub["rois"].items():
            s = r["summary"]
            lo = r["leftOut"]
            if r["roiVoxels"] is not None:
                title = "ROI %s" % name
                where = "%i voxels in the scan, %i fitted by both" % (r["roiVoxels"], r["fitted"])
            else:
                title = "All voxels (no --roi)"
                where = "%i fitted by both" % r["fitted"]
            if "selected" in r:
                where += ", %i selected (%i below the threshold or NaN, %i not fitted by the " \
                         "selecting analysis)" % (r["selected"], r["belowThreshold"],
                                                  r["notFittedBySelect"])
            lines.append("  %s: %s; left out %i %s: failed fold A %i / B %i, non-finite "
                         "prediction A %i / B %i, extreme prediction A %i / B %i%s" % (
                             title, where, lo["total"], note("leftout"), lo["failedFoldA"],
                             lo["failedFoldB"], lo["nonFiniteA"], lo["nonFiniteB"],
                             lo["extremeA"], lo["extremeB"],
                             ", non-finite difference %i" % lo["nonFiniteDifference"]
                             if lo["nonFiniteDifference"] else ""))
            if not s["n"]:
                lines.append("    no voxel left: nothing computed")
                continue
            lines.append("    n = %i voxels; cvR2 A mean %s (median %s), B mean %s (median %s); "
                         "cvr A mean %s, B %s" % (
                             s["n"], _d(s["cvR2A"]["mean"], "%.3f"),
                             _d(s["cvR2A"]["median"], "%.3f"), _d(s["cvR2B"]["mean"], "%.3f"),
                             _d(s["cvR2B"]["median"], "%.3f"), _d(s["cvrA"]["mean"], "%.3f"),
                             _d(s["cvrB"]["mean"], "%.3f")))
            lines.append("    dcvR2 mean %s, median %s, SD %s; > 0 in %i of %i voxels (%.0f%%) %s; "
                         "dcvr mean %s" % (
                             _d(s["dcvR2"]["mean"]), _d(s["dcvR2"]["median"]),
                             _d(s["dcvR2"]["sd"], "%.4f"), s["nPositive"], s["n"],
                             100.0 * s["fractionPositive"], note("positive"),
                             _d(s["dcvr"]["mean"])))
            pr = s["perRun"]
            lines.append("    per held-out run, ROI mean of dR2w (their mean = the mean dcvR2):")
            for k, run in enumerate(pr["runs"]):
                lines.append("      run %i (fold %s, %s): %s" % (
                    run, pr["fold"][k] if pr["fold"] else "?", pr["labels"][k],
                    _d(pr["values"][k])))
            lines.append("      mean over runs %s" % _d(pr["meanOverRuns"]))
            bt = s["byType"]
            if bt:
                lines.append("    per stimulus type (each voxel's difference pooled over the "
                             "type's runs), ROI mean (median): " + ", ".join(
                                 "%s %s (%s)" % (t, _d(v["mean"]), _d(v["median"]))
                                 for t, v in bt.items()))
            sf, sfb, ct = s["signFlipRuns"], s["signFlipFolds"], s["correctedT"]
            if "error" in sf:
                lines.append("    sign flips over the runs: not computed (%s)" % sf["error"])
            else:
                lines.append("    sign flips over the %i runs: mean %s, nominal p %s (%i patterns, "
                             "smallest p %s) -- uncalibrated, anti-conservative: not a p value %s"
                             % (sf["n"], _d(sf["statistic"]), _p(sf["p"]), sf["nPermutations"],
                                _p(sf["pMin"]), note("perrun")))
            if "error" in sfb:
                lines.append("    sign flips over the folds: not computed (%s)" % sfb["error"])
            else:
                lines.append("    sign flips over the %i folds (each fold's runs together): p %s "
                             "(%i patterns, smallest possible p %s) %s" % (
                                 sfb["nBlocks"], _p(sfb["p"]), sfb["nPermutations"],
                                 _p(sfb["pMin"]), note("perfold")))
            if "error" in ct:
                lines.append("    corrected resampled t over the folds: not computed (%s)"
                             % ct["error"])
            else:
                lines.append("    corrected resampled t over the folds (dR2wFold): t %s, df %i, "
                             "p %s -- a heuristic %s %s" % (
                                 _d(ct["t"], "%.3g"), ct["df"], _p(ct["p"]), note("tcorr"),
                                 note("calibration")))
    lines.append("")
    if doc["acrossSubjects"] is None:
        lines.append("Across subjects: none -- one subject %s" % note("single"))
    else:
        lines.append("Across subjects (random effects: the primary inference) %s" % note("across"))
        for name, one in doc["acrossSubjects"].items():
            t, w = one["tTest"], one["wilcoxon"]
            lines.append("  %s: %i subject(s)%s; subject means of dcvR2: %s; their mean %s%s"
                         % (name, one["n"], " (no voxel left: %s)" % ", ".join(one["leftOut"])
                            if one["leftOut"] else "",
                            ", ".join("%s %s" % (lab, _d(val)) for lab, val in
                                      zip(one["subjects"], one["values"])) or "-",
                            _d(one["mean"]),
                            " (SD %s)" % _d(one["sd"], "%.4f") if one["n"] > 1 else ""))
            if t["p"] is None:
                lines.append("    one-sample t test: needs 2 subjects or more")
            else:
                lines.append("    one-sample t test: t(%i) = %s, p = %s" % (
                    t["df"], _d(t["t"], "%.3g"), _p(t["p"])))
            if w is not None:
                lines.append("    Wilcoxon signed-rank (exact): W+ = %g of %i ranked (%i zero), "
                             "p = %s (smallest possible with %i: %s)" % (
                                 w["Wplus"], w["n"], w["nZero"], _p(w["p"]), w["n"],
                                 _p(w["pMin"])))
    lines.append("")
    lines.append("Notes")
    for k, key in enumerate(notes, 1):
        lines.append("  [%i] %s" % (k, CAVEATS[key]))
    return "\n".join(lines)


# ==============================================================================================
# the command line
# ==============================================================================================
def _spec_list(args) -> list:
    """The subjects (module docstring, "Several subjects"), each a dict with every key filled
    in; Refused for a listing that cannot be read, a subject without A or B, a selection given
    for some subjects only, a subject twice."""
    raw = []
    for s in ([args.session_folder] if args.session_folder else []) + list(args.session or []):
        raw.append(({"session": s}, os.getcwd()))
    if args.sessions:
        path = os.path.abspath(os.path.expanduser(args.sessions))
        try:
            with open(path, encoding="utf-8") as f:
                listing = json.load(f)
        except (OSError, ValueError) as e:
            raise Refused("--sessions %s: %s" % (args.sessions, e))
        if isinstance(listing, dict):
            listing = listing.get("sessions")
        if not isinstance(listing, list) or not all(isinstance(x, dict) and x.get("session")
                                                    for x in listing):
            raise Refused("--sessions %s: a list of {\"session\": folder, ...} (or "
                          "{\"sessions\": [...]}) is needed" % args.sessions)
        raw.extend((dict(x), os.path.dirname(path)) for x in listing)
    if not raw:
        raise Refused("no session: give SESSION, --session or --sessions")
    specs, seen, labels = [], set(), {}
    for x, base in raw:
        folder = os.path.expanduser(str(x["session"]))
        folder = os.path.abspath(folder if os.path.isabs(folder) else os.path.join(base, folder))
        spec = {"session": folder, "group": x.get("group") or args.group,
                "scan": int(x.get("scan") or args.scan), "a": x.get("a") or args.a,
                "b": x.get("b") or args.b, "selectBy": x.get("selectBy") or args.select_by}
        if not spec["a"] or not spec["b"]:
            raise Refused("%s: --a and --b (or the listing's \"a\" and \"b\") name the two "
                          "analyses compared" % folder)
        key = os.path.realpath(folder)
        if key in seen:
            raise Refused("the session %s is given twice: each subject once (the tests across "
                          "subjects take each session as an independent subject)" % folder)
        seen.add(key)
        label = str(x.get("label") or os.path.basename(folder.rstrip(os.sep)) or folder)
        labels[label] = labels.get(label, 0) + 1
        spec["label"] = label if labels[label] == 1 else "%s#%i" % (label, labels[label])
        specs.append(spec)
    chosen = [bool(s["selectBy"]) for s in specs]
    if any(chosen) and not all(chosen):
        raise Refused("the selecting analysis is given for some subjects only: every subject's "
                      "voxels must be selected alike (--select-by, or \"selectBy\" for each)")
    if any(chosen) and args.threshold is None:
        raise Refused("--select-by needs --threshold: the voxels kept have the selecting "
                      "analysis' cvR2 >= it")
    if not any(chosen) and args.threshold is not None:
        raise Refused("--threshold needs --select-by: the threshold is on a third analysis' "
                      "cvR2 -- one on A's or B's would favour that model (notes/08 section 3)")
    return specs


def _output_paths(args, specs) -> dict:
    """--json and --map as absolute paths, refused inside a session's folder (or the map's
    folder missing); with several subjects the map's file per subject in --map's folder."""
    from mrpytools.io.writeguard import inside
    out = {"json": None, "maps": {}, "mapFolder": None}
    paths = []
    if args.json:
        out["json"] = os.path.abspath(os.path.expanduser(args.json))
        paths.append(("--json", out["json"]))
    if args.map:
        m = os.path.abspath(os.path.expanduser(args.map))
        if len(specs) == 1:
            if not m.lower().endswith((".nii", ".hdr", ".img")):
                m += ".nii"
            out["maps"][specs[0]["label"]] = m
        else:
            out["mapFolder"] = m
            for s in specs:
                safe = "".join(ch if ch.isalnum() or ch in "-_.#" else "_" for ch in s["label"])
                out["maps"][s["label"]] = os.path.join(m, safe + MAP_SUFFIX)
        paths.append(("--map", m))
    for opt, p in paths:
        for s in specs:
            if inside(p, s["session"]):
                raise Refused("%s %s is inside the session %s: nothing is written into a "
                              "session -- choose a file outside it" % (opt, p, s["session"]))
    if out["json"] and out["json"] in out["maps"].values():
        raise Refused("--json and --map name the same file")
    return out


def parser():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See the module docstring (tools/prf_compare_cv.py) and README.md, \"pRF model "
               "comparison: comparing two cross-validated analyses\".")
    ap.add_argument("session_folder", nargs="?", default=None, metavar="SESSION",
                    help="the session folder (read only)")
    ap.add_argument("--session", action="append", default=None,
                    help="a subject's session folder (repeat for several subjects)")
    ap.add_argument("--sessions", default=None, metavar="LIST.json",
                    help="the subjects as a JSON list of {\"session\", \"group\", \"scan\", "
                         "\"a\", \"b\", \"selectBy\", \"label\"}")
    ap.add_argument("--group", default=GROUP, help="(default %s)" % GROUP)
    ap.add_argument("--scan", type=int, default=1, help="(default 1)")
    ap.add_argument("--a", default=None, help="model A's cross-validated analysis (its name)")
    ap.add_argument("--b", default=None, help="model B's cross-validated analysis")
    ap.add_argument("--roi", action="append", default=None,
                    help="an ROI of the session (its name in ROIs/, or a file); repeat for "
                         "several (default: every voxel both analyses fitted)")
    ap.add_argument("--partial-volume", action="store_true",
                    help="the ROIs' voxels as getROICoordinates' default (xformROIcoords) "
                         "instead of pRF's straightXform")
    ap.add_argument("--select-by", default=None, metavar="ANALYSIS",
                    help="a third cross-validated analysis (e.g. the Gaussian): keep the voxels "
                         "whose cvR2 in it is >= --threshold")
    ap.add_argument("--threshold", type=float, default=None,
                    help="the selecting analysis' cvR2 threshold")
    ap.add_argument("--json", default=None, help="write every number to this JSON file")
    ap.add_argument("--map", default=None,
                    help="write the per-voxel dcvR2 as a NIfTI file in the scan's space (several "
                         "subjects: a folder, one file per subject)")
    return ap


def run(args) -> int:
    t0 = time.time()
    specs = _spec_list(args)
    outputs = _output_paths(args, specs)
    roi_names = list(dict.fromkeys(args.roi or []))
    before = {s["session"]: snapshot(s["session"]) for s in specs}
    subjects, headers = [], {}
    for spec in specs:
        sub = read_subject(spec, roi_names, partial_volume=args.partial_volume)
        one = compare_subject(sub, roi_names, args.threshold)
        headers[spec["label"]] = sub["header"]
        subjects.append(one)
    doc = {"tool": TOOL, "version": VERSION, "argv": getattr(args, "argv", None),
           "settings": {"group": args.group, "scan": args.scan, "a": args.a, "b": args.b,
                        "selectBy": args.select_by, "threshold": args.threshold,
                        "rois": roi_names, "partialVolume": bool(args.partial_volume),
                        "statistic": "mean over voxels"},
           "subjects": subjects,
           "acrossSubjects": across_subjects(subjects, roi_names) if len(subjects) > 1 else None}
    print(report_text(doc))
    written = []
    if outputs["maps"]:
        for sub in subjects:
            path = outputs["maps"][sub["label"]]
            os.makedirs(os.path.dirname(path), exist_ok=True)
            desc = "dcvR2 = cvR2(%s) - cvR2(%s)" % (sub["analyses"]["a"]["name"],
                                                    sub["analyses"]["b"]["name"])
            sub["map"] = write_map(path, headers[sub["label"]], sub["dims"], sub["mapLinear"],
                                   sub["mapValues"], desc)
            written.append(path)
    changes = []
    for s in specs:
        changes += snapshot_changes(before[s["session"]], snapshot(s["session"]))
    doc["dataUnchanged"] = not changes
    doc["dataChanges"] = changes
    doc["seconds"] = time.time() - t0
    print("")
    print("The session%s: %s" % ("s" if len(specs) > 1 else "",
                                 "unchanged (files and folders, sizes and modification times)"
                                 if not changes else "CHANGED: " + "; ".join(changes[:20])))
    if outputs["json"]:
        os.makedirs(os.path.dirname(outputs["json"]), exist_ok=True)
        with open(outputs["json"], "w", encoding="utf-8") as f:
            json.dump(_jsonable(doc), f, separators=(",", ":"), allow_nan=True)
        written.append(outputs["json"])
    for path in written:
        print("Wrote %s" % path)
    return 1 if changes else 0


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    args.argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        return run(args)
    except Refused as e:
        print("(%s) %s. Nothing was written." % (TOOL, e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
