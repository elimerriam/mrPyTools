#!/usr/bin/env python
"""Three cross-validated pRF analyses -- the circular Gaussian, CSS and divNorm-neural -- fitted one
after the other on the voxels of an ROI that an earlier analysis fits well, then compared.

notes/08's model comparison in one unattended command (README, "pRF model comparison: three
cross-validated analyses in one run"):

1. **The voxels.** The ROI's voxels in the scan, as pRF's restriction 'ROI: <name>' takes them
   (getROICoordinates with straightXform: driver.get_voxel_restriction), whose value in an earlier
   analysis' overlay -- e.g. the r2 of an ordinary Gaussian fit -- is at least the threshold; a
   voxel that analysis did not fit (NaN) is left out. They are saved as a new ROI in the scan's own
   grid (tutorial 7, "An ROI from tutorial 6's coherence, and the fit from a script"), so that the
   three analyses, the window and tools/prf_compare_cv.py use exactly these voxels: before anything
   is fitted the script checks that pRF's restriction to the new ROI gives them, no voxel more or
   less.
2. **The fits.** Three analyses of that ROI made with pRFGUI's crossval box (docs/differences/
   prf.md, "Cross-validation: crossval is the port's cross-validated mode") and the dialog's
   defaults otherwise (``pRF(v, justGetParams=1, defaultParams=1)``), by default with
   levenberg-marquardt, hrfType 'GLMsingle library', the full prefit, 4 folds and the fit of all
   runs (crossvalFullFit); nestedStart 'on' for CSS and divNorm-neural (the user's decision of
   2026-12-04: notes/08) and 'auto' for the Gaussian, which has no nested point. They are saved as
   ``<group>/pRFAnal/<prefix>gauss``, ``<prefix>css`` and ``<prefix>dnn`` (.mat). All three are
   prepared -- settings, stimulus, folds -- before the first fit starts, so that a problem with
   the last is found at once, not hours later.
3. **The comparison.** tools/prf_compare_cv.py, CSS against divNorm-neural on the new ROI, its
   voxels selected by the cross-validated Gaussian's cvR2 (at least the same threshold); its
   report, JSON and dcvR2 map go to the output folder.

Unattended: nothing waits for an answer (a question the code would ask is answered with the default
it takes without a window, and the log says which); macOS is kept awake while the script runs
(``caffeinate``); every few minutes the log says how far the running fit is and about how long it
has left -- pRF's own lines come when each fit ends. Everything goes to the terminal and, with
timestamps, to ``prf_cv_trio.log`` in the output folder (default
``validation/out/prf_cv_trio_<date>_<time>/`` in the repository: never inside the session).

Into the session the script writes only the new ROI (``ROIs/<name>.mat``) and the three analyses'
files; the window may stay open on the session (File > ROI > Load and File > Analysis > Load show
them afterwards). A pRF run in the window at the same time shares the computer's cores with it.

Run again, it continues: an analysis already saved by an earlier run with these settings is
skipped, an existing ROI with exactly these voxels reused; any other existing file of those names
stops the script before anything is written. ``--dry-run`` opens the session read-only and does
everything but fitting and saving: the voxels, the check of the restriction, the three runs'
settings, folds and memory.

In the venv, from the repository's folder, one command per line (SESSION stands for the session's
folder; ROI and ANALYSIS for an ROI and an analysis of it):

    python tools/prf_cv_trio.py SESSION --roi ROI --select-by ANALYSIS --dry-run
    python tools/prf_cv_trio.py SESSION --roi ROI --select-by ANALYSIS

Exit status: 0 when every analysis is saved (or was already) and the comparison ran; 1 when
something was refused or failed (the log says what); 130 after Ctrl-C (the fit running then is not
saved; the analyses saved before stay).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, "tools")

#: the three analyses: (the name's suffix, rfType, nestedStart)
MODELS = (("gauss", "gaussian", "auto"),
          ("css", "gaussian-css", "on"),
          ("dnn", "divNorm-neural", "on"))
#: names the script makes or is given: a MATLAB variable name (saveAnalysis saves the analysis
#: as a variable named after it; mrTools' fixBadChars would change any other name)
NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
LOG_NAME = "prf_cv_trio.log"

log = logging.getLogger("mrpytools.prf_cv_trio")


class Refused(Exception):
    """The script stops before (more) is written: the message says why."""


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def _clock(t=None) -> str:
    return time.strftime("%H:%M", time.localtime(time.time() if t is None else t))


def _span(seconds) -> str:
    """A duration as '2 h 05 min', '7 min 03 s' or '41 s'."""
    s = int(round(max(0.0, float(seconds))))
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    if h:
        return "%d h %02d min" % (h, m)
    if m:
        return "%d min %02d s" % (m, s)
    return "%d s" % s


def _say(msg, *args):
    log.info("(prf_cv_trio) " + msg, *args)


def _warn(msg, *args):
    log.warning("(prf_cv_trio) " + msg, *args)


def _number_text(x) -> str:
    """A threshold in a name: 0.1 -> '0p1', -0.05 -> 'm0p05'."""
    return ("%g" % x).replace("-", "m").replace(".", "p").replace("+", "")


def _setting_text(value) -> str:
    """A pRFFit row's value for the log: 4.0 -> '4', 'on' -> 'on'."""
    if isinstance(value, float) and value.is_integer():
        return "%d" % value
    return str(value)


def _scalar(x, default=None):
    """A MATLAB value as a Python float (None/empty: ``default``)."""
    if x is None:
        return default
    a = np.asarray(x)
    if a.size == 0:
        return default
    try:
        return float(a.ravel()[0])
    except (TypeError, ValueError):
        return default


def _text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    a = np.asarray(x)
    if a.size == 1:
        return str(a.ravel()[0])
    return str(x)


def _scan_d(an, scan):
    """An analysis' d of scan ``scan`` (1-based) as read from its file (a cell: an object array)."""
    d = an.d
    if isinstance(d, np.ndarray) and d.dtype == object:
        cells = d.ravel(order="F")
        return cells[scan - 1] if scan - 1 < cells.size else None
    if isinstance(d, (list, tuple)):
        return d[scan - 1] if scan - 1 < len(d) else None
    return d if scan == 1 else None


# ----------------------------------------------------------------------------------------------
# the user interface of an unattended run
# ----------------------------------------------------------------------------------------------
def script_ui():
    """A UserInterface (core/ui.py) whose questions are answered as without a window -- with the
    default the code passes, MATLAB's preselected answer -- and logged, so that nothing waits for
    an answer during an unattended run and the log says what was asked and taken."""
    from mrpytools.core.ui import UserInterface

    class ScriptUI(UserInterface):
        def __init__(self):
            super().__init__()
            self.asked = []

        def _asked(self, kind, text, answer):
            self.asked.append((kind, str(text), answer))
            shown = "its defaults" if kind == "dialog" else repr(answer)
            _warn("%s with no one to answer it: %r -- taken: %s", kind, str(text), shown)

        def _show_warning(self, msg):
            pass                  # (logged, and shown on the terminal, by the log's handlers)

        def ask_question(self, question, *args, **kwargs):
            answer = super().ask_question(question, *args, **kwargs)
            self._asked("question", question, answer)
            return answer

        def select_from_list(self, title, *args, **kwargs):
            answer = super().select_from_list(title, *args, **kwargs)
            self._asked("list", title, answer)
            return answer

        def params_dialog(self, title, *args, **kwargs):
            answer = super().params_dialog(title, *args, **kwargs)
            self._asked("dialog", title, answer)
            return answer

        def ask_params(self, title, *args, **kwargs):
            answer = super().ask_params(title, *args, **kwargs)
            self._asked("dialog", title, answer)
            return answer

        def get_file(self, title, *args, **kwargs):
            answer = super().get_file(title, *args, **kwargs)
            self._asked("file dialog", title, answer)
            return answer

        def put_file(self, title, *args, **kwargs):
            answer = super().put_file(title, *args, **kwargs)
            self._asked("file dialog", title, answer)
            return answer

        def get_directory(self, title, *args, **kwargs):
            answer = super().get_directory(title, *args, **kwargs)
            self._asked("folder dialog", title, answer)
            return answer

    return ScriptUI()


class Progress:
    """pRF's ``progress(text, fraction)``: a line every ``every`` seconds with the fraction done
    (of the whole analysis: the fit of all runs and every fold), the time so far and an estimate of
    the time left at the pace so far; a phase without a fraction (a prefit) is said once when it
    begins."""

    def __init__(self, label, every):
        self.label = label
        self.every = float(every)
        self.t0 = time.time()
        self.last = self.t0
        self.phase = None
        self.ended = False
        self.lines = 0

    def __call__(self, text, fraction):
        now = time.time()
        text = "" if text is None else str(text).strip()
        try:
            f = None if fraction is None else float(fraction)
        except (TypeError, ValueError):
            f = None
        if f is None or not math.isfinite(f):
            if text and text != self.phase:
                _say("[%s] %s: %s", _clock(now), self.label, text)
                self.phase = text
                self.lines += 1
            return
        self.phase = None
        if f <= 0 or self.ended or (now - self.last < self.every and f < 1):
            return
        spent = now - self.t0
        left = spent * (1.0 - f) / f
        _say("[%s] %s: %.1f %% done%s -- %s so far, about %s left at this pace (ending around %s)",
             _clock(now), self.label, 100.0 * min(f, 1.0), " (%s)" % text if text else "",
             _span(spent), _span(left), time.strftime("%a %H:%M", time.localtime(now + left)))
        self.last = now
        self.ended = f >= 1
        self.lines += 1


def keep_awake():
    """macOS: ``caffeinate -i -s -w <this process>`` -- no idle sleep (and no system sleep on
    power) while the script runs. None elsewhere, or when caffeinate is not there."""
    exe = shutil.which("caffeinate")
    if sys.platform != "darwin" or exe is None:
        return None
    try:
        return subprocess.Popen([exe, "-i", "-s", "-w", str(os.getpid())],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


# ----------------------------------------------------------------------------------------------
# the voxels and the ROI
# ----------------------------------------------------------------------------------------------
def _restriction(v, group_name, scan, roi_name):
    """The voxels pRF fits with params.restrict 'ROI: <roi_name>': a set of (x, y, z), 1-based."""
    from mrpytools.analysis.prf.driver import get_voxel_restriction
    from mrpytools.io.matfile import MatStruct
    p = MatStruct()
    p.groupName = group_name
    p.restrict = "ROI: " + roi_name
    x, y, z = get_voxel_restriction(v, p, scan, disp=lambda m: None)
    return {(int(a), int(b), int(c)) for a, b, c in zip(np.ravel(x), np.ravel(y), np.ravel(z))}


def find_analysis_file(v, group_num, name):
    """An analysis' file in the group's folder: ``pRFAnal/<name>.mat``, else ``<name>.mat`` taken
    in the group's folder (so 'corAnal/corAnal' names corAnal's). None when neither exists."""
    from mrpytools.core.view import view_get
    folder = view_get(v, "datadir", group_num)
    base = name[:-4] if name.endswith(".mat") else name
    for rel in (os.path.join("pRFAnal", base + ".mat"), base + ".mat"):
        path = os.path.join(folder, rel)
        if os.path.isfile(path):
            return path
    return None


def select_voxels(v, group_name, group_num, scan, roi, select_by, overlay, threshold):
    """The voxels of ROI ``roi`` (pRF's restriction) whose value in overlay ``overlay`` of the
    analysis ``select_by`` is at least ``threshold``. Returns a dict: ``coords`` (4 x n, 1-based
    scan voxels, the ROI's order), ``nRoi`` (the ROI's voxels in the scan), ``nValued`` (those with
    a finite value), ``nSelected``, ``analysis`` (its file), ``analysisName``, ``values`` (the
    selected voxels' values)."""
    from mrpytools.core.view import view_get, view_set
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.roi.ops import load_roi
    roi_file = os.path.join(view_get(v, "roiDir"), roi + ".mat")
    if not os.path.isfile(roi_file):
        raise Refused("the ROI %s is not in the session (no %s)" % (roi, roi_file))
    if roi not in list(view_get(v, "roiNames") or []):
        load_roi(v, [roi], select=False)
    if roi not in list(view_get(v, "roiNames") or []):
        raise Refused("the ROI %s could not be loaded from %s" % (roi, roi_file))
    path = find_analysis_file(v, group_num, select_by)
    if path is None:
        raise Refused("no analysis %s in the group %s (looked for %s.mat in its pRFAnal folder "
                      "and in the group's folder)" % (select_by, group_name, select_by))
    pr = _restriction(v, group_name, scan, roi)
    if not pr:
        raise Refused("the ROI %s has no voxel in scan %i of %s" % (roi, scan, group_name))
    voxels = sorted(pr, key=lambda c: (c[2], c[1], c[0]))      # linear (column-major) order
    before = int(view_get(v, "numAnalyses") or 0)
    load_analysis(v, path)
    num = int(view_get(v, "currentAnalysis") or 0)
    if num == 0 or int(view_get(v, "numAnalyses") or 0) < max(before, 1):
        raise Refused("the analysis in %s could not be loaded" % path)
    name = _text(view_get(v, "analysisName", num))
    try:
        names = list(view_get(v, "overlayNames", num) or [])
        if overlay not in names:
            raise Refused("the analysis %s has no overlay %r (its overlays: %s)"
                          % (name, overlay, ", ".join(names) or "none"))
        ov = view_get(v, "overlayNum", overlay)
        data = view_get(v, "overlayData", scan, ov)
        if data is None or np.size(data) == 0:
            raise Refused("the overlay %s of %s has no data for scan %i" % (overlay, name, scan))
        dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan, group_num))[:3]]
        data = np.asarray(data, dtype=float).reshape(dims, order="F")
    finally:
        view_set(v, "deleteAnalysis", num)
    idx = np.array(voxels, dtype=np.int64) - 1
    values = data[idx[:, 0], idx[:, 1], idx[:, 2]]
    valued = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        keep = valued & (values >= threshold)
    chosen = np.array(voxels, dtype=float)[keep]
    coords = np.vstack([chosen.T, np.ones((1, chosen.shape[0]))]) if chosen.size else \
        np.zeros((4, 0))
    return {"coords": coords, "nRoi": len(voxels), "nValued": int(valued.sum()),
            "nSelected": int(keep.sum()), "analysis": path, "analysisName": name,
            "values": values[keep]}


def make_roi(v, group_name, group_num, scan, roi_name, coords, notes):
    """The ROI of the selected voxels, in the scan's grid: a file of that name with exactly these
    voxels is loaded and reused ('reused'); otherwise one is made in the view ('new'; saved later
    by :func:`save_new_roi`). Either way pRF's restriction to it must give the selected voxels --
    else Refused, before anything is written."""
    from mrpytools.core.view import view_get, view_set
    from mrpytools.roi.ops import load_roi, new_roi
    want = {(int(a), int(b), int(c)) for a, b, c in coords[:3].T}
    path = os.path.join(view_get(v, "roiDir"), roi_name + ".mat")
    if os.path.exists(path):
        if roi_name not in list(view_get(v, "roiNames") or []):
            load_roi(v, [roi_name], select=False)
        got = _restriction(v, group_name, scan, roi_name)
        if got != want:
            raise Refused("%s exists and holds other voxels (%i in the scan; the selection has "
                          "%i, %i of them in both): give the new ROI another name (--roi-name), "
                          "or move that file away" % (path, len(got), len(want), len(got & want)))
        return "reused", path
    if roi_name in list(view_get(v, "roiNames") or []):
        view_set(v, "deleteROI", view_get(v, "roiNum", roi_name))
    num = new_roi(v, name=roi_name, select=False, color="yellow", notes=notes,
                  xform=view_get(v, "scanSform", scan, group_num),
                  voxel_size=view_get(v, "scanVoxelSize", scan, group_num),
                  coords=coords, sform_code=view_get(v, "scanSformCode", scan, group_num),
                  vol2mag=view_get(v, "scanVol2mag", scan, group_num),
                  vol2tal=view_get(v, "scanVol2tal", scan, group_num))
    if num is None:
        raise Refused("the ROI %s could not be made in the view" % roi_name)
    got = _restriction(v, group_name, scan, roi_name)
    if got != want:
        raise Refused("pRF's restriction to the new ROI %s gives %i voxels, not the %i selected "
                      "(%i of them in both): nothing was written" % (roi_name, len(got), len(want),
                                                                     len(got & want)))
    return "new", path


def save_new_roi(v, roi_name):
    from mrpytools.roi.ops import save_roi
    path = save_roi(v, roi_name, confirm=True)
    if path is None:
        raise Refused("the ROI %s was not saved" % roi_name)
    return path


# ----------------------------------------------------------------------------------------------
# the three analyses
# ----------------------------------------------------------------------------------------------
def fit_settings(args, rf_type, nested) -> dict:
    """The pRFFit rows the script sets (the dialog's defaults for the rest)."""
    return {"rfType": rf_type, "algorithm": args.algorithm, "hrfType": args.hrf_type,
            "quickPrefit": float(bool(args.quick_prefit)), "nestedStart": nested,
            "prefitOnly": 0.0, "defaultConstraints": 1.0, "betaEachScan": 0.0,
            "crossval": 1.0, "crossvalFolds": float(args.folds),
            "crossvalFullFit": float(not args.no_full_fit), "verbose": 0.0}


def make_params(v, group_num, scan, name, roi_name, settings):
    """pRF's params: the dialog's defaults for the scan (``pRF(v, justGetParams=1,
    defaultParams=1)``), the name, the restriction and the script's rows."""
    from mrpytools.analysis.prf.driver import pRF
    params = pRF(v, justGetParams=1, defaultParams=1, scanList=[scan], groupNum=group_num)
    if params is None:
        raise Refused("pRF gave no parameters for scan %i" % scan)
    params.saveName = name
    params.restrict = "ROI: " + roi_name
    for key, value in settings.items():
        params.pRFFit[key] = value
    return params


def _same(a, b) -> bool:
    if isinstance(b, str):
        return _text(a).strip().lower() == b.strip().lower()
    x = _scalar(a)
    return x is not None and abs(x - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def existing_analysis(path, name, scan, roi_name, settings):
    """None when ``path`` holds this script's analysis ``name`` of the ROI with ``settings`` --
    fitted, with each scan's cross-validation record --, else why it does not (a text)."""
    from mrpytools.io.matfile import loadmat
    try:
        data = loadmat(path)
    except Exception as e:  # noqa: BLE001  (a damaged file is reported, never replaced)
        return "it cannot be read (%s)" % e
    an = data.get(name)
    if an is None:
        return "it holds no analysis %s (it holds %s)" % (name, ", ".join(data) or "nothing")
    try:
        if _text(an.type) != "pRFAnal":
            return "it is a %s, not a pRF analysis" % _text(an.type)
        if _text(an.params.restrict) != "ROI: " + roi_name:
            return "its restriction is %r, not 'ROI: %s'" % (_text(an.params.restrict), roi_name)
        fit = an.params.pRFFit
        differ = [k for k, val in settings.items() if k != "verbose" and not _same(fit[k], val)]
        if differ:
            return "it was fitted with other settings (%s)" % ", ".join(
                "%s %s, here %s" % (k, _text(fit[k]) or "[]", _setting_text(settings[k]))
                for k in differ)
        d = _scan_d(an, scan)
        if d is None or "crossValidation" not in list(d.keys()):
            return "scan %i of it holds no cross-validated fits" % scan
    except (AttributeError, KeyError, TypeError) as e:
        return "it is not a complete pRF analysis (%s)" % e
    return None


def prepare_only(v, params, workers, disp):
    """pRF's steps up to prepare -- reconcile, check, prepare_prf with save=False: the settings,
    the stimulus, the voxels, the folds -- and nothing computed. The job, or None (refused: the
    messages say why)."""
    from mrpytools.analysis.prf.driver import check_prf_params, prepare_prf
    from mrpytools.analysis.reconcile import default_reconcile_params
    p = default_reconcile_params(None, params.copy())[0]
    if p is None:
        return None
    p = check_prf_params(p)
    return prepare_prf(v, p, save=False, n_workers=workers, disp=disp)


def fit_one(v, params, workers, every, label):
    """One analysis, fitted and saved by pRF (as a script's ``pRF(v, params)``), with progress
    lines; pRF's d, or None."""
    from mrpytools.analysis.prf.driver import pRF
    return pRF(v, params.copy(), save=True, progress=Progress(label, every), n_workers=workers)


def compare(session, args, names, roi_name, out):
    """tools/prf_compare_cv.py, CSS against divNorm-neural, in its own process; its report is
    written into the output folder and the log. Returns its exit status."""
    tool = os.path.join(TOOLS, "prf_compare_cv.py")
    report = os.path.join(out, "compare_css_dnn.txt")
    cmd = [sys.executable, tool, session, "--group", args.group, "--scan", str(args.scan),
           "--a", names["css"], "--b", names["dnn"], "--roi", roi_name,
           "--select-by", names["gauss"], "--threshold", repr(float(args.threshold)),
           "--json", os.path.join(out, "compare_css_dnn.json"),
           "--map", os.path.join(out, "dcvR2_css_dnn.nii")]
    _say("comparing: %s", " ".join(cmd[1:]))
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(report, "w", encoding="utf-8") as f:
        f.write(r.stdout)
        if r.stderr:
            f.write("\n" + r.stderr)
    for line in (r.stdout + ("\n" + r.stderr if r.stderr else "")).splitlines():
        log.info("    %s", line)
    _say("the comparison's report: %s (exit status %i)", report, r.returncode)
    return r.returncode


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def _write_summary(out, summary):
    path = os.path.join(out, "summary.json")
    tmp = path + ".partial"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    os.replace(tmp, path)


def run(args, session, out) -> int:
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get, view_set
    import mrpytools.plugins.pRFv2  # noqa: F401  (pRF's analysis type, merge function, plots)

    t_start = time.time()
    summary = {"session": session, "out": out, "dryRun": bool(args.dry_run),
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "analyses": []}
    names = {short: args.prefix + short for short, _rf, _n in MODELS}
    roi_name = args.roi_name or "%s_%sge%s" % (args.roi, args.overlay,
                                               _number_text(args.threshold))
    for label, value in [("--roi", args.roi), ("--roi-name", roi_name),
                         ("--select-by",
                          os.path.splitext(os.path.basename(args.select_by))[0])] + \
            [("--prefix", n) for n in names.values()]:
        if not NAME_RE.match(value):
            raise Refused("%s %r: a name needs letters, digits and underscores, starting with a "
                          "letter" % (label, value))
    if args.folds < 2:
        raise Refused("--folds %i: at least 2" % args.folds)
    _say("%s on %s", "DRY RUN (nothing fitted or saved)" if args.dry_run else "run", session)
    _say("output folder: %s", out)
    open_session(session, read_only=bool(args.dry_run))
    todo = []
    try:
        v = new_view()
        group_num = view_get(v, "groupNum", args.group)
        if group_num is None or (np.size(group_num) == 0):
            raise Refused("the session has no group %s" % args.group)
        group_num = int(_scalar(group_num))
        view_set(v, "curGroup", group_num)
        n_scans = int(_scalar(view_get(v, "nScans", group_num), 0))
        if not 1 <= args.scan <= n_scans:
            raise Refused("the group %s has %i scan(s): no scan %i" % (args.group, n_scans,
                                                                         args.scan))
        anal_dir = os.path.join(view_get(v, "datadir", group_num), "pRFAnal")

        # 1. the names: an existing file is this script's finished analysis (skipped) or stops
        #    the run before anything is written
        plan = []
        for short, rf_type, nested in MODELS:
            name = names[short]
            settings = fit_settings(args, rf_type, nested)
            path = os.path.join(anal_dir, name + ".mat")
            entry = {"name": name, "rfType": rf_type, "nestedStart": nested, "path": path,
                     "status": "to fit", "settings": settings}
            if os.path.exists(path):
                why = existing_analysis(path, name, args.scan, roi_name, settings)
                if why is not None:
                    raise Refused("%s exists and is not this script's analysis: %s. Choose other "
                                  "names (--prefix) or move the file away" % (path, why))
                entry["status"] = "done before"
            plan.append(entry)
        summary["analyses"] = plan

        # 2. the voxels
        sel = select_voxels(v, args.group, group_num, args.scan, args.roi, args.select_by,
                            args.overlay, args.threshold)
        n = sel["nSelected"]
        _say("ROI %s: %i voxels in scan %i of %s; %i with a value in %s's %s; %i (%.1f %%) with "
             "%s >= %g", args.roi, sel["nRoi"], args.scan, args.group, sel["nValued"],
             sel["analysisName"], args.overlay, n, 100.0 * n / max(sel["nRoi"], 1), args.overlay,
             args.threshold)
        if n == 0:
            raise Refused("no voxel of %s has %s >= %g in %s: nothing to fit"
                          % (args.roi, args.overlay, args.threshold, sel["analysisName"]))
        q = np.percentile(sel["values"], [0, 25, 50, 75, 100])
        _say("their %s: min %.3f, quartiles %.3f %.3f %.3f, max %.3f", args.overlay, *q)
        summary["roi"] = {"name": roi_name, "source": args.roi, "selectBy": sel["analysis"],
                          "overlay": args.overlay, "threshold": args.threshold,
                          "nRoi": sel["nRoi"], "nValued": sel["nValued"], "nSelected": n}

        # 3. the ROI of those voxels (in the view; checked against pRF's restriction)
        notes = ("The voxels of %s in scan %i of %s whose %s in the analysis %s is at least %g, "
                 "selected by tools/prf_cv_trio.py on %s" % (args.roi, args.scan, args.group,
                                                           args.overlay, sel["analysisName"],
                                                           args.threshold,
                                                           time.strftime("%Y-%m-%d %H:%M")))
        how, roi_path = make_roi(v, args.group, group_num, args.scan, roi_name, sel["coords"],
                                 notes)
        _say("ROI %s (%s): pRF's restriction to it gives exactly the %i selected voxels",
             roi_name, "the existing file, the same voxels" if how == "reused" else
             "new" + (", not saved: dry run" if args.dry_run else ""), n)
        summary["roi"].update({"file": roi_path, "how": how})

        # 4. every analysis prepared before any fit: settings, stimulus, voxels, folds
        todo = [e for e in plan if e["status"] == "to fit"]
        for e in plan:
            if e["status"] == "done before":
                _say("%s: already saved by an earlier run with these settings (%s): skipped",
                     e["name"], e["path"])
        quiet = (lambda m: None) if not args.dry_run else None
        for e in todo:
            e["params"] = make_params(v, group_num, args.scan, e["name"], roi_name, e["settings"])
            _say("%s: %s", e["name"], ", ".join("%s %s" % (k, _setting_text(val)) for k, val in
                                               e["settings"].items() if k != "verbose"))
            job = prepare_only(v, e["params"], args.workers, quiet)
            if job is None:
                raise Refused("pRF refused the settings of %s (the messages above say why): "
                              "nothing was fitted" % e["name"])
            e["voxels"] = int(sum(np.size(sj.x) for sj in job.scans))
            if e["voxels"] != n:
                raise Refused("pRF would fit %i voxels for %s, not the %i selected"
                              % (e["voxels"], e["name"], n))
            del job
        _write_summary(out, _public(summary))
        if args.dry_run:
            _say("DRY RUN: everything checked; nothing fitted, nothing written into the session. "
                 "%i analysis(es) to fit, %i already saved", len(todo), len(plan) - len(todo))
            return 0

        # 5. the ROI saved, then the fits, one after the other
        if how == "new":
            _say("ROI saved: %s", save_new_roi(v, roi_name))
        failures = 0
        for i, e in enumerate(todo, 1):
            t0 = time.time()
            e["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
            e["status"] = "fitting"
            _write_summary(out, _public(summary))
            _say("[%s] %s (%i of %i): rfType %s, %i voxels, %i folds%s -- started",
                 _clock(t0), e["name"], i, len(todo), e["rfType"], n, args.folds,
                 "" if args.no_full_fit else " and the fit of all runs")
            try:
                d = fit_one(v, e["params"], args.workers, 60.0 * args.progress_every, e["name"])
            except KeyboardInterrupt:
                e["status"] = "stopped (Ctrl-C): not saved"
                e["seconds"] = time.time() - t0
                _write_summary(out, _public(summary))
                raise
            except Exception:  # noqa: BLE001  (logged; the next analysis is fitted all the same)
                log.exception("(prf_cv_trio) %s failed:", e["name"])
                d = None
                e["status"] = "failed (an error: the log has it)"
            else:
                if d is None:
                    e["status"] = "failed (refused or nothing computed: the messages above say why)"
                elif not os.path.isfile(e["path"]):
                    e["status"] = "failed (not saved)"
                else:
                    e["status"] = "saved"
            e["seconds"] = time.time() - t0
            if e["status"] != "saved":
                failures += 1
            _say("[%s] %s: %s after %s", _clock(), e["name"], e["status"], _span(e["seconds"]))
            try:                                          # (its overlays out of memory)
                num = view_get(v, "analysisNum", e["name"])
                if num is not None and np.size(num) and _scalar(num, 0) > 0:
                    view_set(v, "deleteAnalysis", int(_scalar(num)))
            except Exception:  # noqa: BLE001
                pass
            _write_summary(out, _public(summary))
        summary["questions"] = [list(map(str, q)) for q in getattr(mlr.ui, "asked", [])]
    finally:
        close_session()

    # 6. the comparison, when all three are saved
    code = 1 if failures else 0
    if all(e["status"] in ("saved", "done before") for e in summary["analyses"]):
        if args.no_compare:
            _say("comparison skipped (--no-compare)")
        else:
            rc = compare(session, args, names, roi_name, out)
            summary["comparisonExit"] = rc
            code = code or (1 if rc else 0)
    else:
        _say("no comparison: not every analysis was saved")
    summary["seconds"] = time.time() - t_start
    _write_summary(out, _public(summary))
    _say("finished after %s:", _span(summary["seconds"]))
    for e in summary["analyses"]:
        _say("  %-16s %-14s %s%s", e["name"], e["rfType"], e["status"],
             " (%s)" % _span(e["seconds"]) if "seconds" in e else "")
    return code


def _public(summary):
    """The summary without the params structs (summary.json)."""
    out = dict(summary)
    out["analyses"] = [{k: val for k, val in e.items() if k != "params"}
                       for e in summary.get("analyses", [])]
    return out


def build_parser():
    ap = argparse.ArgumentParser(
        prog="prf_cv_trio.py",
        description="Fit three cross-validated pRF analyses (gaussian, gaussian-css, "
                    "divNorm-neural) one after the other on the voxels of an ROI that an earlier "
                    "analysis fits well, then compare CSS with divNorm-neural "
                    "(tools/prf_compare_cv.py).",
        epilog="Run with --dry-run first: it checks everything and fits nothing.")
    ap.add_argument("session", metavar="SESSION", help="the session's folder")
    ap.add_argument("--roi", required=True, help="the ROI whose voxels are fitted (ROIs/<ROI>.mat)")
    ap.add_argument("--select-by", required=True, metavar="ANALYSIS",
                    help="the analysis whose overlay selects the voxels (its name in the group's "
                         "pRFAnal folder, or a path in the group's folder such as corAnal/corAnal)")
    ap.add_argument("--overlay", default="r2", help="its overlay (default r2)")
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="the voxels with at least this value are fitted (default 0.1)")
    ap.add_argument("--roi-name", default=None,
                    help="the new ROI's name (default <ROI>_<overlay>ge<threshold>, e.g. "
                         "V1_r2ge0p1)")
    ap.add_argument("--prefix", default="pRFcv_",
                    help="the analyses' names: <prefix>gauss, <prefix>css, <prefix>dnn "
                         "(default pRFcv_)")
    ap.add_argument("--group", default="Concatenation", help="(default Concatenation)")
    ap.add_argument("--scan", type=int, default=1, help="(default 1)")
    ap.add_argument("--folds", type=int, default=4, help="cross-validation folds (default 4)")
    ap.add_argument("--no-full-fit", action="store_true",
                    help="no fit of all runs (crossvalFullFit off: no ordinary maps)")
    ap.add_argument("--algorithm", default="levenberg-marquardt",
                    choices=("levenberg-marquardt", "nelder-mead-bnd", "nelder-mead"),
                    help="(default levenberg-marquardt)")
    ap.add_argument("--hrf-type", default="GLMsingle library",
                    choices=("GLMsingle library", "canonical"),
                    help="(default 'GLMsingle library')")
    ap.add_argument("--quick-prefit", action="store_true", help="the quick prefit (default: full)")
    ap.add_argument("--workers", type=int, default=None,
                    help="processes for the fits (default: pRF's, every core)")
    ap.add_argument("--out", default=None,
                    help="the output folder (default validation/out/prf_cv_trio_<date>_<time>; "
                         "never inside the session)")
    ap.add_argument("--progress-every", type=float, default=10.0, metavar="MINUTES",
                    help="a progress line every so many minutes (default 10)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check everything, fit nothing: the session is opened read-only")
    ap.add_argument("--no-compare", action="store_true", help="no comparison at the end")
    ap.add_argument("--no-caffeinate", action="store_true",
                    help="(macOS) let the computer sleep as usual")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from mrpytools.core.ui import configure_logging, use_ui
    from mrpytools.io.writeguard import inside
    session = os.path.abspath(os.path.expanduser(args.session))
    if not os.path.isfile(os.path.join(session, "mrSession.mat")):
        sys.stderr.write("prf_cv_trio: %s is no session folder (no mrSession.mat)\n" % session)
        return 1
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.abspath(os.path.expanduser(args.out)) if args.out else \
        os.path.join(REPO, "validation", "out", "prf_cv_trio_" + stamp +
                     ("_dryrun" if args.dry_run else ""))
    if inside(out, session):
        sys.stderr.write("prf_cv_trio: the output folder %s is inside the session: choose one "
                         "outside it (--out)\n" % out)
        return 1
    os.makedirs(out, exist_ok=True)
    log_file = configure_logging(log_file=os.path.join(out, LOG_NAME))
    awake = None if (args.dry_run or args.no_caffeinate) else keep_awake()
    try:
        _say("tools/prf_cv_trio.py %s", " ".join(sys.argv[1:] if argv is None else argv))
        _say("log: %s", log_file)
        if awake is not None:
            _say("the computer is kept awake while this runs (caffeinate)")
        with use_ui(script_ui()):
            return run(args, session, out)
    except Refused as e:
        _warn("stopped: %s", e)
        return 1
    except KeyboardInterrupt:
        _warn("stopped by Ctrl-C: the analysis being fitted is not saved; those saved before "
              "stay (run the same command again to fit the rest)")
        return 130
    finally:
        if awake is not None and awake.poll() is None:
            awake.terminate()


if __name__ == "__main__":
    sys.exit(main())
