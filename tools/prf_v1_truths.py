#!/usr/bin/env python3
"""Realistic "true" pRF parameters for the model-recovery simulation of notes/08 (CSS against
divNorm, both with the GLMsingle HRF library), from fits to the user's own V1 voxels: FreeSurfer's
V1 labels mapped into a session's scan, V1 voxels with a usable retinotopic signal sampled, each
fitted on the full data with 'gaussian', 'gaussian-css' and 'divNorm' (hrfType 'GLMsingle
library') -- divNorm also from a second start, 'divNorm-gs0' (below) --, and per voxel and model
the fitted parameters, HRF index, fit quality and noise properties recorded.

    python tools/prf_v1_truths.py --session <7T retinotopy session> \\
        --subject <7T subject's FreeSurfer folder>     his session and FreeSurfer subject, 100
                                                       voxels per hemisphere, every core, the full
                                                       prefit
    python tools/prf_v1_truths.py --select-only        the V1 mapping, its checks, the selection
    python tools/prf_v1_truths.py --quick-prefit --workers 3 --models divNorm --start 0 \\
        --count 50 --out piece1.json                   a piece: voxels 0-49 of the sample
    python tools/prf_v1_truths.py --merge piece1.json piece2.json ... --out all.json
                                                       pieces of one run: one JSON, one summary

(The later examples leave out --session and --subject.) Defaults: --session the folder the
environment variable MRPY_TEST_PRF_SESSION names, else tests/local_data_paths.json's entry of that
name (where the tests find the 7T retinotopy session: tests/_example_data.py; without either
--session must be given), --group Concatenation, --scan 1
(Raw 1-8: 4 wedge/ring runs of 168 frames, 4 bar runs of 143, TR 1.5 s), --subject the folder
MRPY_TEST_FREESURFER (or that entry) names (the 7T subject's FreeSurfer folder; else required),
--label V1_exvivo.thresh (lh.<label>.label and rh.<label>.label in the subject's label folder: his
choice of V1).

**Read only.** ``mlr.read_only`` is set before the session is opened (and again after: opening
resets it), so every writer of mrPyTools refuses (io/writeguard.py); nothing is saved -- no
analysis, no ROI (the labels become ROI structs in memory that are never installed in a view),
no stimulus image, no mrLastView.mat (the session is closed with close_session, which drops the
state) --; the FreeSurfer subject's files are only read. The tool records the session's and the
subject's file lists with sizes and modification times before it starts and after it ends and
says (and stores in the JSON) whether anything changed; it exits with status 1 if so. It writes
only the JSON (--out; default validation/out/prf_v1_truths_<host>_<time>.json, git-ignored) and,
while it fits, the worker pool's temporary folder (in TMPDIR; removed).

**V1 in the scan.** mrPyTools' File > ROI > Import Freesurfer Label conversion (roi/fslabel.py:
mlr_get_surface_names, mlr_import_freesurfer_label -- mrUtilities' mlrImportFreesurferLabel and
mlrMakeROIFromSurfaceVertices: the label's vertices on the subject's surfRelax WM (inner) and GM
(outer) surfaces, blended at 11 cortical depths and rounded to the voxels of the surfRelax
anatomy, MATLAB's FreeSurfer surface offset corrected as the port does by default) gives each
hemisphere's V1 as anatomy voxels with the anatomy's sform. getROICoordinates' computation then
takes them into the scan without a view (:func:`roi_scan_coords`: core/xforms.py scan2roi -- the
ROI's xform and the scan's sform through magnet coordinates, what viewGet 'scan2roi' returns --
and core/roi_coords.py's rounding, distinct voxels, inside the scan), with pRF's straightXform
(getVoxelRestriction's 'ROI:' restriction: each anatomy voxel's centre transformed and rounded),
or with --partial-volume getROICoordinates' default (xformROIcoords: the best-covered voxels,
volume preserved). Scan voxels in both hemispheres' sets are dropped (they would mix the two
visual fields). Checks, each in the report and the JSON ('v1'):
  * the session's own surface base(s) (Anatomy/: a saved base whose sidecar holds a surface
    coordMap) against the port's import of the same hemisphere's surfRelax surfaces with MATLAB's
    offset (as MATLAB made the base): vertex for vertex; and the base's sform against the
    surfRelax anatomy's and against the scan's vol2mag (the anatomy the session was aligned to) --
    the transforms the session uses are the ones the conversion uses;
  * where V1 lies on its own hemisphere's cortical surface (the GM surface in world coordinates):
    its centroid's position along the hemisphere's posterior-anterior and medial-lateral extents
    and its posterior end against the hemisphere's (the occipital pole), and the side (world x of
    the two hemispheres' V1: RAS, x grows to the right);
  * a pRFNext analysis of the scan (another plugin's: <session>/<group>/pRFNextAnal/pRFNext.mat,
    --prfnext): the share of each hemisphere's V1 voxels with pRFNext r2 > 0.2 whose pRF lies in
    the contralateral visual field (cos(polarAngle) > 0: the right visual field, for lh);
  * after the fits, the same share for each model's fitted centres.

**Selection.** A criterion independent of the models compared: the circular Gaussian's prefit --
pRFFit's joint library prefit for rfType 'gaussian' (pRFGUI's prefit grid, quick or full, times
the 20 HRFs: the prefit the 'gaussian' fit starts from) -- its best response's correlation with
the voxel's series (best_prefit_pair's choice, with its float32 products; the value rescaled from
pRFFit's normalisation by the un-centred series' norm to a correlation: the responses have zero
mean, each run's taken out by the filtering, the series of a concatenation a mean of 1). CSS and
divNorm both nest the Gaussian, so it favours neither (the pRFNext r2 is a CSS fit's: reported,
not used). Voxels with prefit r2 >= --min-r2 (default 0.2) are eligible; --n per hemisphere
(default 100) are drawn at random (--seed; one stream per hemisphere), in linear order -- the
sample: lh's voxels, then rh's.

**Fits.** Per model one FitPool (analysis/prf/driver.py: --workers processes, default every
usable core, BLAS pinned to one thread each; one worker fits in this process) given pRF's first
call's prefit (computed once per model), pRFGUI's defaults (prf_elliptical_recovery's
FIT_PARAMS: defaultConstraints, applyFiltering, betaEachScan off, ...), hrfType 'GLMsingle
library' (the joint prefit chooses the HRF, the fit keeps it, the 20 are re-checked at the end
with at most one refit), the full prefit (--quick-prefit: pRFGUI's quick one -- the full joint
prefit at 1,244 frames holds 7623 x 20 x 1244 float32 values, 0.76 GB per model, also written
once to the pool's temporary folder), the lean objective, and --algorithm 'levenberg-marquardt'
(default): lsqnonlin's trust-region-reflective algorithm, which honours the model's constraints
(pRFv2's defaults: the centre within the stimulus' extent, widths, gains and constants >= 0,
CSS's exponent in 0-5) and fits in double (fit.fit_in_double); 'nelder-mead' ignores the
constraints (MATLAB's fminsearch), 'nelder-mead-bnd' honours them.

**divNorm's start.** divNorm nests the Gaussian -- with a surround gain of 0, (gc*p + ac)/dc -
ac/dc is linear in the centre's drive p, and divNorm then gives the Gaussian's time course for
the same centre and HRF exactly (checked on his voxels, 2026-12-04) --, so its best fit is at
least as good as the Gaussian's. Yet with hrfType 'GLMsingle library', from pRF_divNorm.m's start
(initParams [0 0 4 4 1 1 10 100]; its prefit is computed with them) the fits on his data mostly
end far below the Gaussian's r2 (117 of 200 here). The cause, found after this run (notes/08,
"divNorm with the HRF library"): pRF_divNorm.m convolves the centre's and the surround's drives
with the HRF BEFORE it divides, and 17 of the library's 20 HRFs have an undershoot, so the
convolved surround drive dips below 0 after each stimulation -- at the start (surround gain 1,
divisive constant 100, surround drives in the thousands at 0.15-deg pixels) the denominator
gs*p- + dc crosses 0 and the model has poles: the joint prefit picks poor (grid point, HRF) pairs,
mostly late HRFs with small undershoots, and the fit stays near them, with every algorithm and
prefit tried. With pRFv2's canonical HRF (a gamma, no undershoot) the same start works (none of
12 of these voxels more than 0.005 below the Gaussian's r2, nelder-mead or levenberg-marquardt,
quick or full prefit), and so does the library when the division comes before the HRF (Aqil et
al.'s order; again none of 12). 'divNorm-gs0' is the same model with the same constraints started at a surround gain of
0 (the paramsInfo pRFFit takes, its initParams' surroundAmplitude 0: the prefit is then the
Gaussian's, the denominator dc > 0) -- a script's start, which the GUI does not offer; its fits
avoid the poles at the start, but the model still has them wherever gs times the undershoot
exceeds dc. The summary says for each how often its fit ended below the nested Gaussian's r2.
'divNorm' is what the port's analysis (and the cross-validation built on it) fits today.
Either way divNorm's gains and constants are identified only as two ratios (:func:`add_derived`:
gs/dc and ac/gc; scaling all four, or gc and ac, together leaves the fitted time course as it is
-- checked on his voxels): the raw values run away along those directions.

**Recorded per voxel**: hemisphere, scan coordinates (x, y, z, 1-based) and linear index, the
prefit r2, the pRFNext r2, the series' SD (each run's mean taken out; percent of the mean); per
model: the parameters (canonical: the fit's own vector, names in 'paramNames'), hrfIndex (1-20),
r2 (pRFFit's: 1 - residual over total sum of squares for levenberg-marquardt, corr^2 for
nelder-mead), each run's correlation r, and the noise: the residual = the series minus the scaled
model (pRFFit getModelResponse at the fitted parameters and HRF: scaleAndOffset's model over the
whole concatenation), each run's mean taken out; its SD and the model's SD (percent of the
series' mean), their ratio (the recovery tools' --noise: noise SD over the model's SD), the
lag-1 autocorrelation of the residual per run and pooled (the sum over runs of sum e_t e_(t-1)
over the sum over runs of sum e_t^2), and the AR(1) coefficient that gives that pooled lag-1
autocorrelation after the scan's filtering (an AR(1) process with unit innovations, each run
filtered as pRFFit filters the model -- applyConcatFiltering, as the recovery tools filter their
noise (prf_elliptical_recovery.unit_noise) --, by simulation: 'arLookup'); 'r2Check' is the r2
of that residual minus the fit's (rounding level).

**The summary** (printed, and 'summary' in the JSON), per model: median and IQR of each
parameter, the eccentricity, CSS's effective size (rfWidth / sqrt(css): Kay et al. 2013's pRF
size), hrfIndex (and its histogram), r2, the SDs, the noise ratio and the AR(1) coefficients; how
often CSS's exponent is below 1 (compressive), each model's parameters at their bounds (within
1e-3 x max(1, |start value|) of a finite bound) or run away towards an infinite one (beyond
100 x max(1, |start value|)); the share of fitted centres in the contralateral visual field; and
per pair of models the share of voxels with the higher in-sample r2 -- a description, NOT a model
comparison (notes/08: in-sample r2 favours the more flexible model) -- and, where one model nests
the other, how often the nesting model's fit ended more than 0.005 below the nested one's.

**The JSON**: 'tool', 'version', 'machine', 'argv', 'settings' (what defines a run; pieces must
agree), 'piece' (--models, --start, --count, --workers), 'stimulus', 'v1' (the mapping, counts
and checks per hemisphere), 'selection' (the criterion, its distribution per hemisphere, the
sample's coordinates), 'paramNames', 'paramsInfo' (minParams, maxParams, initParams per model),
'arLookup', 'voxels' (one record per voxel of this piece: the fields above, 'fits' keyed by
model), 'summary', 'timings', 'warnings', 'dataUnchanged'; --merge adds 'merged' (the pieces).

**Run times** in the Claude sandbox (4 CPUs, OpenBLAS, his concatenation, quick prefit, 3
workers, 2026-12-04): the session, V1 mapping, checks and selection about 10 s; per voxel and
worker with levenberg-marquardt 'gaussian' 0.21 s, 'gaussian-css' 0.54 s, 'divNorm' 5.8-6.5 s,
'divNorm-gs0' 2.8 s; each voxel's residual 0.01-0.02 s in this process -- 200 voxels with all four
fits took about 14 minutes there, in 8 pieces (outputs/prf_model_comparison/v1_truths.json of
that session).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import importlib.util
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _load_elliptical_tool():
    """tools/prf_elliptical_recovery.py as a module (tools/ is not a package): pRFGUI's fit
    defaults, the computer's description, statistics and file helpers."""
    spec = importlib.util.spec_from_file_location(
        "_prf_elliptical_recovery_for_v1", os.path.join(HERE, "prf_elliptical_recovery.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ER = _load_elliptical_tool()

TOOL = "prf_v1_truths"
VERSION = 1
#: the fits: the three models of the brief -- and 'divNorm-gs0', divNorm started at a surround
#: gain of 0 (module docstring, "divNorm's start")
MODELS = ("gaussian", "gaussian-css", "divNorm", "divNorm-gs0", "divNorm-neural")
#: each fit's rfType
RF_TYPE = {"gaussian": "gaussian", "gaussian-css": "gaussian-css", "divNorm": "divNorm",
           "divNorm-gs0": "divNorm", "divNorm-neural": "divNorm-neural"}
#: start values that differ from the model file's initParams (the constraints do not change)
START = {"divNorm-gs0": {"surroundAmplitude": 0.0}}
LIBRARY = "GLMsingle library"
ALGORITHMS = ("levenberg-marquardt", "nelder-mead", "nelder-mead-bnd")
HEMIS = ("lh", "rh")
CONTRA = {"lh": "right", "rh": "left"}          # the visual field each hemisphere represents
#: --session's and --subject's defaults: the 7T retinotopy session and the 7T subject's FreeSurfer
#: folder, where the tests find them (local_data_path; None when not configured: the options must
#: then be given)
SESSION_ENV = "MRPY_TEST_PRF_SESSION"
SUBJECT_ENV = "MRPY_TEST_FREESURFER"


def local_data_path(name):
    """The folder the environment variable ``name`` names, else the entry ``name`` of
    tests/local_data_paths.json (not in git: this computer's list of where the data sets are,
    tests/_example_data.py) -- ``~`` expanded; None when neither gives one."""
    p = os.environ.get(name)
    if not p:
        try:
            with open(os.path.join(REPO, "tests", "local_data_paths.json"), encoding="utf-8") as f:
                p = json.load(f).get(name)
        except (OSError, ValueError, AttributeError):
            p = None
    return os.path.expanduser(str(p)) if p else None


DEFAULT_SESSION = local_data_path(SESSION_ENV)
DEFAULT_SUBJECT = local_data_path(SUBJECT_ENV)
DEFAULT_LABEL = "V1_exvivo.thresh"
PRFNEXT = os.path.join("pRFNextAnal", "pRFNext.mat")     # (under the group's folder)
PRFNEXT_R2 = 0.2                                # the pRFNext check's r2 threshold
MIN_R2 = 0.2                                    # the selection's default prefit r2 threshold
BOUND_TOL = 1e-3                                # at a bound: within this x max(1, |start|)
RUNAWAY = 100.0                                 # run away: beyond this x max(1, |start|)
#: which model nests which (the nested model's r2 is reachable by the nesting one: CSS at
#: exponent 1, divNorm with a surround gain of 0) -- a fit more than NESTED_TOL below the nested
#: model's r2 ended in a local optimum
NESTS = {("gaussian", "gaussian-css"), ("gaussian", "divNorm"), ("gaussian", "divNorm-gs0"),
         ("gaussian", "divNorm-neural")}
NESTED_TOL = 0.005
AR_GRID = tuple(round(-0.5 + 0.05 * k, 2) for k in range(30))    # -0.5 .. 0.95
AR_REPS = 400                                   # series per run and coefficient (the lookup)
AR_SEED = 20261204
R2_TIE = 1e-6                                   # the r2 comparisons: |difference| below = tie
SELECT_BLOCK = 256                              # voxels per product in the prefit correlations
#: pRFGUI's defaults for the fit (fitTypeParams): prf_elliptical_recovery's, with the library
FIT_PARAMS = dict(ER.FIT_PARAMS, hrfType=LIBRARY)


def _quiet(_msg):
    pass


# ----------------------------------------------------------------------------------------------
# the data stay as they were
# ----------------------------------------------------------------------------------------------
def snapshot(roots) -> dict:
    """Every file and folder under ``roots`` with its size and modification time (ns) -- as
    tests/conftest.py's data guard records them."""
    out = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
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


# ----------------------------------------------------------------------------------------------
# the session (read only)
# ----------------------------------------------------------------------------------------------
class Scan:
    """What the tool needs of one scan, read with the session open read only and closed again
    before anything is fitted: the stimulus as pRF builds it (stim cell, concatInfo, frame period,
    junk frames, a description), the scan's parameters (its NIfTI header's transforms), size,
    voxel size and time-series file."""

    def __init__(self, session, group, scan, fit_params):
        import numpy as np
        from mrpytools.analysis.prf import driver as D
        from mrpytools.analysis.prf import stimulus as S
        from mrpytools.core.mlr import close_session, mlr, open_session
        from mrpytools.core.view import new_view, view_get
        from mrpytools.io.matfile import MatStruct, as_list
        path = os.path.abspath(os.path.expanduser(session))
        if not os.path.isfile(os.path.join(path, "mrSession.mat")):
            raise SystemExit("(%s) no mrSession.mat in %s" % (TOOL, path))
        mlr.read_only = True            # (before anything is opened ...)
        open_session(path)              # (it resets the flag first, so:)
        mlr.read_only = True            # nothing is written into the session from now on
        try:
            v = new_view()
            g = view_get(v, "groupNum", group)
            if g is None:
                raise SystemExit("(%s) the session has no group %r" % (TOOL, group))
            g = int(g)
            n_scans = int(view_get(v, "nScans", g) or 0)
            if not 1 <= scan <= n_scans:
                raise SystemExit("(%s) group %s has scans 1-%i, not %i" % (TOOL, group,
                                                                          n_scans, scan))
            ci = D.first_fit_concat_info(v, scan, g)
            fp = MatStruct(**fit_params)
            fp.saveStimImage = 0
            fp.recomputeStimImage = 0
            fp.concatInfo = ci
            stim = S.get_stim(v, scan, fp, group_num=g)
            if stim is None:
                raise SystemExit("(%s) no stimulus for %s scan %i (no stimfile?)"
                                 % (TOOL, group, scan))
            self.frame_period = float(view_get(v, "framePeriod", scan, g))
            self.junk = view_get(v, "junkFrames", scan, g)
            stimfile = view_get(v, "stimFileName", scan, g)
            self.dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan, g))[:3]]
            self.voxel_size = [float(d) for d in np.ravel(view_get(v, "scanVoxelSize", scan,
                                                                     g))[:3]]
            self.tseries = str(view_get(v, "tseriesPath", scan, g))
            self.scan_params = as_list(as_list(mlr.groups)[g - 1]["scanParams"])[scan - 1] \
                .copy(deep=True)
        finally:
            S.clear_stim_cache()
            close_session()             # (nothing saved: the state is dropped)
        self.session, self.group, self.scan = path, group, int(scan)
        self.stim, self.concat_info = stim, ci
        st0 = stim[0]
        X, Y = np.asarray(st0.x, float), np.asarray(st0.y, float)
        n_frames = [int(np.shape(st.im)[2]) if np.ndim(st.im) >= 3 else 1 for st in stim]
        self.desc = {"session": path, "group": group, "scan": int(scan),
                     "frames": int(sum(n_frames)), "runs": len(stim), "framesPerRun": n_frames,
                     "framePeriod": self.frame_period,
                     "junkFrames": np.asarray(self.junk, float).ravel().tolist()
                     if self.junk is not None else None,
                     "grid": [int(X.shape[0]), int(X.shape[1])],
                     "field": [float(X.min()), float(X.max()), float(Y.min()), float(Y.max())],
                     "concatenation": "hipassfilter" in ci,
                     "filterType": str(ci.get("filterType")) if "filterType" in ci else None,
                     "stimfile": [str(s) for s in stimfile] if isinstance(stimfile, (list, tuple))
                     else str(stimfile), "dims": self.dims, "voxelSize": self.voxel_size,
                     "tseries": self.tseries}


# ----------------------------------------------------------------------------------------------
# V1 in the scan
# ----------------------------------------------------------------------------------------------
def roi_scan_coords(roi, scan_params, dims, scan_voxel_size, straight=True):
    """getROICoordinates(v, roi, scan, group[, 'straightXform=1']) for an ROI struct that is in
    no view: core/roi_coords.py's computation with core/xforms.py scan2roi (the transform viewGet
    'scan2roi' returns for an ROI of the view). 3 x N (1-based), distinct, sorted by x, then y,
    then z, inside the scan."""
    import numpy as np
    from mrpytools.core import xforms
    from mrpytools.mlab import mround
    from mrpytools.render.rois import xform_roi_coords
    inv = np.linalg.inv(np.asarray(xforms.scan2roi(roi, scan_params), dtype=float))
    rc = np.asarray(roi.coords, dtype=float)
    if rc.shape[0] == 3:
        rc = np.vstack([rc, np.ones(rc.shape[1])])
    if straight:
        c = mround(inv @ rc)
    else:
        c = xform_roi_coords(rc, inv, np.ravel(roi.voxelSize), scan_voxel_size)
        if c is None:
            return np.zeros((3, 0))
        c = mround(c)
    c = np.unique(c.T, axis=0).T[:3]
    ok = np.all((c >= 1) & (c <= np.asarray(dims, dtype=float)[:, None]), axis=0)
    return c[:, ok]


def linear_index(dims, c):
    """MATLAB's sub2ind (1-based) of the columns of ``c`` (3 x N)."""
    import numpy as np
    c = np.asarray(c, dtype=np.int64)
    return (c[0] - 1) + dims[0] * ((c[1] - 1) + dims[1] * (c[2] - 1)) + 1


def surface_names(subject):
    """mlrGetSurfaceNames' left and right surface names of the subject's surfRelax folder (from
    its left GM surface; the folder's one anatomy)."""
    from mrpytools.roi import fslabel
    surf_dir = os.path.join(subject, "surfRelax")
    gms = sorted(glob.glob(os.path.join(surf_dir, "*_left_GM.off")))
    if not gms:
        raise SystemExit("(%s) no *_left_GM.off in %s" % (TOOL, surf_dir))
    left, right = fslabel.mlr_get_surface_names(surf_path=gms[0])
    if left is None:
        raise SystemExit("(%s) %s holds no anatomy, or several (mlrGetSurfaceNames)"
                         % (TOOL, surf_dir))
    return {"lh": left, "rh": right}


def map_v1(subject, label, scan, partial_volume=False):
    """Each hemisphere's V1 in the scan (module docstring): {'names': surface names, 'rois': the
    ROI structs (in memory), 'coords': {hemi: 3 x N used}, 'report': counts}."""
    import numpy as np
    from mrpytools.roi import fslabel
    names = surface_names(subject)
    rois, straight, pv, report = {}, {}, {}, {}
    for hemi in HEMIS:
        f = os.path.join(subject, "label", "%s.%s.label" % (hemi, label))
        if not os.path.isfile(f):
            raise SystemExit("(%s) no label %s" % (TOOL, f))
        n_vertices = int(fslabel.read_label(f).shape[0])
        # (save_dir None: nothing is written; the ROI is installed in no view)
        roi = fslabel.mlr_import_freesurfer_label(f, left_surface_names=names["lh"],
                                                  right_surface_names=names["rh"])
        if roi is None:
            raise SystemExit("(%s) the label %s could not be converted" % (TOOL, f))
        rois[hemi] = roi
        straight[hemi] = roi_scan_coords(roi, scan.scan_params, scan.dims, scan.voxel_size, True)
        pv[hemi] = roi_scan_coords(roi, scan.scan_params, scan.dims, scan.voxel_size, False)
        report[hemi] = {"label": f, "labelVertices": n_vertices,
                        "anatomyVoxels": int(np.shape(roi.coords)[1]),
                        "anatomyVoxelSize": [float(v) for v in np.ravel(roi.voxelSize)],
                        "scanVoxelsStraight": int(straight[hemi].shape[1]),
                        "scanVoxelsPartialVolume": int(pv[hemi].shape[1])}
    chosen = pv if partial_volume else straight
    keys = {h: set(map(tuple, chosen[h].T.astype(int))) for h in HEMIS}
    both = keys["lh"] & keys["rh"]
    coords = {}
    for hemi in HEMIS:
        keep = np.array([tuple(c) not in both for c in chosen[hemi].T.astype(int)], dtype=bool)
        coords[hemi] = chosen[hemi][:, keep] if keep.size else chosen[hemi]
        report[hemi]["scanVoxels"] = int(coords[hemi].shape[1])
    report["inBothHemispheres"] = len(both)
    report["method"] = ("getROICoordinates' default (xformROIcoords, partial volume)"
                        if partial_volume else "pRF's straightXform (getVoxelRestriction)")
    report["offsetCorrection"] = surface_offset(names["lh"])
    return {"names": names, "rois": rois, "coords": coords, "report": report}


def surface_offset(names):
    """The voxels import_surface_off subtracts from MATLAB's FreeSurfer surface coordinates for
    these surfaces (io/surface.py freesurfer_offset; zero outside a FreeSurfer subject's
    surfRelax folder or at 1 mm)."""
    import numpy as np
    from mrpytools.io.mlrimage import read_nifti_header
    from mrpytools.io.surface import freesurfer_offset, is_freesurfer_surfrelax
    if not is_freesurfer_surfrelax(str(names.path)):
        return [0.0, 0.0, 0.0]
    hdr = read_nifti_header(os.path.join(str(names.path), str(names.anatomy)))
    return [float(v) for v in np.ravel(freesurfer_offset(hdr))]


def base_check(scan, names):
    """The session's own surface bases against the conversion's sources (module docstring):
    per base its hemisphere, the largest |difference| of its innerCoords and outerCoords from the
    port's import of the same surfaces with MATLAB's offset (fix_freesurfer_offset=False), and
    the largest |difference| of its sform from the surfRelax anatomy's and the scan's vol2mag."""
    import numpy as np
    from mrpytools.io.mlrimage import read_nifti_header
    from mrpytools.io.session import load_base_sidecar
    from mrpytools.io.surface import import_surface_off
    anat_dir = os.path.join(scan.session, "Anatomy")
    lh = names["lh"]
    anat_hdr = read_nifti_header(os.path.join(str(lh.path), str(lh.anatomy)))
    anat_sform = np.asarray(anat_hdr.sform44, dtype=float)
    vol2mag = scan.scan_params.get("vol2mag")
    out = {"anatomy": os.path.join(str(lh.path), str(lh.anatomy)),
           "anatomySform": anat_sform.tolist(),
           "anatomySformMinusScanVol2mag": None if vol2mag is None else
           float(np.max(np.abs(anat_sform - np.asarray(vol2mag, dtype=float)))), "bases": []}
    if not os.path.isdir(anat_dir):
        return out
    for f in sorted(os.listdir(anat_dir)):
        if not f.lower().endswith((".hdr", ".nii")):
            continue
        img = os.path.join(anat_dir, f)
        try:
            b = load_base_sidecar(img)
        except Exception as e:  # noqa: BLE001  (an unreadable sidecar: said, not fatal)
            out["bases"].append({"file": img, "error": str(e)})
            continue
        if b is None or b.get("coordMap") is None or float(np.ravel(b.get("type", 0))[0]) != 2:
            continue
        cm = b.coordMap
        inner = str(cm.get("innerCoordsFileName", ""))
        hemi = "lh" if "left" in inner.lower() else "rh" if "right" in inner.lower() else None
        rec = {"file": img, "name": str(b.get("name")), "hemi": hemi,
               "anatFileName": str(cm.get("anatFileName")), "path": str(cm.get("path"))}
        if hemi is not None:
            port = import_surface_off(None, params=names[hemi], fix_freesurfer_offset=False)
            for k in ("innerCoords", "outerCoords"):
                a = np.asarray(cm[k], dtype=float).reshape(-1, 3)
                p = np.asarray(port.coordMap[k], dtype=float).reshape(-1, 3)
                rec[k + "MaxDiff"] = float(np.max(np.abs(a - p))) if a.shape == p.shape \
                    else "%s vertices against %s" % (a.shape[0], p.shape[0])
        hdr = read_nifti_header(img)
        if hdr is not None and "sform44" in hdr:
            s = np.asarray(hdr.sform44, dtype=float)
            rec["sformMinusAnatomySform"] = float(np.max(np.abs(s - anat_sform)))
            if vol2mag is not None:
                rec["sformMinusScanVol2mag"] = float(np.max(np.abs(
                    s - np.asarray(vol2mag, dtype=float))))
        out["bases"].append(rec)
    return out


def anatomy_check(v1, scan):
    """Where each hemisphere's V1 lies on its own cortical surface, and in the world (module
    docstring)."""
    import numpy as np
    from mrpytools.core import xforms
    from mrpytools.io.surface import import_surface_off
    out = {}
    for hemi in HEMIS:
        roi = v1["rois"][hemi]
        A = xforms.roi2mag(roi)                     # anatomy voxel (1-based) -> world, mm
        base = import_surface_off(None, params=v1["names"][hemi])
        gm = np.asarray(base.coordMap.outerCoords, dtype=float).reshape(-1, 3)
        w = A @ np.vstack([gm.T, np.ones(gm.shape[0])])
        r = A @ np.vstack([np.asarray(roi.coords, float)[:3],
                           np.ones(np.shape(roi.coords)[1])])
        s2m = xforms.scan2mag(scan.scan_params)
        c = v1["coords"][hemi]
        sw = s2m @ np.vstack([c, np.ones(c.shape[1])])
        medial = w[0].max() if hemi == "lh" else w[0].min()
        lateral = w[0].min() if hemi == "lh" else w[0].max()
        cen = r[:3].mean(axis=1)
        out[hemi] = {
            "hemisphereExtent": {"x": [float(w[0].min()), float(w[0].max())],
                                 "y": [float(w[1].min()), float(w[1].max())],
                                 "z": [float(w[2].min()), float(w[2].max())]},
            "v1Centroid": [float(v) for v in cen],
            "v1Extent": {"x": [float(r[0].min()), float(r[0].max())],
                         "y": [float(r[1].min()), float(r[1].max())],
                         "z": [float(r[2].min()), float(r[2].max())]},
            "posteriorAnteriorPercent": float(100 * (cen[1] - w[1].min())
                                              / (w[1].max() - w[1].min())),
            "posteriorEndMm": float(r[1].min() - w[1].min()),
            "medialLateralPercent": float(100 * abs(cen[0] - medial) / abs(lateral - medial)),
            "scanVoxelsWorldCentroid": [float(v) for v in sw[:3].mean(axis=1)]
            if c.shape[1] else None,
            "scanVoxelExtent": {"x": [int(c[0].min()), int(c[0].max())],
                                "y": [int(c[1].min()), int(c[1].max())],
                                "z": [int(c[2].min()), int(c[2].max())]} if c.shape[1] else None}
    out["lhLeftOfRh"] = bool(out["lh"]["v1Centroid"][0] < out["rh"]["v1Centroid"][0])
    return out


def load_prfnext(path, scan):
    """The r2 and polarAngle overlays (the scan's) of a pRFNext analysis, or None."""
    import numpy as np
    from mrpytools.io.matfile import MatStruct, as_list, loadmat
    if not path or not os.path.isfile(path):
        return None
    d = loadmat(path)
    a = next((x for x in d.values() if isinstance(x, MatStruct) and "overlays" in x), None)
    if a is None:
        return None
    out = {"file": path, "name": str(a.get("name")),
           "rfType": str(a.params.get("rfType")) if isinstance(a.get("params"), MatStruct)
           else None}
    for ov in as_list(a.overlays):
        if ov.get("name") in ("r2", "polarAngle", "eccentricity"):
            data = as_list(ov.get("data"))
            if len(data) >= scan.scan and data[scan.scan - 1] is not None:
                arr = np.asarray(data[scan.scan - 1], dtype=float)
                if arr.shape == tuple(scan.dims):
                    out[str(ov.name)] = arr
    return out if "r2" in out and "polarAngle" in out else None


def prfnext_check(prfnext, coords):
    """Per hemisphere: V1 voxels with a finite pRFNext r2, those above PRFNEXT_R2, and the share
    of those in the contralateral visual field."""
    import numpy as np
    if prfnext is None:
        return None
    out = {"file": prfnext["file"], "rfType": prfnext["rfType"], "r2Threshold": PRFNEXT_R2}
    for hemi in HEMIS:
        c = coords[hemi].astype(int) - 1
        r2 = prfnext["r2"][c[0], c[1], c[2]]
        pa = prfnext["polarAngle"][c[0], c[1], c[2]]
        good = np.isfinite(r2) & np.isfinite(pa) & (r2 > PRFNEXT_R2)
        contra = (np.cos(pa[good]) > 0) if hemi == "lh" else (np.cos(pa[good]) < 0)
        out[hemi] = {"voxels": int(c.shape[1]), "finite": int(np.isfinite(r2).sum()),
                     "aboveThreshold": int(good.sum()),
                     "contralateral": int(contra.sum()),
                     "contralateralShare": float(contra.mean()) if good.any() else float("nan"),
                     "field": CONTRA[hemi]}
    return out


# ----------------------------------------------------------------------------------------------
# the selection
# ----------------------------------------------------------------------------------------------
def prefit_correlations(model_response, ts, block=SELECT_BLOCK):
    """Per voxel (rows of ``ts``) the joint library prefit's best response (K x n x T: grid
    points x HRFs) as a correlation with its series: best_prefit_pair's products (float32), the
    largest over the grid and the HRFs (NaN responses left out), rescaled from pRFFit's
    normalisation (the un-centred series' norm) to a correlation (module docstring)."""
    import numpy as np
    mr = np.asarray(model_response)
    R = mr.reshape(-1, mr.shape[-1])
    bad = np.any(np.isnan(R), axis=1)
    if bad.any():
        R = R[~bad]
    R = np.ascontiguousarray(R, dtype=np.float32)
    X = np.asarray(ts, dtype=float)
    centred = X - X.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(X ** 2, axis=1))
    norm_c = np.sqrt(np.sum(centred ** 2, axis=1))
    best = np.full(X.shape[0], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        for b0 in range(0, X.shape[0], block):
            tsn = (centred[b0:b0 + block] / norm[b0:b0 + block, None]).astype(np.float32)
            best[b0:b0 + block] = np.max(R @ tsn.T, axis=0)
        return best * norm / norm_c


def _quantiles(values, qs=(10, 25, 50, 75, 90)):
    import numpy as np
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    return {str(q): (float(np.percentile(v, q)) if v.size else float("nan")) for q in qs}


def spearman(a, b):
    """Spearman's rank correlation of two equally long lists (pairs with a NaN left out; ties
    ranked by their mean rank)."""
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")

    def rank(x):
        order = np.argsort(x, kind="stable")
        r = np.empty(x.size)
        r[order] = np.arange(x.size, dtype=float)
        _u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=r)
        return sums[inv] / cnt[inv]
    ra, rb = rank(a[ok]), rank(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1])


def select(v1, prefit_r, prfnext, args, dims):
    """The eligible voxels (prefit r2 >= --min-r2) and the sample of --n per hemisphere
    (module docstring): (sample list of voxel dicts, selection report)."""
    import numpy as np
    report = {"criterion": "the circular Gaussian's prefit r2 (rfType 'gaussian', hrfType "
                           "'%s', %s prefit: the best (grid point, HRF) response's squared "
                           "correlation with the series)"
                           % (LIBRARY, "quick" if args.quick_prefit else "full"),
              "threshold": args.min_r2, "n": args.n, "seed": args.seed}
    sample = []
    for h_i, hemi in enumerate(HEMIS):
        c = v1["coords"][hemi]
        r = prefit_r[hemi]
        r2 = r ** 2
        lin = linear_index(dims, c)
        ok = np.isfinite(r2) & (r2 >= args.min_r2)
        elig = np.flatnonzero(ok)
        rng = np.random.default_rng([int(args.seed), h_i])
        take = np.sort(rng.permutation(elig)[:args.n]) if elig.size else elig
        pn = None
        if prfnext is not None:
            cc = c.astype(int) - 1
            pn = prfnext["r2"][cc[0], cc[1], cc[2]]
        rep = {"voxels": int(c.shape[1]), "prefitR2Quantiles": _quantiles(r2),
               "atLeast": {"%g" % t: int(np.sum(np.isfinite(r2) & (r2 >= t)))
                           for t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)},
               "eligible": int(elig.size), "sampled": int(take.size)}
        if pn is not None:
            rep["prfnextR2Quantiles"] = _quantiles(pn)
            rep["spearmanPrefitPrfnext"] = spearman(r2, pn)
            rep["sampledPrfnextR2Quantiles"] = _quantiles(pn[take])
        rep["sampledPrefitR2Quantiles"] = _quantiles(r2[take])
        report[hemi] = rep
        for k in take:
            sample.append({"hemi": hemi, "x": int(c[0, k]), "y": int(c[1, k]),
                           "z": int(c[2, k]), "linear": int(lin[k]),
                           "prefitR2": float(r2[k]),
                           "prfnextR2": None if pn is None or not math.isfinite(pn[k])
                           else float(pn[k]), "_row": (hemi, int(k))})
    report["sample"] = [[s["hemi"], s["x"], s["y"], s["z"]] for s in sample]
    return sample, report


# ----------------------------------------------------------------------------------------------
# the fits
# ----------------------------------------------------------------------------------------------
def fit_type_params(model, algorithm, quick):
    return dict(FIT_PARAMS, rfType=RF_TYPE[model], algorithm=algorithm,
                quickPrefit=1 if quick else 0)


def start_params_info(scan, op, ftp, model):
    """For a fit with its own start values (:data:`START`): the model's paramsInfo
    (fit.prepare_fit_constraints: setParams, the constraints rounded as setFitParams rounds them)
    with those start values -- given to pRF's first call (its prefit is computed with them) and to
    every voxel's call; None for the others."""
    import numpy as np
    from mrpytools.analysis.prf import fit as F
    if model not in START:
        return None
    info = F.prepare_fit_constraints(None, scan.scan, ftp, op, disp=_quiet)
    names = [str(n) for n in info.paramNames]
    init = np.asarray(info.initParams, dtype=float).ravel().copy()
    for name, value in START[model].items():
        init[names.index(name)] = float(value)
    info.initParams = init.reshape(1, -1)
    return info


def first_call(scan, op, ftp, warn, params_info=None):
    """pRF's first pRFFit call (returnPrefit: the model's prefit, paramsInfo, the concatInfo the
    voxels' calls get); ``params_info``: :func:`start_params_info`'s."""
    from mrpytools.analysis.prf import fit as F
    kw = {} if params_info is None else {"paramsInfo": params_info}
    first = F.pRFFit(None, scan.scan, [], [], [], stim=op, concatInfo=scan.concat_info,
                     concatInfoIsOwn=True, fitTypeParams=ftp, returnPrefit=True,
                     framePeriod=scan.frame_period, junkFrames=scan.junk, disp=_quiet, warn=warn,
                     **kw)
    if first is None:
        raise SystemExit("(%s) pRFFit's first call returned nothing" % TOOL)
    return first


def fit_voxels(scan, first, op, ftp, voxels, series, workers, warn):
    """pRFFit on each voxel (rows of ``series``) through the pRF worker pool (analysis/prf/pool.py
    FitPool): per voxel None or the worker's result (a pool.VoxelFit: r2, polar_angle,
    eccentricity, std, params, r, hrf_index)."""
    import numpy as np
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf.pool import FitPool, FitStatic
    n = len(voxels)
    static = FitStatic(stim=op, concat_info=first.concatInfo, prefit=first.prefit,
                       params_info=first.paramsInfo, fit_type_params=ftp,
                       frame_period=scan.frame_period, junk_frames=scan.junk, scan=scan.scan,
                       group_name=scan.group, n=n, matlab=False, model=None,
                       literal_power=False, double=bool(F.fit_in_double(ftp)),
                       lean=bool(F.LEAN_OBJECTIVE))
    tasks = [(np.array([i]), np.array([float(v["x"])]), np.array([float(v["y"])]),
              np.array([float(v["z"])]), np.asarray(series[i], float).reshape(1, -1))
             for i, v in enumerate(voxels)]
    out = [None] * n
    if not tasks:
        return out
    with FitPool(static, min(workers, len(tasks)), len(tasks), blas_threads=1) as pool:
        results = pool.run(tasks, cancelled=lambda: False)
    for task, (res, msgs) in zip(tasks, results):
        for kind, m in msgs:
            if kind == "warn":
                warn(m)
        for i, one in zip(task[0], res):
            out[int(i)] = one
    return out


def ar1_runs(e, lengths):
    """Each run's lag-1 autocorrelation of ``e`` (each run's mean taken out) and the pooled one
    (sums over runs of the numerators and of the denominators)."""
    import numpy as np
    per, num, den, start = [], 0.0, 0.0, 0
    for n in lengths:
        x = np.asarray(e[start:start + n], float)
        start += n
        x = x - x.mean()
        a, b = float(np.sum(x[1:] * x[:-1])), float(np.sum(x * x))
        per.append(a / b if b > 0 else float("nan"))
        num, den = num + a, den + b
    return per, (num / den if den > 0 else float("nan"))


def ar_lookup(concat_info, lengths, grid=AR_GRID, reps=AR_REPS, seed=AR_SEED):
    """The pooled lag-1 autocorrelation (:func:`ar1_runs`' estimator) of AR(1) noise with each
    coefficient of ``grid`` (unit innovations, stationary), each run filtered as pRFFit filters
    the model (applyConcatFiltering): the mean over ``reps`` series per run. Returns the list."""
    import numpy as np
    from mrpytools.analysis.prf import models as M
    rng = np.random.default_rng(seed)
    out = []
    for a in grid:
        num = den = 0.0
        c = math.sqrt(1 - a * a)
        for i, n in enumerate(lengths, 1):
            e = rng.standard_normal((reps, n))
            z = np.empty_like(e)
            z[:, 0] = e[:, 0]
            for t in range(1, n):
                z[:, t] = a * z[:, t - 1] + c * e[:, t]
            f = np.asarray(M.apply_concat_filtering(z, concat_info, i), float)
            f = f - f.mean(axis=1, keepdims=True)
            num += float(np.sum(f[:, 1:] * f[:, :-1]))
            den += float(np.sum(f * f))
        out.append(num / den)
    return out


def ar_before_filtering(measured, lookup):
    """The AR(1) coefficient whose filtered noise has the pooled lag-1 autocorrelation
    ``measured`` (linear interpolation in the lookup; clipped to its grid, which is said:
    (value, clipped))."""
    import numpy as np
    g = np.asarray(lookup["grid"], float)
    f = np.asarray(lookup["filtered"], float)
    if not math.isfinite(measured):
        return float("nan"), False
    order = np.argsort(f)
    clipped = bool(measured < f[order][0] or measured > f[order][-1])
    return float(np.interp(measured, f[order], g[order])), clipped


def noise_of(scan, first, op, ftp, voxel, params, hrf_index, series, lengths, lookup):
    """The residual's properties for one fit (module docstring)."""
    import numpy as np
    from mrpytools.analysis.prf import fit as F
    kw = {} if hrf_index is None else {"hrfIndex": float(hrf_index)}
    g = F.pRFFit(None, scan.scan, float(voxel["x"]), float(voxel["y"]), float(voxel["z"]),
                 stim=op, concatInfo=first.concatInfo, fitTypeParams=ftp,
                 params=np.asarray(params, float).reshape(1, -1), getModelResponse=1,
                 tSeries=np.asarray(series, float), framePeriod=scan.frame_period,
                 junkFrames=scan.junk, paramsInfo=first.paramsInfo,
                 double=bool(F.fit_in_double(ftp)), lean=False, disp=_quiet, warn=_quiet, **kw)
    model = np.ravel(np.asarray(g.modelResponse, float))
    data = np.ravel(np.asarray(g.tSeries, float))
    e = data - model
    mean = float(data.mean())
    pieces, start = [], 0
    for n in lengths:
        x = e[start:start + n]
        pieces.append(x - x.mean())
        start += n
    ed = np.concatenate(pieces)
    with np.errstate(invalid="ignore", divide="ignore"):
        res_sd = float(np.sqrt(np.mean(ed ** 2)))
        sig_sd = float(model.std())
        per, pooled = ar1_runs(e, lengths)
        ar_pre, clipped = ar_before_filtering(pooled, lookup)
        eo = e - e.mean()
        r2 = float(1 - np.sum(eo ** 2) / np.sum((data - mean) ** 2))
        return {"residualSD": 100 * res_sd / mean, "signalSD": 100 * sig_sd / mean,
                "noiseRatio": res_sd / sig_sd if sig_sd > 0 else float("nan"),
                "ar1": pooled, "ar1Runs": per, "ar1BeforeFiltering": ar_pre,
                "ar1Clipped": clipped, "r2Residual": r2}


def fit_record(one, noise, names=None):
    """A voxel's fit of one model (the worker's result, a pool.VoxelFit, and :func:`noise_of`'s
    dict) with the quantities :func:`add_derived` derives from its parameters."""
    import numpy as np
    params = [float(p) for p in np.ravel(one.params)]
    rec = {"params": params, "r2": float(one.r2),
           "r": [float(v) for v in np.ravel(one.r)],
           "hrfIndex": int(round(float(one.hrf_index))) if one.hrf_index is not None
           and math.isfinite(one.hrf_index) else None,
           "eccentricity": float(math.hypot(params[0], params[1])),
           "polarAngle": float(math.atan2(params[1], params[0]))}
    add_derived(rec, names)
    if noise is not None:
        rec.update(noise)
        rec["r2Check"] = noise["r2Residual"] - rec["r2"]
        del rec["r2Residual"]
    return rec


#: the derived quantities (:func:`add_derived`) and their labels in the summary
DERIVED = (("effectiveSize", "rfWidth/sqrt(css) (deg)"),
           ("normWeight", "gs/dc (normalisation wt)"), ("actRatio", "ac/gc (activation ratio)"))


def _ratio(a, b):
    if b == 0:
        return float("inf") if a > 0 else float("nan")
    return a / b


def add_derived(rec, names):
    """What a fit's parameters mean where they are not identified one by one (in place; also
    for the records of a merged run, which may predate them):
      CSS: ``effectiveSize`` = rfWidth / sqrt(css), Kay et al. 2013's pRF size (the SD of the
      response to a point) -- the fits trade width against exponent along it;
      divNorm: ``normWeight`` = gs/dc and ``actRatio`` = ac/gc, the only combinations of its
      gains and constants the time course depends on: (gc*p + ac)/(gs*q + dc) - ac/dc =
      (gc/dc) * ((p + ac/gc)/((gs/dc)*q + 1) - ac/gc), and scaleAndOffset's amplitude absorbs
      gc/dc -- scaling gc, gs, ac and dc together changes nothing, nor does scaling gc and ac
      together (the fits run away along these directions)."""
    if rec is None or names is None:
        return rec
    p = rec["params"]
    if "css" in names and "rfWidth" in names:
        css = p[names.index("css")]
        rec["effectiveSize"] = p[names.index("rfWidth")] / math.sqrt(css) if css > 0 \
            else float("nan")
    if all(n in names for n in ("centerAmplitude", "surroundAmplitude", "actConst",
                                "divConst")):
        gc, gs, ac, dc = (p[names.index(n)] for n in ("centerAmplitude", "surroundAmplitude",
                                                      "actConst", "divConst"))
        rec["normWeight"] = _ratio(gs, dc)
        rec["actRatio"] = _ratio(ac, gc)
    return rec


# ----------------------------------------------------------------------------------------------
# the summary
# ----------------------------------------------------------------------------------------------
def dist(values):
    import numpy as np
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if not v.size:
        return {"n": 0, "median": float("nan"), "q25": float("nan"), "q75": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {"n": int(v.size), "median": float(np.median(v)),
            "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
            "min": float(v.min()), "max": float(v.max())}


def summarize(voxels, param_names, params_info, models):
    """The summary of the voxels' fits (module docstring)."""
    import numpy as np
    out = {"models": {}, "pairs": [], "boundTolerance": BOUND_TOL, "runaway": RUNAWAY}
    for m in models:
        recs = [(v, v["fits"][m]) for v in voxels if m in v.get("fits", {})]
        ok = [(v, f) for v, f in recs if f is not None and all(math.isfinite(p) for p in
                                                                f["params"])]
        names = list(param_names.get(m, []))
        s = {"n": len(recs), "nFit": len(ok), "params": {}}
        for k, name in enumerate(names):
            s["params"][name] = dist(f["params"][k] for _v, f in ok)
        for key in ("eccentricity", "r2", "residualSD", "signalSD", "noiseRatio", "ar1",
                    "ar1BeforeFiltering", "r2Check") + tuple(k for k, _l in DERIVED):
            if key in dict(DERIVED) and not any(key in f for _v, f in ok):
                continue
            s[key] = dist(f.get(key) for _v, f in ok)
        s["rawSD"] = dist(v.get("rawSD") for v, _f in ok)
        idx = [f["hrfIndex"] for _v, f in ok if f.get("hrfIndex") is not None]
        s["hrfIndex"] = dist(idx)
        s["hrfIndexCounts"] = [int(sum(1 for i in idx if i == k)) for k in range(1, 21)]
        s["ar1Clipped"] = int(sum(1 for _v, f in ok if f.get("ar1Clipped")))
        s["contralateral"] = {}
        for hemi in HEMIS:
            xs = [f["params"][0] for v, f in ok if v["hemi"] == hemi]
            c = sum(1 for x in xs if (x > 0 if hemi == "lh" else x < 0))
            s["contralateral"][hemi] = {"n": len(xs), "contralateral": c,
                                        "share": c / len(xs) if xs else float("nan")}
        info = params_info.get(m)
        if info is not None:
            lo = np.asarray(info["minParams"], float)
            hi = np.asarray(info["maxParams"], float)
            init = np.asarray(info["initParams"], float)
            tol = BOUND_TOL * np.maximum(1.0, np.abs(init))
            far = RUNAWAY * np.maximum(1.0, np.abs(init))
            bounds = {}
            for k, name in enumerate(names):
                p = np.array([f["params"][k] for _v, f in ok], float)
                rec = {"lower": float(lo[k]), "upper": float(hi[k]),
                       "atLower": int(np.sum(np.isfinite(lo[k]) & (p <= lo[k] + tol[k]))),
                       "atUpper": int(np.sum(np.isfinite(hi[k]) & (p >= hi[k] - tol[k])))}
                if not np.isfinite(hi[k]):
                    rec["runaway"] = int(np.sum(p >= far[k]))
                if not np.isfinite(lo[k]):
                    rec["runawayDown"] = int(np.sum(p <= -far[k]))
                bounds[name] = rec
            s["bounds"] = bounds
            s["anyAtBound"] = int(sum(
                1 for _v, f in ok if any(
                    (np.isfinite(lo[k]) and f["params"][k] <= lo[k] + tol[k])
                    or (np.isfinite(hi[k]) and f["params"][k] >= hi[k] - tol[k])
                    or (not np.isfinite(hi[k]) and f["params"][k] >= far[k])
                    for k in range(len(names)))))
        if m == "gaussian-css" and "css" in names:
            k = names.index("css")
            e = [f["params"][k] for _v, f in ok]
            s["compressive"] = {"n": len(e), "below1": int(sum(1 for x in e if x < 1)),
                                "share": (sum(1 for x in e if x < 1) / len(e)) if e
                                else float("nan")}
        out["models"][m] = s
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            d = [v["fits"][b]["r2"] - v["fits"][a]["r2"] for v in voxels
                 if v.get("fits", {}).get(a) is not None and v["fits"].get(b) is not None
                 and math.isfinite(v["fits"][a]["r2"]) and math.isfinite(v["fits"][b]["r2"])]
            higher = sum(1 for x in d if x > R2_TIE)
            lower = sum(1 for x in d if x < -R2_TIE)
            pair = {"a": a, "b": b, "n": len(d), "bHigher": higher, "aHigher": lower,
                    "ties": len(d) - higher - lower, "difference": dist(d)}
            if (a, b) in NESTS:
                # (b nests a: b's best r2 is at least a's -- b's fits below it by more than
                # NESTED_TOL ended in local optima)
                pair["bNestsA"] = True
                pair["bBelowNested"] = int(sum(1 for x in d if x < -NESTED_TOL))
                pair["nestedTolerance"] = NESTED_TOL
            out["pairs"].append(pair)
    return out


def _f(v, fmt="%.3g"):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else fmt % v


def _row(name, d, fmt="%.3g"):
    return "    %-26s %9s  [%9s %9s]  (%9s .. %9s)  n=%i" % (
        name, _f(d["median"], fmt), _f(d["q25"], fmt), _f(d["q75"], fmt), _f(d["min"], fmt),
        _f(d["max"], fmt), d["n"])


def print_summary(summary, settings, out=print):
    out("\nSummary of the fits (%s, hrfType '%s', %s prefit) -- in-sample descriptions, not a "
        "model comparison" % (settings["algorithm"], settings["hrfType"],
                              "quick" if settings["quickPrefit"] else "full"))
    out("    %-26s %9s  [%9s %9s]  (%9s .. %9s)" % ("", "median", "25%", "75%", "min", "max"))
    for m, s in summary["models"].items():
        out("\n  %s: %i voxels, %i fitted" % (m, s["n"], s["nFit"]))
        for name, d in s["params"].items():
            out(_row(name, d))
        out(_row("eccentricity (deg)", s["eccentricity"]))
        for key, label in DERIVED:
            if key in s:
                out(_row(label, s[key]))
        out(_row("hrfIndex", s["hrfIndex"], "%.0f"))
        out("    %-26s %s" % ("hrfIndex counts 1..20", " ".join(str(c) for c in
                                                             s["hrfIndexCounts"])))
        out(_row("r2", s["r2"]))
        out(_row("series SD (%)", s["rawSD"]))
        out(_row("model SD (%)", s["signalSD"]))
        out(_row("residual SD (%)", s["residualSD"]))
        out(_row("noise SD / model SD", s["noiseRatio"]))
        out(_row("AR(1) residual (pooled)", s["ar1"]))
        out(_row("AR(1) before filtering", s["ar1BeforeFiltering"]))
        out(_row("r2 check (residual - fit)", s["r2Check"], "%.1e"))
        if s.get("ar1Clipped"):
            out("    (%i AR(1) coefficients outside the lookup's range: clipped)"
                % s["ar1Clipped"])
        c = s["contralateral"]
        out("    contralateral centres: lh %s of %s, rh %s of %s" % (
            c["lh"]["contralateral"], c["lh"]["n"], c["rh"]["contralateral"], c["rh"]["n"]))
        if "compressive" in s:
            cc = s["compressive"]
            out("    CSS exponent < 1 (compressive): %i of %i (%s%%)" % (
                cc["below1"], cc["n"], _f(100 * cc["share"], "%.0f")))
        if "bounds" in s:
            parts = []
            for name, b in s["bounds"].items():
                bits = []
                if b["atLower"]:
                    bits.append("%i at %g" % (b["atLower"], b["lower"]))
                if b["atUpper"]:
                    bits.append("%i at %g" % (b["atUpper"], b["upper"]))
                if b.get("runaway"):
                    bits.append("%i run away up" % b["runaway"])
                if b.get("runawayDown"):
                    bits.append("%i run away down" % b["runawayDown"])
                if bits:
                    parts.append("%s: %s" % (name, ", ".join(bits)))
            out("    at a bound (or run away): %s; voxels with any: %i" % (
                "; ".join(parts) if parts else "none", s.get("anyAtBound", 0)))
    if summary["pairs"]:
        out("\n  In-sample r2, per voxel (NOT a model comparison: the more flexible model fits "
            "noise too):")
        for p in summary["pairs"]:
            d = p["difference"]
            out("    %-12s vs %-12s n=%3i: %-12s higher in %3i, %-12s in %3i, ties %i; r2(%s) - "
                "r2(%s) median %s [%s %s]" % (
                    p["b"], p["a"], p["n"], p["b"], p["bHigher"], p["a"], p["aHigher"],
                    p["ties"], p["b"], p["a"], _f(d["median"], "%+.4f"),
                    _f(d["q25"], "%+.4f"), _f(d["q75"], "%+.4f")))
            if p.get("bNestsA"):
                out("      (%s nests %s: in %i of %i voxels its fit ended more than %g below "
                    "the nested model's r2 -- local optima)" % (
                        p["b"], p["a"], p["bBelowNested"], p["n"], p["nestedTolerance"]))


def print_v1(v1_report, checks, out=print):
    r = v1_report
    out("\nV1 in the scan (%s; MATLAB's FreeSurfer offset corrected, the port's default):"
        % r["method"])
    for hemi in HEMIS:
        h = r[hemi]
        out("  %s: %i label vertices -> %i anatomy voxels (%g mm) -> %i scan voxels straight, "
            "%i partial volume; %i used" % (hemi, h["labelVertices"], h["anatomyVoxels"],
                                            h["anatomyVoxelSize"][0], h["scanVoxelsStraight"],
                                            h["scanVoxelsPartialVolume"], h["scanVoxels"]))
    out("  in both hemispheres' sets (dropped): %i" % r["inBothHemispheres"])
    b = checks.get("base")
    if b is not None:
        out("  surfRelax anatomy's sform - scan's vol2mag: max |difference| %s"
            % _f(b["anatomySformMinusScanVol2mag"], "%.3g"))
        for rec in b["bases"]:
            if "error" in rec:
                out("  session base %s: unreadable (%s)" % (rec["file"], rec["error"]))
                continue
            out("  session base %s (%s): innerCoords / outerCoords - the port's import with "
                "MATLAB's offset: max |difference| %s / %s; its sform - the anatomy's %s, - the "
                "scan's vol2mag %s" % (
                    rec["name"], rec["hemi"], rec.get("innerCoordsMaxDiff"),
                    rec.get("outerCoordsMaxDiff"), _f(rec.get("sformMinusAnatomySform")),
                    _f(rec.get("sformMinusScanVol2mag"))))
        if not b["bases"]:
            out("  (the session has no surface base to compare with)")
    a = checks.get("anatomy")
    if a is not None:
        for hemi in HEMIS:
            h = a[hemi]
            out("  %s V1 on its hemisphere's GM surface: centroid at %.0f%% of the posterior(0)-"
                "anterior(100) extent, %.0f%% of the medial(0)-lateral(100) one; its posterior "
                "end %.1f mm from the hemisphere's; centroid (world, mm) %s" % (
                    hemi, h["posteriorAnteriorPercent"], h["medialLateralPercent"],
                    h["posteriorEndMm"], ", ".join("%.1f" % v for v in h["v1Centroid"])))
        out("  lh V1 left of rh V1 (world x): %s" % a["lhLeftOfRh"])
    p = checks.get("prfnext")
    if p is not None:
        for hemi in HEMIS:
            h = p[hemi]
            out("  pRFNext (%s): %s V1 voxels with r2 > %g: %i of %i finite; in the %s visual "
                "field %i (%s%%)" % (p["rfType"], hemi, p["r2Threshold"], h["aboveThreshold"],
                                     h["finite"], h["field"], h["contralateral"],
                                     _f(100 * h["contralateralShare"], "%.0f")))


def print_selection(sel, out=print):
    out("\nSelection: %s >= %g; %i per hemisphere at random (seed %i)"
        % (sel["criterion"], sel["threshold"], sel["n"], sel["seed"]))
    for hemi in HEMIS:
        h = sel[hemi]
        q = h["prefitR2Quantiles"]
        out("  %s: %i voxels; prefit r2 quantiles 10/25/50/75/90%%: %s; >= 0.05/0.1/0.2/0.3/0.4/"
            "0.5: %s; eligible %i, sampled %i" % (
                hemi, h["voxels"], " ".join(_f(q[k], "%.3f") for k in ("10", "25", "50", "75",
                                                                      "90")),
                "/".join(str(h["atLeast"][k]) for k in ("0.05", "0.1", "0.2", "0.3", "0.4",
                                                         "0.5")),
                h["eligible"], h["sampled"]))
        if "spearmanPrefitPrfnext" in h:
            qp = h["prfnextR2Quantiles"]
            out("      pRFNext r2 quantiles: %s; Spearman with the prefit r2 %.2f; the sample's "
                "prefit r2 median %s, pRFNext r2 median %s" % (
                    " ".join(_f(qp[k], "%.3f") for k in ("10", "25", "50", "75", "90")),
                    h["spearmanPrefitPrfnext"], _f(h["sampledPrefitR2Quantiles"]["50"], "%.3f"),
                    _f(h["sampledPrfnextR2Quantiles"]["50"], "%.3f")))


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def _check(args):
    if not args.session:
        raise SystemExit("--session: the session folder (or set %s, or give it in "
                         "tests/local_data_paths.json)" % SESSION_ENV)
    if not args.subject:
        raise SystemExit("--subject: the FreeSurfer subject's folder (or set %s, or give it in "
                         "tests/local_data_paths.json)" % SUBJECT_ENV)
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in args.models if m not in MODELS]
    if bad or not args.models or len(set(args.models)) != len(args.models):
        raise SystemExit("--models: some of %s (each once), not %s" % (",".join(MODELS),
                                                                      ",".join(args.models)))
    args.models = [m for m in MODELS if m in args.models]
    if args.algorithm not in ALGORITHMS:
        raise SystemExit("--algorithm: one of %s" % ", ".join(ALGORITHMS))
    if args.n < 1:
        raise SystemExit("--n >= 1")
    if args.start < 0 or (args.count is not None and args.count < 0):
        raise SystemExit("--start >= 0, --count >= 0")
    if args.workers is not None and args.workers < 1:
        raise SystemExit("--workers >= 1")
    if not 0 <= args.min_r2 < 1:
        raise SystemExit("--min-r2: in [0, 1)")


def _settings(args, scan, subject):
    return {"session": scan.session, "subject": subject, "label": args.label,
            "group": scan.group, "scan": scan.scan, "partialVolume": bool(args.partial_volume),
            "quickPrefit": bool(args.quick_prefit), "algorithm": args.algorithm,
            "hrfType": LIBRARY, "minR2": args.min_r2, "n": args.n, "seed": args.seed,
            "prfnext": args.prfnext,
            "fitTypeParams": {k: v for k, v in FIT_PARAMS.items()
                              if k not in ("rfType", "algorithm", "quickPrefit")}}


def _default_out():
    import socket
    return ER._default_out(TOOL, socket.gethostname())


def run(args) -> int:
    import numpy as np
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import models as M
    t_start = time.time()
    info = ER.machine_info()
    workers = args.workers or ER._usable_cpus()
    subject = os.path.abspath(os.path.expanduser(args.subject))
    session = os.path.abspath(os.path.expanduser(args.session))
    if not os.path.isdir(subject):
        raise SystemExit("(%s) no FreeSurfer subject %s" % (TOOL, subject))
    roots = [session, subject]
    before = snapshot(roots)
    warnings = {}
    timings = {}

    def warn(msg):
        warnings[msg] = warnings.get(msg, 0) + 1

    t0 = time.time()
    scan = Scan(session, args.group, args.scan, fit_type_params("gaussian", args.algorithm,
                                                                 args.quick_prefit))
    lengths = [int(b - a + 1) for a, b in np.asarray(scan.concat_info.runTransition,
                                                     float).reshape(-1, 2)]
    print("pRF (v2) V1 truths on %s (%s): %s %s:%i -- %i frames in %i run(s), TR %g s; "
          "scan %s, %s mm" % (info["host"], info.get("cpus", "%s CPUs" % info["cpu_count"]),
                              scan.session, scan.group, scan.scan, scan.desc["frames"],
                              scan.desc["runs"], scan.frame_period,
                              "x".join(str(d) for d in scan.dims),
                              "x".join("%.3g" % d for d in scan.voxel_size)), flush=True)
    v1 = map_v1(subject, args.label, scan, args.partial_volume)
    checks = {"base": base_check(scan, v1["names"]), "anatomy": anatomy_check(v1, scan)}
    prfnext_path = None
    if args.prfnext != "none":
        prfnext_path = args.prfnext or os.path.join(scan.session, scan.group, PRFNEXT)
    prfnext = load_prfnext(prfnext_path, scan) if prfnext_path else None
    checks["prfnext"] = prfnext_check(prfnext, v1["coords"])
    timings["session, V1 and checks"] = time.time() - t0
    print_v1(v1["report"], checks)

    # the selection: the circular Gaussian's joint library prefit
    t0 = time.time()
    ftps = {m: fit_type_params(m, args.algorithm, args.quick_prefit) for m in MODELS}
    from mrpytools.analysis.prf import fit as F
    double = bool(F.fit_in_double(ftps["gaussian"]))
    op = M.prepare_stim(scan.stim, double=double)
    gauss = first_call(scan, op, ftps["gaussian"], warn)
    series = {}
    prefit_r = {}
    for hemi in HEMIS:
        c = v1["coords"][hemi]
        series[hemi] = D.read_voxels(scan.tseries, c[0], c[1], c[2]) if c.shape[1] \
            else np.zeros((0, scan.desc["frames"]))
        prefit_r[hemi] = prefit_correlations(gauss.prefit.modelResponse, series[hemi])
    sample, selection = select(v1, prefit_r, prfnext, args, scan.dims)
    timings["selection"] = time.time() - t0
    print_selection(selection)
    lookup = {"grid": list(AR_GRID), "reps": AR_REPS, "seed": AR_SEED,
              "runLengths": lengths}

    start = args.start
    stop = len(sample) if args.count is None else min(len(sample), start + args.count)
    piece = sample[start:stop] if not args.select_only else []
    voxels = []
    for k, s in enumerate(piece):
        hemi, row = s["_row"]
        ts = series[hemi][row]
        rec = {kk: vv for kk, vv in s.items() if kk != "_row"}
        rec["index"] = start + k
        segs, st = [], 0
        for n in lengths:
            segs.append(ts[st:st + n] - ts[st:st + n].mean())
            st += n
        rec["rawSD"] = float(100 * np.sqrt(np.mean(np.concatenate(segs) ** 2)) / ts.mean())
        rec["fits"] = {}
        rec["_ts"] = ts
        voxels.append(rec)
    param_names, params_info = {}, {}
    if voxels:
        t0 = time.time()
        lookup["filtered"] = ar_lookup(scan.concat_info, lengths)
        timings["AR lookup"] = time.time() - t0
        print("\nFitting %i voxels (sample %i-%i of %i) with %s; %s, %s prefit, %i worker(s)"
              % (len(voxels), start, stop - 1, len(sample), ", ".join(args.models),
                 args.algorithm, "quick" if args.quick_prefit else "full", workers), flush=True)
    for m in args.models:
        if not voxels:
            break
        t0 = time.time()
        # (the gaussian's first call is the selection's; the others' prefits are made here and
        # let go after their model's fits)
        first = gauss if m == "gaussian" else first_call(
            scan, op, ftps[m], warn, start_params_info(scan, op, ftps[m], m))
        t_first = time.time() - t0
        param_names[m] = [str(x) for x in first.paramsInfo.paramNames]
        params_info[m] = {k: [float(x) for x in np.ravel(first.paramsInfo[k])]
                          for k in ("minParams", "maxParams", "initParams")}
        t0 = time.time()
        res = fit_voxels(scan, first, op, ftps[m], voxels, [v["_ts"] for v in voxels],
                         workers, warn)
        t_fit = time.time() - t0
        t0 = time.time()
        for v, one in zip(voxels, res):
            if one is None or not all(math.isfinite(p) for p in np.ravel(one.params)):
                v["fits"][m] = None
                continue
            hrf = None if one.hrf_index is None else float(one.hrf_index)
            noise = noise_of(scan, first, op, ftps[m], v, one.params, hrf, v["_ts"], lengths,
                             lookup)
            v["fits"][m] = fit_record(one, noise, param_names[m])
        t_noise = time.time() - t0
        timings[m] = {"prefit": t_first, "fits": t_fit, "residuals": t_noise,
                      "voxels": len(voxels), "workers": min(workers, len(voxels)),
                      "msPerVoxelPerWorker": 1e3 * t_fit * min(workers, len(voxels))
                      / len(voxels)}
        print("  %-12s prefit %.1f s, %i fits %.1f s (%.0f ms per voxel per worker), residuals "
              "%.1f s" % (m, t_first, len(voxels), t_fit, timings[m]["msPerVoxelPerWorker"],
                          t_noise), flush=True)
        del first, res
    for v in voxels:
        v.pop("_ts", None)
    settings = _settings(args, scan, subject)
    summary = summarize(voxels, param_names, params_info, args.models) if voxels else None
    if summary is not None:
        print_summary(summary, settings)
    for msg, count in warnings.items():
        print("  (said %i times) %s" % (count, msg))
    after = snapshot(roots)
    changes = snapshot_changes(before, after)
    print("\nThe session and the FreeSurfer subject: %s" % (
        "unchanged (%i files and folders, sizes and modification times)" % len(after)
        if not changes else "CHANGED: " + "; ".join(changes[:20])))
    doc = {"tool": TOOL, "version": VERSION, "machine": info,
           "argv": sys.argv[1:] if args.argv is None else args.argv, "settings": settings,
           "piece": {"models": args.models, "start": start, "count": len(piece),
                     "workers": workers, "selectOnly": bool(args.select_only)},
           "stimulus": scan.desc, "v1": {"report": v1["report"], "checks": checks},
           "selection": selection, "paramNames": param_names, "paramsInfo": params_info,
           "arLookup": lookup, "voxels": voxels, "summary": summary, "timings": timings,
           "seconds": time.time() - t_start, "warnings": warnings,
           "dataUnchanged": not changes, "dataChanges": changes}
    ER._save(doc, args.out or _default_out())
    return 1 if changes else 0


def merge(args) -> int:
    """Join the JSONs of pieces of one run (the same settings and sample): their voxels' fits
    (a voxel's fit of a model in two pieces must be identical), one summary."""
    docs = []
    for p in args.merge:
        with open(os.path.expanduser(p)) as f:
            docs.append((p, json.load(f)))
    if not docs:
        raise SystemExit("--merge: no files")
    ref_path, ref = docs[0]
    by_key, order = {}, []
    param_names, params_info, pieces, timings, warnings = {}, {}, [], [], {}
    lookup = None
    for p, d in docs:
        if d.get("tool") != TOOL:
            raise SystemExit("%s: not a %s result" % (p, TOOL))
        for key in ("settings", "selection", "stimulus"):
            if d.get(key) != ref.get(key):
                raise SystemExit("%s: its %s differ from %s's" % (p, key, ref_path))
        if d["v1"]["report"] != ref["v1"]["report"]:
            raise SystemExit("%s: its V1 mapping differs from %s's" % (p, ref_path))
        if d.get("arLookup", {}).get("filtered") is not None:
            if lookup is not None and lookup["filtered"] != d["arLookup"]["filtered"]:
                raise SystemExit("%s: its AR lookup differs from an earlier piece's" % p)
            lookup = d["arLookup"]
        for m, names in d.get("paramNames", {}).items():
            if param_names.setdefault(m, names) != names:
                raise SystemExit("%s: the parameter names of %s differ" % (p, m))
        for m, inf in d.get("paramsInfo", {}).items():
            if params_info.setdefault(m, inf) != inf:
                raise SystemExit("%s: the constraints of %s differ" % (p, m))
        for v in d.get("voxels", []):
            key = (v["hemi"], v["x"], v["y"], v["z"])
            if key not in by_key:
                by_key[key] = dict(v, fits={})
                order.append(key)
            have = by_key[key]
            for m, f in v.get("fits", {}).items():
                if m in have["fits"] and have["fits"][m] != f:
                    raise SystemExit("%s: voxel %s's %s fit differs from an earlier piece's"
                                     % (p, key, m))
                have["fits"][m] = f
        for msg, c in d.get("warnings", {}).items():
            warnings[msg] = warnings.get(msg, 0) + c
        timings.append({"file": os.path.abspath(p), "timings": d.get("timings")})
        pieces.append({"file": os.path.abspath(p), "argv": d.get("argv"),
                       "piece": d.get("piece"), "seconds": d.get("seconds"),
                       "machine": d.get("machine"), "dataUnchanged": d.get("dataUnchanged")})
    sample = [tuple(s) for s in ref["selection"]["sample"]]
    rank = {s: i for i, s in enumerate(sample)}
    order.sort(key=lambda k: rank.get(k, len(rank)))
    voxels = [by_key[k] for k in order]
    for v in voxels:                    # (pieces written before a derived quantity existed)
        for m, f in v["fits"].items():
            add_derived(f, param_names.get(m))
    models = [m for m in MODELS if any(m in v["fits"] for v in voxels)]
    summary = summarize(voxels, param_names, params_info, models) if voxels else None
    missing = {m: sum(1 for s in sample if s not in by_key or m not in by_key[s]["fits"])
               for m in models}
    print("Merged %i pieces: %i of the sample's %i voxels; fits missing per model: %s" % (
        len(docs), len(voxels), len(sample), ", ".join("%s %i" % kv for kv in missing.items())
        or "-"))
    print_v1(ref["v1"]["report"], ref["v1"]["checks"])
    print_selection(ref["selection"])
    if summary is not None:
        print_summary(summary, ref["settings"])
    doc = {"tool": TOOL, "version": VERSION, "merged": pieces, "machine": ref.get("machine"),
           "argv": sys.argv[1:] if args.argv is None else args.argv,
           "settings": ref["settings"], "stimulus": ref["stimulus"], "v1": ref["v1"],
           "selection": ref["selection"], "paramNames": param_names, "paramsInfo": params_info,
           "arLookup": lookup or ref.get("arLookup"), "voxels": voxels, "summary": summary,
           "missing": missing, "timings": timings, "warnings": warnings,
           "dataUnchanged": all(p["dataUnchanged"] for p in pieces)}
    ER._save(doc, args.out or ER._default_out(TOOL + "_merged",
                                              (ref.get("machine") or {}).get("host", "host")))
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring (tools/prf_v1_truths.py).")
    ap.add_argument("--session", default=DEFAULT_SESSION,
                    help="the session folder (read only; default: the folder the environment "
                         "variable %s or tests/local_data_paths.json names, else required)"
                         % SESSION_ENV)
    ap.add_argument("--group", default="Concatenation", help="(default Concatenation)")
    ap.add_argument("--scan", type=int, default=1, help="(default 1)")
    ap.add_argument("--subject", default=DEFAULT_SUBJECT,
                    help="the FreeSurfer subject (its label and surfRelax folders; default: the "
                         "folder the environment variable %s or tests/local_data_paths.json "
                         "names, else required)" % SUBJECT_ENV)
    ap.add_argument("--label", default=DEFAULT_LABEL,
                    help="lh.<label>.label and rh.<label>.label (default %s)" % DEFAULT_LABEL)
    ap.add_argument("--partial-volume", action="store_true",
                    help="getROICoordinates' default (partial volume) instead of pRF's "
                         "straightXform")
    ap.add_argument("--prfnext", default=None,
                    help="a pRFNext analysis for the checks (default <session>/<group>/%s; "
                         "'none': no check)" % PRFNEXT)
    ap.add_argument("--models", default=",".join(MODELS),
                    help="some of %s (default all)" % ",".join(MODELS))
    ap.add_argument("--algorithm", default="levenberg-marquardt",
                    help="levenberg-marquardt (default), nelder-mead or nelder-mead-bnd")
    ap.add_argument("--quick-prefit", action="store_true",
                    help="pRFGUI's quickPrefit (default: the full prefit)")
    ap.add_argument("--min-r2", type=float, default=MIN_R2,
                    help="the selection's prefit r2 threshold (default %g)" % MIN_R2)
    ap.add_argument("--n", type=int, default=100, help="voxels per hemisphere (default 100)")
    ap.add_argument("--seed", type=int, default=1, help="(default 1)")
    ap.add_argument("--start", type=int, default=0,
                    help="the piece's first voxel in the sample (lh's, then rh's; default 0)")
    ap.add_argument("--count", type=int, default=None,
                    help="the piece's number of voxels (default: to the end of the sample)")
    ap.add_argument("--select-only", action="store_true",
                    help="the V1 mapping, its checks and the selection; no fits")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: every usable core)")
    ap.add_argument("--out", default=None,
                    help="the JSON file (default validation/out/%s_<host>_<time>.json)" % TOOL)
    ap.add_argument("--merge", nargs="+", default=None, metavar="JSON",
                    help="join the JSONs of pieces of one run (no fits)")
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
