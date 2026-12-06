"""GLM_v2's roisConfidenceInterval interrogator (Plugin/GLM_v2/interrogatorFunctions/
roisConfidenceInterval.m, Julien Besle 2010) and the figure it draws (mrUtilities/Plot/
plotConfidenceIntervals.m): "computes confidence interval of beta estimates in ROIs, plots them
against numbers of events" -- how the bootstrap confidence interval of each ROI's estimates
narrows as more events (or runs) enter the estimate.

The click does not matter. A dialog 'Bootstrap parameters' (analysis type GLM or Deconvolution,
analysis parameters from the current analysis or defined anew, bootstrap type, ROI averaging
before or after the fit, maxNCombinations, totalNRand, confidenceLevel, which ROIs), then the
analysis' own dialogs (GLM_v2's glmAnalysisGUI; for a deconvolution, eventRelatedGUI's display of
the erAnal's parameters). For each scan of the analysis: the ROIs' time series (loadScanRois; with
'beforeFittingGLM' each ROI's voxels averaged first), every event modelled by its own regressors
(the single-trial model: an HRF per event for a GLM, a deconvolution per event otherwise), fitted
(getGlmStatistics), the first nEventPerType single-event estimates of each event type kept;
then for k events, from 2 to nEventPerType in at most 10 steps, bootstrap confidence intervals of
the mean of k estimates over subsets of k events ("combinations"). The figure (one per scan,
selectGraphWin) is interactive: which of the four dimensions -- estimate types (conditions),
components (basis functions or TRs), numbers of events, ROIs -- are the figure's rows, its
columns, the x axis of each plot and the overlapping series, and the plot type (CI or estimate,
as bars or curves) are rows of a modeless dialog beside it (plotConfidenceIntervals' popups),
with the y range, the baseline and 'Save Data'.

**What MATLAB runs.** The current mrTools version of this interrogator was written for an older
GLM_v2 and errors on most paths (docs/differences.md, "GLM_v2 interrogators"):

* GLM: ``params.scanNum(1)`` (roisConfidenceInterval.m:103: ``params`` is undefined; the analysis'
  params are meant) and ``analysisParams.testParams.*`` (:99,129,184: convertOldGlmParams and
  glmAnalysisGUI keep contrasts, restrictions (F-tests) and tTestSide at the top level) error at
  once; then makeDesignMatrix's stimCell2Mat errors because the single events get onsets but
  their durations stay grouped by event type ("stimulus onsets and durations are not
  compatible"), and makeDesignMatrix is given scan 1's parameters for every scan (:226,244, its
  4th argument is the scan). All fixed here as the code's intent says (the single events get
  their own durations, and a scan's stimToEVmatrix, made for the event types, is left out of the
  single-event design).
* 'Residuals' bootstrapping (the dialog's default) calls ``[boot_d, dump, T, F] =
  getGlmStatistics(...)`` (:354) for the bootstrap T and F of an old getGlmStatistics; the current
  one returns ``[d, out]`` ("Too many output arguments") and no longer resamples residuals. Said
  right after the 'Bootstrap parameters' dialog -- a warning and the dialog again with
  'Single-trial Estimates' on top; scripts get NotImplementedError -- before the analysis'
  dialogs and before any data are read.
* Deconvolution with single-trial estimates runs -- until the figure's component labels
  (:467: ``mat2cell`` of ``sprintf('%2.d', times)`` cut in pieces of 12 characters, which fails
  for times that are not whole seconds, e.g. a 1.5 s TR): the labels are written per component.

**The statistics** (fixed by default, ``matlab=True`` reproduces MATLAB):

* MATLAB never uses the combinations it draws: every "combination" of k events is the first k
  events (:329 ``ehdr(1:runNumbers(iRun),...)``), so each k's interval is the bootstrap of one
  fixed subset, and its average over 'combinations' only repeats it: here each combination's
  events (the intent the comments state: ":376 we will estimate the extent of the CI per
  combination, and then get an average over combinations").
* MATLAB splits totalNRand among the combinations (:317 ``nBootstrap = round(totalNRand/
  nCombinations)``) and takes each combination's percentile interval from its own few resamples:
  with the defaults (totalNRand 1000, at most 1000 combinations) and 20 or more events per type,
  one resample per combination -- every interval has zero width; with 4 resamples, the range of
  4 values (a ~60% interval, not 95%). Here the resamples of all combinations are pooled as
  deviations from their combination's mean, and the interval is the pooled deviations'
  percentiles (lower ``round(alpha/2*N)``-th and upper ``round((1-alpha/2)*N)``-th of N =
  nCombinations*nBootstrap): the same budget, and exactly MATLAB's interval when there is one
  combination.
* MATLAB samples the GLM's HRF from time 0 (:187, sampleDelay 0); glmAnalysis, whose parameters
  'From current Analysis' are, samples it from the scan's acquisitionDelay (default tr/2, which
  makeDesignMatrix assumes too): here the acquisitionDelay.
* The single-event design of a concatenation is detrended like the data (makeDesignMatrix /
  makescm with ``fix_detrend``: docs/differences.md "The model detrended like the data"), as the
  analyses' designs are -- MATLAB's undetrended design with ``matlab=True`` or when the
  analysis' params record MATLAB's statistics (``mrpytoolsStatistics`` 'matlab').

Not ported: the statistical-threshold lines of plotConfidenceIntervals (only the 'Residuals' path,
which MATLAB cannot run, makes thresholds). The random numbers are numpy's (``seed``): MATLAB's
resamples cannot be reproduced (validation/glmv2plots_check.m compares the deterministic part:
the actual values with ``matlab=True``, the numbers of combinations and resamples, the axes).
MATLAB puts the view on the analysis' group (:136) before reading the data: here prepare reads
that group without switching (core/jobs.py: a cancelled or failed job changes nothing) and
install switches. The help text of totalNRand ("per combination") is MATLAB's, although MATLAB
splits it among the combinations and the port pools the same budget.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .. import mlab
from ..analysis.glmv2.rois import load_scan_rois
from ..core.jobs import Job, Task, check_cancelled, run_task
from ..core.mlr import mlr
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, as_list, is_empty
from .figure import BLACK, FigureSpec, Panel, Trace
from .glmv2_interrogators import num2str_row

__all__ = ["rois_confidence_interval", "prepare_rois_confidence_interval",
           "compute_rois_confidence_interval", "install_rois_confidence_interval",
           "bootstrap_runs", "event_numbers", "ConfidenceIntervalsPlot", "BOOTSTRAP_TYPES",
           "PLOT_MODES", "component_labels"]

ANALYSIS_TYPES = ("GLM", "Deconvolution")
BOOTSTRAP_TYPES = ("Residuals", "Single-trial Estimates")
ROI_AVERAGING = ("beforeFittingGLM", "afterFittingGLM")
WHICH_ROIS = ("Loaded ROIs", "Visible ROIs")
PLOT_MODES = ("CI Histograms", "CI Curves", "Estimate Histograms", "Estimate Curves")
MAX_N_TIME_UNITS = 10            # roisConfidenceInterval.m:47
MIN_EVENTS_PER_TYPE = 2          # :260 "bootstrp doesn't seem to deal very well with ... one"
GLM_TYPES = ("glmAnal", "glmcAnal", "glmAnalStats", "deconvAnal")
#: why 'Residuals' bootstrapping cannot run (MATLAB errors there too)
RESIDUALS_ERROR = (
    "(roisConfidenceInterval) 'Residuals' bootstrapping cannot run: MATLAB errors at "
    "roisConfidenceInterval.m:354 ([boot_d,dump,T,F] = getGlmStatistics(...): 'Too many output "
    "arguments' -- it was written for an older getGlmStatistics that returned the bootstrap T and "
    "F statistics of resampled residuals; the current one returns [d, out] and resamples "
    "nothing; for a GLM it errors earlier, at :103). Use 'Single-trial Estimates'.")
#: plotConfidenceIntervals' colours: color2RGB's names ([7 5 6 8 4 3 2 1 10])
COLOR_ORDER_NAMES = ("orange", "green", "blue", "purple", "red", "cyan", "magenta", "yellow",
                     "black")


def _put_on_top(top, items) -> list:
    return [top] + [i for i in items if i != top]


def _cells(x) -> list:
    if is_empty(x):
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return as_list(x)


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _ints(x) -> list:
    if x is None or is_empty(x):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


# ==============================================================================================
# the dialogs
# ==============================================================================================
def _bootstrap_info(menus, values):
    """roisConfidenceInterval.m:54-63's paramsInfo."""
    return [
        ["analysisType", menus["analysisType"], "type=popupmenu",
         "Type of analysis to estimate confidence interval for."],
        ["analysisParams", menus["analysisParams"], "type=popupmenu",
         "Keep GLM parameters from saved analysis or redefine"],
        ["bootstrapType", menus["bootstrapType"], "type=popupmenu",
         "At what stage bootstrap is performed"],
        ["roiAveraging", menus["roiAveraging"], "type=popupmenu",
         "averaging across voxels is performed either before or after fitting the GLM and "
         "computing the statistics"],
        ["maxNCombinations", values["maxNCombinations"], "minmax=[1 inf]",
         "Maximum number of combinations for a given number of runs"],
        ["totalNRand", values["totalNRand"], "minmax=[1 inf]",
         "Number of bootstrap resampling per combination"],
        ["confidenceLevel", values["confidenceLevel"], "minmax=[0 1]",
         "Defines the confidence interval boundaries. Example: if level = .95, boundaries will "
         "be at 2.5 and 97.5 % of the bootstrap distribution"],
        ["whichROIs", menus["whichROIs"], "type=popupmenu",
         "Which Rois to include in the analysis"]]


def _er_disp_params(params):
    """eventRelatedGUI('params', params, ...): with params, eventRelatedGUI only shows them
    (dispParams: the filtering, the scans and their parameters, nothing editable) and returns
    them -- None when its dialog is cancelled."""
    if "scanNum" not in params:
        raise KeyError("(eventRelatedGUI) Reference to non-existent field 'scanNum'.")
    info = []
    if "applyFiltering" in params:
        info.append(["applyFiltering", _num(params.applyFiltering, 0), "editable=0",
                     "Whether filtering was applied to the columns of the stimulus convolution "
                     "matrix"])
    sp = _cells(params.scanParams)
    for s in _ints(params.scanNum):
        p = sp[s - 1] if s <= len(sp) else MatStruct()
        info.append([f"scan{s}", f"hdrlen {mlab.num2str(_num(p.get('hdrlen'), np.nan))} s, "
                     f"preprocess '{p.get('preprocess', '')}': {p.get('description', '')}",
                     "editable=0", f"Scan {s}"])
    answer = mlr.ui.params_dialog("Event Related parameters", info)
    return None if answer is None else params


def _analysis_params(v, kind, analysis_params, use_default, *, matlab=False,
                     matlab_stimvol=False):
    """roisConfidenceInterval.m:79-86. GLM: glmAnalysisGUI with the params (its dialogs open
    whatever 'From current Analysis' says: MATLAB passes 'useDefault', which glmAnalysisGUI does
    not read -- its argument is defaultParams); ``matlab`` / ``matlab_stimvol``: its Show Design
    and getStimvol as MATLAB's (glm_analysis_gui). Deconvolution: eventRelatedGUI's display."""
    if kind == "GLM":
        from ..analysis.glmv2.dialogs import glm_analysis_gui
        return glm_analysis_gui(v, analysis_params, matlab=matlab, matlab_stimvol=matlab_stimvol)
    return _er_disp_params(analysis_params)


def _check_params(kind, bootstrap_type, ap) -> list:
    """roisConfidenceInterval.m:96-122: what makes it ask again (MATLAB's warnings)."""
    out = []
    if kind == "GLM":
        contrasts = ap.get("contrasts") if "contrasts" in ap else None
        ftests = _ftests(ap)
        if bootstrap_type == "Single-trial Estimates" and (not is_empty(contrasts) or ftests):
            out.append("'Single-trial Estimates' not compatible with contrasts or fTests, please "
                       "redefine parameters")
        sp = _cells(ap.get("scanParams"))
        scans = _ints(ap.get("scanNum"))
        first = sp[scans[0] - 1] if scans and scans[0] <= len(sp) else MatStruct()
        if first is not None and not is_empty(first) and (
                (isinstance(first.get("stimDuration"), str) and first.stimDuration == "fromFile")
                or str(first.get("stimDurationMode", "")) == "From file"):
            out.append("Function not implemented for stimDuration = fromFile, Please redefine "
                       "parameters")
        if _num(ap.get("covCorrection"), 0):
            out.append("Function not implemented for Covariance Correction, Please redefine "
                       "parameters")
    else:
        sp = _cells(ap.get("scanParams"))
        if sp and sp[0] is not None and not is_empty(sp[0]) and \
                _num(sp[0].get("inplaceConcat"), 0):
            out.append("'inplaceConcat' is not supported, Please redefine parameters")
    return out


def _ftests(ap) -> list:
    """The analysis' F-tests: GLM_v2's ``restrictions`` (one matrix each; convertOldGlmParams
    turns old ``fTests`` rows into them), or old-style ``fTests`` rows."""
    if "restrictions" in ap and not is_empty(ap.restrictions):
        return [r for r in _cells(ap.restrictions) if not is_empty(r)]
    if "fTests" in ap and not is_empty(ap.fTests):
        return list(np.atleast_2d(np.asarray(ap.fTests, dtype=float)))
    return []


# ==============================================================================================
# the job
# ==============================================================================================
@dataclass(eq=False)
class ScanData:
    """One scan's ROI data for compute: ``d`` (loadScanRois' struct after the ROI averaging, with
    stimvol, stimDurations, stimNames, tr, ...), each ROI's voxel indices, the estimates per event
    (``n_estimates``), the scan's description and, for a concatenation whose concatInfo holds no
    filterType, the filterType of its .mat params (``filter_type``, the designs' detrend)."""
    scan: int
    d: MatStruct
    roi_voxels: list
    n_estimates: int
    description: str
    filter_type: object = None


@dataclass(eq=False, kw_only=True)
class ConfidenceJob(Job):
    """What prepare reads: the parameters and each scan's data."""
    analysis_type: str
    bootstrap: dict
    analysis_params: MatStruct
    roi_nums: list
    roi_labels: list
    scans: list = field(default_factory=list)
    seed: object = None
    matlab: bool = False
    precision: str = "double"
    group_num: int = None


@dataclass(eq=False)
class ScanResult:
    """One scan's bootstrap: the four arrays nEstimateTypes x nEstimates x nRuns x nRois (ROIs
    last, as plotConfidenceIntervals gets them), the axes, the figure's name and its lines."""
    scan: int
    actual: np.ndarray
    boot_mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    axes_names: list
    axes_values: list
    axes_units: list
    axes_labels: list
    plot_mode: str
    name: str
    info: list


@dataclass(eq=False)
class ConfidenceResult:
    job: ConfidenceJob
    scans: list


def rois_confidence_interval(v, overlay_num=None, scan=None, x=None, y=None, z=None, roi=None,
                             *, shift_down=False, runner=None, bootstrap_params=None,
                             analysis_params=None, seed=None, matlab=False, progress=None):
    """roisConfidenceInterval.m (see the module docstring). ``bootstrap_params`` (the
    'Bootstrap parameters' dialog's fields) and ``analysis_params`` (the analysis' params) replace
    the dialogs; ``seed`` seeds the resampling. Returns the figures' controllers
    (:class:`ConfidenceIntervalsPlot`, one per scan, shown), the started BackgroundJob
    (``runner``), or None (cancelled)."""
    job = prepare_rois_confidence_interval(v, bootstrap_params, analysis_params, seed=seed,
                                           matlab=matlab)
    if job is None:
        return None
    return run_task(Task("roisConfidenceInterval", v, job, compute_rois_confidence_interval,
                         install_rois_confidence_interval), runner, progress)


def prepare_rois_confidence_interval(v, bootstrap_params=None, analysis_params=None, *,
                                     seed=None, matlab=False):
    """roisConfidenceInterval.m:16-213: the dialogs, the checks, the ROIs' data per scan (GUI
    thread), read in the analysis' group without switching the view to it (install does, as
    MATLAB's :136). The events: getStimvol's MATLAB behaviour (``matlab=True``) with ``matlab``
    and for a current analysis MATLAB made (no ``mrpytoolsStatistics`` record) or recording
    MATLAB's statistics (analysis/eventrelated.py ``analysis_matlab_mode``: the events its
    estimates were fitted to -- a concatenation with a run lacking its stimfile is not refused
    then, with a warning once, ``note_matlab_events``); the port's otherwise."""
    from ..analysis.eventrelated import (analysis_matlab_mode, note_matlab_events,
                                         scan_filter_type)
    from ..analysis.glmv2 import convert_old_glm_params
    from ..analysis.glmv2.analysis import is_matlab_statistics
    from ..core.paramsinfo import defaults_of, parse_params_info
    ap = view_get(v, "analysisParams")
    menus = {}
    kind = "GLM"
    events_matlab = design_matlab = bool(matlab)
    current_analysis = None
    if not is_empty(ap):
        atype = view_get(v, "analysisType")
        if atype in GLM_TYPES or atype == "erAnal":
            current_analysis = view_get(v, "analysis")
            events_matlab = events_matlab or analysis_matlab_mode(ap)
            design_matlab = design_matlab or is_matlab_statistics(ap)
        if atype in GLM_TYPES:
            ap = convert_old_glm_params(ap)
            menus["analysisParams"] = ["From current Analysis", "Define"]
            kind = "GLM"
        elif atype == "erAnal":
            menus["analysisParams"] = ["From current Analysis", "Define"]
            kind = "Deconvolution"
        else:
            ap = None
    if ap is None or is_empty(ap):
        menus["analysisParams"] = ["Define"]
        ap = MatStruct(groupName=view_get(v, "groupName", view_get(v, "curGroup")))
        kind = "GLM"
    menus["analysisType"] = _put_on_top(kind, ANALYSIS_TYPES)
    menus["bootstrapType"] = list(BOOTSTRAP_TYPES)
    menus["roiAveraging"] = list(ROI_AVERAGING)
    menus["whichROIs"] = list(WHICH_ROIS)
    values = {"maxNCombinations": math.inf, "confidenceLevel": .95, "totalNRand": 1000.0}
    scripted = bootstrap_params is not None
    while True:
        info = _bootstrap_info(menus, values)
        if scripted:
            bp = defaults_of(parse_params_info(info))
            bp.update(dict(bootstrap_params))
        else:
            bp = mlr.ui.params_dialog("Bootstrap parameters", info)
            if bp is None:
                return None
        for k in ("analysisParams", "analysisType", "bootstrapType", "roiAveraging"):
            menus[k] = _put_on_top(bp[k], menus[k])
        if bp["bootstrapType"] == "Residuals":
            # MATLAB errors at :354 only after the analysis' dialogs (GLM: at :103 already);
            # 'Residuals' is the dialog's default, so say it at once
            if scripted:
                raise NotImplementedError(RESIDUALS_ERROR)
            mlr.warn(RESIDUALS_ERROR)
            menus["bootstrapType"] = _put_on_top("Single-trial Estimates",
                                                 menus["bootstrapType"])
            continue
        use_default = bp["analysisParams"] != "Define"
        kind = bp["analysisType"]
        if scripted and analysis_params is not None:
            temp = analysis_params
        elif scripted and use_default:
            temp = ap
        else:
            temp = _analysis_params(v, kind, ap, use_default, matlab=design_matlab,
                                    matlab_stimvol=events_matlab)
        if temp is None:
            if scripted:
                return None
            continue
        ap = temp
        problems = _check_params(kind, bp["bootstrapType"], ap)
        if not problems:
            break
        for msg in problems:
            mlr.warn(msg)
        if scripted:
            return None
    # :136 sets the view's group to the analysis' (the window's too): done by install; prepare
    # reads that group without switching (core/jobs.py: prepare changes nothing)
    group_num = int(view_get(v, "curGroup"))
    if "groupName" in ap and not is_empty(ap.groupName):
        g = view_get(v, "groupNum", ap.groupName)
        if is_empty(g):
            raise ValueError(f"(roisConfidenceInterval) no group {ap.groupName}")
        group_num = int(np.ravel(g)[0])
    if bp["whichROIs"] == "Loaded ROIs":
        roi_nums = list(range(1, int(view_get(v, "nROIs") or 0) + 1))
    else:
        roi_nums = _ints(view_get(v, "visibleROIs"))
    if not roi_nums:
        mlr.warn("(roisConfidenceInterval) No ROI")
        return None
    labels = []
    for r in roi_nums:
        roi = view_get(v, "roi", r)
        n = 0 if is_empty(roi.coords) else int(np.shape(roi.coords)[1])
        labels.append(f"{roi.name}\n({n} voxels)")
    from ..core.prefs import get_pref
    job = ConfidenceJob(group_name=str(view_get(v, "groupName", group_num)), analysis_type=kind,
                        bootstrap=dict(bp), analysis_params=ap, roi_nums=roi_nums,
                        roi_labels=labels, seed=seed, matlab=matlab,
                        precision=str(get_pref("defaultPrecision") or "double"),
                        group_num=group_num)
    matlab_scan = _scan_after_group_switch(v, group_num)    # (MATLAB's title: :155)
    sp = _cells(ap.get("scanParams"))
    for s in _ints(ap.get("scanNum")):
        scan_params = sp[s - 1] if s <= len(sp) else None
        if scan_params is None or is_empty(scan_params):
            raise ValueError(f"(roisConfidenceInterval) the analysis has no parameters for scan "
                             f"{s}")
        with mlr.ui.wait_cursor():
            d, roi_voxels, _ = load_scan_rois(v, [s], roi_nums, group_num)
        if bp["roiAveraging"] == "beforeFittingGLM":
            data = np.asarray(d.data).reshape(d.data.shape[0], -1)
            mean = np.stack([data[idx - 1].mean(axis=0) for idx in roi_voxels])
            d.data = mean.reshape(len(roi_nums), 1, 1, -1)
            d.dim = np.array([[float(len(roi_nums)), 1.0, 1.0, float(mean.shape[1])]])
        d.volumes = np.arange(1, int(np.shape(d.data)[3]) + 1, dtype=float).reshape(1, -1)
        if events_matlab:
            note_matlab_events(d, "roisConfidenceInterval", current_analysis, s, group_num)
        d = _get_stimvol(d, scan_params, matlab=events_matlab)
        if not _cells(d.get("stimvol")):
            mlr.warn("No stim volumes found")
            return None
        if kind == "GLM":
            from ..analysis.glmv2 import feval_hrf
            dss = _num(d.get("designSupersampling"), 1.0)
            # (:187 samples the HRF from time 0; glmAnalysis -- whose parameters these are --
            # from the scan's acquisitionDelay, default tr/2, as makeDesignMatrix assumes)
            delay = 0.0 if matlab else _num(scan_params.get("acquisitionDelay"),
                                            _num(d.tr) / 2)
            hrf_params, hrf = feval_hrf(ap.hrfModel, ap.get("hrfParams"),
                                        _num(d.tr) / dss, delay, True)
            ap = ap.copy(deep=False)
            ap.hrfParams = hrf_params
            job.analysis_params = ap
            d.hrf = np.asarray(hrf, dtype=float)
            n_est = int(np.atleast_2d(d.hrf.T).shape[0]) if d.hrf.ndim == 2 else 1
        else:
            n_est = int(math.ceil(_num(scan_params.hdrlen) / _num(d.tr)))
        pre = scan_params.get("preprocess") if "preprocess" in scan_params else None
        if pre is not None and not is_empty(pre):
            from ..analysis.glmv2.dialogs import event_related_pre_process
            d, _ = event_related_pre_process(d, pre)
        desc = view_get(v, "description", matlab_scan if matlab else s, group_num)
        job.scans.append(ScanData(s, d, roi_voxels, n_est, str(desc),
                                  scan_filter_type(v, s, group_num, d.get("concatInfo"))))
    return job if job.scans else None


def _get_stimvol(d, scan_params, matlab=False):
    """roisConfidenceInterval.m:178's ``getStimvol(d, analysisParams.scanParams{scanNum})``:
    analysis/stimvol.py's get_stimvol, which takes GLM_v2's timing fields (supersamplingMode,
    stimDurationMode, the supersampling factors) itself; ``matlab``: MATLAB's getStimvol
    (stimvol.py's defaults and module switches otherwise)."""
    from ..analysis.stimvol import get_stimvol
    return get_stimvol(d, scan_params, matlab=True if matlab else None)


def _scan_after_group_switch(v, group_num) -> int:
    """The view's current scan once viewSet 'curGroup' has put it on ``group_num``: the group's
    remembered scan, no more than its number of scans, 1 rather than 0 (viewSet's rule)."""
    if int(view_get(v, "curGroup")) == int(group_num):
        return int(view_get(v, "curScan") or 1)
    n_scans = int(view_get(v, "nScans", group_num) or 0)
    remembered = view_get(v, "groupScanNum", group_num)
    scan = min(int(np.ravel(remembered)[0]) if not is_empty(remembered) else 1, n_scans)
    return scan if scan else (1 if n_scans else 0)


# ==============================================================================================
# compute: the single-trial model and the bootstrap
# ==============================================================================================
def event_numbers(n_event_per_type, max_n_time_units=MAX_N_TIME_UNITS,
                  min_n=MIN_EVENTS_PER_TYPE) -> np.ndarray:
    """roisConfidenceInterval.m:259-262: the numbers of events whose intervals are computed,
    ``min + (rem(n-min, step):step:n-min)`` with ``step = ceil((n-min)/maxNTimeUnits)`` -- at most
    11 numbers ending at n. With n = min there is one, n (MATLAB: rem(0,0) is NaN, so none)."""
    n = int(n_event_per_type)
    if n < min_n:
        raise ValueError(f"(roisConfidenceInterval) at least {min_n} events of each type are "
                         f"needed (the smallest type has {n})")
    if n == min_n:
        return np.array([n])
    step = int(math.ceil((n - min_n) / max_n_time_units))
    start = (n - min_n) % step
    return min_n + np.arange(start, n - min_n + 1, step)


def _single_trial_estimates(job, sd, messages):
    """roisConfidenceInterval.m:234-279: the single-event model (each event its own regressors),
    its fit, and the first nEventPerType events' estimates of each type: (ehdr nEventPerType x
    nTypes x nEstimates x nRois, number of events per type)."""
    from ..analysis.eventrelated import make_scm
    from ..analysis.glmv2 import get_glm_statistics, make_design_matrix
    from ..analysis.glmv2.analysis import is_matlab_statistics
    d = sd.d
    stimvol = [np.ravel(np.asarray(s, dtype=float)) for s in _cells(d.stimvol)]
    n_types = len(stimvol)
    boot = d.copy(deep=False)
    singles = np.concatenate(stimvol) if stimvol else np.zeros(0)
    boot.stimvol = [np.array([[t]]) for t in singles]           # num2cell(cell2mat(d.stimvol))
    boot.nhdr = float(n_types)
    # the single-event design detrended like the data (docs/differences.md "The model detrended
    # like the data"), unless MATLAB's is asked for -- here, or by the analysis' record
    fix_detrend = not (job.matlab or is_matlab_statistics(job.analysis_params))
    if job.analysis_type == "GLM":
        durations = [np.ravel(np.asarray(s, dtype=float)) for s in _cells(d.get("stimDurations"))]
        params = job.analysis_params
        if not job.matlab:
            # each event its own EV: its own duration (MATLAB leaves the durations grouped by
            # type, so stimCell2Mat errors) and no EV combination matrix (made for the types)
            if durations:
                boot.stimDurations = [np.array([[t]]) for t in np.concatenate(durations)]
            params = _without_ev_matrix(params, sd.scan)
        kw = {k: getattr(messages, k) for k in ("warn", "disp")
              if _accepts(make_design_matrix, k)}
        boot = make_design_matrix(boot, params, 1, 1 if job.matlab else sd.scan,
                                  fix_detrend=fix_detrend, filter_type=sd.filter_type, **kw)
    else:
        boot = make_scm(boot, sd.n_estimates, bool(_num(job.analysis_params.get(
            "applyFiltering"), 0)), fix_detrend=fix_detrend, filter_type=sd.filter_type)
    boot, _ = get_glm_statistics(boot, None, 0, job.precision, disp=messages.disp,
                                 warn=messages.warn)
    ehdr_all = np.asarray(boot.ehdr, dtype=float)               # voxels x 1 x 1 x events x est
    n_event = [s.size for s in stimvol]
    n_per = min(n_event)
    n_est = ehdr_all.shape[4]
    n_rois = len(job.roi_nums)
    ehdr = np.full((n_per, n_types, n_est, n_rois), np.nan)
    for r in range(n_rois):
        c = 0
        for t in range(n_types):
            sel = ehdr_all[:, 0, 0, c:c + n_per, :]                     # voxels x events x est
            if job.bootstrap["roiAveraging"] == "beforeFittingGLM":
                ehdr[:, t, :, r] = sel[r]
            else:
                ehdr[:, t, :, r] = sel[sd.roi_voxels[r] - 1].mean(axis=0)
            c += n_event[t]
    return ehdr, n_event


def _without_ev_matrix(params, scan):
    """The analysis' params with the scan's stimToEVmatrix removed (the single-event design's
    EVs are the events themselves)."""
    sp = _cells(params.get("scanParams"))
    if scan > len(sp) or sp[scan - 1] is None or is_empty(sp[scan - 1]) or \
            "stimToEVmatrix" not in sp[scan - 1]:
        return params
    p = params.copy(deep=False)
    one = sp[scan - 1].copy(deep=False)
    one.rmfield("stimToEVmatrix")
    sp = list(sp)
    sp[scan - 1] = one
    p.scanParams = mlab.cell_row(sp)
    return p


def _accepts(fn, name) -> bool:
    import inspect
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):     # pragma: no cover
        return False


def _combinations(n_max, k, max_n, rng):
    """roisConfidenceInterval.m:299-314: the k-event subsets of 1..n_max -- all of them
    (combnk) when n_max < 20, a random subset of ``max_n`` of them if there are more; otherwise
    ``max_n`` random ones (the first k of random permutations). 0-based, one row each."""
    if n_max < 20:
        combos = np.array(list(itertools.combinations(range(n_max), k)), dtype=np.int64)
        if combos.shape[0] > max_n:
            combos = combos[rng.permutation(combos.shape[0])[:int(max_n)]]
        return combos
    return np.array([rng.permutation(n_max)[:k] for _ in range(int(max_n))], dtype=np.int64)


def bootstrap_runs(ehdr, run_numbers, total_n_rand, max_n_combinations, alpha, rng, *,
                   matlab=False, progress=None, cancelled=None):
    """roisConfidenceInterval.m:281-403 for single-trial estimates ``ehdr`` (events x types x
    estimates x ROIs): for each number of events k, the combinations of k events, nBootstrap =
    round(totalNRand/nCombinations) resamples of each (with replacement), and the interval.

    Returns ``(actual, boot_mean, lower, upper, n_combinations, n_bootstrap)``: the first four
    types x estimates x ROIs x runs -- ``actual`` the mean of the combinations' means; the
    interval ``[boot_mean - lower, boot_mean + upper]``. Fixed (module docstring): each
    combination's own events, and the percentiles of the deviations of all resamples from their
    combination's mean. ``matlab``: the first k events for every combination and each
    combination's percentile interval averaged, as MATLAB."""
    ehdr = np.asarray(ehdr, dtype=float)
    shape = ehdr.shape[1:]
    n_runs = len(run_numbers)
    actual = np.zeros(shape + (n_runs,))
    boot_mean, lower, upper = actual.copy(), actual.copy(), actual.copy()
    max_n = min(max_n_combinations, total_n_rand)               # :291
    n_comb, n_boot = [], []
    n_max = int(run_numbers[-1])
    total_steps = n_runs * (n_runs + 1) / 2
    done = 0
    for j, k in enumerate(run_numbers):
        k = int(k)
        combos = _combinations(n_max, k, max_n, rng)
        nc = combos.shape[0]
        nb = int(mlab.mround(total_n_rand / nc))                 # :317
        n_comb.append(nc)
        n_boot.append(nb)
        lo_i = max(1, int(mlab.mround((alpha / 2) * nb)))        # :319-320 (1-based)
        hi_i = int(mlab.mround((1 - alpha / 2) * nb))
        devs = []
        for c in range(nc):
            if cancelled is not None and c % 64 == 0:
                check_cancelled(cancelled)
            this = ehdr[:k] if matlab else ehdr[combos[c]]       # :329
            mean_c = this.mean(axis=0)
            actual[..., j] += mean_c
            idx = rng.integers(0, k, size=(max(nb, 0), k))       # bootstrp: with replacement
            boots = this[idx].mean(axis=1) if nb > 0 else np.zeros((0,) + shape)
            if matlab:
                boots = np.sort(boots, axis=0)
                bm = boots.mean(axis=0)
                boot_mean[..., j] += bm
                if nb > 0 and hi_i >= 1:
                    upper[..., j] += boots[hi_i - 1] - bm
                    lower[..., j] += bm - boots[lo_i - 1]
                else:                                            # (an empty index errors)
                    upper[..., j] += np.nan
                    lower[..., j] += np.nan
            else:
                devs.append(boots - mean_c)
            if progress is not None and c % 64 == 0:
                progress((done + (c / nc) * (j + 1)) / total_steps,
                         f"Bootstrap resampling, {k} events")
        actual[..., j] /= nc
        if matlab:
            boot_mean[..., j] /= nc
            upper[..., j] /= nc
            lower[..., j] /= nc
        else:
            pooled = np.sort(np.concatenate(devs, axis=0), axis=0)
            m = pooled.shape[0]
            lo_p = max(1, int(mlab.mround((alpha / 2) * m)))
            hi_p = max(1, int(mlab.mround((1 - alpha / 2) * m)))
            mean_dev = pooled.mean(axis=0)
            boot_mean[..., j] = actual[..., j] + mean_dev
            upper[..., j] = pooled[hi_p - 1] - mean_dev
            lower[..., j] = mean_dev - pooled[lo_p - 1]
        done += j + 1
    return actual, boot_mean, lower, upper, n_comb, n_boot


def component_labels(values, matlab_format=False) -> list:
    """The components' labels: 'Component ' and ``sprintf('%2.d', value)`` for whole numbers
    (MATLAB's labels, :467); other values -- a deconvolution's times with a 1.5 s TR, on which
    MATLAB's mat2cell errors -- with num2str."""
    out = []
    for val in np.ravel(np.asarray(values, dtype=float)):
        if float(val) == math.trunc(float(val)):
            out.append("Component %2d" % int(val))
        else:
            out.append("Component " + mlab.num2str(val))
    return out


def compute_rois_confidence_interval(job, progress, cancelled):
    """The single-trial fits and the bootstrap of every scan (no view, no mlr)."""
    rng = np.random.default_rng(job.seed)
    bp = job.bootstrap
    alpha = 1 - float(bp["confidenceLevel"])
    results = []
    title = "RoisConfidenceInterval"
    for i, sd in enumerate(job.scans):
        if not job.matlab:
            title = "RoisConfidenceInterval"
        title += " - " + sd.description
        title += " - " + job.analysis_type
        title += " - Single Response Estimates Bootstrapping"
        progress(i / len(job.scans), f"Fitting Single-Event Model for scan {sd.scan}")
        ehdr, n_event = _single_trial_estimates(job, sd, job.messages)
        runs = event_numbers(min(n_event))
        actual, bmean, lower, upper, n_comb, n_boot = bootstrap_runs(
            ehdr, runs, float(bp["totalNRand"]), float(bp["maxNCombinations"]), alpha, rng,
            matlab=job.matlab, progress=lambda f, t=None: progress((i + f) / len(job.scans), t),
            cancelled=cancelled)
        n_types, n_est = ehdr.shape[1], ehdr.shape[2]
        stim_names = [str(n) for n in _cells(sd.d.get("stimNames"))]
        type_names = []
        for t in range(n_types):
            name = stim_names[t] if t < len(stim_names) else f"event type {t + 1}"
            type_names.append(f"{t + 1}: {name}")
        if job.analysis_type == "GLM":
            plot_mode, unit, cname = "Estimate Histograms", "Components", "Basis Functions"
            comps = np.arange(1, n_est + 1, dtype=float)
        else:
            plot_mode, unit, cname = "Estimate Curves", "Time (sec)", "TRs"
            comps = (np.arange(1, n_est + 1) - .5) * _num(sd.d.tr)
        run_labels = [f"{mlab.num2str(k)} events" for k in runs]
        # (:404-406: num2str of integer vectors, right-aligned in fixed widths)
        info = [f"Number of combination of events:{num2str_row(n_comb)}",
                f"Number of resamples per combination: {num2str_row(n_boot)}",
                "Total number of resamples: "
                f"{num2str_row(np.array(n_boot) * np.array(n_comb))}"]
        # put the ROIs dimension last (types x estimates x runs x ROIs)
        perm = (0, 1, 3, 2)
        results.append(ScanResult(
            sd.scan, actual.transpose(perm), bmean.transpose(perm), lower.transpose(perm),
            upper.transpose(perm),
            axes_names=["Beta Estimates", cname, "Runs", "ROIs"],
            axes_values=[np.arange(1, n_types + 1, dtype=float), comps,
                         np.asarray(runs, dtype=float),
                         np.arange(1, len(job.roi_nums) + 1, dtype=float)],
            axes_units=["Beta Estimates", unit, "events", "ROIs"],
            axes_labels=[type_names, component_labels(comps), run_labels, list(job.roi_labels)],
            plot_mode=plot_mode, name=title, info=info))
    return ConfidenceResult(job, results)


def install_rois_confidence_interval(v, result):
    """roisConfidenceInterval.m:136's group switch (the view -- and its window -- on the
    analysis' group), then the figures, one per scan (selectGraphWin), each with its controls."""
    job = result.job
    if job.group_num is not None and int(view_get(v, "curGroup")) != int(job.group_num):
        view_set(v, "curGroup", int(job.group_num))
    plots = []
    for r in result.scans:
        p = ConfidenceIntervalsPlot(r.actual, r.boot_mean, r.lower, r.upper, None, r.axes_names,
                                    r.axes_values, r.axes_units, r.axes_labels,
                                    plot_mode=r.plot_mode, name=r.name, info=r.info)
        p.show()
        plots.append(p)
    return plots


# ==============================================================================================
# plotConfidenceIntervals
# ==============================================================================================
def _colors(n) -> list:
    from ..core.colormaps import color2rgb
    order = [tuple(float(c) for c in color2rgb(name)) for name in COLOR_ORDER_NAMES]
    reps = int(math.ceil(max(n, 1) / len(order)))
    return (order * reps)[:max(n, 1)]


def _label_text(label) -> str:
    if isinstance(label, (list, tuple)):
        return "\n".join(str(x) for x in label)
    return str(label)


class ConfidenceIntervalsPlot:
    """plotConfidenceIntervals.m: the figure of the four arrays (types x estimates x runs x
    ROIs) -- rows of plots along one dimension (``order[3]``, MATLAB's 'Figure Y Axis', ROIs at
    first), columns along another (``order[2]``, 'Figure X Axis', the numbers of events), each
    plot's x axis a third (``order[0]``, 'Plots X Axis', the estimate types) and the fourth as
    overlapping, coloured series (``order[1]``). The plot types: the estimates (bars or curves,
    with the intervals as error bars: from boot_mean - lower to boot_mean + upper) or the
    intervals' sizes (lower + upper, bars or curves). The controls are a modeless dialog
    (MATLAB's uicontrols in the figure): the three dimension popups (redrawn at once: MATLAB's
    'Redraw Plots' button is not needed), the plot type, 'Show Baseline', the y range and 'Save
    Data'. Without a GUI nothing is drawn; :meth:`spec` is the figure."""

    def __init__(self, actual, boot_mean, lower, upper, threshold, axes_names, axes_values,
                 axes_units, axes_labels, figure=None, plot_mode=None, *, name="", info=()):
        self.actual = np.asarray(actual, dtype=float)
        self.boot_mean = np.asarray(boot_mean, dtype=float)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.threshold = threshold
        self.axes_names = list(axes_names)
        self.axes_values = [np.ravel(np.asarray(a, dtype=float)) for a in axes_values]
        self.axes_units = list(axes_units)
        self.axes_labels = [list(a) for a in axes_labels]
        self.plot_mode = plot_mode or "CI Curves"
        self.name = name
        self.info = list(info)
        with np.errstate(invalid="ignore"):
            self.min_value = float(np.nanmin(self.boot_mean - self.lower))
            self.max_value = float(np.nanmax(self.boot_mean + self.upper))
        self.order = [0, 1, 2, 3]
        self.show_baseline = True
        self.handle = None
        self.dialog = None
        self._gen = 0
        self._last = None

    # -- the popups' dimension choices (chooseYsubPlotDim, chooseXsubPlotDim, chooseXaxisDim) --
    def choose_y(self, dim):
        """'Figure Y Axis': the rows' dimension (0-based); the others keep their order."""
        rest = [d for d in range(4) if d != dim]
        old_x = self.order[2]
        self.order = rest + [dim]
        self.choose_x(old_x if old_x in rest else rest[-1])

    def choose_x(self, dim):
        """'Figure X Axis': the columns' dimension, one of the three that are not the rows'."""
        rest = sorted(self.order[:3])
        if dim not in rest:
            dim = rest[-1]
        others = [d for d in rest if d != dim]
        old_plot_x = self.order[0]
        self.order[2] = dim
        self.order[:2] = others
        self.choose_plot_x(old_plot_x if old_plot_x in others else others[0])

    def choose_plot_x(self, dim):
        """'Plots X Axis': each plot's x axis, one of the two left; the other overlaps."""
        rest = sorted(self.order[:2])
        if dim not in rest:
            dim = rest[0]
        self.order[0] = dim
        self.order[1] = [d for d in rest if d != dim][0]

    # -- the figure (drawPlots) ----------------------------------------------------------------
    def spec(self) -> FigureSpec:
        o = self.order
        y_labels = self.axes_labels[o[3]]
        x_labels = self.axes_labels[o[2]]
        z_labels = [_label_text(z) for z in self.axes_labels[o[1]]]
        z_values = self.axes_values[o[1]]
        x_units = self.axes_units[o[0]]
        x_values = self.axes_values[o[0]]
        a = self.actual.transpose(o)
        bm = self.boot_mean.transpose(o)
        lo = self.lower.transpose(o)
        up = self.upper.transpose(o)
        size = up + lo
        n_y, n_x = len(y_labels), len(x_labels)
        colors = _colors(len(z_values))
        x_scale = (0.0, float(math.floor(x_values[-1] + 1)))
        hist = self.plot_mode in ("CI Histograms", "Estimate Histograms")
        estimate = self.plot_mode in ("Estimate Histograms", "Estimate Curves")
        values = a if estimate else size
        panels = []
        for yi in range(n_y):
            for xi in range(n_x):
                traces = self._traces(values[:, :, xi, yi], bm[:, :, xi, yi], lo[:, :, xi, yi],
                                      up[:, :, xi, yi], x_values, z_values, colors, z_labels,
                                      hist, estimate, legend=(yi == 0 and xi == 0))
                p = Panel(yi, xi, traces=traces, xlim=x_scale,
                          ylim=(self.min_value, self.max_value),
                          xticks=[float(t) for t in x_values],
                          title=_label_text(x_labels[xi]) if yi == 0 else "",
                          ylabel=_label_text(y_labels[yi]) if xi == 0 else "",
                          xlabel=x_units if yi == n_y - 1 else "",
                          hlines=[(0.0, BLACK, "--")] if self.show_baseline else [],
                          legend=(yi == 0 and xi == 0 and len(z_labels) > 1),
                          tag=f"{yi + 1},{xi + 1}")
                panels.append(p)
        return FigureSpec(self.name, n_y, n_x, panels)

    @staticmethod
    def _positions(x_values, z_values, n_z):
        """Where each series' bars (and error bars) are: one x value -- the series spread
        around it, ``x + (z - mean(z))/(z(end) - z(1))``, width 0.8/nz; several -- grouped bars
        (MATLAB's bar 'grouped': group width min(0.8, nz/(nz+1.5)) of the x spacing)."""
        x = np.asarray(x_values, dtype=float)
        if x.size == 1:
            z = np.asarray(z_values, dtype=float)
            span = (z[-1] - z[0]) if z.size > 1 and z[-1] != z[0] else 1.0
            return [x + (zz - z.mean()) / span for zz in z], 0.8 / max(n_z, 1)
        spacing = float(np.min(np.diff(x))) if x.size > 1 else 1.0
        group = min(0.8, n_z / (n_z + 1.5)) * spacing
        w = group / n_z
        return [x + (j - (n_z - 1) / 2) * w for j in range(n_z)], w

    def _traces(self, vals, bm, lo, up, x_values, z_values, colors, z_labels, hist, estimate,
                legend):
        n_z = vals.shape[1]
        traces = []
        if hist:
            pos, width = self._positions(x_values, z_values, n_z)
            for j in range(n_z):
                traces.append(Trace(pos[j], vals[:, j], "bars", colors[j], width=width,
                                    label=z_labels[j] if legend else ""))
                if estimate:
                    traces += _error_bars(pos[j], bm[:, j], lo[:, j], up[:, j], BLACK)
        else:
            x = np.asarray(x_values, dtype=float)
            if x.size == 1:
                pos, _ = self._positions(x_values, z_values, n_z)
                xs = np.array([p[0] for p in pos])
                traces.append(Trace(xs, vals[0, :], "line", BLACK))
                if estimate:
                    for j in range(n_z):
                        traces += _error_bars(np.array([xs[j]]), bm[:, j], lo[:, j], up[:, j],
                                              colors[j])
            else:
                for j in range(n_z):
                    ok = ~np.isnan(vals[:, j])
                    xx = np.where(ok, x, np.nan)
                    traces.append(Trace(xx, vals[:, j], "line", colors[j],
                                        label=z_labels[j] if legend else ""))
                    if estimate:
                        traces += _error_bars(x, bm[:, j], lo[:, j], up[:, j], colors[j])
        return traces

    # -- the window and its controls ------------------------------------------------------------
    def controls_info(self) -> list:
        """The dialog's rows: the popups (each choice first in its list), the plot type, the
        baseline, the y range, 'Save Data', and MATLAB's text under the figure."""
        names = self.axes_names
        o = self.order
        y_choices = _put_on_top(names[o[3]], names)
        x_choices = _put_on_top(names[o[2]], [names[d] for d in sorted(o[:3])])
        px_choices = _put_on_top(names[o[0]], [names[d] for d in sorted(o[:2])])
        return [["figureYAxis", y_choices, "type=popupmenu", "Figure Y Axis"],
                ["figureXAxis", x_choices, "type=popupmenu", "Figure X Axis"],
                ["plotsXAxis", px_choices, "type=popupmenu", "Plots X Axis"],
                ["plotType", _put_on_top(self.plot_mode, list(PLOT_MODES)), "type=popupmenu",
                 "Plot Type"],
                ["showBaseline", 1 if self.show_baseline else 0, "type=checkbox",
                 "Show Baseline"],
                ["maxY", self.max_value, "Max Y scale"],
                ["minY", self.min_value, "Min Y scale"],
                ["saveData", 0, "type=pushbutton", "buttonString=Save Data", "callback",
                 self.save_data, "Save the arrays to a .mat file"],
                ["resamples", "  ".join(self.info), "editable=0",
                 "The combinations and resamples"]]

    def show(self):
        """selectGraphWin and the controls."""
        self.handle = mlr.ui.show_figure(self.spec())
        if self.handle is not None:
            self.handle.on_close(self._closed)
        self.controls()
        return self.handle

    def controls(self):
        info = self.controls_info()
        old = self.dialog
        self._gen += 1
        gen = self._gen
        kw = {} if old is None else {"replace": old}
        self._last = {r[0]: (r[1][0] if isinstance(r[1], list) else r[1]) for r in info}
        self.dialog = mlr.ui.params_dialog(
            "plotConfidenceIntervals", info, dict(self._last),
            callback=lambda p, g=gen: self._if_current(g, self.callback, p),
            cancel_callback=lambda g=gen: self._if_current(g, self._dialog_closed), **kw)
        return self.dialog

    def _if_current(self, gen, fn, *args):
        return fn(*args) if gen == self._gen else None

    def callback(self, params):
        """A control changed: see which, apply it, redraw (rebuild the dialog when a dimension
        popup changed, since the other popups' entries follow it)."""
        names = self.axes_names
        last = self._last or {}
        rebuild = False
        if params.get("figureYAxis") != last.get("figureYAxis"):
            self.choose_y(names.index(params["figureYAxis"]))
            rebuild = True
        elif params.get("figureXAxis") != last.get("figureXAxis"):
            self.choose_x(names.index(params["figureXAxis"]))
            rebuild = True
        elif params.get("plotsXAxis") != last.get("plotsXAxis"):
            self.choose_plot_x(names.index(params["plotsXAxis"]))
            rebuild = True
        if params.get("plotType") and params.get("plotType") != last.get("plotType"):
            self.plot_mode = str(params["plotType"])
        if "showBaseline" in params:
            self.show_baseline = bool(_num(params["showBaseline"], 1))
        for key, attr in (("maxY", "max_value"), ("minY", "min_value")):
            if key in params and _num(params[key]) is not None:
                setattr(self, attr, float(_num(params[key])))
        self._last = dict(params)
        if self.handle is not None:
            self.handle.update(self.spec())
        if rebuild:
            self.controls()
        return None

    def save_data(self, *args):
        """'Save Data' (saveData): the arrays and the axes into a .mat file the user names."""
        from ..io.matfile import savemat
        path = mlr.ui.put_file("Mat file name", None, "*.mat")
        if not path:
            return None
        out = {"actualValue": self.actual, "upperErrorBar": self.upper,
               "lowerErrorBar": self.lower, "bootstrapMean": self.boot_mean,
               "axesNames": mlab.cell_row(self.axes_names),
               "axesLabels": mlab.cell_row([mlab.cell_row([_label_text(x) for x in a])
                                            for a in self.axes_labels]),
               "axesUnits": mlab.cell_row(self.axes_units),
               "axesValues": mlab.cell_row([a.reshape(1, -1) for a in self.axes_values])}
        if self.threshold is not None and not is_empty(self.threshold):
            out["statisticalThreshold"] = np.asarray(self.threshold, dtype=float)
        savemat(str(path), out)
        return path

    def _closed(self):
        self.handle = None
        d, self.dialog = self.dialog, None
        self._gen += 1
        if d is not None:
            try:
                d.close()
            except RuntimeError:          # (its Qt object is already deleted)
                pass

    def _dialog_closed(self):
        self.dialog = None


def _error_bars(x, mean, lower, upper, color) -> list:
    """MATLAB's ``errorbar(x, mean, lower, upper, 'x')``: a vertical line from mean - lower to
    mean + upper at each x, and an x at the mean."""
    x = np.asarray(x, dtype=float).ravel()
    mean, lower, upper = (np.asarray(t, dtype=float).ravel() for t in (mean, lower, upper))
    xs = np.column_stack([x, x, np.full(x.size, np.nan)]).ravel()
    ys = np.column_stack([mean - lower, mean + upper, np.full(x.size, np.nan)]).ravel()
    return [Trace(xs, ys, "line", color), Trace(x, mean, "points", color, symbol="x")]


#: An interrogator that acts (computes in the background, then shows its figures)
rois_confidence_interval.background = True
