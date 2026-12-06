"""GLM_v2's glmAnalysis (Plugin/GLM_v2/newGlmAnalysis/glmAnalysis.m): the GLM analysis' driver --
Analysis > GLM analysis (v2) -- and GLM_v2's View/Modify Params & Recompute
(GLM_v2Plugin.m:623-658 recomputeAnalysisCallback).

``glm_analysis(v, params=None, ...)`` is ``[thisView, params] = glmAnalysis(thisView, params)``:
without params the dialogs ask for them (analysis/glmv2/dialogs.py glm_analysis_gui), then the
analysis runs in the three stages of notes/05 ("An analysis runs in three stages"; core/jobs.py):

* :func:`prepare_glm_analysis` (GUI thread; changes nothing): refuses what is not ported, before
  anything is computed; defaultReconcileParams; per scan the frames, dimensions, the voxels to
  analyse (the subset box -- the whole scan for 'Whole volume' -- or the box of the loaded or
  visible ROIs, glmv2/rois.py get_rois_box, read for the analysis' group without switching the
  view to it), the slice blocks of getNumSlicesAtATime (and, for ROIs, glmAnalysis' batches of
  loads), and the design -- getStimvol, the preprocess string, the HRF model with its defaults
  (whose params replace params.hrfParams, glmAnalysis.m:325), makeDesignMatrix, testDesignMatrix:
  MATLAB recomputes the same design for every block, here it is made once per scan -- and the
  noise model of a concatenation's preprocessing (statistics.py preprocessing_noise_model, for the
  effective degrees of freedom). MATLAB's question when a block needs more memory than the
  maxBlocksize preference (getGlmStatistics' alloc, which asks at every allocation past it) is
  asked here, once, never in compute.
* :func:`compute_glm_analysis` (a worker thread in the GUI; no mlr, view or Qt): each block's
  time series, getGlmStatistics (with the job's precision, noise model and messages), the
  blocks concatenated (bit-identically: the voxels' computations are independent), per scan
  transformStatistic (the uncorrected, FDR- and FWE-adjusted maps), then the analysis struct as
  glmAnalysis.m:619-1015 builds it: ``d`` per scan with MATLAB's fields, and every overlay with
  MATLAB's names, data, colormaps, ranges, clips, alpha overlays and params.
* :func:`install_glm_analysis` (GUI thread): the view on the analysis' group, viewSet
  newAnalysis, the redraw, saveAnalysis (``<group>/<type>/<saveName>.mat``; an existing file is
  merged, renamed or overwritten as the overwritePolicy preference says -- saveAnalysis'
  Merge, with defaultReconcileParams and defaultMergeParams); returns the params.

Statistics (docs/differences.md, "GLM_v2 analysis: design, HRFs and statistics"): fixed by
default -- the effective degrees of freedom of a concatenation, the 'Or' T-equivalent, the
adjusted 'Multiple-stage Step-up' p, events kept in their own run, and the design detrended like
the data (docs/differences.md "The model detrended like the data", 2026-12-06: with
highpassDesign each run's columns get the linear detrend concatTSeries applied to the data
before its filter, with projectOutGlobalComponent projectOutMeanVector's own detrend) -- and
``matlab=True`` runs everything as MATLAB does (rdf n - p - 1, sqrt(F), MATLAB's 'Multiple-stage
Step-up' map, events spilling into the next run, makeDesignMatrix without the detrend,
getStimvol's MATLAB behaviour -- a concatenation's stimfiles taken in order --, mrParamsDefault's
contingent popups in script mode: glmAnalysisGUI's ``fix_contingent_popups``; Show Design draws
the design of the statistics asked for). The analysis' params record which:
``params.mrpytoolsStatistics`` 'corrected' or 'matlab' (as Combine/Transform Overlays records its
overlays'; MATLAB ignores the field) with its version ``params.mrpytoolsStatisticsVersion``
(:data:`STATISTICS_VERSION`, 2 since 2026-12-06: a 'corrected' without a version was computed
without the model detrend) -- a record, not a parameter: params given with it have it replaced;
:func:`is_matlab_statistics` reads it (glmPlot's getEstimates switch, roisConfidenceInterval's
design, and View/Modify Params & Recompute, which recomputes an analysis with the statistics it
records -- the default ones for an analysis without the record, one MATLAB made, and, with a
warning first, for a 'corrected' without a version; eventRelated's and eventRelatedGlm's
analyses record theirs in the same fields, so their Recompute here keeps their model too).
saveAnalysis' Merge warns when the saved analysis and the new one record different statistics
(analysis/reconcile.py default_merge_params). glmPlot and the other interrogators draw the model
from the analysis' stored design (d.scm), so they follow how it was computed.

Not ported (refused before any computation, NotImplementedError naming the option): permutation
tests and permutation-based FWE adjustment (MATLAB's own glmAnalysis errors on them: computeRandP
is undefined), bootstrap tests, bootstrap FWE adjustment and confidence intervals, TFCE,
correlated-noise correction (covCorrection), spatial smoothing, the saturation correction
(nonLinearityCorrection with hrfDoubleGamma) and hrfFslFlobs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...core.colormaps import stats_color_map
from ...core.jobs import Job, Task, check_cancelled, job_group_num, old_style_progress, run_task
from ...core.mlr import mlr
from ...core.mlrutil import datestr_now, str2num
from ...core.prefs import get_pref
from ...core.view import to_cell, view_get, view_set
from ...io.matfile import MatStruct, MatStructArray, is_empty
from ...mlab import as_cell_items, hot, jet, mround, num2str
from ... import specfun
from ..eventrelated import (STATISTICS_VERSION, STATISTICS_VERSION_FIELD,
                            describe_statistics_record, record_statistics, statistics_record_of)

__all__ = ["glm_analysis", "prepare_glm_analysis", "compute_glm_analysis", "install_glm_analysis",
           "recompute_glm_analysis", "GlmV2Job", "GlmV2Scan", "GlmV2Result", "STATISTICS_FIELD",
           "STATISTICS_MODES", "STATISTICS_VERSION_FIELD", "STATISTICS_VERSION",
           "is_matlab_statistics", "statistics_switches"]

#: the analysis params field that records which statistics the analysis holds (Combine/Transform
#: Overlays' name for the same record)
STATISTICS_FIELD = "mrpytoolsStatistics"
#: its values: the port's statistics ('corrected', the default) and MATLAB's ('matlab')
STATISTICS_MODES = ("corrected", "matlab")


def statistics_switches(matlab=False) -> dict:
    """The switches of the core that ``matlab`` sets, by name: MATLAB's degrees of freedom
    (``rdf_mode``), sqrt(F) as the 'Or' "T" (``or_t_statistic``), MATLAB's 'Multiple-stage
    Step-up' map (``multistage_step_up``), events spilling into the next run (``fix_run_spill``),
    makeDesignMatrix without the detrend concatTSeries applied to the data (``fix_detrend``),
    mrParamsDefault's contingent popups (``fix_contingent_popups``, the dialogs' script mode) and
    getEstimates' 'Or' standard-error order (``fix_contrast_ste_order``, read by glmPlot through
    :func:`is_matlab_statistics`)."""
    m = bool(matlab)
    return {"rdf_mode": "matlab" if m else "effective",
            "or_t_statistic": "sqrtF" if m else "equivalent",
            "multistage_step_up": "matlab" if m else "adjusted",
            "fix_run_spill": not m, "fix_detrend": not m, "fix_contingent_popups": not m,
            "fix_contrast_ste_order": not m}


def is_matlab_statistics(params) -> bool:
    """True when an analysis' params record MATLAB's statistics (``params.mrpytoolsStatistics``
    'matlab'); False for the port's ('corrected') and for analyses MATLAB made (no record)."""
    return isinstance(params, (MatStruct, dict)) and STATISTICS_FIELD in params and \
        params[STATISTICS_FIELD] == "matlab"


# ============================================================================== small helpers
def _defined(p, name) -> bool:
    return isinstance(p, (MatStruct, dict)) and name in p and not is_empty(p[name])


def _get(p, name, default=None):
    """``p.name``, or ``default`` when it is missing or empty (params that did not come from the
    dialogs: MATLAB would error reading the field)."""
    return p[name] if _defined(p, name) else default


def _scalar(x) -> float:
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return float(np.asarray(x, dtype=float).ravel()[0])


def _flag(p, name, default=False) -> bool:
    """A numeric switch of the params (``if params.name``; missing: ``default``)."""
    if not _defined(p, name):
        return bool(default)
    v = p[name]
    if isinstance(v, str):
        return bool(v)
    return bool(np.all(np.asarray(v, dtype=float) != 0))


def _ints(x) -> list:
    if x is None or (not isinstance(x, (list, tuple)) and is_empty(x)):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


def _cell_list(c) -> list:
    """A MATLAB cell (object array, list) as a list; a lone value as a one-element list; [] as
    an empty list."""
    if c is None or (isinstance(c, np.ndarray) and c.dtype != object and c.size == 0):
        return []
    return list(as_cell_items(c))


def _names(c) -> list:
    if c is None or isinstance(c, str):
        return [] if c is None else [c]
    return [str(x) for x in _cell_list(c)]


def _num_rows(x) -> int:
    """``size(x,1)`` of a numeric matrix (0 for [])."""
    if x is None or (not isinstance(x, (list, tuple)) and is_empty(x)):
        return 0
    return int(np.atleast_2d(np.asarray(x, dtype=float)).shape[0])


def _dtype(precision):
    return np.float32 if str(precision) == "single" else np.float64


def _row(values) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(1, -1)


def _num_slices_raw(num_volumes, dims, precision):
    """getNumSlicesAtATime's second output alone (glmAnalysis.m:228 asks for two outputs: no
    precision switch, no message)."""
    bytes_per_num = 4 if str(precision) == "single" else 8
    max_blocksize = get_pref("maxBlocksize")
    max_blocksize = 250000000.0 if is_empty(max_blocksize) else _scalar(max_blocksize)
    n = bytes_per_num * num_volumes * dims[0] * dims[1]
    return math.inf if n == 0 else max_blocksize / n


# ============================================================================== the job
@dataclass(eq=False)
class GlmV2Scan:
    """One scan of a GLM_v2 job: what glmAnalysis' scan loop reads through viewGet, getRoisBox
    and loadScan, and the design it makes, worked out in the GUI thread."""
    scan: int
    precision: str               # the class this scan is computed and its d stored in
    scan_dims: tuple             # viewGet dims: (nx, ny, nz)
    num_volumes: int             # viewGet nFrames
    box: np.ndarray              # subsetBox{iScan}: 3 x 2 ints, 1-based, inclusive
    path: str                    # the time series (viewGet tseriesPathStr)
    nslices: int                 # viewGet nSlices (loadTSeries checks a block's slices against it)
    junk: int                    # viewGet junkFrames: loadScan drops them
    loads: list                  # [(first, last)]: the box's slices of each load, 1-based
    batches: list                # [[load index (0-based), ...]]: the loads computed together
    d: Any                       # actualD: loadScan's d without data, after getStimvol, the
    #                              preprocessing, the HRF, d.volumes, makeDesignMatrix and
    #                              testDesignMatrix -- what every block's d starts from
    params: Any                  # the params as glmAnalysis has them at this scan (its hrfParams)
    noise_model: Any = None      # statistics.PreprocessingNoiseModel, or None (MATLAB's n - p - 1)
    rdf_mode: str = "matlab"     # getGlmStatistics' rdf_mode for this scan
    roi: bool = False            # 'Loaded ROI(s)' / 'Visible ROI(s)'
    used_voxels: Any = None      # usedVoxelsInBox (box-sized booleans)
    roi_position: Any = None     # any(whichRoi, 4)
    margin_voxels: Any = None    # getRoisBox's marginVoxels

    @property
    def box_dims(self) -> tuple:
        return tuple(int(self.box[k, 1] - self.box[k, 0] + 1) for k in range(3))


@dataclass(eq=False, kw_only=True)
class GlmV2Job(Job):
    """glmAnalysis' job (core/jobs.py Job): the params as glmAnalysis will store them
    (reconciled, the last scan's hrfParams, the statistics record), the group's ``n_scans``, a
    :class:`GlmV2Scan` per analysed scan, the precision after the scan loop (the overlays'), the
    statistics switches (:func:`statistics_switches`), ``verbose`` and ``save``."""
    params: Any
    n_scans: int
    scans: list
    precision: str = "double"
    switches: dict = field(default_factory=statistics_switches)
    verbose: bool = True
    save: bool = True


@dataclass(eq=False)
class GlmV2Result:
    """What :func:`compute_glm_analysis` returns: the analysis struct glmAnalysis installs
    (its ``d`` per scan and its ``overlays``)."""
    job: GlmV2Job
    analysis: Any


# ============================================================================== prepare
def _refuse_not_ported(params, number_tests):
    """Raise NotImplementedError, naming every option asked for that is not ported, before
    anything is computed (the dialogs refuse them already; scripts' params reach here)."""
    asked = []
    if number_tests and (_flag(params, "permutationTests")
                         or (_flag(params, "parametricTests", True)
                             and _flag(params, "permutationFweAdjustment"))):
        asked.append("permutation tests (permutationTests / permutationFweAdjustment: MATLAB's "
                     "glmAnalysis errors on them -- computeRandP is undefined)")
    for name, what in (("bootstrapTests", "bootstrap tests (bootstrapTests)"),
                       ("bootstrapFweAdjustment",
                        "bootstrap-based FWE adjustment (bootstrapFweAdjustment)"),
                       ("bootstrapIntervals", "bootstrap confidence intervals (bootstrapIntervals)"),
                       ("TFCE", "threshold-free cluster enhancement (TFCE, which needs FSL)"),
                       ("covCorrection", "correlated-noise correction (covCorrection)"),
                       ("spatialSmoothing", "spatial smoothing (spatialSmoothing > 0)")):
        if _flag(params, name):
            asked.append(what)
    model = str(_get(params, "hrfModel", "hrfDoubleGamma"))
    if model == "hrfFslFlobs":
        asked.append("the HRF model hrfFslFlobs (FSL's FLOBS)")
    if _flag(params, "nonLinearityCorrection"):
        hrf_params = _get(params, "hrfParams")
        if model == "hrfDoubleGamma" or (isinstance(hrf_params, (MatStruct, dict))
                                         and "maxModelHrf" in hrf_params):
            # (MATLAB saturates only for a model that reports maxModelHrf; it ignores the switch
            # for the others, and so does makeDesignMatrix here)
            asked.append("the saturation correction (nonLinearityCorrection)")
    if asked:
        raise NotImplementedError("(glmAnalysis) not ported yet: " + "; ".join(asked))


def _subset_box(sp, dims):
    """``subsetBox{iScan} = eval(scanParams{iScan}.subsetBox)`` (glmAnalysis.m:158): 3 x 2 ints.
    Crash fixes: a box without its Z row (the dialog's help: "Zs are optional"; MATLAB errors on
    subsetBox(3,1)) takes the scan's slices, and params without a subsetBox the whole scan; a box
    outside the scan is refused with its numbers (MATLAB errors reading the time series)."""
    text = _get(sp, "subsetBox")
    if text is None:
        box = np.array([[1, dims[0]], [1, dims[1]], [1, dims[2]]], dtype=float)
    else:
        box = str2num(str(text)) if isinstance(text, str) else np.asarray(text, dtype=float)
        if box is None:
            raise ValueError(f"(glmAnalysis) cannot evaluate the subset box {text!r}")
        box = np.atleast_2d(np.asarray(box, dtype=float))
        if box.shape == (2, 2):
            box = np.vstack([box, [1.0, float(dims[2])]])
        if box.shape != (3, 2):
            raise ValueError(f"(glmAnalysis) the subset box {text!r} is not [X1 X2;Y1 Y2;Z1 Z2]")
    box = np.asarray(mround(box), dtype=np.int64)
    for k in range(3):
        if not 1 <= box[k, 0] <= box[k, 1] <= dims[k]:
            raise ValueError(f"(glmAnalysis) the subset box {np.ravel(box).tolist()} is outside "
                             f"the scan's {list(dims)} voxels")
    return box


def _roi_numbers(v, rois) -> list:
    """viewGet visibleRois is the roiGroup's names with showROIs 'group': their numbers."""
    out = []
    for r in _cell_list(rois):
        if isinstance(r, str):
            n = view_get(v, "roiNum", r)
            if not is_empty(n):
                out.append(int(_scalar(n)))
        else:
            out.extend(_ints(r))
    return out


def _percent_signal(v, scan, group_num, mat_params=None) -> bool:
    """concatTSeries' percentSignal for a concatenation, from the scan's .mat file (viewGet
    'params'), which the noise model of the effective degrees of freedom needs
    (statistics.preprocessing_noise_model). When it cannot be read -- the file does not load, or
    holds no params.percentSignal -- a warning, and 1: concatTSeries' default (its dialog's and
    concatTSeriesReconcileParams'). ``mat_params``: eventrelated.py ``concat_params``' answer
    when the caller has read the file already."""
    from ..eventrelated import concat_params
    p, why = concat_params(v, scan, group_num) if mat_params is None else mat_params
    if isinstance(p, MatStruct) and _defined(p, "percentSignal"):
        return _flag(p, "percentSignal")
    if isinstance(p, MatStruct):
        why = "its .mat file holds no params.percentSignal"
    elif why == "its .mat file holds no params":
        why = "its .mat file holds no params.percentSignal"
    mlr.warn(f"(glmAnalysis) The concatTSeries parameters of scan {scan} are not known: {why}. "
             "The effective degrees of freedom take its time series as converted to percent "
             "signal (percentSignal 1, concatTSeries' default)")
    return True


def _statistics_bytes(d, dims, n_frames, precision, params, number_contrasts, number_f_tests):
    """What getGlmStatistics' alloc counts for one block (whos('d') with the block's data, then
    each array it allocates; getGlmStatistics.m:280-357): the bytes compared with the
    maxBlocksize preference."""
    from .statistics import _nbytes
    isz = np.dtype(_dtype(precision)).itemsize
    vox = int(dims[0] * dims[1] * dims[2])
    n_comp = int(_scalar(d.nhdr) * _scalar(d.nHrfComponents)) - len(_ints(d.get("emptyEVcomponents")))
    compute_t = _flag(params, "computeTtests")
    or_mode = str(_get(params, "componentsCombination", "Add")) == "Or" and \
        np.count_nonzero(np.asarray(_get(params, "componentsToTest", 1.0), dtype=float)) > 1
    n_t = 0 if or_mode else number_contrasts
    n_tests = number_contrasts + number_f_tests
    total = _nbytes(d) + vox * n_frames * isz
    total += (n_comp * dims[0] + dims[0] + n_frames * dims[0]) * isz      # betas, thisS2, residuals
    total += (n_comp * vox + 3 * vox) * isz                               # ehdr, rss, tss, s2
    if n_t:
        total += (dims[0] * n_t + n_t * vox) * isz                        # contrast betas
    if number_f_tests or compute_t:
        total += (2 * dims[0] * n_tests + dims[0] * n_t + n_tests * vox) * isz
        if _flag(params, "outputStatistic"):
            total += n_tests * vox * isz
        if number_f_tests:
            total += dims[0] * number_f_tests * isz
    return total


def _check_tests_fit_the_design(params, d):
    """getGlmStatistics' errors for contrasts, F-tests or componentsToTest that do not fit the
    design (getGlmStatistics.m:96-118), raised before anything is computed (MATLAB raises them
    in its first block)."""
    n_ev = int(_scalar(d.nhdr))
    n_comp = int(_scalar(d.nHrfComponents))
    contrasts = _get(params, "contrasts")
    if _num_rows(contrasts) and np.atleast_2d(np.asarray(contrasts, dtype=float)).shape[1] != n_ev:
        raise ValueError("(glmAnalysis) contrasts incompatible with number of EVs "
                         f"({np.atleast_2d(np.asarray(contrasts, dtype=float)).shape[1]} columns "
                         f"for {n_ev} EVs)")
    for r in _cell_list(_get(params, "restrictions")):
        r = np.atleast_2d(np.asarray(r, dtype=float))
        if r.size and r.shape[1] != n_ev:
            raise ValueError(f"(glmAnalysis) F tests incompatible with number of EVs "
                             f"({r.shape[1]} columns for {n_ev} EVs)")
    components = np.asarray(_get(params, "componentsToTest", np.ones(n_comp)), dtype=float)
    if components.size != n_comp:
        raise ValueError(f"(glmAnalysis) componentsToTest has {components.size} entries for "
                         f"{n_comp} HRF components")


def prepare_glm_analysis(v, params, *, save=True, matlab=False, verbose=True):
    """glmAnalysis' prepare stage (GUI thread; ``params`` as the dialogs give them): what the
    scan loop of glmAnalysis.m:151-345 reads and the design it makes, without computing the
    statistics and without changing the view or the session. Returns a :class:`GlmV2Job`, or
    None when glmAnalysis gives up (after MATLAB's message: no stim volumes, more data than
    getNumSlicesAtATime allows for whole slices, an EV matrix that does not fit the event types,
    or the memory question answered No). Raises NotImplementedError for an option not ported
    and MatlabError for an unknown group, before anything is computed."""
    from .design import make_design_matrix, test_design_matrix
    from .dialogs import event_related_pre_process
    from .hrf import feval_hrf
    from .rois import get_rois_box
    from .statistics import preprocessing_noise_model
    from ..eventrelated import (concat_filter_type, concat_params, get_num_slices_at_a_time,
                                load_scan)
    from ..reconcile import default_reconcile_params
    from ..stimvol import get_stimvol

    switches = statistics_switches(matlab)
    if params is None or not isinstance(params, MatStruct):
        raise TypeError("(glmAnalysis) params must be the struct glmAnalysisGUI returns")
    group_name = params.groupName
    group_num = job_group_num(v, group_name)        # (viewSet groupName errors for an unknown one)
    # Reconcile params with current status of group (glmAnalysis.m:53); the statistics record is
    # not a parameter (Combine/Transform's convention): the one given is replaced at the end
    params = params.copy(deep=False)
    params.rmfield(STATISTICS_FIELD)
    params.rmfield(STATISTICS_VERSION_FIELD)
    params = default_reconcile_params(None, params)[0]
    params = params.copy(deep=False)

    scan_params = _cell_list(params.get("scanParams"))                   # :57
    number_f_tests = len(_cell_list(_get(params, "restrictions")))       # :58
    number_contrasts = _num_rows(_get(params, "contrasts"))              # :59
    number_tests = number_f_tests + number_contrasts                     # :60
    _refuse_not_ported(params, number_tests)                             # :61 computePermutations
    voxels_margin = [0, 0, 0]                                            # :63-87 (no covCorrection,
    #                                                                       no smoothing: refused)
    precision = str(get_pref("defaultPrecision") or "double")            # :94
    analysis_volume = str(_get(params, "analysisVolume", "Whole volume"))
    roi_analysis = analysis_volume in ("Loaded ROI(s)", "Visible ROI(s)")
    scans = []
    largest = (0.0, None)                       # the largest block: (bytes, (scan, dims))
    for i_scan in _ints(params.scanNum):                                 # :151
        num_volumes = int(view_get(v, "nFrames", i_scan, group_num))     # :152
        scan_dims = tuple(int(x) for x in np.ravel(view_get(v, "dims", i_scan, group_num))[:3])
        sp = scan_params[i_scan - 1] if i_scan - 1 < len(scan_params) else None
        if not isinstance(sp, MatStruct):
            raise ValueError(f"(glmAnalysis) params.scanParams has no parameters for scan "
                             f"{i_scan}")
        # the dimensions of the subset of voxels to load (:156-184)
        used = which_roi = margin_voxels = None
        if roi_analysis:
            if analysis_volume == "Visible ROI(s)":
                roi_list = _roi_numbers(v, view_get(v, "visibleRois"))
            else:
                roi_list = list(range(1, int(view_get(v, "numberOfRois") or 0) + 1))
            box, which_roi, margin_voxels, _ = get_rois_box(v, [i_scan], voxels_margin, roi_list,
                                                            group=group_num)
            box = np.asarray(box, dtype=np.int64)
            used = margin_voxels | np.any(which_roi, axis=3)             # :167
        else:
            box = _subset_box(sp, scan_dims)
        subset_dims = tuple(int(box[k, 1] - box[k, 0] + 1) for k in range(3))   # :185

        # the number of slices to load at once (:206-247; TFCE's whole-volume load: refused)
        max_n_slices, raw_num_slices, _, precision = get_num_slices_at_a_time(
            num_volumes, subset_dims, precision)                         # :208
        max_n_slices = min(subset_dims[2], max_n_slices)
        slices_to_load = [max_n_slices] * (subset_dims[2] // max_n_slices)
        if subset_dims[2] % max_n_slices:
            slices_to_load.append(subset_dims[2] % max_n_slices)
        last_slices = list(np.cumsum(slices_to_load))                    # :259
        first_slices = [last - n + 1 for last, n in zip(last_slices, slices_to_load)]
        loads = [(int(f), int(last)) for f, last in zip(first_slices, last_slices)]
        if roi_analysis:
            # as many loads per batch as the useful voxels of a batch fit in memory (:220-236).
            # MATLAB quirk kept (it only groups the loads, the values do not depend on it): a
            # load's voxels are counted on the slices from the batch's start, not its own
            batches = [[]]
            n_voxels, current_first = 0, 0
            for i_load in range(len(slices_to_load)):
                this_n = int(np.count_nonzero(
                    used[:, :, current_first:current_first + slices_to_load[i_load]]))
                n_voxels += this_n
                if _num_slices_raw(num_volumes, (n_voxels, 1, 1), precision) < 1:
                    batches.append([])
                    current_first = int(sum(slices_to_load[:i_load + 1]))
                    n_voxels = this_n
                batches[-1].append(i_load)
            # (:237-241: smoothing / covariance planes other than 'Axial' over several batches --
            # both refused)
        else:
            batches = [[k] for k in range(len(slices_to_load))]          # :244
        if raw_num_slices < 1:                                           # :249-252
            mlr.warn("Too many data points to perform the analysis on whole slices. Implement row "
                     "analysis support, increase memory block size or reduce subset box/ROI(s) "
                     f"size (by a factor {num2str(subset_dims[2] / raw_num_slices)}). Aborting...")
            return None

        # ---- the design (:283-336): the same for every block, made once here
        template = load_scan(v, i_scan, group_num, 0)
        # (matlab: getStimvol as MATLAB's -- a concatenation's stimfiles taken in order...;
        # otherwise stimvol.py's defaults and module switches)
        d = get_stimvol(template.copy(deep=False), sp, matlab=True if matlab else None)  # :286
        if not _cell_list(d.stimvol):
            mlr.warn("No stim volumes found")
            return None
        if not is_empty(sp.get("preprocess")):                           # :289-291
            d, _ = event_related_pre_process(d, sp.preprocess)
        hrf_params, hrf = feval_hrf(str(params.hrfModel), params.hrfParams,
                                    _scalar(d.tr) / _scalar(d.designSupersampling),
                                    None if is_empty(sp.get("acquisitionDelay"))
                                    else _scalar(sp.acquisitionDelay), True)        # :325
        params.hrfParams = hrf_params
        d.hrf = hrf
        d.volumes = _row(np.arange(1, int(_scalar(np.ravel(d.dim)[3])) + 1))         # :327
        # the concatenation's filterType when its concatInfo holds none (an older
        # concatTSeries'): from the params of its .mat file, read once for the design's detrend
        # and the noise model (eventrelated.py concat_filter_type)
        concat_info = template.get("concatInfo") if "concatInfo" in template else None
        mat_params = filter_type = None
        if isinstance(concat_info, (MatStruct, dict)) and not is_empty(concat_info):
            filter_type = concat_filter_type(concat_info)
            if filter_type is None:
                mat_params = concat_params(v, i_scan, group_num)
                filter_type = concat_filter_type(concat_info, mat_params[0])
        scan_snapshot = params.copy(deep=False)
        d = make_design_matrix(d, scan_snapshot, 1 if verbose else 0, i_scan,
                               fix_run_spill=switches["fix_run_spill"],
                               fix_detrend=switches["fix_detrend"],
                               filter_type=filter_type)                              # :372
        if d.get("scm") is None:
            # makeDesignMatrix said why (the EV combination matrix does not fit the event types);
            # MATLAB goes on and errors in getGlmStatistics
            return None
        d.emptyEVcomponents = test_design_matrix(d.scm, d.nhdr, d.nHrfComponents,
                                                 params.get("EVnames"))              # :373
        if d.emptyEVcomponents is not None:                                          # :374-378
            mlr.warn(f"(glmAnalysis) Not enough data in scan {i_scan} to estimate all EV "
                     "components, ignoring empty components (This has not been tested...)")
        _check_tests_fit_the_design(params, d)

        # ---- the noise model of the preprocessing (the effective degrees of freedom)
        noise_model, rdf_mode = None, "matlab"
        if switches["rdf_mode"] == "effective" and isinstance(concat_info, (MatStruct, dict)) \
                and "runTransition" in concat_info and not is_empty(concat_info["runTransition"]):
            # (concatTSeries' percentSignal is read only for a concatenation: a scan without its
            # runTransition has MATLAB's n - p - 1, preprocessing_noise_model's None)
            noise_model = preprocessing_noise_model(
                concat_info, percent_signal=_percent_signal(v, i_scan, group_num, mat_params),
                filter_type=filter_type)
            if noise_model is not None:
                rdf_mode = "effective"

        s = GlmV2Scan(
            scan=i_scan, precision=precision, scan_dims=scan_dims, num_volumes=num_volumes,
            box=box, path=view_get(v, "tseriesPathStr", i_scan, group_num),
            nslices=int(view_get(v, "nSlices", i_scan, group_num)),
            junk=int(view_get(v, "junkFrames", i_scan, group_num)), loads=loads, batches=batches,
            d=d, params=scan_snapshot, noise_model=noise_model, rdf_mode=rdf_mode,
            roi=roi_analysis, used_voxels=used,
            roi_position=None if which_roi is None else np.any(which_roi, axis=3),
            margin_voxels=margin_voxels)
        scans.append(s)
        for batch in batches:
            first, last = loads[batch[0]][0], loads[batch[-1]][1]
            if roi_analysis:
                dims = (int(np.count_nonzero(used[:, :, first - 1:last])), 1, 1)
            else:
                dims = (subset_dims[0], subset_dims[1], last - first + 1)
            nbytes = _statistics_bytes(d, dims, num_volumes, precision, params,
                                       number_contrasts, number_f_tests)
            if nbytes > largest[0]:
                largest = (nbytes, (i_scan, dims))

    # getGlmStatistics' memory question (alloc, getGlmStatistics.m:1045-1049): asked here, once,
    # for the largest block -- MATLAB asks at every allocation past the preference
    max_blocksize = get_pref("maxBlocksize")
    max_blocksize = 250000000.0 if is_empty(max_blocksize) else _scalar(max_blocksize)
    if largest[0] > max_blocksize:
        question = ("(getGlmStatistics) This analysis requires %.2f Gb of data to be loaded in "
                    "memory at once,\nwhich is more than your MemoryBlock preference. This "
                    "presumably happens because you are using a large ROI.\nConsider running the "
                    "analysis on a (sub)volume or a smaller ROI.\nAre you sure you want to "
                    "proceed ?" % (largest[0] / 1024 ** 3))
        if mlr.ui.ask_question(question, ["Yes", "No"], "Yes") != "Yes":
            mlr.disp("(getGlmStatistics) Analysis aborted")
            return None
    record_statistics(params, matlab)
    return GlmV2Job(group_name=group_name, params=params,
                    n_scans=int(view_get(v, "nScans", group_num)), scans=scans,
                    precision=precision, switches=switches, verbose=bool(verbose), save=save)


# ============================================================================== compute
def _read_box_block(s, first, last):
    """``loadScan(thisView, iScan, [], subsetBox(3,1) + [first last] - 1, precision,
    subsetBox(1,:), subsetBox(2,:))`` without the view: the box's rows and columns of slices
    first..last (box-relative) -- only loadScan's frames (the junk ones are dropped at the
    source: the same values) -- as (bx, by, nz, nFrames)."""
    from ...io.tseries import read_tseries
    b = s.box
    frames = [s.junk + 1, s.junk + s.num_volumes]
    data = read_tseries(s.path, [int(b[2, 0]) + first - 1, int(b[2, 0]) + last - 1], frames,
                        [int(b[0, 0]), int(b[0, 1])], [int(b[1, 0]), int(b[1, 1])], s.precision,
                        nslices=s.nslices, nframes=s.junk + s.num_volumes)
    data = np.asarray(data)
    bx, by, _ = s.box_dims
    return data.reshape((bx, by, last - first + 1, -1), order="F")


def _read_roi_batch(s, first, last):
    """The ROI voxels of the box's slices first..last (glmAnalysis.m:268-279: each load's box
    slab, the voxels of usedVoxelsInBox kept, in MATLAB's find order, concatenated) as (nVoxels,
    1, 1, nFrames); read a part of a slice at a time (glmv2/rois.py read_box_voxels: the same
    values, without loading the whole slab)."""
    from .rois import read_box_voxels
    b = s.box.copy()
    b[2] = [s.box[2, 0] + first - 1, s.box[2, 0] + last - 1]
    mask = s.used_voxels[:, :, first - 1:last]
    data = read_box_voxels(s.path, b, mask, s.junk, s.num_volumes, s.precision, s.nslices)
    return data.reshape((data.shape[0], 1, 1, data.shape[1]))


def _reshape_to_roi_box(data, position, ndim):
    """reshapeToRoiBox (glmAnalysis.m:1038-1044): ``data`` (nVoxels, 1, 1, A, B) into the box
    (bx, by, bz, A, B), NaN outside the ROIs -- in double whatever the class of ``data`` (MATLAB
    quirk: ``NaN(...)``), with ``ndim`` dimensions (MATLAB drops the trailing singletons)."""
    data = np.asarray(data)
    n4 = data.shape[3] if data.ndim > 3 else 1
    n5 = data.shape[4] if data.ndim > 4 else 1
    out = np.full((position.size, n4, n5), np.nan)
    out[np.ravel(position, order="F")] = data.reshape(data.shape[0], n4, n5)
    out = out.reshape(position.shape[:3] + (n4, n5), order="F")
    return out.reshape(out.shape[:ndim]) if ndim < 5 else out


def _in_volume(box_data, box, scan_dims, dtype):
    """``x = NaN([scanDims ...], precision); x(box,...) = boxData`` -- the box's values in a
    scan-sized array of the class ``dtype``, NaN outside; the box's own array when it is the
    whole scan in that class (no copy)."""
    box_data = np.asarray(box_data)
    whole = all(box[k, 0] == 1 and box[k, 1] == scan_dims[k] for k in range(3))
    if whole and box_data.dtype == dtype:
        return box_data
    out = np.full(tuple(scan_dims) + box_data.shape[3:], np.nan, dtype=dtype)
    out[box[0, 0] - 1:box[0, 1], box[1, 0] - 1:box[1, 1], box[2, 0] - 1:box[2, 1]] = box_data
    return out


@dataclass(eq=False)
class _ScanMaps:
    """One scan's maps over its box (glmAnalysis' ehdr, s2, r2{iScan}, contrast{iScan},
    statistic{iScan} and the three p maps) and its d."""
    scan: Any
    d: Any
    ehdr: Any
    s2: Any
    r2: Any
    contrast: Any = None
    statistic: Any = None
    parametric_p: Any = None
    fdr_p: Any = None
    fwe_p: Any = None


def _cat3(parts):
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=2)


def compute_glm_analysis(job, progress, cancelled):
    """glmAnalysis' compute stage: for each scan and block, the time series (read without the
    view), getGlmStatistics with the job's precision, noise model and messages; the blocks
    concatenated (and, for ROIs, reshapeToRoiBox); per scan transformStatistic; then the
    analysis struct of glmAnalysis.m:619-1015. Touches neither mlr nor a view (core/jobs.py).
    Polls ``cancelled()`` before each block (and getGlmStatistics before each slice); reports
    ``progress(fraction, text)`` over all the scans' slices. Returns a :class:`GlmV2Result`."""
    from .adjust import transform_statistic
    from .statistics import get_glm_statistics

    params = job.params
    sw = job.switches
    number_f_tests = len(_cell_list(_get(params, "restrictions")))
    number_contrasts = _num_rows(_get(params, "contrasts"))
    number_tests = number_f_tests + number_contrasts
    parametric = _flag(params, "parametricTests", True)
    compute_t = _flag(params, "computeTtests")
    output_statistic = _flag(params, "outputStatistic")
    total_slices = sum(s.box_dims[2] for s in job.scans) or 1
    done_slices = 0
    maps = []
    for s in job.scans:
        ehdr, s2, r2, contrast, statistic, p_raw = [], [], [], [], [], []
        d = None
        for batch in s.batches:
            first, last = s.loads[batch[0]][0], s.loads[batch[-1]][1]
            check_cancelled(cancelled)
            data = _read_roi_batch(s, first, last) if s.roi else _read_box_block(s, first, last)
            d = s.d.copy(deep=False)                                     # :332-336 actualD
            d.data = data
            d.dim = _row(data.shape)                                     # :337
            if s.roi:                                                    # :340-349
                d.roiPositionInBox = s.roi_position[:, :, first - 1:last]
                d.marginVoxels = s.margin_voxels[:, :, first - 1:last]
                d.covEstimationBrainMask = None
            n_block = last - first + 1
            offset = done_slices + first - 1

            def block_progress(fraction=None, text=None, _o=offset, _n=n_block, _s=s.scan):
                if fraction is not None:
                    progress((_o + float(fraction) * _n) / total_slices,
                             f"(glmAnalysis) Scan {_s}: estimating model parameters")
            d, out = get_glm_statistics(
                d, s.params, 1, s.precision, 1, disp=job.messages.disp,
                warn=job.messages.warn, progress=block_progress, cancelled=cancelled,
                or_t_statistic=sw["or_t_statistic"], rdf_mode=s.rdf_mode,
                noise_model=s.noise_model)                               # :381
            if s.roi:                                                    # :400-442
                pos = d.roiPositionInBox
                d.ehdr = _reshape_to_roi_box(d.ehdr, pos, 5)
                out.r2 = _reshape_to_roi_box(out.r2, pos, 3)
                d.s2 = _reshape_to_roi_box(d.s2, pos, 3)
                if "contrast" in out:
                    out.contrast = _reshape_to_roi_box(out.contrast, pos, 4)
                if "parametricP" in out:
                    out.parametricP = _reshape_to_roi_box(out.parametricP, pos, 4)
                if "statistic" in out:
                    out.statistic = _reshape_to_roi_box(out.statistic, pos, 4)
            ehdr.append(d.ehdr)                                          # :444-487
            r2.append(out.r2)
            s2.append(d.s2)
            if "contrast" in out:
                contrast.append(out.contrast)
            if (number_f_tests or compute_t) and "parametricP" in out:
                # (MATLAB concatenates the p and the statistic only for parametric tests, and so
                # errors on outputStatistic without them -- crash fixed: the statistic is kept)
                if parametric:
                    p_raw.append(out.parametricP)
                if output_statistic and "statistic" in out:
                    statistic.append(out.statistic)
        done_slices += s.box_dims[2]
        d = d.copy(deep=False)
        d.rmfield("data")                                                # :543
        m = _ScanMaps(scan=s, d=d, ehdr=_cat3(ehdr), s2=_cat3(s2), r2=_cat3(r2),
                      contrast=_cat3(contrast) if contrast else None,
                      statistic=_cat3(statistic) if statistic else None)
        if (number_f_tests or compute_t) and number_tests and parametric and p_raw:   # :581-597
            m.parametric_p, m.fdr_p, m.fwe_p = transform_statistic(
                _cat3(p_raw), s.precision, params,
                multistage_step_up=sw["multistage_step_up"])
        maps.append(m)
    return GlmV2Result(job, _output_analysis(job, maps))


# ---------------------------------------------------------------------- the analysis struct
def _scan_d(job, m):
    """glmAnal.d{iScan} (glmAnalysis.m:619-658, and the fields removed at :996-1015)."""
    params, s = job.params, m.scan
    from .numerics import mr_downsample, mrem
    d = m.d.copy(deep=False)                                             # :620 copyFields(d)
    dss = _scalar(d.designSupersampling)
    ess = _scalar(d.estimationSupersampling)
    tr = _scalar(d.tr)
    sp = _cell_list(params.get("scanParams"))[s.scan - 1]
    acq = _get(sp, "acquisitionDelay")
    d.stimvol = to_cell([np.unique(np.ceil(np.asarray(x, dtype=float).ravel() / dss)).reshape(1, -1)
                         for x in _cell_list(d.stimvol)])                # :621-625
    # (params without an acquisitionDelay -- not from the dialogs: makeDesignMatrix's default)
    acq_value = tr / 2 if acq is None else _scalar(acq)
    hrf = d.hrf
    d.hrf = mr_downsample(hrf, dss / ess,
                          math.floor(mrem(acq_value, tr / ess) * dss / ess / tr) + 1)   # :626
    d.actualhrf = hrf                                                    # :627
    d.acquisitionDelay = acq                                             # :629
    d.EVnames = params.get("EVnames")                                    # :630
    d.dim = _row(list(s.scan_dims) + [s.num_volumes])                    # :631
    dtype = _dtype(s.precision)
    d.ehdr = _in_volume(m.ehdr, s.box, s.scan_dims, dtype)               # :632-633
    d.s2 = _in_volume(m.s2, s.box, s.scan_dims, dtype)                   # :634-635
    if _num_rows(_get(params, "contrasts")):                             # :647-648
        d.contrasts = params.contrasts
    if _cell_list(_get(params, "restrictions")):                         # :655-658
        d.fTestNames = params.get("fTestNames")
        d.restrictions = params.get("restrictions")
    # remove unnecessary fields so that it is not too large to save (:996-1015)
    d.rmfield("stimfile")
    if isinstance(d.get("varname"), MatStruct) and "paramInfo" in d.varname:
        varname = d.varname.copy(deep=False)
        varname.rmfield("paramInfo")
        d.varname = varname
    return d


def _overlay_base(job, date_string, n_scans):
    """glmAnalysis.m:683-705's defaultOverlay (each overlay gets its own cells)."""
    o = MatStruct()
    o.groupName = job.params.groupName
    o.function = "glmAnalysis"
    o.reconcileFunction = "defaultReconcileParams"
    o.date = date_string
    o.params = [None] * n_scans
    # colormap is made with a little bit less on the dark end
    o.colormap = hot(312)[-256:, :]
    o.alpha = 1.0
    o.interrogator = "glmPlot"
    o.mergeFunction = "defaultMergeParams"
    o.colormapType = "normal"
    o.range = np.array([[0.0, 1.0]])
    o.clip = np.array([[0.0, 1.0]])
    o.alphaOverlay = ""
    o.alphaOverlayExponent = 1.0
    o.data = [None] * n_scans
    o.name = ""
    return o


def _new_overlay(base, name, data_by_scan, params_by_scan, **fields):
    """An overlay from the defaultOverlay ``base``: its name, data and params (per scan, in the
    group's scan order: 1 x nScans cells) and other fields."""
    o = base.copy(deep=False)
    o.name = name
    o.data = to_cell(list(data_by_scan))
    o.params = to_cell(list(params_by_scan))
    for k, val in fields.items():
        o[k] = val
    return o


def _values(arrays):
    """The non-NaN values of the arrays, in one vector of their class (MATLAB's
    ``x = [x; a(:)]; x = x(~isnan(x))``)."""
    vals = [np.asarray(a).ravel() for a in arrays if a is not None]
    vals = np.concatenate(vals) if vals else np.zeros(0)
    return vals[~np.isnan(vals)]


def _beta_scale(arrays):
    """glmAnalysis.m:722-733 / 757-770: [min max] of the values (the clip) and their 95th
    percentile of |value| (the range: [-p95 p95]), in the values' class. Crash fix: no value
    (all NaN) gives [0 0] (MATLAB indexes element 0 and errors)."""
    vals = _values(arrays)
    if vals.size == 0:
        return np.array([[0.0, 0.0]]), np.array([[0.0, 0.0]])
    min_beta, max_beta = vals.min(), vals.max()
    ordered = np.sort(np.abs(vals))
    beta_perc95 = max(vals.dtype.type(0), ordered[int(mround(ordered.size * .95)) - 1])
    rng = np.array([[-beta_perc95, beta_perc95]], dtype=vals.dtype)
    return rng, np.array([[min_beta, max_beta]], dtype=vals.dtype)


def _test_overlays(base, maps_by_scan, scan_maps, test_type_string, test_output, test_names,
                   threshold, precision):
    """makeOverlay (glmAnalysis.m:1049-1075): one overlay per test of the p maps
    ``maps_by_scan`` (box arrays, per analysed scan), named and scaled by ``test_output``."""
    o = base.copy(deep=False)
    if test_output == "P value":
        o.colormap = stats_color_map(256)
        name_prefix = test_type_string + "P ["
        rng, clip = [0.0, 1.0], [0.0, threshold]
    elif test_output == "Z value":
        # 1e-16 is the smallest non-zero P value getGlmStatistics outputs (T2p, F2p)
        top = float(np.asarray(specfun.norminv(1 - 1e-16)).item())
        rng = [0.0, top]
        clip = [float(np.asarray(specfun.norminv(1 - max(threshold, 1e-16))).item()), top]
        name_prefix = test_type_string + "Z ["
    elif test_output == "-log10(P) value":
        rng = [0.0, -math.log10(1e-16)]
        clip = [-math.log10(max(threshold, 1e-16)), -math.log10(1e-16)]
        name_prefix = "-log10(" + test_type_string + "P) ["
    else:                                       # (MATLAB's namePrefix is then undefined)
        raise ValueError(f"(glmAnalysis) unknown testOutput '{test_output}'")
    dtype = _dtype(precision)
    o.range = np.array([rng], dtype=dtype)     # converted to the overlays' precision (:1065-1066)
    o.clip = np.array([clip], dtype=dtype)
    out = []
    for i_test, test_name in enumerate(test_names):
        data = list(base.data)
        for m, values in zip(scan_maps, maps_by_scan):
            s = m.scan
            data[s.scan - 1] = _in_volume(values[:, :, :, i_test], s.box, s.scan_dims, dtype)
        out.append(_new_overlay(o, name_prefix + test_name + "]", data, base.params))
    return out


def _output_analysis(job, scan_maps):
    """glmAnalysis.m:619-1015: the analysis struct with its d per scan and its overlays."""
    from .design import make_contrast_names
    params = job.params
    precision = job.precision
    n_scans = job.n_scans
    scan_params = _cell_list(params.get("scanParams"))
    number_f_tests = len(_cell_list(_get(params, "restrictions")))
    number_contrasts = _num_rows(_get(params, "contrasts"))
    number_tests = number_f_tests + number_contrasts
    compute_t = _flag(params, "computeTtests")
    components = np.asarray(_get(params, "componentsToTest", 1.0), dtype=float).ravel()
    add_mode = np.count_nonzero(components) == 1 or \
        str(_get(params, "componentsCombination", "Add")) == "Add"

    # ---- glmAnal.d (:619-658), the fields removed (:996-1015)
    d_cells = [None] * max(m.scan.scan for m in scan_maps)
    for m in scan_maps:
        d_cells[m.scan.scan - 1] = _scan_d(job, m)

    # ---- Output Analysis (:663-680)
    date_string = datestr_now()
    glm_anal = MatStruct()
    glm_anal.d = to_cell(d_cells)
    glm_anal.name = params.saveName
    if str(params.hrfModel) == "hrfDeconvolution":
        glm_anal.type = "deconvAnal"
    elif not _cell_list(_get(params, "restrictions")) and not compute_t:
        glm_anal.type = "glmAnal"
    else:
        glm_anal.type = "glmAnalStats"
    glm_anal.groupName = params.groupName
    glm_anal.function = "glmAnalysis"
    glm_anal.reconcileFunction = "defaultReconcileParams"
    glm_anal.mergeFunction = "defaultMergeParams"
    glm_anal.guiFunction = "glmAnalysisGUI"
    glm_anal.params = params
    glm_anal.date = date_string

    # ---- the overlays (:682-705)
    base = _overlay_base(job, date_string, n_scans)
    dtype = _dtype(precision)
    nan_data = list(base.data)
    sp_by_scan = [None] * n_scans
    for m in scan_maps:
        s = m.scan
        # NaN outside the box (transparent), in the precision after the scan loop (:703-705)
        nan_data[s.scan - 1] = np.full(s.scan_dims, np.nan, dtype=dtype)
        sp_by_scan[s.scan - 1] = scan_params[s.scan - 1] if s.scan - 1 < len(scan_params) else None
    base.data = nan_data
    base.params = sp_by_scan

    # r2 (:708-716)
    data = list(base.data)
    for m in scan_maps:
        data[m.scan.scan - 1] = _in_volume(m.r2, m.scan.box, m.scan.scan_dims, dtype)
    overlays = [_new_overlay(base, "r2", data, sp_by_scan, colormapType="setRangeToMax")]

    # parameter estimates as overlays (:718-749)
    ev_names = _names(params.get("EVnames"))
    if _flag(params, "outputEstimatesAsOverlays"):
        rng, clip = _beta_scale([d_cells[m.scan.scan - 1].ehdr for m in scan_maps])
        # (MATLAB counts the components of the last scan's ehdr: iScan is the loop's last value)
        last_ehdr = np.asarray(d_cells[scan_maps[-1].scan.scan - 1].ehdr)
        n_components = int(last_ehdr.shape[4]) if last_ehdr.ndim > 4 else 1
        for i_beta in range(int(_scalar(_get(params, "numberEVs", len(ev_names))))):
            for i_component in range(n_components):
                if n_components == 1:
                    name = ev_names[i_beta]
                else:
                    name = f"{ev_names[i_beta]} - Component {num2str(i_component + 1)}"
                data = list(base.data)
                for m in scan_maps:
                    data[m.scan.scan - 1] = d_cells[m.scan.scan - 1].ehdr[:, :, :, i_beta,
                                                                          i_component]
                overlays.append(_new_overlay(base, name, data, sp_by_scan, range=rng, clip=clip,
                                             colormap=jet(256)))

    # the contrast beta weights (:751-784)
    contrast_names = make_contrast_names(_get(params, "contrasts"), ev_names,
                                         str(_get(params, "tTestSide", "Both")))   # :752
    first_contrast_overlay = len(overlays) + 1
    if number_contrasts and add_mode:
        rng, clip = _beta_scale([m.contrast for m in scan_maps])
        for i_contrast in range(number_contrasts):
            data = list(base.data)
            for m in scan_maps:
                if m.contrast is not None:
                    data[m.scan.scan - 1] = _in_volume(m.contrast[:, :, :, i_contrast],
                                                       m.scan.box, m.scan.scan_dims, dtype)
            overlays.append(_new_overlay(base, contrast_names[i_contrast], data, sp_by_scan,
                                         range=rng, clip=clip, colormap=jet(256),
                                         alphaOverlay=None))   # betaAlphaOverlay{iContrast} = []

    # the tests (:786-994)
    if number_tests:
        test_names = [f"T ({n})" for n in contrast_names[:number_contrasts]] + \
            [f"F ({n})" for n in _names(_get(params, "fTestNames"))]
        stats = [m for m in scan_maps if m.statistic is not None]
        if _flag(params, "outputStatistic") and stats:                   # :798-832
            # (cell2mat(statistic) puts the scans side by side -- and errors when their boxes'
            # other dimensions differ: the scans' values are taken together here)
            if number_contrasts and compute_t:
                vals = _values([np.abs(m.statistic[:, :, :, :number_contrasts]) for m in stats])
                max_abs_t = vals.max() if vals.size else np.nan
                rng = np.array([[-max_abs_t, max_abs_t]], dtype=stats[0].statistic.dtype)
                for i_test in range(number_contrasts):
                    data = list(base.data)
                    for m in stats:
                        data[m.scan.scan - 1] = _in_volume(m.statistic[:, :, :, i_test],
                                                           m.scan.box, m.scan.scan_dims, dtype)
                    overlays.append(_new_overlay(base, test_names[i_test], data, sp_by_scan,
                                                 range=rng, clip=rng.copy(), colormap=jet(256)))
            if number_f_tests:
                vals = _values([m.statistic[:, :, :, number_contrasts:] for m in stats])
                # (range(2) = min(max(...)) is the maximum; the values go into defaultOverlay's
                # double range)
                rng = np.array([[vals.min(), vals.max()]] if vals.size else [[np.nan, np.nan]],
                               dtype=float)
                for i_test in range(number_contrasts, number_contrasts + number_f_tests):
                    data = list(base.data)
                    for m in stats:
                        data[m.scan.scan - 1] = _in_volume(m.statistic[:, :, :, i_test],
                                                           m.scan.box, m.scan.scan_dims, dtype)
                    overlays.append(_new_overlay(base, test_names[i_test], data, sp_by_scan,
                                                 range=rng, clip=rng.copy()))

        last_uncorrected = last_fdr = last_fwe = 0                       # :834-836
        p_maps = [m for m in scan_maps if m.parametric_p is not None]
        test_output = str(_get(params, "testOutput", "P value"))
        threshold = _scalar(_get(params, "statisticalThreshold", 0.05))
        if _flag(params, "parametricTests", True) and p_maps:            # :837-878
            # (MATLAB errors when there are contrasts without T-tests and no F-test: no p map was
            # made -- crash fixed: no P overlay then)
            overlays += _test_overlays(base, [m.parametric_p for m in p_maps], p_maps, "",
                                       test_output, test_names, threshold, precision)
            last_uncorrected = len(overlays)
            if _flag(params, "fdrAdjustment") and all(m.fdr_p is not None for m in p_maps):
                overlays += _test_overlays(base, [m.fdr_p for m in p_maps], p_maps,
                                           "FDR-adjusted ", test_output, test_names, threshold,
                                           precision)
                last_fdr = len(overlays)
            if _flag(params, "fweAdjustment") and all(m.fwe_p is not None for m in p_maps):
                overlays += _test_overlays(base, [m.fwe_p for m in p_maps], p_maps,
                                           "FWE-adjusted ", test_output, test_names, threshold,
                                           precision)
                last_fwe = len(overlays)
        # (bootstrap and permutation overlays: not ported, refused in prepare)

        alpha = str(_get(params, "alphaContrastOverlay", "None"))       # :966-974
        if alpha == "Uncorrected" and last_uncorrected:
            last_contrast_alpha = last_uncorrected
        elif alpha == "FDR" and last_fdr:
            last_contrast_alpha = last_fdr
        elif alpha == "FWE" and last_fwe:
            last_contrast_alpha = last_fwe
        else:
            last_contrast_alpha = 0
        if last_contrast_alpha and compute_t and add_mode:               # :975-992
            # set the contrast alpha overlay to the statistical value: inverse masking for p
            # values, normal masking for Z or -log10(p) values
            exponent = -1.0 if test_output == "P value" else .5
            for i_contrast in range(number_contrasts):
                k = first_contrast_overlay + i_contrast - 1
                source = last_contrast_alpha - number_f_tests - number_contrasts + i_contrast
                o = overlays[k].copy(deep=False)
                o.alphaOverlayExponent = exponent
                o.alphaOverlay = overlays[source].name
                overlays[k] = o

    glm_anal.overlays = MatStructArray(overlays, overlays[0].fieldnames, (1, len(overlays)))
    return glm_anal


# ============================================================================== install
def install_glm_analysis(v, result):
    """glmAnalysis' install stage (GUI thread): the view on the analysis' group (glmAnalysis.m:50
    switches it before computing), viewSet newAnalysis (:1019), the redraw (:1020-1022), and,
    with the job's ``save``, saveAnalysis (:1026; a file of that name is merged, renamed or
    overwritten as the overwritePolicy preference says) and the redraw after it (:1030-1033).
    Returns the params (glmAnalysis' second output)."""
    job = result.job
    view_set(v, "groupName", job.group_name)
    view_set(v, "newAnalysis", result.analysis)
    mlr.refresh_display(view_get(v, "viewNum"))
    if job.save:
        from ...edit.filesave import save_analysis
        save_analysis(v, result.analysis.name, confirm=False)
        mlr.refresh_display(view_get(v, "viewNum"))
    return job.params


# ============================================================================== the driver
def _gui(v, params, *, group_name=None, scan_list=None, default_params=False, matlab=False):
    """glmAnalysisGUI, with the switches of the statistics: ``matlab`` -- MATLAB's
    mrParamsDefault in script mode (the contingent popups), Show Design's design and getStimvol
    as MATLAB's."""
    from .dialogs import glm_analysis_gui
    return glm_analysis_gui(
        v, params=params, group_name=group_name, scan_list=scan_list,
        default_params=default_params,
        fix_contingent_popups=statistics_switches(matlab)["fix_contingent_popups"],
        matlab=bool(matlab))


def glm_analysis(v, params=None, *, just_get_params=False, default_params=False, scan_list=None,
                 save=True, progress=None, runner=None, matlab=False, verbose=True):
    """``[thisView, params] = glmAnalysis(thisView, params, 'justGetParams=?', 'defaultParams=?',
    'scanList=?')``: GLM_v2's GLM analysis (module docstring). Without ``params`` (or with
    ``just_get_params``) glmAnalysisGUI asks for them (``default_params``: its defaults, no
    dialog; ``scan_list``: those scans); returns the params, or None when cancelled or when
    glmAnalysis gives up (after its message). Then prepare -> compute -> install in this thread
    (``progress(text, fraction)``, mlr.progress by default) -- or, given a job ``runner``
    (core/jobs.py; the GUI passes its own), compute in the background: the started job is
    returned at once and the runner installs the result when it ends.

    ``save=False``: install without saving (scripts, the reference comparison; MATLAB always
    saves). ``matlab=True``: MATLAB's statistics everywhere the port fixes them
    (:func:`statistics_switches`; the dialogs' mrParamsDefault too, with ``default_params``, and
    Show Design) and getStimvol's MATLAB behaviour (analysis/stimvol.py ``get_stimvol(...,
    matlab=True)``), recorded as ``params.mrpytoolsStatistics`` 'matlab' with
    ``params.mrpytoolsStatisticsVersion``."""
    progress = old_style_progress(progress)
    if params is None or just_get_params:                                # glmAnalysis.m:35-37
        params = _gui(v, params, scan_list=scan_list, default_params=default_params,
                      matlab=matlab)
    if params is None:                                                   # :40-42
        mlr.disp("(glmAnalysis) GLM analysis cancelled")
        return None
    if just_get_params:                                                  # :44-45
        return params
    job = prepare_glm_analysis(v, params, save=save, matlab=matlab, verbose=verbose)
    if job is None:
        return None
    return run_task(Task("glmAnalysis", v, job, compute_glm_analysis, install_glm_analysis),
                    runner, progress)


# ============================================================================== Recompute
def recompute_glm_analysis(v, analysis, *, runner=None, save=True):
    """GLM_v2's View/Modify Params & Recompute (GLM_v2Plugin.m:623-658 recomputeAnalysisCallback)
    for an analysis made by glmAnalysis -- and, as GLM_v2 maps them (:633-637), by eventRelated
    and eventRelatedGlm (their guiFunction eventRelatedGUI / eventRelatedGlmGUI): glmAnalysisGUI
    with the analysis' group and params (convertOldGlmParams brings old params up to date: an
    erAnal's become an hrfDeconvolution GLM, saved under the analysis' name, as MATLAB with
    GLM_v2 does), the tseriesFile field dropped when the group changed, then glmAnalysis with
    ``runner`` (the GUI's job runner). Returns what glm_analysis returns; None when cancelled.

    The statistics are those the analysis records (:func:`is_matlab_statistics`): an analysis
    computed with MATLAB's (``matlab=True``) is recomputed with MATLAB's, dialogs included, one
    computed with the port's -- or made by MATLAB, without the record -- with the port's; so
    Recompute never switches an analysis to other statistics (merged with its saved file, the
    file would hold scans computed both ways under one record). One exception, said before the
    computation: the record 'corrected' without a version (:data:`STATISTICS_VERSION_FIELD`; a
    GLM_v2 analysis computed before 2026-12-06) stood for the port's statistics with MATLAB's
    undetrended design; recomputed, its design is detrended like the data (the default since
    then; docs/differences.md "The model detrended like the data") -- a warning says so, naming
    the scans whose design the detrend changes, and how to keep MATLAB's model
    (``glm_analysis(..., matlab=True)``: MATLAB's statistics everywhere) -- and it is recorded
    with the current version.
    ``save=False``: install without saving (a script; the menu saves, as MATLAB)."""
    group_name = analysis.get("groupName")                               # :630
    params = analysis.get("params")                                      # :638
    matlab = is_matlab_statistics(params)
    record, version = statistics_record_of(params)
    params = _gui(v, params, group_name=group_name, matlab=matlab)       # :640-641
    if params is None:                                                   # :643-645
        mlr.disp("(glmAnalysis) Analysis cancelled")
        return None
    if "groupName" in params and group_name != params.groupName and "tseriesFile" in params:
        params = params.copy(deep=False)                                 # :648-650
        params.rmfield("tseriesFile")
    if record == "corrected" and (version is None or version < STATISTICS_VERSION):
        changed = _scans_the_detrend_changes(v, params)
        if changed:
            mlr.warn(
                f"(glmAnalysis) {analysis.get('name')} records the statistics "
                f"{describe_statistics_record(analysis.get('params'))}. Recomputed now, its "
                "design is detrended like the data -- the default since 2026-12-06 "
                "(docs/differences.md \"The model detrended like the data\") --, which changes "
                f"the design of {changed}: its estimates will differ from the ones computed "
                "before. To keep MATLAB's model, run the analysis from a script with "
                "glm_analysis(v, params, matlab=True) (MATLAB's statistics everywhere).")
    return glm_analysis(v, params, runner=runner, save=save, matlab=matlab)   # :652-654


def _scans_the_detrend_changes(v, params) -> str:
    """The scans of ``params`` (glmAnalysisGUI's answer) whose design the model detrend changes,
    as a text ('' when none): concatenations whose runs concatTSeries detrended, with
    highpassDesign, or with a projected mean vector, with projectOutGlobalComponent
    (analysis/glmv2/design.py make_design_matrix's ``fix_detrend``)."""
    from ..eventrelated import concat_detrended, scan_filter_type
    group = view_get(v, "groupNum", params.get("groupName"))
    if is_empty(group):
        return ""
    scan_params = _cell_list(params.get("scanParams"))
    out = []
    for s in _ints(params.get("scanNum")):
        ci = view_get(v, "concatInfo", s, group)
        if not isinstance(ci, (MatStruct, dict)) or is_empty(ci):
            continue
        sp = scan_params[s - 1] if s - 1 < len(scan_params) else None
        detrended = _flag(sp, "highpassDesign") and \
            concat_detrended(ci, scan_filter_type(v, s, group, ci))
        projected = _flag(sp, "projectOutGlobalComponent") and "projection" in ci and \
            any(not is_empty(p) for p in _cell_list(ci["projection"]))
        if detrended or projected:
            out.append(s)
    if not out:
        return ""
    return ("scan " if len(out) == 1 else "scans ") + ", ".join(str(s) for s in out)
