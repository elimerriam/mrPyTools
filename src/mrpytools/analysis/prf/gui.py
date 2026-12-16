"""pRFv2's ``pRFGUI.m``: the parameter dialog of the pRF analysis, its 'Continue existing
analysis?' dialog, the read-only parameter display of an existing analysis (its guiFunction:
Analysis > View/Modify Params & Recompute), and the dialog's two buttons, Display stimulus
(pRFGUIDispStimulus: the stimulus images in mlrVol) and Display HDR (pRFGUIDispHDR: the gamma
function, as a figure).

``pRFGUI(params=None, groupNum=None, defaultParams=0, scanList=None, v=None,
pRFFitParamsOnly=0)`` has MATLAB's arguments:

* with ``params``: dispParams -- the analysis' parameters in a read-only dialog 'pRF parameters'
  -- and None (MATLAB's pRFGUI returns ``[]`` then: View/Modify Params & Recompute only shows);
* otherwise, when the view holds an analysis (MATLAB's list puts the current analysis' name on
  top of the pRF analyses' -- also when it is no pRF analysis, as MATLAB's putOnTopOfList adds
  it) and not ``defaultParams``: the 'Continue existing analysis?' dialog (continueAnalysis,
  continueWhich, restrict); continuing returns the old analysis' params with the new restrict,
  ``mergeAnalysis`` and the voxels it computed (``computedVoxels``);
* then 'Set pRF parameters' (or its defaults, mrParamsDefault, with ``defaultParams``): groupName,
  saveName, restrict (None, every flat and surface base, 'Base: ALL' with two or more, every ROI;
  the current base and ROI on top), mrPyTools' numWorkers (:func:`num_workers_row`) and pRFFit's
  rows -- rfType, betaEachScan, algorithm,
  defaultConstraints, prefitOnly, quickPrefit, verbose, yFlipStimulus, xFlipStimulus,
  timeShiftStimulus, Display stimulus with dispStimScan, mrPyTools' hrfType
  (:func:`hrf_type_row`), the HDR's timelag, tau, exponent,
  diffOfGamma, amplitudeRatio, timelag2, tau2, exponent2, Display HDR, saveStimImage,
  recomputeStimImage, applyFiltering, stimImageDiffTolerance, crossval, and mrPyTools'
  crossvalFolds and crossvalFullFit (:func:`crossval_rows`); ``pRFFitParamsOnly``
  shows only pRFFit's rows and returns them as they are (pRFFit's interrogator asks so);
* the view goes to the chosen group (viewSet groupName, as MATLAB's), the scans are
  ``scanList``, all of them with ``defaultParams``, or chosen (selectScans' 'Choose scans'), and
  the rows from rfType on move into ``params.pRFFit`` (with MATLAB's empty ``paramInfo`` there:
  pRFGUI.m:195-196 truncates params.paramInfo before it copies the rest).

Fixed (docs/differences.md, "pRF analysis (v2)"): continuing an analysis that is no pRF analysis (the
current analysis MATLAB lists) stops with a message instead of MATLAB's error in pRF. And
Display stimulus shows the images as the fit uses them -- as they were presented, a clockwise
wedge turning clockwise in mlrVol --, where MATLAB's pRFGUIDispStimulus flips them in y once
more and shows them upside down (the user's request of 2026-12-09; ``matlab=True`` -- pRFGUI's
keyword, which reaches the button -- keeps MATLAB's flip and message: :func:`stimulus_volume`).

mrPyTools' own (docs/differences.md, "pRFGUI"): the numWorkers row after restrict -- the worker
processes of the fits, 1 to this computer's cores, which its help names; the value chosen is
kept for the session (the preference ``pRFNumWorkers``, never saved) and is not kept in the
analysis (the driver leaves the field and its paramInfo row out). A row MATLAB's dialog does not
have: a departure from the rule agreed with the user, "same controls and rows" (HANDOFF.md,
"Decisions agreed with the user"). And the rfType popup's last choices, 'gaussian-elliptical'
and 'divNorm-neural' (:data:`PORT_ONLY_RF_TYPES`, after MATLAB's seven in their order; the row's
help says what they are: :data:`ELLIPTICAL_HELP`, :data:`DIVNORM_NEURAL_HELP`): the port's own
elliptical pRF (docs/differences.md, "the port's own rfType 'gaussian-elliptical'") and divNorm
with the division before the HRF (docs/differences.md, "the port's own rfType
'divNorm-neural'"). And pRFFit's row hrfType (:func:`hrf_type_row`,
:data:`PORT_ONLY_FIT_ROWS`), just before the HDR's rows (timelag ...): 'canonical' -- pRFv2's
gamma HRF, the default -- or 'GLMsingle library' -- each voxel's HRF chosen from GLMsingle's 20
(docs/differences.md, "the port's own HRF option 'GLMsingle library'"). Unlike numWorkers it
changes what is computed, so it moves into ``params.pRFFit`` with MATLAB's rows and the analysis
keeps it; the read-only display shows it ('canonical' for an analysis without the field, as
MATLAB makes them), and pRFFitParamsOnly's dialog (pRFFit's interrogator, Shift) has it too. And
pRFFit's row nestedStart (:func:`nested_start_row`, :data:`PORT_ONLY_FIT_ROWS`), right after
quickPrefit: 'auto' (the default: on for 'divNorm-neural' with levenberg-marquardt or
nelder-mead-bnd, off with plain nelder-mead and for every other rfType), 'on' or
'off' -- whether a model that contains the circular Gaussian is also fitted from the Gaussian's
fitted point (docs/differences.md, "the port's own option nestedStart"); it moves into
``params.pRFFit`` and the analysis keeps it, the read-only display shows it ('auto' for params
without it), pRFFitParamsOnly's dialog does not (pRFFit's interrogator fits from the usual start
only). And the cross-validated mode (driver.py, "Cross-validation"): MATLAB's crossval row --
which MATLAB's pRF ignores, only pRFv2's cluster split runner reading it -- turns it on, its help
(:data:`CROSSVAL_HELP`) saying what the port does, and two rows of the port's own right after it,
contingent on it (:func:`crossval_rows`): crossvalFolds (the number of folds, 4 by default) and
crossvalFullFit (also the fit of all runs, on by default); they move into ``params.pRFFit``, the
analysis keeps them ([] while crossval is unticked, as MATLAB's dialog leaves a row contingent on
an unticked box), pRFFitParamsOnly's dialog does not show them.
"""

from __future__ import annotations

import functools

import numpy as np

from ...core.mlr import mlr
from ...core.mrinit import put_on_top_of_list
from ...core.paramsinfo import mr_params_default, mr_params_get
from ...core.view import view_get, view_set
from ...io.matfile import MatOpaque, MatStruct, is_empty
from ...mlab import as_cell_items, mround
from . import hrflibrary as HL

__all__ = ["pRFGUI", "prf_gui", "restrict_choices", "prf_analyses", "fit_params_info",
           "top_params_info", "num_workers_row", "hrf_type_row", "continue_params_info",
           "disp_params", "disp_params_info", "disp_hdr", "hdr_figure", "disp_stimulus",
           "stimulus_volume", "recompute_prf", "FIT_PARAM_NAMES", "MATLAB_FIT_PARAM_NAMES",
           "PORT_ONLY_ROWS", "PORT_ONLY_FIT_ROWS", "DIALOG_TITLE", "CONTINUE_TITLE",
           "DISPLAY_TITLE", "HDR_WINDOW", "DISPLAY_STIMULUS_NOTE", "MATLAB_FLIP_NOTE", "RF_TYPES",
           "MATLAB_RF_TYPES", "PORT_ONLY_RF_TYPES",
           "ELLIPTICAL_HELP", "DIVNORM_NEURAL_HELP", "HRF_TYPES", "HRF_TYPE_HELP",
           "nested_start_row", "NESTED_START_CHOICES", "NESTED_START_HELP", "crossval_rows",
           "CROSSVAL_FOLDS_DEFAULT", "CROSSVAL_HELP", "CROSSVAL_FOLDS_HELP",
           "CROSSVAL_FULL_FIT_HELP"]

DIALOG_TITLE = "Set pRF parameters"
CONTINUE_TITLE = "Continue existing analysis?"
DISPLAY_TITLE = "pRF parameters"
HDR_WINDOW = "pRFGUIDispHDR"
#: what Display stimulus says before mlrVol opens (:func:`stimulus_volume`): the images as the
#: fit uses them -- as they were presented, unless the dialog's yFlipStimulus / xFlipStimulus
#: flip them -- and how mlrVol (imageOrientation 1) lays them out
DISPLAY_STIMULUS_NOTE = ("(pRFGUI) Displaying the stimulus as the fit uses it (in mlrVol's "
                         "Axial view x to the right, y up)")
#: pRFGUIDispStimulus' message (``matlab=True``), before its flip, which turns the images upside
#: down in mlrVol (pRFGetStimImageFromStimfile's own flip already makes them y up)
MATLAB_FLIP_NOTE = ("(pRFGUI) Flipping image in y dimension so that appears in mlrVol the way it "
                    "was presented")

#: MATLAB's pRFGUI's rfType choices, in its order
MATLAB_RF_TYPES = ["gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
                   "gaussian-DoG-CSS", "divNorm"]
#: the rfType choices that are mrPyTools' own, after MATLAB's: the elliptical Gaussian pRF
#: (models.py pRF_elliptical) and divNorm with the division before the HRF (models.py
#: pRF_divNormNeural); MATLAB's pRFv2 has neither model
PORT_ONLY_RF_TYPES = ("gaussian-elliptical", "divNorm-neural")
#: the rfType popup's choices: MATLAB's seven in its order, then mrPyTools' own
RF_TYPES = MATLAB_RF_TYPES + list(PORT_ONLY_RF_TYPES)
#: what the rfType row's help says of mrPyTools' own choice, after MATLAB's text (no '=' in it:
#: tests/test_prf_reference.py compares the rows' 'key=value' options with MATLAB's). Nothing
#: in it says the port's theta is AFNI's in sign or orientation on a screen (that depends on a
#: stimulus dataset's layout); on AFNI's own images they agree (validation/afni_prf6_check.sh,
#: run by the user on 2026-12-04: docs/differences.md, "The AFNI reference").
ELLIPTICAL_HELP = ("gaussian-elliptical (mrPyTools' own: MATLAB's pRFv2 cannot fit it, and its "
                   "pRFPlot and Continue cannot use the analysis) fits an elliptical gaussian "
                   "with Conv_PRF_6's parameterisation (Silson et al. 2018, corrected), in "
                   "degrees: x, y, rfWidth (the std along the minor axis), sigmaRatio (the major "
                   "std over the minor, at least 1) and theta (the major axis' angle "
                   "counter-clockwise from horizontal, in radians; its overlay in degrees). "
                   "Noise elongates the fits, with every algorithm, and small pRFs (1 deg or "
                   "less) often end as needles: read the shape only where sigmaRatio exceeds "
                   "what tools/prf_elliptical_recovery.py gives for circles with your stimulus.")
#: what the rfType row's help says of mrPyTools' own 'divNorm-neural' (after ELLIPTICAL_HELP; no
#: '=' in it, as above): what it is and why, the poles of pRFv2's divNorm with an HRF that
#: undershoots (notes/08, "divNorm with the HRF library"; docs/differences.md, "the port's own
#: rfType 'divNorm-neural'": they follow from the undershoot by arithmetic -- the convolved
#: surround drive goes negative --; the measured case is the library's: 117 of 200 V1 voxels of
#: the user's 7T session ended more than 0.005 below the nested Gaussian's r2 with
#: levenberg-marquardt and the quick prefit), that divNorm-neural's denominator stays positive
#: only while its surround gain and divisive constant are at least 0, and the algorithm --
#: measured on synthetic voxels (8-direction bars, the user's 0.15-deg pixels, Gaussian truths,
#: r2 about 0.45; 2026-12-04): plain nelder-mead ended divNorm's surround gain below 0 in 20 of 80
#: canonical fits and its denominator below 0 in 14 of 40 library fits, divNorm-neural's divisive
#: constant below 0 (the denominator crossing 0) in 5 of 160 fits; levenberg-marquardt and
#: nelder-mead-bnd, which keep the gains and constants at 0 or more, in none of 160.
DIVNORM_NEURAL_HELP = (
    "divNorm-neural (mrPyTools' own: MATLAB's pRFv2 cannot fit it, and its pRFPlot and Continue "
    "cannot use the analysis) is divNorm with the division on the neural drives before the HRF, "
    "the order of Aqil, Knapen and Dumoulin (2021) and prfpy, so that its denominator stays "
    "positive with any HRF while the surround gain is at least 0 and the divisive constant above "
    "0 (levenberg-marquardt and nelder-mead-bnd keep them from going below 0). divNorm convolves "
    "the centre and surround drives with the HRF first: with an HRF that undershoots (hrfType "
    "GLMsingle library, or diffOfGamma) its denominator can cross zero, which follows from the "
    "undershoot, and its fits can fail (measured with the GLMsingle library). nelder-mead "
    "ignores the constraints and in simulations drove the surround gain or the divisive constant "
    "of both divNorm types below zero: fit them with levenberg-marquardt or nelder-mead-bnd.")
#: pRFFit's row hrfType (mrPyTools' own): its choices, pRFv2's canonical gamma HRF (the default)
#: and GLMsingle's library (hrflibrary.HRF_TYPES)
HRF_TYPES = list(HL.HRF_TYPES)
#: the hrfType row's help (no '=' in it: tests/test_prf_reference.py compares the rows'
#: 'key=value' options with MATLAB's). The references: GLMsingle's README (Prince et al. 2022,
#: eLife 11:e77599) and the Natural Scenes Dataset its library was derived from (Allen et al.
#: 2022, Nature Neuroscience 25:116). The peaks are those of the kernels the fit uses
#: (hrflibrary.prf_library: each HRF's response to a stimulus lasting one time step of the
#: stimulus) with 1.5-s frames -- 3.4 to 6.5 s after the stimulus' onset (HRFs 18 and 19
#: together; sampled at 1.5 s: 3.0 to 7.5 s), the same at the 7T session's 1.49997 s --, not
#: GLMsingle's responses to a 0.1-s stimulus (2.7 to 5.7 s); the order is GLMsingle's.
HRF_TYPE_HELP = (
    "The hemodynamic response function of the model (mrPyTools' own row: MATLAB's pRFv2 has only "
    "its canonical HRF and ignores this setting). canonical: pRFv2's gamma function with the "
    "parameters below (timelag, tau, exponent; with diffOfGamma minus a second gamma), the same "
    "for every voxel. GLMsingle library: each voxel's HRF is one of the 20 HRFs of GLMsingle's "
    "library (Prince et al. 2022, eLife), derived from the Natural Scenes Dataset (Allen et al. "
    "2022, Nature Neuroscience), chosen by the prefit, which is evaluated with every HRF, and "
    "checked again after the fit (a better HRF at the fitted parameters: the fit is redone once "
    "with it). The analysis then has the overlay hrfIndex (1 to 20 in GLMsingle's order, from "
    "the earliest-peaking HRF to the latest: as the fit uses them, the responses to one frame "
    "of the stimulus peak 3.4 to 6.5 s after its onset with frames of 1.5 s), and timelag, "
    "tau, exponent, diffOfGamma and the second gamma's rows are unused. Not with rfType "
    "gaussian-hdr, which fits its own HRF. MATLAB's pRFPlot and Continue would compute such an "
    "analysis' voxels with the canonical HRF.")
#: pRFFit's row nestedStart (mrPyTools' own): its choices (fit.NESTED_START_VALUES), 'auto' the
#: default
NESTED_START_CHOICES = ["auto", "on", "off"]
#: the nestedStart row's help (no '=' in it, as above). The evidence: notes/08 (the
#: model-recovery simulation of 2026-12-04: divNorm-neural's training fits ended below the
#: Gaussian it contains in 33 of 400 folds of Gaussian truths with the quick prefit); the cost:
#: the driver's (one Gaussian fit and a second fit of the model per voxel -- with the library the
#: second end's re-check of the 20 HRFs --; the Gaussian's own prefit once per scan, 20 x 7623 x
#: 1244 x 4 bytes = 0.76 GB for the library's full prefit on the user's concatenation); 'auto'
#: off with plain nelder-mead: driver.NESTED_AUTO_OFF_NOTE (its nested point's surround gain 0 is
#: the bound nelder-mead ignores; from there the kept fits of 30 Gaussian voxels had negative
#: surround gains in 10-14 against 1-6 without the nested start).
NESTED_START_HELP = (
    "Where the nonlinear fit starts (mrPyTools' own row: MATLAB's pRFv2 ignores this setting). "
    "A model that contains the circular gaussian as a special case (divNorm and divNorm-neural "
    "at surround gain 0, gaussian-css at exponent 1, gaussian-DoG-CSS at surround amplitude 0 "
    "and exponent 1, gaussian-diffs and gaussian-divs at surround gain 0, gaussian-hdr with the "
    "canonical HRF, gaussian-elliptical as a circle) can end its fit in a local optimum below "
    "that gaussian. on: each voxel is fitted as a gaussian first (with the model's HRF), then the "
    "model from its usual start and from the gaussian's fitted point, and the better fit is "
    "kept, so that no fit ends below the gaussian (the analysis' d.nestedStartWon says which "
    "start's fit was kept); with the GLMsingle library both fits are checked against the 20 "
    "HRFs before they are compared. It costs a gaussian fit and a second fit of the model per "
    "voxel (roughly twice the time) and the gaussian's own prefit once per scan (with the "
    "GLMsingle library and the full prefit 0.76 GB on a concatenation of 1244 frames). With "
    "nelder-mead, which ignores constraints, fits from a nested point on a bound (a surround gain "
    "of 0) can walk into negative surround gains: the run then warns. auto (the default): on for "
    "divNorm-neural with levenberg-marquardt or nelder-mead-bnd, as its fits ended below the "
    "gaussian it contains in 33 of 400 folds of a simulation (notes/08), off for it with "
    "nelder-mead (said), off for every other rfType, so that MATLAB's models are fitted as "
    "MATLAB fits them. off: the usual start only. Not used by prefitOnly, nor by pRFFit's "
    "interrogator and pRFPlot's fit of a voxel the analysis does not hold.")
ALGORITHMS = ["nelder-mead", "levenberg-marquardt", "nelder-mead-bnd"]
#: the crossvalFolds row's default: 4 folds (the user's decision of 2026-12-04, notes/08)
CROSSVAL_FOLDS_DEFAULT = 4
#: the crossval row's help (MATLAB's "Check this to run leave-one-run-out cross-validation.",
#: which only pRFv2's cluster split runner reads -- MATLAB's pRF ignores the box --, says what
#: the port's mode does instead; no '=' in it, as above). The mode: driver.py, "Cross-validation"
CROSSVAL_HELP = (
    "Check this to cross-validate the fits across runs (in mrPyTools; MATLAB's pRF ignores this "
    "box, which only pRFv2's cluster split runner reads). The runs of the concatenation are "
    "split into crossvalFolds folds, each holding out runs of every stimulus type and direction "
    "as their stimfiles name them; each fold fits every voxel on the other runs -- the prefit, "
    "the fit and, with the GLMsingle library, the HRF -- and predicts the runs it holds out with "
    "the amplitude of that fit. The analysis then has the overlays cvR2 (the variance of the "
    "held-out runs the predictions explain, pooled over all of them, which can be negative) and "
    "cvr (the correlation of the held-out runs with their predictions), and keeps each fold's "
    "parameters and each held-out run's scores in d.crossValidation: models with different "
    "numbers of parameters are compared by how well they predict runs they were not fitted on. "
    "With as many folds as runs this is leave-one-run-out cross-validation. Only for a "
    "concatenation of runs, and not with prefitOnly or betaEachScan.")
#: the crossvalFolds row's help (no '=' in it)
CROSSVAL_FOLDS_HELP = (
    "The number of folds of the cross-validation (mrPyTools' own row), at least 2 and at most "
    "the number of runs: each fold holds out about runs/folds runs, spread over the stimulus "
    "types and directions (8 runs of 4 wedge or ring runs and 4 bar runs in 4 folds: each fold "
    "holds out one of each). Each fold costs roughly a fit of the runs it trains on. A script "
    "may give the folds themselves: a list of the runs each fold holds out.")
#: the crossvalFullFit row's help (no '=' in it)
CROSSVAL_FULL_FIT_HELP = (
    "Also fit all runs together (mrPyTools' own row): the analysis' ordinary overlays -- r2, "
    "polarAngle, eccentricity, rfHalfWidth -- and each voxel's fit for pRFPlot, exactly as "
    "without cross-validation. Unticked, only the folds are fitted: the ordinary overlays stay "
    "empty and pRFPlot has no fit to show.")


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else default


def _get(s, name, default=None):
    if s is None:
        return default
    if isinstance(s, dict):
        return s.get(name, default)
    try:
        return s[name] if name in s else default
    except TypeError:
        return getattr(s, name, default)


# ==============================================================================================
# the rows
# ==============================================================================================
def restrict_choices(v) -> list:
    """The restrict popup's entries: 'None', 'Base: <name>' for every flat or surface base,
    'Base: ALL' when there are two or more, 'ROI: <name>' for every ROI; the current base (if it
    is one of them) and then the current ROI put on top."""
    restrict = ["None"]
    put_on_top = []
    n_bases = 0
    cur_base = view_get(v, "curBase")
    for i_base in range(1, int(view_get(v, "numBase") or 0) + 1):
        btype = _num(view_get(v, "baseType", i_base), 0)
        if btype > 0:
            restrict.append(f"Base: {view_get(v, 'baseName', i_base)}")
            if cur_base is not None and _num(cur_base) == i_base:
                if put_on_top:
                    put_on_top[0] = restrict[-1]
                else:
                    put_on_top.append(restrict[-1])
            n_bases += 1
    if n_bases >= 2:
        restrict.append("Base: ALL")
    roi_names = view_get(v, "roiNames") or []
    cur_roi = view_get(v, "curROI")
    cur = np.ravel(np.asarray(cur_roi, dtype=float)) if cur_roi is not None \
        and not is_empty(cur_roi) else np.zeros(0)
    for i_roi, name in enumerate(roi_names, start=1):
        restrict.append(f"ROI: {name}")
        if cur.size and np.all(cur == i_roi):           # (if iRoi == curROI)
            put_on_top.append(restrict[-1])
    for top in put_on_top:
        restrict = put_on_top_of_list(top, restrict)
    return list(restrict)


def prf_analyses(v) -> list:
    """The analyses pRFGUI offers to continue: the view's pRF analyses ('pRFAnal'), with the
    current analysis' name put on top -- by putOnTopOfList, which adds it when it is not one of
    them (MATLAB's list then names a correlation analysis too)."""
    names = view_get(v, "analysisNames") or []
    out = []
    for i, name in enumerate(names, start=1):
        if view_get(v, "analysisType", i) == "pRFAnal":
            out.append(name)
        out = list(put_on_top_of_list(view_get(v, "analysisName"), out))
    return out


def top_params_info(v, group_num=None) -> list:
    """The dialog's top rows: MATLAB's groupName (the given group on top), saveName and
    restrict, then mrPyTools' own numWorkers (:func:`num_workers_row`)."""
    group_names = list(put_on_top_of_list(view_get(v, "groupName", group_num),
                                          view_get(v, "groupNames") or []))
    return [
        ["groupName", group_names, "Name of group from which to do pRF analysis"],
        ["saveName", "pRF", "File name to try to save as"],
        ["restrict", restrict_choices(v), "Restrict to the analysis to some subset of voxels. "
         "If you choose a base anatomy then it will restrict to the voxels that are on the base. "
         "If you choose an roi it will restrict the analysis to the voxels in the roi"],
        num_workers_row(),
    ]


#: the rows of the main dialog that are mrPyTools' own, not MATLAB's pRFGUI's
PORT_ONLY_ROWS = ("numWorkers",)


def num_workers_row() -> list:
    """mrPyTools' row after restrict: numWorkers, the worker processes of the fits (MATLAB's
    parfor uses the open parallel pool) -- 1 to this computer's usable cores, by default the
    preference ``pRFNumWorkers`` (the value chosen last in this session: :func:`pRFGUI` sets it,
    unsaved) within them, else all of them; the help names the computer's cores (core/cpus.py).
    A top-level param, so it never reaches pRFFit; the driver reads it and leaves it out of the
    analysis (driver.py _analysis_params)."""
    from ...core import cpus
    from .driver import NUM_WORKERS_PARAM, default_workers
    info = cpus.cpu_info()
    n_max = info.usable
    default = min(max(default_workers(), 1), n_max)
    return [NUM_WORKERS_PARAM, float(default), f"minmax=[1 {n_max}]", "incdec=[-1 1]", "round=1",
            "Number of processes that fit the voxels at the same time (this computer: "
            f"{info.text}). Any number gives the same results; fewer keep the computer more "
            "responsive."]


#: the rows of pRFFit's part of the dialog that are mrPyTools' own, not MATLAB's pRFGUI's, in
#: the dialog's order: they change what is computed, so -- unlike :data:`PORT_ONLY_ROWS` -- they
#: move into ``params.pRFFit`` with MATLAB's rows and the analysis keeps them
PORT_ONLY_FIT_ROWS = ("nestedStart", "hrfType", "crossvalFolds", "crossvalFullFit")
#: the rows pRFFitParamsOnly's dialog (pRFFit's interrogator: one voxel, from the usual start,
#: on every run) leaves out
_NOT_FOR_ONE_VOXEL = ("nestedStart", "crossvalFolds", "crossvalFullFit")


def nested_start_row() -> list:
    """mrPyTools' row of pRFFit right after quickPrefit: nestedStart, a popup of
    :data:`NESTED_START_CHOICES` -- 'auto' (the default: on for 'divNorm-neural' with
    levenberg-marquardt or nelder-mead-bnd, off with plain nelder-mead and for every other
    rfType), 'on', 'off' (docs/differences.md, "the port's own option nestedStart") --, its
    help :data:`NESTED_START_HELP`. It moves into ``params.pRFFit`` (the driver reads it; the
    worker processes get it with the rest of fitTypeParams) and stays with the analysis.
    pRFFitParamsOnly's dialog (pRFFit's interrogator, which fits from the usual start only) does
    not show it."""
    return ["nestedStart", list(NESTED_START_CHOICES), NESTED_START_HELP]


def hrf_type_row() -> list:
    """mrPyTools' row of pRFFit just before the HDR's rows (timelag ...): hrfType, a popup of
    :data:`HRF_TYPES` -- 'canonical' (pRFv2's gamma HRF, the default) or 'GLMsingle library'
    (each voxel's HRF chosen from GLMsingle's 20: docs/differences.md, "the port's own HRF
    option 'GLMsingle library'") --, its help :data:`HRF_TYPE_HELP`. It moves into
    ``params.pRFFit`` (pRFFit's fitParams.hrfType, which the worker processes get with the
    rest of fitTypeParams) and stays with the analysis."""
    return ["hrfType", list(HRF_TYPES), HRF_TYPE_HELP]


def crossval_rows() -> list:
    """mrPyTools' two rows of pRFFit right after crossval, both contingent on it (MATLAB's
    dialog leaves such rows [] while their box is unticked, as diffOfGamma's): crossvalFolds --
    the folds, :data:`CROSSVAL_FOLDS_DEFAULT` by default, a whole number from 2 (the driver
    refuses more folds than the scan's runs) -- and crossvalFullFit -- also the fit of all runs,
    on by default --, their help :data:`CROSSVAL_FOLDS_HELP` and :data:`CROSSVAL_FULL_FIT_HELP`.
    They move into ``params.pRFFit`` (the driver reads them) and stay with the analysis.
    pRFFitParamsOnly's dialog (pRFFit's interrogator, which fits one voxel on every run) does not
    show them."""
    return [["crossvalFolds", CROSSVAL_FOLDS_DEFAULT, "minmax=[2 inf]", "incdec=[-1 1]",
             "round=1", CROSSVAL_FOLDS_HELP, "contingent=crossval"],
            ["crossvalFullFit", True, "type=checkbox", CROSSVAL_FULL_FIT_HELP,
             "contingent=crossval"]]


def fit_params_info(v=None, *, matlab=False) -> list:
    """pRFFit's rows, from rfType to crossval (pRFGUI.m:119-148), with mrPyTools' nestedStart
    (:func:`nested_start_row`) right after quickPrefit and hrfType (:func:`hrf_type_row`) just
    before the HDR's rows; the Display stimulus button and dispStimScan only with a view. The
    button shows the images as the fit uses them, y up; ``matlab``: as MATLAB's, flipped upside
    down (:func:`stimulus_volume`)."""
    rows = [
        ["rfType", list(RF_TYPES), "Type of pRF fit. Gaussian fits a gaussian with x,y,width as "
         "parameters to each voxel. gaussian-hdr fits also the hemodynamic response with the "
         "parameters of the hdr as below. gaussian-css incorporates a compressive spatial "
         "summation exponent non-linearity when calculating neuron response, gaussian-diffs "
         "calculates response as the difference between a center and a surround gaussians. "
         "gaussian-divs takes the quotient of center and surround gaussians. "
         + ELLIPTICAL_HELP + " " + DIVNORM_NEURAL_HELP],
        ["betaEachScan", False, "type=checkbox", "Compute a separate beta weight (scaling) for "
         "each scan in the concanetation. This may be useful if there is some reason to believe "
         "that different scans have different magnitude responses, this will allow the fit to "
         "scale the magnitude for each scan"],
        ["algorithm", list(ALGORITHMS), "Which algorithm to use for optimization. "
         "Levenberg-marquardt seems to get stuck in local minimum, so the default is "
         "nelder-mead. However, levenberg-marquardt can set bounds for parameters, so may be "
         "better for when you are trying to fit the hdr along with the rf, since the hdr "
         "parameters can fly off to strange values."],
        ["defaultConstraints", 1, "type=checkbox", "Sets how to constrain the search (i.e. what "
         "are the allowed range of stimulus parameters). The default is to constrain so that the "
         "x,y of the RF has to be within the stimulus extents (other parameter constrains will "
         "print to the matlab window). If you click this off a dialog box will come up after the "
         "stimulus has been calculated from the stimfiles allowing you to specify the "
         "constraints on the parameters of the model. You may want to custom constrain the "
         "parameters if you know something about the RFs you are trying to model (like how big "
         "they are) to keep the nonlinear fits from finding unlikely parameter estimates. Note "
         "that nelder-mead is an unconstrained fit so this will not do anything."],
        ["prefitOnly", False, "type=checkbox", "Check this if you want to ONLY do a prefit and "
         "not optimize further. The prefit computes a preset set of model parameters "
         "(x,y,rfHalfWidth) and picks the one that produces a mdoel with the highest correlation "
         "with the time series. You may want to do this to get a quick but accurate fit so that "
         "you can draw a set of ROIs for a full analysis"],
        ["quickPrefit", False, "type=checkbox", "Check this if you want to do a quick prefit - "
         "this samples fewer x,y and rfWidth points. It is faster (especially if coupled with "
         "prefitOnly for a fast check), but the optimization routines may be more likely to get "
         "trapped into local minima or have to search a long time for the minimum"],
        nested_start_row(),                     # (mrPyTools' own: after quickPrefit)
        ["verbose", True, "type=checkbox", "Display verbose information during fits"],
        ["yFlipStimulus", 0, "type=checkbox", "Flip the stimulus image in the y-dimension. "
         "Useful if the subject viewed a stimulus through a mirror which caused the stimulus to "
         "be upside down in the y-dimension"],
        ["xFlipStimulus", 0, "type=checkbox", "Flip the stimulus image in the x-dimension. "
         "Useful if the subject viewed a stimulus which was flipped in the x-dimension"],
        ["timeShiftStimulus", 0, "incdec=[-1 1]", "Time shift the stimulus, this is useful if "
         "the stimulus created is not correct and needs to be shifted in time (i.e. number of "
         "volumes)"],
    ]
    if v is not None:
        n_scans = int(view_get(v, "nScans") or 0)
        rows.append(["dispStim", 0, "type=pushbutton", "buttonString=Display stimulus",
                     "Display the stimulus for scan number: dispStimScan with the current "
                     "parameters", "callback",
                     functools.partial(_disp_stimulus_button, matlab=bool(matlab)),
                     "passParams=1", "callbackArg", v])
        rows.append(["dispStimScan", view_get(v, "curScan"), "incdec=[-1 1]",
                     f"minmax=[1 {n_scans}]", "round=1",
                     "Sets which scans stimulus will be displayed when you press Display "
                     "stimulus button"])
    rows.append(hrf_type_row())                 # (mrPyTools' own: before the HDR's rows)
    rows += [
        ["timelag", 1, "minmax=[0 inf]", "incdec=[-0.5 0.5]", "The timelag of the gamma "
         "function used to model the HDR. If using gaussian-hdr, this is just the initial value "
         "and the actual value will be fit."],
        ["tau", 0.6, "minmax=[0 inf]", "incdec=[-0.1 0.1]", "The tau (width) of the gamma "
         "function used to model the HDR. If using gaussian-hdr, this is just the initial value "
         "and the actual value will be fit."],
        ["exponent", 6, "minmax=[0 inf]", "incdec=[-1 1]", "The exponent of the gamma function "
         "used to model the HDR. This is always a fixed param."],
        ["diffOfGamma", False, "type=checkbox", "Set to true if you want the HDR to be a "
         "difference of gamma functions - i.e. have a positive and a delayed negative "
         "component"],
        ["amplitudeRatio", 0.3, "minmax=[0 inf]", "incdec=[-0.1 0.1]", "Ratio of amplitude of "
         "1st gamma to second gamma", "contingent=diffOfGamma"],
        ["timelag2", 2, "minmax=[0 inf]", "incdec=[-0.5 0.5]", "Time lag of 2nd ggamma for when "
         "you are using a difference of gamma functions", "contingent=diffOfGamma"],
        ["tau2", 1.2, "minmax=[0 inf]", "incdec=[-0.1 0.1]", "The tau (width) of the second "
         "gamma function.", "contingent=diffOfGamma"],
        ["exponent2", 6, "minmax=[0 inf]", "incdec=[-1 1]", "The exponent of the 2nd gamma "
         "function.", "contingent=diffOfGamma"],
        ["dispHDR", 0, "type=pushbutton", "buttonString=Display HDR", "Display the HDR with the "
         "current parameters", "callback", _disp_hdr_button, "passParams=1"],
        ["saveStimImage", 0, "type=checkbox", "Save the stim image back to the stimfile. This is "
         "useful in that the next time the stim image will not have to be recomputed but can be "
         "directly read from the file (it will get saved as a variable called stimImage"],
        ["recomputeStimImage", 0, "type=checkbox", "Even if there is an already computed stim "
         "image (see saveStimImage) above, this will force a recompute of the image. This is "
         "useful if there is an update to the code that creates the stim images and need to "
         "make sure that the stim image is recreated"],
        ["applyFiltering", 1, "type=checkbox", "If set to 1 then applies the same filtering that "
         "concatenation does to the model. Does not do any filtering applied by averages. If "
         "this is not a concat then does nothing besides mean subtraction. If turned off, will "
         "still do mean substraction on model."],
        ["stimImageDiffTolerance", 5, "minmax=[0 100]", "incdec=[-1 1]", "When averaging the "
         "stim images should be the same, but some times we are off by a frame here and there "
         "due to inconsequential timing inconsistenices. Set this to a small value, like 5 to "
         "ignore that percentage of frames of the stimulus that differ within an average. If "
         "this threshold is exceeded, the code will ask you if you want to continue - otherwise "
         "it will just print out to the buffer the number of frames that have the problem"],
        ["crossval", False, "type=checkbox", CROSSVAL_HELP],
    ]
    rows += crossval_rows()                     # (mrPyTools' own: after crossval)
    return rows


#: the names of pRFFit's rows, in order (with the view's two Display stimulus rows, and
#: mrPyTools' nestedStart, hrfType, crossvalFolds and crossvalFullFit: :data:`PORT_ONLY_FIT_ROWS`)
FIT_PARAM_NAMES = (
    "rfType", "betaEachScan", "algorithm", "defaultConstraints", "prefitOnly", "quickPrefit",
    "nestedStart", "verbose", "yFlipStimulus", "xFlipStimulus", "timeShiftStimulus", "dispStim",
    "dispStimScan", "hrfType", "timelag", "tau", "exponent", "diffOfGamma", "amplitudeRatio",
    "timelag2", "tau2", "exponent2", "dispHDR", "saveStimImage", "recomputeStimImage",
    "applyFiltering", "stimImageDiffTolerance", "crossval", "crossvalFolds", "crossvalFullFit")
#: MATLAB's pRFGUI's rows of pRFFit, in its order: :data:`FIT_PARAM_NAMES` without mrPyTools'
MATLAB_FIT_PARAM_NAMES = tuple(n for n in FIT_PARAM_NAMES if n not in PORT_ONLY_FIT_ROWS)


def continue_params_info(analyses, restrict_row) -> list:
    """The 'Continue existing analysis?' rows: continueAnalysis, continueWhich and the restrict
    row, both contingent on continueAnalysis."""
    return [
        ["continueAnalysis", 0, "type=checkbox", "Continue running a previously run analysis "
         "with same parameters. This is usually done on a different restriction set and will "
         "look at the old analysis to make sure not to compute voxels that have already been "
         "run. In the end will merge the analyses"],
        ["continueWhich", list(analyses), "Which analysis to continue",
         "contingent=continueAnalysis"],
        list(restrict_row) + ["contingent=continueAnalysis"],
    ]


# ==============================================================================================
# pRFGUI
# ==============================================================================================
def _ask(params_info, title, use_default):
    if use_default:
        return mr_params_default(params_info)
    values = mlr.ui.params_dialog(title, params_info, None, modal=True)
    if values is None:
        return None
    return mr_params_get(params_info, dict(values))


def _continue(v, params_info, default_params):
    """The 'Continue existing analysis?' step: the params to continue with, or None (go on to
    the main dialog), or False (MATLAB would fail: stop)."""
    analyses = prf_analyses(v)
    if not analyses or default_params:
        return None
    info = continue_params_info(analyses, params_info[2])
    cp = _ask(info, CONTINUE_TITLE, False)
    if cp is None or not _num(cp.get("continueAnalysis"), 0):
        return None
    num = view_get(v, "analysisNum", cp.continueWhich)
    a = view_get(v, "analysis", num) if num is not None else None
    if a is None or a.get("type") != "pRFAnal" or "pRFFit" not in (a.get("params") or {}):
        mlr.warn(f"(pRFGUI) {cp.continueWhich} is not a pRF analysis: it cannot be continued "
                 "(MATLAB lists the current analysis here whatever its type, and then fails)")
        return False
    params = view_get(v, "analysisParams", num)
    params = params.copy(deep=False)
    params.restrict = cp.restrict
    params.mergeAnalysis = True
    d = a.get("d")
    if d is not None and not is_empty(d):
        cells = as_cell_items(d)
        computed = []
        for i, di in enumerate(cells):
            if isinstance(di, MatStruct) and "linearCoords" in di:
                while len(computed) <= i:
                    computed.append(None)
                computed[i] = di.linearCoords
        if computed:
            out = np.empty((1, len(computed)), dtype=object)
            for i, c in enumerate(computed):
                out[0, i] = c
            params.computedVoxels = out
    return params


def _select_scans(v, title="Choose scans"):
    """selectScans(v): the scans chosen (buttondlg: none ticked at first); [] when cancelled.
    Each entry is selectScans.m's sprintf('%i:%s (%s)', ...) as MATLAB writes it
    (core/selectinlist.py scan_entry: a description [] gives '1:run01.nii (')."""
    from ...core.selectinlist import scan_entry
    n = int(view_get(v, "nScans") or 0)
    if n == 0:
        raise RuntimeError("No scans found!")
    names = [scan_entry(i, view_get(v, "description", i), view_get(v, "tSeriesFile", i))
             for i in range(1, n + 1)]
    chosen = mlr.ui.select_from_list(title, names, [])
    if not chosen:
        return []
    return [int(c) for c in chosen if 1 <= int(c) <= n]


def pRFGUI(params=None, groupNum=None, defaultParams=0, scanList=None, v=None,
           pRFFitParamsOnly=0, *, matlab=False):
    """``params = pRFGUI('params',..,'groupNum',..,'defaultParams',..,'scanList',..,'v',v,
    'pRFFitParamsOnly',..)`` (module docstring): the params struct or None (cancelled, or a
    display of ``params``). ``matlab`` reaches the dialog's Display stimulus button
    (:func:`fit_params_info`: MATLAB's images, upside down)."""
    from ...core.view import delete_view, new_view
    if params is not None:
        disp_params(params)
        return None
    delete_on_exit = False
    if v is None:
        v = new_view()
        delete_on_exit = True
    try:
        info = []
        if not pRFFitParamsOnly:
            info = top_params_info(v, groupNum)
            cont = _continue(v, info, defaultParams)
            if cont is False:
                return None
            if cont is not None:
                return cont
        n_top = len(info)
        info = info + fit_params_info(v, matlab=matlab)
        if pRFFitParamsOnly:
            # (pRFFit's interrogator fits one voxel from the usual start, on every run: no
            # nestedStart row, no cross-validation rows)
            info = [row for row in info if row[0] not in _NOT_FOR_ONE_VOXEL]
        params = _ask(info, DIALOG_TITLE, bool(defaultParams))
        if params is None:
            return None
        if pRFFitParamsOnly:
            return params
        if not defaultParams:
            _remember_num_workers(params)
        view_set(v, "groupName", params.groupName)
        if scanList is not None and not is_empty(scanList):
            scans = [int(s) for s in np.ravel(np.asarray(scanList, dtype=float))]
        elif defaultParams:
            scans = list(range(1, int(view_get(v, "nScans") or 0) + 1))
        else:
            scans = _select_scans(v)
        if not scans:
            return None
        params.scanNum = np.asarray(scans, dtype=float).reshape(1, -1)
        return _split_fit_params(params, info, n_top)
    finally:
        if delete_on_exit:
            delete_view(v)


#: snake_case name of :func:`pRFGUI`
prf_gui = pRFGUI


def _remember_num_workers(params):
    """The numWorkers chosen in the dialog kept for this session as the preference
    ``pRFNumWorkers`` -- the next dialog shows it, a continued run (which asks no numWorkers)
    uses it -- and never saved (~/.mrDefaults.mat is MATLAB's)."""
    from ...core.prefs import set_pref
    from .driver import NUM_WORKERS_PARAM, _positive_count
    n = _positive_count(_get(params, NUM_WORKERS_PARAM))
    if n is not None:
        set_pref("pRFNumWorkers", float(n), save=False)


def _split_fit_params(params, info, n_top):
    """pRFGUI.m:184-199: the rows from rfType on move into ``params.pRFFit``; params.paramInfo
    keeps the first rows, and pRFFit's paramInfo is the empty rest of the truncated list (MATLAB's
    order of the two assignments)."""
    out = MatStruct()
    fit = MatStruct()
    moving = False
    names = [r[0] for r in info]
    for name in list(params.keys()):
        if name in names and names.index(name) >= n_top:
            continue
        out[name] = params[name]
    for i, name in enumerate(names):
        if moving or name == "rfType":
            fit[name] = params[name] if name in params else None
            moving = True
            if name == "rfType":
                pi = params.get("paramInfo")
                kept = list(as_cell_items(pi))[:i] if pi is not None else []
                cell = np.empty((1, len(kept)), dtype=object)
                for k, row in enumerate(kept):
                    cell[0, k] = row
                out.paramInfo = cell
                fit.paramInfo = np.empty((1, 0), dtype=object)
    out.pRFFit = fit
    return out


# ==============================================================================================
# dispParams and View/Modify Params
# ==============================================================================================
def _row_list(row) -> list:
    if isinstance(row, np.ndarray) and row.dtype == object:
        return list(row.ravel(order="F"))
    return list(row)


def disp_params_info(params) -> list:
    """dispParams' rows: the analysis' top rows (paramInfo) with their values, then every field of
    ``params.pRFFit`` but paramInfo, dispHDR and dispStim -- all not editable. mrPyTools' own
    rows (:data:`PORT_ONLY_ROWS`: numWorkers, which an analysis never keeps) are not shown, also
    for params straight from the dialog. pRFFit's hrfType (mrPyTools' own, which the analysis
    keeps: :data:`PORT_ONLY_FIT_ROWS`) is shown in its place -- as 'canonical', what such params
    mean, before timelag for params without the field (MATLAB's analyses, old scripts) --, and so
    is its nestedStart: as 'auto', what such params mean (the driver's default), after
    quickPrefit (the fits' d.nestedStartWon says whether a nested start was used)."""
    rows = []
    pinfo = params.get("paramInfo") if isinstance(params, MatStruct) else None
    if pinfo is not None and not is_empty(pinfo):
        for row in as_cell_items(pinfo):
            r = _row_list(row)
            if r and isinstance(r[0], str) and r[0] in params and r[0] not in PORT_ONLY_ROWS:
                r = [x for x in r if not isinstance(x, MatOpaque)]
                r[1] = params[r[0]]
                rows.append(r + ["editable=0"])
    fit = params.get("pRFFit") if isinstance(params, MatStruct) else None
    if fit is not None and not is_empty(fit):
        fit = fit if isinstance(fit, MatStruct) else list(fit)[0]
        names = [name for name in fit.keys() if name not in ("paramInfo", "dispHDR", "dispStim")]
        added = {}
        if "nestedStart" not in names:
            names.insert(names.index("quickPrefit") + 1 if "quickPrefit" in names
                         else len(names), "nestedStart")
            added["nestedStart"] = "auto"
        if "hrfType" not in names:
            names.insert(names.index("timelag") if "timelag" in names else len(names), "hrfType")
            added["hrfType"] = HL.CANONICAL
        for name in names:
            value = added[name] if name in added else fit[name]
            rows.append([name, value, "editable=0"])
    return rows


def disp_params(params):
    """dispParams(params): the read-only 'pRF parameters' dialog. Returns None (MATLAB's
    ``retval = []``)."""
    mlr.ui.params_dialog(DISPLAY_TITLE, disp_params_info(params), None, modal=True)
    return None


def recompute_prf(v, analysis, runner=None):
    """Analysis > View/Modify Params & Recompute for a pRF analysis: MATLAB evals its guiFunction
    with its params -- ``pRFGUI('params',params)`` --, which shows them read-only and returns
    ``[]``, so nothing is computed. Returns None."""
    return pRFGUI(params=analysis.params)


# ==============================================================================================
# the two buttons
# ==============================================================================================
def hdr_figure(params):
    """pRFGUIDispHDR's figure: the HDR -- thisGamma (t = 0:0.1:25) with timelag, tau, exponent,
    less the second gamma for diffOfGamma, normalised to its maximum -- 'k.-', its parameters in
    the title. A FigureSpec for the named window 'pRFGUIDispHDR'."""
    from ...mlab import mcolon
    from ...plot.figure import BLACK, FigureSpec, Panel, Trace
    from .hrf import this_gamma
    t = mcolon(0, 0.1, 25).ravel()
    p = {k: _num(_get(params, k)) for k in ("timelag", "tau", "exponent", "amplitudeRatio",
                                            "timelag2", "tau2", "exponent2")}
    hdr = this_gamma(t, 1, p["timelag"], 0, p["tau"], p["exponent"])
    title = "(timelag: %s tau: %s exponent: %s)" % (_mlrnum2str(p["timelag"]),
                                                     _mlrnum2str(p["tau"]),
                                                     _mlrnum2str(p["exponent"]))
    if _num(_get(params, "diffOfGamma"), 0):
        hdr = hdr - this_gamma(t, p["amplitudeRatio"], p["timelag2"], 0, p["tau2"],
                               p["exponent2"])
        title = "%s - %s x (timelag2: %s tau2: %s exponent2: %s)" % (
            title, _mlrnum2str(p["amplitudeRatio"]), _mlrnum2str(p["timelag2"]),
            _mlrnum2str(p["tau2"]), _mlrnum2str(p["exponent2"]))
    hdr = np.asarray(hdr, dtype=float) / np.max(hdr)
    panel = Panel(0, 0, title=title, xlabel="Time (sec)", ylabel="Amplitude",
                  traces=[Trace(t, hdr, style="linepoints", color=BLACK, symbol=".")])
    return FigureSpec(HDR_WINDOW, 1, 1, [panel])


def _mlrnum2str(x) -> str:
    """mrTools' mlrnum2str(x) (io/mlrimage.py: two decimals at most, trailing zeros dropped)."""
    from ...io.mlrimage import mlrnum2str
    return mlrnum2str(x)


def disp_hdr(params):
    """pRFGUIDispHDR(params): shows :func:`hdr_figure` (mlrSmartfig('pRFGUIDispHDR','reuse')).
    Returns None (MATLAB's retval)."""
    mlr.ui.show_figure(hdr_figure(params), name=HDR_WINDOW)
    return None


def _disp_hdr_button(params):
    try:
        disp_hdr(params)
    except Exception as e:  # noqa: BLE001  (a button's error must not close the dialog)
        from ...core.ui import report_error
        report_error(e, "(pRFGUI) Display HDR")
    return None


def stimulus_volume(v, params, *, matlab=False):
    """What pRFGUIDispStimulus shows: the stimulus of scan ``params.dispStimScan`` with the
    dialog's flips and time shift (pRFFit's justGetStimImage -- its stim cell), the runs'
    images concatenated in time, x by y by frame -- by default as the fit uses them, so that
    mlrVol (imageOrientation 1: the first index to the right, the second upwards in its view
    Axial) shows them as they were presented, y up (:data:`DISPLAY_STIMULUS_NOTE` said).
    ``matlab``: flipped in y with MATLAB's message (:data:`MATLAB_FLIP_NOTE`), as
    pRFGUIDispStimulus does -- mlrImageXform 'flipY' after pRFGetStimImageFromStimfile's own
    flip, which already makes the images y up: mlrVol then shows them upside down, a clockwise
    wedge turning counter-clockwise (docs/differences.md, "pRFGUI"). None when there is no
    stimulus. The dialog's saveStimImage writes the drawn images into the stimfiles as MATLAB's
    does -- except in a window opened read-only, where the save is refused before anything is
    drawn (stimulus.py get_stim) and the stimulus is shown all the same."""
    from .stimulus import get_stim
    from .driver import first_fit_concat_info
    scan = int(mround(_num(_get(params, "dispStimScan"), _num(view_get(v, "curScan"), 1))))
    group_num = int(view_get(v, "curGroup"))
    fp = MatStruct()
    for k in ("xFlipStimulus", "yFlipStimulus", "timeShiftStimulus", "verbose",
              "saveStimImage", "recomputeStimImage", "stimImageDiffTolerance"):
        if _get(params, k) is not None:
            fp[k] = _get(params, k)
    fp.concatInfo = first_fit_concat_info(v, scan, group_num)
    stim = get_stim(v, scan, fp)
    if not stim:
        return None
    im = np.concatenate([np.asarray(s.im) for s in stim], axis=2)
    if matlab:
        mlr.disp(MATLAB_FLIP_NOTE)
        return np.asfortranarray(im[:, ::-1, :])
    mlr.disp(DISPLAY_STIMULUS_NOTE)
    return np.asfortranarray(im)


def disp_stimulus(v, params, *, matlab=False):
    """pRFGUIDispStimulus(v, params): the stimulus volume (:func:`stimulus_volume`; ``matlab``:
    MATLAB's, upside down) in mlrVol (``mlrVol(im,'imageOrientation=1')``). Returns None."""
    im = stimulus_volume(v, params, matlab=matlab)
    if im is not None:
        from ...plot.mlrvol import mlr_vol
        mlr_vol(im, imageOrientation=1)
    return None


def _disp_stimulus_button(v, params, *, matlab=False):
    """The Display stimulus button's callback (passParams, callbackArg the view): ``matlab``
    bound by :func:`fit_params_info` (functools.partial)."""
    try:
        disp_stimulus(v, params, matlab=matlab)
    except Exception as e:  # noqa: BLE001
        from ...core.ui import report_error
        report_error(e, "(pRFGUI) Display stimulus")
    return None
