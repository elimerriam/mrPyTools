"""The pRF analysis (pRFv2's ``pRF.m``): population receptive field fits of every voxel of a
restriction, as the analysis 'pRFAnal' with the overlays r2, polarAngle, eccentricity and
rfHalfWidth -- and, for the port's own rfType 'gaussian-elliptical', sigmaRatio, theta and
radialDeviation after them; for the port's own hrfType 'GLMsingle library', hrfIndex last --,
Analysis > "pRF Analysis (v2)" (plugins/pRFv2.py).

``pRF(v, params=None, justGetParams=0, defaultParams=0, scanList=None, groupNum=None)`` is the
MATLAB function: without params pRFGUI's dialog (analysis/prf/gui.py) asks; the params are
reconciled (defaultReconcileParams) and checked (checkPRFparams: stimImageDiffTolerance); then
it runs in the three stages of notes/05 (core/jobs.py):

* :func:`prepare_prf` (GUI thread, changes nothing): for each scan the voxels of the restriction
  (getVoxelRestriction: 'Base: <name>' -- the voxels a flat or surface base covers at cortical
  depths 0:0.1:1 --, 'Base: ALL', 'ROI: <name>', 'None'; minus the voxels a continued analysis
  computed already), the stimulus (analysis/prf/stimulus.py get_stim), pRFFit's concatInfo, the
  model's parameters and constraints -- analysis/prf/fit.py prepare_fit_constraints: the
  'Set parameter constraints' dialog when defaultConstraints is off (MATLAB asks it in pRFFit's
  first call; here before anything is computed, so that compute never asks) --, the frame period
  and junk frames, the time-series file.
* :func:`compute_prf` (worker thread; never ``mlr``, a view or Qt -- no dialog, no figure:
  dispFit is forced off): per scan pRFFit's first call (``returnPrefit``: the stimulus' extents,
  the prefit's model responses; Cancel is polled while the prefit computes), then the voxels in
  blocks of 240 -- each block's coordinates in loadROITSeries' order (sorted by x, y, z) and its
  time series read from the file (only those voxels: memory) -- fitted by analysis/prf/fit.py
  pRFFit, MATLAB's parfor, in a process pool (:class:`FitPool`: 'spawn' processes of a
  concurrent.futures ProcessPoolExecutor, used for every block of the scan, which share the
  stimulus -- models.prepare_stim's operator, made once per scan, in double for
  'levenberg-marquardt' -- and the prefit through memory-mapped files and never touch mlr, a
  view or Qt; their BLAS libraries run one thread each -- :data:`BLAS_THREAD_VARIABLES`, set
  by each process itself before numpy loads there (core/cpus.py worker_start) --, as the
  processes themselves are the parallelism; the next block's tasks are queued before a
  block's results are collected, so that the processes never wait for the blocks' turns;
  Cancel terminates the processes and installs nothing; a worker that dies (killed, out of
  memory) ends the run with an error, nothing installed; any number of workers gives the same
  numbers -- each voxel is fitted alone, in the same way; but one worker fits in the computing
  thread of this process, with this process' BLAS threads (several by default on Linux), so
  that 1 against N workers could differ at rounding level wherever a BLAS result depends on
  its threads: :class:`FitPool`), and after each block the canonical HRF model (MATLAB's
  ``global canonIdx``).
* :func:`install_prf` (GUI thread): the analysis struct, its overlays (pRF.m's four, and the
  scans' model's own: :func:`overlay_names`), saveAnalysis -- with the overwritePolicy 'Merge'
  for a continued analysis (``params.mergeAnalysis``), the merge function pRFMergeParams
  registered first where nothing registered it (a script that did not load the pRFv2 plugin:
  :func:`ensure_merge_function`) --, the redraw; returns MATLAB's ``d``.

Not MATLAB's (docs/differences.md, "pRF analysis (v2)", "pRF driver"):

* A window opened read-only (``--read-only``) refuses the analysis -- before any dialog, with a
  message in its status bar --, because it saves its analysis file into the session; MATLAB has
  no read-only mode. (Since 2026-12-02 every command that writes into the session refuses in
  such a window: plugins/registry.py ``writes_session``, io/writeguard.py.)
* ``crossval`` (pRFGUI's last row) is read only by pRFv2's cluster split runner (pRFSplit /
  pRFRunSplits, not ported), so MATLAB's pRF ignores it, and so does this one -- with a warning
  that says why.
* The worker count (MATLAB's parfor uses the open parallel pool): pRF's ``n_workers``, else
  the params' ``numWorkers`` -- pRFGUI's own row, after restrict, which the dialog remembers for
  the session in the preference ``pRFNumWorkers`` --, else that preference, else every CPU this
  process may use (core/cpus.py); 1 fits in the computing thread itself. ``numWorkers`` says how
  a run is computed, not what: it is never kept in the analysis (:func:`_analysis_params`: the
  field and its paramInfo row), so MATLAB reads a port-made analysis' params as its own. Said
  once per run, before MATLAB's '(pRF) Scan ... running on %i processor(s)': '(pRF) This
  computer has 16 cores (12 performance, 4 efficiency); fitting with up to 16 processes' (a
  scan starts at most one process per task of its first block -- none for a scan of
  :data:`CHUNK_VOXELS` voxels or fewer, which fits in the computing thread).
* MATLAB's loadROITSeries reads the whole bounding box of each block of 240 voxels (up to the
  whole time series -- 3.7 GB of the 7T concatenation as single, twice that as double); here
  only the block's voxels are read, with the same values (double, the file's scaling).
* pRFFit's scan-length warning, which every voxel's call gives, is said once per scan; the
  workers' NaN message names the group (a worker's pRFFit has no view to ask).
* Fixed by default, ``matlab=True`` reproduces MATLAB: the frame period and the junk frames of
  pRFFit's concatInfo of the scan analysed (MATLAB: the view's current scan's); the canonical
  model of the voxel found valid, with its own parameters (MATLAB uses the first voxel's -- NaN
  when that fit failed -- and stops when no voxel is valid or ``canonIdx`` runs past the voxels
  of a later scan); the returned ``d`` with its ``r2`` (MATLAB's loop over ``length(d)`` of the
  still-empty ``d`` never adds it); 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m (MATLAB's pRFv2:
  pRF_divNorm, its prfModel's catch-all; models.py DOG_CSS_MODEL), said once per run
  (models.DOG_CSS_WARNING, in prepare; with DOG_CSS_SAVE_NOTE -- MATLAB's pRFPlot and Continue
  cannot use the analysis -- when the run saves), with the sign-preserving power
  (models.DOG_CSS_LITERAL_POWER, read in prepare: the job's ``literal_power``).
* The worker processes get every choice as a value -- the model file, pRF_DoG_CSS's power,
  the fit's precision (fit.fit_in_double: fit.MATLAB_LM_SINGLE) and the objective
  (fit.LEAN_OBJECTIVE: the job's ``lean``) --, since a module switch set in the GUI process
  does not reach a spawned process.
* The stimulus' coordinates (2026-12-08, the user's decision: stimulus.py "Coordinates"): the
  reader puts x / y at the centres of the drawn pixels unless ``matlab=True`` or
  stimulus.MATLAB_STIM_COORDINATES (MATLAB's grid from edge to edge); the analysis' d.stim keeps
  what the fits used (merge.stim_grid_used: its stim structs say 'pixel centres', MATLAB's say
  nothing). One analysis holds, per scan, fits on one grid: a continued analysis fits its new
  voxels on the grid its voxels were fitted on -- MATLAB's grid for an analysis MATLAB made, or
  the port before 2026-12-08 --, said once per scan (:func:`_continue_coordinates`), and is
  refused before anything is computed when the view's analysis and its file hold fits on two
  grids; saveAnalysis' Merge refuses to join fits on two grids (merge.StimGridMismatch).
* The junk frames of the models (2026-12-08): every model drops the run's totalJunkedFrames from
  its response by default -- MATLAB's model files' own rules with ``matlab=True``
  (models.Model.junk; docs/differences.md) --, so that on runs with junk frames pRF_gaussian's
  model is not NaN and the nested start applies to every model that contains the Gaussian.
* A prefit-only run's r2 overlay and d.r (2026-12-08): what the nonlinear fit reports, at each
  voxel's prefit point, by default -- MATLAB's prefit r2 on a concatenation is some ten thousand
  times smaller (fit.py "Fixes by default"; ``matlab=True`` MATLAB's maxr^2, and maxr in every
  run's column of d.r).
* One analysis holds the fits of one model: a continued analysis (pRFGUI's 'Continue existing
  analysis?', ``params.mergeAnalysis``) fits its new voxels with the model its voxels were
  fitted with -- pRF_divNorm for a 'gaussian-DoG-CSS' analysis MATLAB made --, saying so once:
  the model of the file saveAnalysis' Merge will join them with, when the run saves and the
  file exists, else of the view's analysis. prepare refuses before anything is computed
  (:func:`_scan_models`, :func:`_refuse_other_parameters`) when the view's analysis and the
  file hold different fits, when the analysis already holds two models or parameter sets,
  when it holds another rfType's model, and when these settings give other parameters
  (gaussian-hdr with diffOfGamma switched) -- every case where the merge would refuse after
  the computation. saveAnalysis' Merge refuses to join two models' fits (merge.py), reported
  as its other refusals. MATLAB continues with whatever its settings run (and its
  pRFMergeParams then stops at params of different lengths, or mixes two models of the same
  length).
* 'gaussian-elliptical' (mrPyTools' own rfType, models.py pRF_elliptical; MATLAB's pRFv2 has no
  such model; docs/differences.md, "the port's own rfType 'gaussian-elliptical'"): its analysis
  has pRF.m's four overlays and the model's own after them (``Model.extra_overlays``:
  sigmaRatio, theta and radialDeviation, as :data:`EXTRA_OVERLAY_SPECS` shows them), the scans'
  model's only (:func:`overlay_names`: one analysis, one model). rfHalfWidth and the model's own
  overlays come from the model's ``overlay_values`` of each fit's (canonical) parameters --
  rfHalfWidth the equal-area SD rfWidth*sqrt(sigmaRatio), theta and radialDeviation in degrees;
  for the model files ``overlay_values`` gives params[2], the fit's std pRF.m stores, bit for
  bit. A run says once, at the end of prepare: when it saves, that MATLAB's pRFPlot (a voxel's
  figure) and Continue cannot use the analysis, which MATLAB loads and whose overlays it shows
  (:data:`ELLIPTICAL_SAVE_NOTE`); and, when it fits (not prefit-only), whatever the algorithm,
  that noise elongates the fitted pRFs -- small ones often end as needles -- so that the shape
  is read only above the sigmaRatio tools/prf_elliptical_recovery.py gives for circles
  (:data:`ELLIPTICAL_NOISE_WARNING`, last). Continue and saveAnalysis' Merge carry the model's
  overlays as the four (paired by name; pRFMergeParams' rule for every overlay: the new run's
  value wherever it has one, the file's elsewhere).
* 'divNorm-neural' (mrPyTools' own rfType, models.py pRF_divNormNeural: pRFv2's divNorm with the
  division on the neural drives before the HRF; docs/differences.md, "the port's own rfType
  'divNorm-neural'"): pRF.m's four overlays, as divNorm's (rfHalfWidth the centre's width,
  params[2]); a run that saves says once that MATLAB's pRFPlot and Continue cannot use the
  analysis (:data:`DIVNORM_NEURAL_SAVE_NOTE`); its Continue and saveAnalysis' Merge go by the
  saved rfType (its parameters have divNorm's names: a 'divNorm' analysis is another model,
  refused as any other). A run of pRFv2's divNorm (pRF_divNorm, whatever rfType runs it) whose
  HRF undershoots -- hrfType 'GLMsingle library', or the canonical HRF with diffOfGamma
  (:func:`hrf_undershoot`) -- says once, at the end of prepare, that its denominator can cross 0
  and that 'divNorm-neural' has no such poles while its surround gain and divisive constant are at
  least 0 (:data:`DIVNORM_UNDERSHOOT_WARNING`, naming what the run fits:
  :func:`divnorm_model_text`).
* hrfType 'GLMsingle library' (mrPyTools' own HRF option, pRFGUI's row hrfType -- params.pRFFit,
  which the worker processes get with the rest of fitTypeParams; 'canonical', pRFv2's gamma
  HRF, is the default and what params without the field mean; hrflibrary.py, fit.py;
  docs/differences.md, "the port's own HRF option 'GLMsingle library'"): each voxel's HRF is
  chosen from GLMsingle's 20 by pRFFit (the joint prefit -- HRFs x grid points x frames,
  float32, which the workers memory-map as they do the canonical prefit -- and a re-check after
  the fit). prepare refuses, before anything is computed, any other hrfType and rfType
  'gaussian-hdr' with the library (fit.LIBRARY_REFUSAL: it fits its own HRF), and a continued
  run whose hrfType is not the analysis' (one analysis holds the fits of one HRF setting:
  :func:`_scan_models`; saveAnalysis' Merge refuses the same, merge.py). Such a run's d gets
  ``hrfIndex`` (1 x voxels, each voxel's HRF, 1 to 20, NaN where no fit: the fits' hrfIndex,
  which :func:`_fit_voxels` returns as a seventh value) and ``hrfLibrary``
  (:func:`hrf_library_record`: what reproduces the kernels -- GLMsingle's
  getcanonicalhrflibrary, the library file's SHA-256, the duration and TR used, the stimulus'
  time step -- and the 20 kernels), its analysis the overlay :data:`HRF_INDEX_OVERLAY` after the
  model's (:data:`HRF_INDEX_SPEC`), and the canonical model after each block is the found
  voxel's kernel (pRFFit's getModelResponse with its hrfIndex; the search passes over the
  voxels without one, uncalled, and stops at the first voxel not fitted yet: :func:`_canonical`).
  A run that saves says once
  :data:`LIBRARY_SAVE_NOTE` (MATLAB's pRFPlot and Continue would compute the voxels with the
  canonical HRF -- not for the port's own models, whose notes say that MATLAB cannot use the
  analysis at all). With 'canonical' everything is as before: d, the overlays, the messages.
* The nested start (mrPyTools' own option, pRFGUI's row nestedStart -- params.pRFFit, kept with
  the analysis; 'auto', the default and what params without the field mean: on for the port's
  own 'divNorm-neural' with levenberg-marquardt or nelder-mead-bnd -- off with plain nelder-mead,
  which ignores the bound the nested point sits on, said once (:data:`NESTED_AUTO_OFF_NOTE`) --,
  off for every other rfType, so MATLAB's models are fitted as MATLAB fits them; 'on' -- with
  nelder-mead and a nested point on a bound a warning, :data:`NESTED_NELDER_MEAD_WARNING`;
  'off'; fit.py "The nested start", docs/differences.md "the port's own option nestedStart"):
  for a scan whose model contains the circular Gaussian in the voxels' calls
  (fit.nested_start_applies: a nested point, models.Model.nests_gaussian, and the Gaussian's
  frames), each voxel is fitted as rfType 'gaussian' first -- a normal pRFFit with the run's
  settings, the model's HRF and the model's constraints on x, y and the width
  (fit.nested_fit_type_params, nested_params_info), its own prefit computed once per scan after
  the model's (with the library the joint one: a second 0.76 GB on the user's 1,244-frame
  concatenation, also written to the pool's temporary folder when worker processes fit) --, then
  the model from its usual start and from its nested point at the Gaussian's parameters, the
  better end kept (pRFFit's ``nested``). Each scan's d then gets ``nestedStartWon``
  (:data:`NESTED_WON_FIELD`: 1 x voxels, 1 / 0 / NaN), the run says what it costs once at the
  end of prepare (:data:`NESTED_START_NOTE`), an invalid value is refused before anything is
  computed, and a continued run follows the analysis' fits where its params have no nestedStart
  (and is refused where they have one that disagrees: :func:`_continue_nested`; saveAnalysis'
  Merge refuses the same, merge.NestedStartMismatch) -- a prefit-only run never uses it, and its
  fits join either kind. A scan's prefits are let go once the scan is fitted (the pool's static
  data with them: :meth:`FitPool.close`). With 'auto' and MATLAB's models (and
  'gaussian-elliptical') nothing changes: d, the overlays, the messages.
"""

from __future__ import annotations

import concurrent.futures as _cf
import concurrent.futures.process  # noqa: F401  (_cf.process.BrokenProcessPool before any pool)
import contextlib
import math
import multiprocessing
import os
import pickle
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ... import mlab
from ...core import cpus
from ...core.jobs import Cancelled, Job, Task, check_cancelled, job_group_num, run_task
from ...core.mlr import mlr
from ...core.mlrutil import datestr_now
from ...core.prefs import get_pref
from ...core.view import to_cell, view_get, view_set
from ...io.matfile import MatStruct, is_empty
from . import hrflibrary as HL

__all__ = ["pRF", "prf", "prepare_prf", "compute_prf", "install_prf", "check_prf_params",
           "get_voxel_restriction", "prf_overlays", "first_fit_concat_info", "fit_pool", "FitPool",
           "read_voxels", "loadroitseries_order", "PRFJob", "PRFScanJob", "PRFResult",
           "PRF_VERSION", "BLOCK_SIZE", "CHUNK_VOXELS", "default_workers", "NUM_WORKERS_PARAM",
           "BLAS_THREAD_VARIABLES", "OVERLAY_NAMES", "elapsed_text", "READ_ONLY_MESSAGE",
           "BROKEN_POOL_MESSAGE", "analysis_to_continue", "continue_models", "overlay_names",
           "EXTRA_OVERLAY_SPECS", "ELLIPTICAL_SAVE_NOTE", "ELLIPTICAL_NOISE_WARNING",
           "ELLIPTICAL_FLOOR_SENTENCE", "HRF_INDEX_OVERLAY", "HRF_INDEX_SPEC",
           "LIBRARY_SAVE_NOTE", "hrf_library_record", "hrf_type_of", "DIVNORM_NEURAL_SAVE_NOTE",
           "DIVNORM_UNDERSHOOT_WARNING", "UNDERSHOOT_STEP", "hrf_undershoot", "NESTED_WON_FIELD",
           "NESTED_POINT_TEXT", "NESTED_START_NOTE", "nested_start_of", "divnorm_model_text",
           "NESTED_LIBRARY_COST", "NESTED_POOL_TEXT", "NESTED_BOUND_TEXT", "NESTED_AUTO_OFF_NOTE",
           "NESTED_NELDER_MEAD_WARNING", "MERGE_FUNCTION", "MERGE_FUNCTION_REF",
           "ensure_merge_function"]

#: pRF.m's pRFVersion
PRF_VERSION = 1
#: pRF.m's blockSize (voxels read and fitted at a time)
BLOCK_SIZE = 240
#: voxels a worker fits per task
CHUNK_VOXELS = 4
#: the params' field (pRFGUI's row of mrPyTools' own, after restrict) holding the number of
#: worker processes: read by prepare, never kept in the analysis (:func:`_analysis_params`)
NUM_WORKERS_PARAM = "numWorkers"
#: the environment variables that set the threads of numpy's BLAS library -- OpenBLAS, OpenMP
#: (OpenBLAS' OpenMP build, MKL's), MKL, macOS Accelerate (vecLib) -- and of numexpr: set in
#: each worker process by the process itself (core/cpus.py worker_start, :class:`FitPool`'s
#: ``blas_threads``)
BLAS_THREAD_VARIABLES = cpus.BLAS_THREAD_VARIABLES
#: the overlays, in pRF.m's order (a model's own follow them: :func:`overlay_names`)
OVERLAY_NAMES = ("r2", "polarAngle", "eccentricity", "rfHalfWidth")
#: the overlays a model adds to pRF.m's four (models.Model.extra_overlays, after them in the
#: model's order), each as (range, clip, colormap): pRF_elliptical's sigmaRatio -- the major SD
#: over the minor, >= 1 (1: a circle) -- from 1 to 4, MATLAB's cool(256) (cyan round to magenta
#: elongated), and its theta and radialDeviation -- degrees in [-90, 90): an orientation, an
#: axial angle -- hsv(256), whose cyclic map gives -90 and 90 (the same orientation) the same
#: colour. colormapType 'normal', interrogator pRFPlot, mergeFunction pRFMergeParams, as the four.
EXTRA_OVERLAY_SPECS = {
    "sigmaRatio": ((1.0, 4.0), (1.0, np.inf), "cool"),
    "theta": ((-90.0, 90.0), (-90.0, 90.0), "hsv"),
    "radialDeviation": ((-90.0, 90.0), (-90.0, 90.0), "hsv"),
}
#: the model of the port's own rfType 'gaussian-elliptical' (models.py; no MATLAB file)
_ELLIPTICAL = "pRF_elliptical"
#: What a run of 'gaussian-elliptical' says once when it saves its analysis (``%s``: who says it,
#: '(pRF)'), as models.DOG_CSS_SAVE_NOTE for 'gaussian-DoG-CSS'. The model is mrPyTools' own,
#: which MATLAB's pRFv2 does not have; its prfModel's catch-all runs pRF_divNorm for an rfType
#: it does not know. Read from pRFv2's code (not run in MATLAB): pRFPlot on a voxel the analysis
#: holds stops in pRF_divNorm's getFitParams (params(6) of five); on a voxel it does not hold, and
#: Continue (pRF.m:153, pRFFit's first call), divNorm's setParams gives eight parameters and
#: getRFModel an empty RF for the unknown rfType, at which the first model response stops.
#: Loading the analysis (viewSet newAnalysis: defaultReconcileParams, its overlays), pRFPlotROI's
#: circles of rfHalfWidth and View/Modify Params (pRFGUI's read-only display) depend on no model.
ELLIPTICAL_SAVE_NOTE = (
    "%s 'gaussian-elliptical' is mrPyTools' own model (pRF_elliptical), which MATLAB's pRFv2 "
    "does not have: MATLAB's pRFPlot (a voxel's figure) and its Continue cannot use the "
    "analysis this run saves (they run pRF_divNorm, its prfModel's catch-all, and stop); MATLAB "
    "loads it and shows its overlays")
#: The default floor of the minor SD (the user's decision of 2026-12-03: models.py
#: _Elliptical.limits, one stimulus pixel), in one sentence (no final period; '%' as '%%'), which
#: ends ELLIPTICAL_NOISE_WARNING (the simulations it quotes ran before the floor existed).
ELLIPTICAL_FLOOR_SENTENCE = (
    "By default levenberg-marquardt and nelder-mead-bnd keep the minor SD at one stimulus pixel "
    "or more (the constraint dialog can lower that minimum), so that their needles end as "
    "ellipses with a minor SD of about one pixel; nelder-mead ignores constraints")
#: What every run of 'gaussian-elliptical' that fits (not a prefit-only one) says once (``%s``:
#: who says it), whatever the algorithm -- last, so that the status bar keeps it. The evidence
#: (docs/differences.md, "the port's own rfType 'gaussian-elliptical'", its paragraph "The
#: application side"): tools/prf_elliptical_recovery.py, 10,440 synthetic fits with his stimuli's
#: 0.15-deg pixels and pRFGUI's full prefit -- noise-free, needles in 1 of 1400
#: levenberg-marquardt fits, 0 of 1320 nelder-mead, 0 of 800 nelder-mead-bnd; with noise of 0.5-1
#: times the signal, circles of 1-2 deg came back with median sigmaRatios from 1.06 (the
#: concatenation of eight runs, 2 deg, noise 0.5) to 3.8 (synthetic bars, 1 deg, noise 1), and
#: needles -- a minor SD under one pixel; their sigmaRatio's median 21, 72 % of them 10 or more,
#: 99 % under 500 -- in up to 76 % of the fits of pRFs of 0.5 deg, under levenberg-marquardt and
#: nelder-mead alike, on the same voxels (577 and 616 of 2560 paired fits).
ELLIPTICAL_NOISE_WARNING = (
    "%s 'gaussian-elliptical': noise elongates fitted pRFs, with every algorithm. Simulated "
    "circles of 1-2 deg came back with median sigmaRatios of 1.06-3.8 (noise 0.5-1 times the "
    "signal, r2 0.5-0.8), and up to three quarters of the pRFs of 1 deg or less as needles (a "
    "minor SD under one pixel, a sigmaRatio mostly of 10 to several hundred). Read sigmaRatio, "
    "theta and radialDeviation only where sigmaRatio exceeds what "
    "tools/prf_elliptical_recovery.py gives for circles with your stimulus and noise"
    + (". " + ELLIPTICAL_FLOOR_SENTENCE if ELLIPTICAL_FLOOR_SENTENCE else ""))
#: the overlay of an analysis fitted with hrfType 'GLMsingle library' (the port's own HRF option,
#: hrflibrary.py), after the model's: each voxel's library HRF, 1 to 20 (fit.hrfIndex; d.hrfIndex
#: holds the same values)
HRF_INDEX_OVERLAY = "hrfIndex"
#: its (range, clip, colormap): 1 to 20 -- the library's HRFs in GLMsingle's order, from the
#: earliest peak to the latest (the kernels the fit uses, each HRF's response to one stimulus
#: frame: 3.4 to 6.5 s after its onset with frames of 1.5 s; GLMsingle's responses to a 0.1-s
#: stimulus 2.7 to 5.7 s) --, MATLAB's summer(256), a sequential map (dark green the earliest
#: peak, yellow the latest) that no other pRF overlay uses; colormapType 'normal', interrogator
#: pRFPlot, mergeFunction pRFMergeParams, as the four
HRF_INDEX_SPEC = ((1.0, float(HL.LIBRARY_SIZE)), (1.0, float(HL.LIBRARY_SIZE)), "summer")
#: What a run with hrfType 'GLMsingle library' says once when it saves its analysis (``%s``: who
#: says it, '(pRF)'), as ELLIPTICAL_SAVE_NOTE -- not when its model is one of the port's own
#: (pRF_elliptical, pRF_DoG_CSS), whose own notes say that MATLAB's pRFPlot and Continue cannot
#: use the analysis at all (:data:`_MATLAB_CANNOT_USE`). Read from pRFv2's code (not run in
#: MATLAB): MATLAB's pRFFit reads none of hrfType, d.hrfIndex and d.hrfLibrary, so its pRFPlot
#: computes a stored voxel's model (getModelResponse) -- and fits a voxel the analysis does not
#: hold -- with the canonical gamma HRF of the params' timelag, tau and exponent, and its Continue
#: fits the new voxels with that HRF and merges them in (pRFMergeParams: its d without hrfIndex,
#: the file's hrfIndex overlay added as it is: saveAnalysis.m) -- no error anywhere. Loading the
#: analysis (viewSet newAnalysis), its overlays (hrfIndex among them), pRFPlotROI and View/Modify
#: Params depend on no HRF.
LIBRARY_SAVE_NOTE = (
    "%s hrfType 'GLMsingle library' is mrPyTools' own HRF option, which MATLAB's pRFv2 does not "
    "have: MATLAB's pRFPlot (a voxel's figure) would compute the voxels of the analysis this run "
    "saves with pRFv2's canonical gamma HRF instead of each voxel's library HRF (d.hrfIndex), "
    "and its Continue would fit the new voxels with that HRF -- wrong model curves and fits, "
    "without an error; MATLAB loads the analysis and shows its overlays")
#: the port's own models, whose analyses MATLAB's pRFPlot and Continue cannot use at all (their
#: notes say so: ELLIPTICAL_SAVE_NOTE, models.DOG_CSS_SAVE_NOTE, DIVNORM_NEURAL_SAVE_NOTE): no
#: LIBRARY_SAVE_NOTE for them
_MATLAB_CANNOT_USE = ("pRF_elliptical", "pRF_DoG_CSS", "pRF_divNormNeural")
#: pRFv2's divNorm (models/pRF_divNorm.m: the drives convolved with the HRF, then divided) and the
#: port's own rfType 'divNorm-neural' (models.py pRF_divNormNeural: divided, then convolved; no
#: MATLAB file)
_DIVNORM = "pRF_divNorm"
_DIVNORM_NEURAL = "pRF_divNormNeural"
#: What a run of 'divNorm-neural' says once when it saves its analysis (``%s``: who says it,
#: '(pRF)'), as ELLIPTICAL_SAVE_NOTE. Read from pRFv2's code (not run in MATLAB): MATLAB's pRFFit
#: does not know the rfType -- its prfModel's catch-all runs pRF_divNorm (whose eight parameters
#: have the same names: its getFitParams reads them), and getRFModel makes no RF for an rfType
#: outside its list (rfModel = [], with an 'Unknown rfType' header) --, so pRFPlot on a voxel the
#: analysis holds (getModelResponse) and on one it does not (the interrogator's fit), and Continue
#: (pRF.m:153, pRFFit's first call: the prefit's model responses), stop at pRF_divNorm's first
#: stimulus product, ``sum(sum(rfModel.*stim.im(:,:,frameNum)))`` with an empty rfModel. (Were the
#: rfType added to getRFModel's list, MATLAB would compute pRF_divNorm -- the HRF before the
#: division, another model -- from these parameters without an error.) Loading the analysis, its
#: overlays, pRFPlotROI's circles and View/Modify Params depend on no model. The port's pRFPlot,
#: Continue and saveAnalysis' Merge go by the analysis' saved rfType.
DIVNORM_NEURAL_SAVE_NOTE = (
    "%s 'divNorm-neural' is mrPyTools' own model (pRF_divNormNeural: divNorm with the division "
    "before the HRF), which MATLAB's pRFv2 does not have: MATLAB's pRFPlot (a voxel's figure) "
    "and its Continue cannot use the analysis this run saves (they run pRF_divNorm, its "
    "prfModel's catch-all, with no RF for an rfType it does not know, and stop); MATLAB loads it "
    "and shows its overlays")
#: What a run of pRFv2's divNorm (pRF_divNorm: rfType 'divNorm'; 'gaussian-DoG-CSS' with
#: models.DOG_CSS_MODEL = 'pRF_divNorm' or matlab=True, or continuing an analysis MATLAB made with
#: it) says once at the end of prepare -- before anything is computed -- when its HRF undershoots
#: (:func:`hrf_undershoot`; ``%s``: who says it, what the run fits -- :func:`divnorm_model_text`,
#: so that a 'gaussian-DoG-CSS' run is not called rfType 'divNorm' --, then what undershoots). The
#: poles follow from the undershoot by arithmetic (the convolved surround drive goes negative); the
#: measured case is the library's (docs/differences.md, "the port's own rfType 'divNorm-neural'";
#: notes/08): of 200 V1 voxels of a 7T retinotopy session (the V1 truths run: levenberg-marquardt,
#: quick prefit) 117 ended more than 0.005 below the nested Gaussian's r2; 12 of those 117, fitted
#: again, did in 7 (levenberg-marquardt) and 8 (nelder-mead), with pRFv2's canonical gamma in none,
#: divNorm-neural's in none. divNorm-neural's denominator stays positive only while gs and dc are
#: at least 0, which levenberg-marquardt and nelder-mead-bnd keep (plain nelder-mead does not).
DIVNORM_UNDERSHOOT_WARNING = (
    "%s %s convolves the centre's and the surround's drives with the HRF and then divides, "
    "(gc*conv(p+) + ac)/(gs*conv(p-) + dc) - ac/dc, and %s: the convolved surround drive goes "
    "below 0 after each stimulation, so the denominator can cross 0 -- the model has poles there "
    "wherever gs times that undershoot exceeds dc, which follows from the undershoot itself -- "
    "and its fits can fail (measured with the GLMsingle library: of 200 V1 voxels of a 7T "
    "retinotopy session 117 ended more than 0.005 below the nested Gaussian's r2 with "
    "levenberg-marquardt and the quick prefit; 12 of them fitted again did in 7 with "
    "levenberg-marquardt and 8 with nelder-mead, with pRFv2's canonical gamma in none). "
    "mrPyTools' own rfType 'divNorm-neural' divides the drives before the HRF (the order of "
    "Aqil, Knapen & Dumoulin 2021 and prfpy): its denominator stays positive with any HRF while "
    "the surround gain is at least 0 and the divisive constant above 0 (levenberg-marquardt and "
    "nelder-mead-bnd keep them from going below 0)")
#: the canonical HRF's sampling step for :func:`hrf_undershoot` (seconds): finer than any frame
#: period, so that an undershoot of the HRF pRFFit samples at the stimulus' time step is seen
UNDERSHOOT_STEP = 0.1
#: the field of each scan's d of a run fitted with the port's own nested start (fit.py, "The
#: nested start"; pRFGUI's row nestedStart): per voxel, in d.params' order, 1 where the fit kept
#: the end of its start at the nested Gaussian's point, 0 the usual start's end, NaN no fit
NESTED_WON_FIELD = "nestedStartWon"
#: how each model's nested point is named in the run's messages (models.Model.nested_params)
NESTED_POINT_TEXT = {
    "pRF_gaussianhdr": "the canonical HRF's timelag and tau",
    "pRF_css": "exponent 1",
    "pRF_diffGaussian": "surround gain 0",
    "pRF_divGaussian": "surround gain 0",
    "pRF_DoG_CSS": "surround amplitude 0 and exponent 1",
    "pRF_divNorm": "surround gain 0",
    "pRF_divNormNeural": "surround gain 0",
    "pRF_elliptical": "sigmaRatio 1, a circle"}
#: What a run fitted with the nested start says once, at the end of prepare (``%s``: who says
#: it, the setting -- e.g. "nestedStart 'auto': on for rfType 'divNorm-neural' with
#: levenberg-marquardt" --, the model's nested point, :data:`NESTED_LIBRARY_COST` or '', the
#: Gaussian's prefit's size and its shape, :data:`NESTED_POOL_TEXT` or ''). Why: notes/08 (the
#: model-recovery simulation: divNorm-neural's training fits ended below the Gaussian it contains
#: in 33, 29 and 12 of 400 folds with the quick prefit, fewer but some with the full prefit).
NESTED_START_NOTE = (
    "%s Nested start (%s): every voxel is also fitted from its circular Gaussian fit -- the "
    "model at %s, where its time course is the Gaussian's -- and the better of the two ends is "
    "kept (d.nestedStartWon: 1 that end, 0 the usual start's), so that no fit ends below the "
    "Gaussian it contains (fits of such models can stop in local optima there). Cost: per voxel "
    "a Gaussian fit and a second fit of the model (roughly twice the time)%s, per scan the "
    "Gaussian's own prefit, %s (%s), held in this process while the scan is fitted%s")
#: what NESTED_START_NOTE adds to the cost with hrfType 'GLMsingle library': each end re-checked
#: against the 20 HRFs before the two are compared (fit.py, "The nested start")
NESTED_LIBRARY_COST = (", with the GLMsingle library also the 20 HRFs re-checked at the nested "
                       "end (and its refit where another HRF is better)")
#: what NESTED_START_NOTE says when worker processes fit a scan (FitPool: more than one worker
#: and more than one task of CHUNK_VOXELS voxels in the scan's first block)
NESTED_POOL_TEXT = " and written once more to the worker processes' temporary folder"
#: the nested points that lie on a bound of the model's default constraints where the usual
#: start does not (the surround gain 0, its minimum, against a start value of 1) -- plain
#: nelder-mead, which ignores constraints, walks from there into negative surround gains (a
#: denominator that crosses 0 for the divisive models): :data:`NESTED_NELDER_MEAD_WARNING`,
#: :data:`NESTED_AUTO_OFF_NOTE`. (pRF_elliptical's sigmaRatio 1 is not here: its canonical form
#: makes a sigmaRatio below 1 the same ellipse; pRF_DoG_CSS's usual start has B2 0 already.)
NESTED_BOUND_TEXT = {
    "pRF_diffGaussian": "surround gain 0, its minimum",
    "pRF_divGaussian": "surround gain 0, its minimum",
    "pRF_divNorm": "surround gain 0, its minimum",
    "pRF_divNormNeural": "surround gain 0, its minimum"}
#: What a run says once, at the end of prepare, when nestedStart 'auto' would turn the nested
#: start on for its rfType (fit.NESTED_AUTO_RF_TYPES) but its algorithm is plain nelder-mead
#: (fit.nested_auto_declined; ``%s``: who, the rfType, :data:`NESTED_BOUND_TEXT`'s bound). The
#: evidence (2026-12-04, scratch scripts; docs/differences.md): divNorm-neural on 30 noisy
#: Gaussian voxels with nelder-mead (the test bars, canonical HRF or library, quick or full
#: prefit) kept a fit with a negative surround gain for 10-14 of them with the nested start,
#: against 1-6 without, kept ends with a divisive constant of 0 or less (poles) among them;
#: levenberg-marquardt and nelder-mead-bnd for none.
NESTED_AUTO_OFF_NOTE = (
    "%s nestedStart 'auto' leaves the nested start off for rfType '%s' with nelder-mead, which "
    "ignores the bound the nested point sits on (%s) and from there walks into negative surround "
    "gains: use levenberg-marquardt or nelder-mead-bnd for the divNorm types, as the rfType help "
    "recommends, and 'auto' fits from the nested start too")
#: What a run fitted with the nested start and plain nelder-mead says once, after
#: NESTED_START_NOTE, where a scan's nested point lies on a bound (:data:`NESTED_BOUND_TEXT`:
#: ``%s``: who, the bound) -- nestedStart 'on', or a continued analysis' fits; allowed, as the
#: algorithm is the user's choice.
NESTED_NELDER_MEAD_WARNING = (
    "%s The nested start with nelder-mead: nelder-mead ignores the bound the nested point sits on "
    "(%s), so its fits from there can walk into negative surround gains -- for the divisive "
    "models a denominator that crosses zero; levenberg-marquardt and nelder-mead-bnd keep the "
    "constraints (the rfType help recommends them for the divNorm types)")
#: what a read-only session (the GUI's --read-only) says instead of running the analysis: the
#: message every command that writes into the session gives there (core/mlr.py
#: read_only_message with the registration's title, which the window shows before calling pRF)
READ_ONLY_MESSAGE = ("pRF analysis (v2): not run -- the session is open read-only (--read-only), "
                     "and it writes into the session. Open the session without --read-only to "
                     "run it.")
#: the error a worker process that died ends the run with
BROKEN_POOL_MESSAGE = ("(pRF) A worker process of the pRF fits ended unexpectedly (killed, or out "
                       "of memory?): the fits were stopped and nothing was installed")
#: the merge function every pRF analysis and its overlays name (pRF.m's mergeFunction) and where
#: it is (plugins/pRFv2.py registers the same): :func:`ensure_merge_function`
MERGE_FUNCTION = "pRFMergeParams"
MERGE_FUNCTION_REF = "mrpytools.analysis.prf.merge:pRFMergeParams"


def ensure_merge_function() -> bool:
    """:data:`MERGE_FUNCTION` in the reconcile/merge function table (plugins/registry.py), which
    saveAnalysis' Merge looks the analysis' and its overlays' mergeFunction up in: registered here
    (:data:`MERGE_FUNCTION_REF`) when nothing is registered under the name -- a script that runs
    pRF without loading the pRFv2 plugin. Without it a second run with the same saveName -- the
    file exists: saveAnalysis merges, a continued analysis always --, after computing everything,
    stopped with "(saveAnalysis) Merge function pRFMergeParams is not available, so the old and
    new analyses cannot be merged. Save analysis aborted." and saved nothing; MATLAB's
    pRFMergeParams is on the path with pRFv2's folder, the plugin selected in mrLoadRet or not.
    A function registered under the name already (the plugin's, or one a user registered) is
    kept. :func:`install_prf` calls it for every analysis it installs, so that a later save of
    it from a script merges too. Returns True when this call registered it."""
    from ...plugins import registry
    if registry.has_function(MERGE_FUNCTION):
        return False
    registry.register_function(MERGE_FUNCTION, MERGE_FUNCTION_REF)
    return True


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else default


def _vec(x) -> np.ndarray:
    if x is None or is_empty(x):
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _get(s, name, default=None):
    if s is None:
        return default
    try:
        return s[name] if name in s else default
    except TypeError:
        return getattr(s, name, default)


def elapsed_text(seconds) -> str:
    """mlrDispElapsedTime(t)'s text: the hours, minutes and seconds that are not 0, then the
    milliseconds -- '1 hours 2 min 5 sec 230 ms', '1 min 5 sec 230 ms', '500 ms' -- each part
    floored, in MATLAB's order of operations."""
    t = float(seconds)
    hours = math.floor(t / (60 * 60))
    minutes = math.floor((t - hours * 60 * 60) / 60)
    secs = math.floor(t - hours * 60 * 60 - minutes * 60)
    ms = math.floor((t - hours * 60 * 60 - minutes * 60 - secs) * 1000)
    text = ""
    if hours > 0:
        text = "%i hours " % hours
    if minutes > 0:
        text = "%s%i min " % (text, minutes)
    if secs > 0:
        text = "%s%i sec " % (text, secs)
    return "%s%i ms" % (text, ms)


def _header(text="") -> str:
    """dispHeader(text)'s line."""
    from ...io.mlrimage import disp_header
    return disp_header(text)


def _refuse_read_only(v) -> bool:
    """True -- after :data:`READ_ONLY_MESSAGE` in the status bar -- when the session is open
    read-only (core/mlr.py ``mlr.read_only``, the GUI's --read-only) or the window of ``v`` (else
    the asking window) was opened so (stimulus.py window_read_only): the analysis would save into
    the session. The driver's own second line: the window refuses the menu item before it calls
    pRF (plugins/registry.py read_only_refusal, the same message)."""
    from .stimulus import window_read_only
    if not window_read_only(v):
        return False
    mlr.warn(READ_ONLY_MESSAGE)
    return True


def _matlab_current_scan(v, group_num) -> int:
    """The view's current scan as MATLAB's pRF.m has it once its viewSet(v,'curGroup',group)
    ran: the current scan when the group is the view's current one, else the scan the group was
    left on (groupScanNum), within its scans (1 at least when it has any)."""
    if int(_num(view_get(v, "curGroup"), 0)) == int(group_num):
        return int(_num(view_get(v, "curScan"), 1))
    n = int(_num(view_get(v, "nScans", group_num), 0))
    s = min(int(_num(view_get(v, "groupScanNum", group_num), 0)), n)
    return 1 if (not s and n) else s


def _positive_count(x):
    """A number of processes given as ``x`` -- a number, a numeric string, a one-element array
    -- rounded, when it is at least 1; else None (None, empty, 0, negative, NaN, not a
    number)."""
    try:
        value = _num(x)
    except (TypeError, ValueError):
        return None
    if value is None or not np.isfinite(value) or value < 1:
        return None
    return int(math.floor(value + 0.5))


def default_workers() -> int:
    """The number of worker processes when neither pRF's ``n_workers`` nor the params'
    ``numWorkers`` say: the preference ``pRFNumWorkers`` (mrPyTools' own; pRFGUI's dialog sets
    it for the session) when it is a positive number (rounded), else every CPU this process may
    use (core/cpus.py: all of an Apple-silicon Mac's cores, efficiency cores included -- a
    process there fits fewer voxels, none waits for it)."""
    n = _positive_count(get_pref("pRFNumWorkers"))
    return n if n is not None else cpus.cpu_info().usable


def _worker_count(params, n_workers=None) -> int:
    """The worker processes of a run: ``n_workers`` (pRF's argument, at least 1) when given,
    else the params' ``numWorkers`` (pRFGUI's row) when it is a positive number (rounded), else
    :func:`default_workers`."""
    if n_workers is not None:
        return max(1, int(n_workers))
    n = _positive_count(_get(params, NUM_WORKERS_PARAM))
    return n if n is not None else default_workers()


def _workers_text(n_workers) -> str:
    """What a run says about its processes, once, before MATLAB's '(pRF) Scan ... running on
    %i processor(s)': '(pRF) This computer has 16 cores (12 performance, 4 efficiency); fitting
    with up to 16 processes' (core/cpus.py's text) -- up to: a scan starts at most one process
    per task of its first block (:class:`FitPool`'s ``n_tasks_hint``), none for one task --;
    '... fitting with 1 process' for one worker (the computing thread)."""
    n = int(n_workers)
    return "(pRF) This computer has %s; fitting with %s" % (
        cpus.cpu_info().text, "1 process" if n == 1 else "up to %i processes" % n)


def _row_name(row):
    """The name of a paramsInfo row -- a list, or a cell row as a MAT-file holds it --, or
    None."""
    if isinstance(row, np.ndarray) and row.dtype == object and row.size:
        first = row.ravel(order="F")[0]
    elif isinstance(row, (list, tuple)) and row:
        first = row[0]
    else:
        return None
    return str(first) if isinstance(first, str) else None


def _analysis_params(params):
    """The params the analysis keeps (its struct in the view, pRF.mat): ``params`` without
    mrPyTools' :data:`NUM_WORKERS_PARAM` -- the field and pRFGUI's row of it in paramInfo --,
    which says how a run was computed, not what it computed: MATLAB's pRF, pRFPlot and Continue
    then read the params as their own (and defaultReconcileParams finds no row without its
    field). ``params`` itself when it holds neither."""
    if not isinstance(params, MatStruct):
        return params
    info = params.get("paramInfo")
    rows = mlab.as_cell_items(info)
    keep = [row for row in rows if _row_name(row) != NUM_WORKERS_PARAM]
    if NUM_WORKERS_PARAM not in params and len(keep) == len(rows):
        return params
    out = params.copy(deep=False)
    out.rmfield(NUM_WORKERS_PARAM)
    if len(keep) != len(rows):
        out.paramInfo = list(keep) if isinstance(info, (list, tuple)) else mlab.cell_row(keep)
    return out


# ==============================================================================================
# params
# ==============================================================================================
def check_prf_params(params):
    """checkPRFparams: every element of ``params.pRFFit`` gets stimImageDiffTolerance 5 when it
    has none. Returns the params (a copy when changed)."""
    fit = _get(params, "pRFFit")
    if fit is None:
        return params
    items = list(fit) if not isinstance(fit, MatStruct) else [fit]
    changed = False
    out = []
    for f in items:
        if "stimImageDiffTolerance" not in f:
            f = f.copy(deep=False)
            f.stimImageDiffTolerance = 5.0
            changed = True
        out.append(f)
    if not changed:
        return params
    params = params.copy(deep=False)
    params.pRFFit = out[0] if isinstance(fit, MatStruct) else type(fit)(out, fit.fieldnames)
    return params


def _fit_params(params):
    """``params.pRFFit`` (the first element of a struct array)."""
    fit = _get(params, "pRFFit")
    if fit is None:
        return MatStruct()
    return fit if isinstance(fit, MatStruct) else list(fit)[0]


def hrf_type_of(params) -> str:
    """The HRF option of a pRF analysis' ``params`` (its pRFFit's hrfType, hrflibrary.hrf_type):
    'canonical' -- also without the field, as MATLAB makes analyses -- or 'GLMsingle library'.
    ValueError for any other value (prepare refuses it before anything is computed)."""
    return HL.hrf_type(_fit_params(params))


def _library(params) -> bool:
    """The run's (or the analysis') hrfType is 'GLMsingle library'."""
    return hrf_type_of(params) == HL.LIBRARY


def nested_start_of(params) -> str:
    """The nested-start setting of a pRF run's (or analysis') ``params`` (its pRFFit's
    nestedStart, fit.nested_start_setting): 'auto' -- also without the field --, 'on' or 'off'.
    ValueError for any other value (prepare refuses it before anything is computed)."""
    from .fit import nested_start_setting
    return nested_start_setting(_fit_params(params))


def _nested_start_given(params) -> bool:
    """Whether ``params``' pRFFit has a nestedStart of its own (not missing or empty): a
    continued run without one follows the analysis' fits (:func:`_continue_nested`)."""
    v = _get(_fit_params(params), "nestedStart")
    return v is not None and not is_empty(v)


def _nested_setting_text(params) -> str:
    """The run's nestedStart as the messages name it: "nestedStart 'off'" -- with 'auto' left off
    by plain nelder-mead (fit.nested_auto_declined), saying so."""
    from .fit import nested_auto_declined
    fit = _fit_params(params)
    text = "nestedStart '%s'" % nested_start_of(params)
    if nested_auto_declined(fit):
        text += ", which leaves it off for rfType '%s' with nelder-mead" % (
            str(_get(fit, "rfType", "") or "gaussian"))
    return text


def _prefit_bytes(fit_type_params, n_frames) -> tuple:
    """(bytes, shape text) of a prefit's model responses for a scan of ``n_frames`` frames:
    7623 grid points (196 with quickPrefit) x frames float64, or with hrfType 'GLMsingle
    library' 20 HRFs x grid points x frames float32."""
    from .fit import prefit_grid
    quick = _get(fit_type_params, "quickPrefit")
    n_grid = int(_num(prefit_grid(quick if quick is not None else 0).n))
    if HL.hrf_type(fit_type_params) == HL.LIBRARY:
        return (HL.LIBRARY_SIZE * n_grid * n_frames * 4,
                "%i grid points x %i HRFs x %i frames, float32" % (n_grid, HL.LIBRARY_SIZE,
                                                                  n_frames))
    return n_grid * n_frames * 8, "%i grid points x %i frames, float64" % (n_grid, n_frames)


def _size_text(nbytes) -> str:
    """Bytes as '0.76 GB' (from 0.1 GB) or '14.6 MB'."""
    return "%.2f GB" % (nbytes / 1e9) if nbytes >= 1e8 else "%.1f MB" % (nbytes / 1e6)


def divnorm_model_text(rf_type) -> str:
    """How :data:`DIVNORM_UNDERSHOOT_WARNING` names what a run of pRFv2's pRF_divNorm fits: rfType
    'divNorm' as such; any other rfType -- 'gaussian-DoG-CSS' with matlab=True or
    models.DOG_CSS_MODEL = 'pRF_divNorm', or continuing an analysis MATLAB made with it -- as the
    model MATLAB's pRFv2 fits for it (its prfModel's catch-all)."""
    rf_type = str(rf_type or "gaussian")
    if rf_type == "divNorm":
        return "rfType 'divNorm' (pRFv2's pRF_divNorm)"
    return ("pRFv2's pRF_divNorm -- the model this run fits for rfType '%s', as MATLAB's pRFv2 "
            "does --" % rf_type)


def hrf_undershoot(params) -> str:
    """What makes the HRF of a run with ``params`` undershoot -- go below 0 --, as
    :data:`DIVNORM_UNDERSHOOT_WARNING` names it, or '' when it does not: hrfType 'GLMsingle
    library' (17 of the library's 20 kernels have an undershoot, and the joint prefit can give a
    voxel any of them), or the canonical HRF with diffOfGamma on whose second gamma makes it
    negative -- pRFv2's getCanonicalHRF of the fields pRF_divNorm.m's getFitParams copies
    (timelag, tau, exponent, diffOfGamma, amplitudeRatio, timelag2, tau2, exponent2), sampled
    every :data:`UNDERSHOOT_STEP` s: with amplitudeRatio > 0 and pRFGUI's second gamma, later and
    wider than the first, it does; with amplitudeRatio <= 0 it never does. pRFv2's single gamma
    (diffOfGamma off) is never negative. '' too when the fields cannot be read (the run itself
    then stops in pRFFit, as MATLAB's)."""
    if _library(params):
        return ("with hrfType 'GLMsingle library' a voxel's HRF can undershoot (17 of the "
                "library's 20 do)")
    fit = _fit_params(params)
    from . import models as M
    from .hrf import get_canonical_hrf
    try:
        c = M.model_by_name(_DIVNORM).canonical(fit, None, False)
        if not bool(np.all(np.asarray(c.diffOfGamma if c.diffOfGamma is not None else 0,
                                      dtype=float) != 0)):
            return ""
        with np.errstate(all="ignore"):
            h = np.ravel(np.asarray(get_canonical_hrf(c, UNDERSHOOT_STEP).hrf, dtype=float))
    except Exception:  # noqa: BLE001  (fields missing or [] where read: pRFFit says so itself)
        return ""
    finite = h[np.isfinite(h)]
    if finite.size and float(finite.min()) < 0:
        return ("the canonical HRF with diffOfGamma (minus a second gamma) undershoots, by "
                "%.2g of its peak" % (-float(finite.min()) / max(float(finite.max()), 1e-300)))
    return ""


def hrf_library_record(stim_t) -> MatStruct:
    """What a d fitted with hrfType 'GLMsingle library' keeps as ``hrfLibrary``, to reproduce the
    kernels its voxels were fitted with: ``source`` 'GLMsingle getcanonicalhrflibrary',
    ``sha256`` (the bundled library file's, hrflibrary.TSV_SHA256), ``duration`` and ``tr`` --
    both the stimulus' time step, pRFFit's stimDeltaT = median(diff(stimT)) of the d's
    ``stim_t`` --, ``time`` (1 x n, seconds) and ``hrfs`` (20 x n: row k the kernel of hrfIndex
    k, getcanonicalhrflibrary(duration, tr), hrflibrary.prf_library)."""
    from . import models as M
    dt = float(M.median(np.diff(np.ravel(np.asarray(stim_t, dtype=float)))))
    rec = MatStruct()
    rec.source = "GLMsingle getcanonicalhrflibrary"
    rec.sha256 = HL.TSV_SHA256
    rec.duration = dt
    rec.tr = dt
    rec.time = np.array(HL.library_time(dt), dtype=float).reshape(1, -1)
    rec.hrfs = np.array(HL.prf_library(dt), dtype=float)
    return rec


def _summer(m=256) -> np.ndarray:
    """MATLAB's ``summer(m)`` (its formula: ``[r .5+r/2 .4]``, r = (0:m-1)'/max(m-1,1)) -- the
    :data:`HRF_INDEX_OVERLAY`'s colormap (mlab has none)."""
    r = np.arange(m) / max(m - 1, 1)
    return np.column_stack([r, 0.5 + r / 2, np.full(m, 0.4)])


#: the overlays' colormaps that are not mlab's (by name: :func:`prf_overlays`)
_COLORMAPS = {"summer": _summer}


# ==============================================================================================
# getVoxelRestriction
# ==============================================================================================
def _mr_sub2ind(dims, x, y, z):
    """mrSub2ind: linear indices (1-based, float), NaN for subscripts outside ``dims``."""
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    out = np.full(x.shape, np.nan)
    ok = ((x >= 1) & (x <= dims[0]) & (y >= 1) & (y <= dims[1]) & (z >= 1) & (z <= dims[2])
          & np.isfinite(x) & np.isfinite(y) & np.isfinite(z))
    out[ok] = (x[ok] - 1) + dims[0] * (y[ok] - 1) + dims[0] * dims[1] * (z[ok] - 1) + 1
    return out


def _ind2sub(dims, ind):
    ind = np.asarray(ind, dtype=np.int64) - 1
    x = ind % dims[0]
    y = (ind // dims[0]) % dims[1]
    z = ind // (dims[0] * dims[1])
    return (x + 1).astype(float), (y + 1).astype(float), (z + 1).astype(float)


def get_voxel_restriction(v, params, scanNum, *, disp=None):
    """getVoxelRestriction(v, params, scanNum): the voxels to fit, ``(x, y, z)`` (1-based float
    rows, MATLAB's order), all empty when there are none. ``params.restrict``: 'Base: <name>' (a
    flat or surface base: its voxels at the cortical depths 0:0.1:1, unique, in linear order),
    'Base: ALL' (every flat and surface base), 'ROI: <name>' (getROICoordinates with
    straightXform), 'None' (every voxel of the scan); voxels a continued analysis computed
    (``params.computedVoxels{scanNum}``) are dropped (then in linear order)."""
    from ...core.roi_coords import get_roi_coordinates
    disp = disp or mlr.disp
    group = params.groupName
    group_num = int(view_get(v, "groupNum", group))
    restrict = str(params.restrict)
    empty = (np.zeros(0), np.zeros(0), np.zeros(0))
    dims = [int(d) for d in _vec(view_get(v, "scanDims", scanNum, group_num))[:3]]
    if restrict.startswith("Base: "):
        base_name = restrict[6:]
        if base_name == "ALL":
            base_nums = [b for b in range(1, int(view_get(v, "numBase") or 0) + 1)
                         if int(_num(view_get(v, "baseType", b), -1)) in (1, 2)]
        else:
            bn = view_get(v, "baseNum", base_name)
            base_nums = [None if is_empty(bn) else int(_num(bn))]
        scan_coords = []
        for base_num in base_nums:
            if base_num is None:
                disp(f"(pRF) Could not find base to restrict to: {restrict}")
                continue
            base = view_get(v, "base", base_num)
            if base is None or is_empty(base):
                disp(f"(pRF) Could not find base to restrict to: {restrict}")
                return empty
            if int(_num(base.type, -1)) not in (1, 2):
                continue
            base2scan = np.asarray(view_get(v, "base2scan", scanNum, group_num, base_num),
                                   dtype=float)
            cm = base.coordMap
            for depth in mlab.mcolon(0, 0.1, 1).ravel():
                if int(_num(base.type)) == 1:
                    inner = np.asarray(cm.innerCoords, dtype=float)
                    outer = np.asarray(cm.outerCoords, dtype=float)
                    bc = inner + depth * (outer - inner)
                    n = int(np.prod(np.shape(base.data)))
                    bc = bc.reshape(n, 3, order="F").T
                else:
                    inner = np.asarray(cm.innerVtcs, dtype=float)
                    outer = np.asarray(cm.outerVtcs, dtype=float)
                    bc = (inner + depth * (outer - inner)).T
                bc = np.vstack([bc, np.ones((1, bc.shape[1]))])
                scan_coords.append(mlab.mround(base2scan @ bc))
        if not scan_coords:
            return empty
        sc = np.hstack(scan_coords)
        lin = _mr_sub2ind(dims, sc[0], sc[1], sc[2])
        lin = np.unique(lin[~np.isnan(lin)])
        x, y, z = _ind2sub(dims, lin)
    elif restrict.startswith("ROI: "):
        roi_name = restrict[5:]
        coords, _ = get_roi_coordinates(v, roi_name, scanNum, group_num, straight_xform=True)
        if coords is None or np.size(coords) == 0:
            return empty
        x, y, z = (np.asarray(coords[k], dtype=float) for k in range(3))
    elif restrict.startswith("None"):
        g = np.meshgrid(np.arange(1, dims[0] + 1), np.arange(1, dims[1] + 1),
                        np.arange(1, dims[2] + 1), indexing="ij")
        x, y, z = (a.ravel(order="F").astype(float) for a in g)
    else:
        raise ValueError(f"(pRF) Unknown restriction {restrict!r} (MATLAB stops in the debugger: "
                         "keyboard)")
    computed = _get(params, "computedVoxels")
    if computed is not None and not is_empty(computed):
        cells = mlab.as_cell_items(computed)
        if len(cells) >= scanNum and cells[scanNum - 1] is not None and \
                not is_empty(cells[scanNum - 1]):
            lin = _mr_sub2ind(dims, x, y, z)
            new = np.setdiff1d(lin, _vec(cells[scanNum - 1]))
            if new.size != lin.size:
                disp("(pRF) Dropping %i voxels that have been already computed"
                     % (lin.size - new.size))
                x, y, z = _ind2sub(dims, new)
    return x, y, z


# ==============================================================================================
# the time series of a block
# ==============================================================================================
def loadroitseries_order(x, y, z):
    """The order loadROITSeries returns a block's voxels in (getROICoordinates' unique rows:
    sorted by x, then y, then z): the permutation of the block's voxels."""
    return np.lexsort((np.asarray(z), np.asarray(y), np.asarray(x)))


def read_voxels(path, x, y, z):
    """The time series of the voxels (x, y, z) (1-based) of a NIfTI file, ``n x frames`` double
    with the file's scaling -- the values loadTSeries reads (io/nifti.py read_nifti's conversion)
    -- reading only those voxels (a memory map)."""
    from ...io.nifti import _numpy_dtype, read_header
    hdr = read_header(path)
    dim = np.asarray(hdr.dim, dtype=float).ravel().astype(np.int64)
    shape = dim[1:5].copy()
    shape[shape == 0] = 1
    if dim[5] > 1:
        shape[3] = dim[5]
    dt = _numpy_dtype(hdr)
    offset = int(hdr.vox_offset) if hdr.single_file else 0
    mm = np.memmap(hdr.img_name, dtype=dt, mode="r", offset=offset, shape=tuple(shape),
                   order="F")
    xi = np.asarray(x, dtype=np.int64) - 1
    yi = np.asarray(y, dtype=np.int64) - 1
    zi = np.asarray(z, dtype=np.int64) - 1
    raw = np.array(mm[xi, yi, zi, :])
    del mm
    data = raw.astype(np.float64)
    if hdr.scl_slope != 0:
        if int(hdr.datatype) == 4:
            data[raw == -32768] = np.nan
        data = data * hdr.scl_slope + hdr.scl_inter
    return data.reshape(len(xi), -1)


# ==============================================================================================
# pRFFit's concatInfo of the first call
# ==============================================================================================
def first_fit_concat_info(v, scanNum, group_num, *, matlab=False):
    """The concatInfo pRFFit makes when none is passed (pRFFit.m:17-44), for scan ``scanNum``
    of group ``group_num``: the scan's own (a concatenation's, with ``isConcat`` true and its
    totalJunkedFrames), or a one-run struct with ``isConcat`` false -- whose junkFrames are the
    scan's (MATLAB's ``viewGet(v,'junkFrames')`` reads the view's current scan's: ``matlab``)."""
    ci = view_get(v, "concatInfo", scanNum, group_num)
    if ci is None or is_empty(ci):
        n_frames = int(_num(view_get(v, "nFrames", scanNum, group_num)))
        ci = MatStruct()
        ci.isConcat = False
        ci.n = 1.0
        ci.whichScan = np.ones((1, n_frames))
        ci.whichVolume = mlab.mcolon(1, 1, n_frames)
        ci.runTransition = np.array([[1.0, float(n_frames)]])
        junk_scan = _matlab_current_scan(v, group_num) if matlab else scanNum
        ci.junkFrames = view_get(v, "junkFrames", junk_scan, group_num)
        tjf = view_get(v, "totalJunkedFrames", scanNum, group_num)
        ci.totalJunkedFrames = tjf
        if tjf is not None and not is_empty(tjf):
            vals = _vec(tjf)
            if np.unique(vals).size > 1:
                mlr.disp("(pRFFit) totalJunkedFrames are different for different members of "
                         "component scans - could be an average in which different scans with "
                         "different number of junked frames were removed. This could cause a "
                         "problem in computing what the stimulus was for the average. The total "
                         "junked frames count was: %s, but we will use %i as the actual value for "
                         "computing the stimulus" % (mlab.num2str(vals),
                                                     int(np.floor(np.median(vals)))))
            ci.totalJunkedFrames = float(np.floor(np.median(vals)))
        return ci
    ci = ci.copy(deep=False)
    ci.isConcat = True
    if "totalJunkedFrames" not in ci:
        ci.totalJunkedFrames = view_get(v, "totalJunkedFrames", scanNum, group_num)
    return ci


# ==============================================================================================
# the three stages
# ==============================================================================================
@dataclass(eq=False)
class PRFScanJob:
    """One scan of a pRF job: what pRF.m's loop reads with viewGet, and the model's parameters
    and constraints (pRFFit's paramsInfo: prepare asks the constraint dialog) -- of ``model``,
    the model file the scan's voxels are fitted with (models.prf_model_name, or a continued
    analysis' own: :func:`continue_models`). ``nested``: the scan's voxels are fitted from the
    nested Gaussian's point too (the port's own nested start: :func:`_scan_nested`), with the
    Gaussian's paramsInfo ``nested_params_info`` (fit.nested_params_info)."""
    scan: int
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    scan_dims: tuple
    stim: list
    concat_info: Any
    frame_period: float
    junk_frames: Any
    tseries_path: str
    params_info: Any = None
    model: Any = None
    nested: bool = False
    nested_params_info: Any = None


@dataclass(eq=False, kw_only=True)
class PRFJob(Job):
    """pRF's job (core/jobs.py Job). ``literal_power``: pRF_DoG_CSS's power as its file writes
    it (models.DOG_CSS_LITERAL_POWER when the run was prepared; every pRFFit call of the run,
    the worker processes' too, gets it). ``lean``: the fits' objective is the lean one
    (fit.LEAN_OBJECTIVE when the run was prepared; passed to every pRFFit call the same way)."""
    params: Any
    n_scans: int
    scans: list
    save: bool = True
    n_workers: int = 1
    matlab: bool = False
    literal_power: bool = False
    lean: bool = True
    date: str = ""
    stop: str = ""                    # a message: MATLAB's pRF returns before installing


@dataclass(eq=False)
class PRFResult:
    """What :func:`compute_prf` returns: per scan the overlay values at the voxels, the d
    struct and the overlays' params; ``aborted``: MATLAB's pRF returned before installing."""
    job: PRFJob
    scans: dict = field(default_factory=dict)
    aborted: bool = False


def _compute_fit_params(params):
    """pRFFit's fitTypeParams for the job's calls: ``params.pRFFit`` with dispFit off -- compute
    runs off the GUI thread and in worker processes, which must not draw (MATLAB's per-voxel
    fits would draw dispModelFit for params that ask for it)."""
    fp = _fit_params(params).copy(deep=False)
    fp.dispFit = 0.0
    return fp


# ---------------------------------------------------------------------------- the model to fit
def _view_analysis_named(v, name, group_num):
    """The group's pRF analysis called ``name`` in the view, or None."""
    try:
        n = int(_num(view_get(v, "numberofAnalyses", group_num), 0))
    except Exception:  # noqa: BLE001  (no analyses for that group)
        n = 0
    for i in range(1, n + 1):
        a = view_get(v, "analysis", i, group_num)
        if a is not None and a.get("name") == name and a.get("type") == "pRFAnal":
            return a
    return None


def _file_analysis_named(v, name, group_num):
    """``(path, analysis)`` of ``<group>/pRFAnal/<name>.mat`` -- the file saveAnalysis' Merge
    joins a continued run with --; the analysis None when the file is missing, unreadable (said)
    or holds no pRF analysis."""
    data_dir = view_get(v, "datadir", group_num)
    path = os.path.join(data_dir, "pRFAnal", name + ".mat") if data_dir else ""
    if not path or not os.path.isfile(path):
        return path, None
    from ...io.session import load_analysis_file
    try:
        a = load_analysis_file(path)
    except Exception as e:  # noqa: BLE001  (an unreadable file: the merge will say)
        mlr.disp("(pRF) Could not read %s to see which model its voxels were fitted with: %s"
                 % (path, e))
        return path, None
    return path, (a if a.get("type") == "pRFAnal" else None)


def analysis_to_continue(v, params, group_num, *, save=True):
    """The analysis whose model a continued run (``params.mergeAnalysis``) fits its new voxels
    with: the one saveAnalysis' Merge joins them with -- ``<group>/pRFAnal/<params.saveName>.mat``
    -- when the run saves and that file exists; else the group's pRF analysis of that name in
    the view (pRFGUI's 'Continue existing analysis?' continues one of the view's), else the
    file's. None when there is neither. (:func:`_scan_models` refuses the run when the view's
    and the file's analyses hold different fits.)"""
    name = str(_get(params, "saveName", "") or "")
    if not name:
        return None
    _path, in_file = _file_analysis_named(v, name, group_num)
    if save and in_file is not None:
        return in_file
    in_view = _view_analysis_named(v, name, group_num)
    return in_view if in_view is not None else in_file


def continue_models(a) -> dict:
    """``{scan: model file}`` of the scans of the pRF analysis ``a`` that hold fits: the model
    each scan's voxels were fitted with (models.analysis_model of its d, with the analysis' own
    rfType: an analysis MATLAB made with 'gaussian-DoG-CSS' holds pRF_divNorm fits)."""
    from . import models as M
    out = {}
    if a is None:
        return out
    rf_type = str(_get(_fit_params(a.get("params")), "rfType", "") or "gaussian")
    d = a.get("d")
    if d is None or is_empty(d):
        return out
    for i, di in enumerate(mlab.as_cell_items(d), start=1):
        if isinstance(di, MatStruct) and ("params" in di or "paramsInfo" in di):
            name = M.analysis_model(rf_type, di)
            if name is not None:
                out[i] = name
    return out


def _scan_models(v, params, group_num, scans, *, matlab=False, save=True, sources_out=None):
    """The model file each scan of the run fits, and the fits a continued analysis holds:
    ``({scan: model}, old_fits)``. The rfType's model (models.prf_model_name -- for
    'gaussian-DoG-CSS' pRF_DoG_CSS.m, MATLAB's pRF_divNorm with ``matlab``) for every scan, but
    for a continued run (``params.mergeAnalysis``) the model the analysis' voxels were fitted
    with (one analysis holds the fits of one model), said once; ``old_fits`` (merge.fits_of; []
    for a new analysis) are what each scan's parameters must then match
    (:func:`_refuse_other_parameters`). A continued run concerns the file saveAnalysis' Merge
    joins it with (``<group>/pRFAnal/<saveName>.mat``) when the run saves and the file exists --
    its model decides --, and the view's analysis of that name. Returns None -- the reason
    said, before anything is asked or computed -- when those hold the fits of more than one
    model or parameter set (the view's analysis and the file disagree, or one of them is
    mixed), or of a model these settings cannot run (another rfType's). Also says
    models.DOG_CSS_WARNING once when the run fits pRF_DoG_CSS.m (and, when the run saves,
    models.DOG_CSS_SAVE_NOTE: MATLAB cannot use that analysis). ``sources_out``: a list that
    gets the continued analyses as (who, analysis) pairs (the nested start's check:
    :func:`_continue_nested`)."""
    from . import merge as MG
    from . import models as M
    rf_type = str(_get(_fit_params(params), "rfType", "") or "gaussian")
    settings = M.prf_model_name(rf_type, matlab)
    out = {s: settings for s in scans}
    old_fits = []
    if bool(_num(_get(params, "mergeAnalysis"), 0)):
        name = str(_get(params, "saveName", "") or "")
        in_view = _view_analysis_named(v, name, group_num) if name else None
        path, in_file = _file_analysis_named(v, name, group_num) if name else ("", None)
        sources = []
        if in_file is not None and (save or in_view is None):
            merged = " (which saveAnalysis' Merge joins the new voxels with)" if save else ""
            sources.append(("its file %s%s" % (path, merged), in_file))
        if in_view is not None:
            sources.append(("the analysis in the view", in_view))
        if sources_out is not None:
            sources_out.extend(sources)
        for who, a in sources:
            old_fits += MG.fits_of(who, a.get("params"), a.get("d"))
        bad = MG.first_mismatch(old_fits)
        if bad is not None:
            one, other = bad
            hint = ""
            if one[0] != other[0]:
                hint = (" (Save the view's analysis under another name -- File > Analysis > Save "
                        "-- or load the file's, and continue that one.)")
            mlr.warn("(pRF) Analysis '%s' cannot be continued: %s holds %s, %s holds %s -- one "
                     "analysis holds the fits of one model and parameter set. Nothing was "
                     "computed.%s" % (name, one[0], MG.describe_fits(one), other[0],
                                      MG.describe_fits(other), hint))
            return None
        if _refuse_other_hrf(params, name, sources):
            return None
        known = [f for f in old_fits if f[3][0] is not None]
        if known:
            model, old_rf = known[0][3][0], known[0][2]
            if model not in M.model_candidates(rf_type):
                mlr.warn("(pRF) Analysis '%s' cannot be continued with these settings: its "
                         "voxels were fitted with %s.m (rfType '%s') and rfType '%s' fits %s -- "
                         "one analysis holds the fits of one model. Nothing was computed."
                         % (name, model, old_rf, rf_type,
                            " or ".join(c + ".m" for c in M.model_candidates(rf_type))))
                return None
            out = {s: model for s in scans}
            if model != settings:
                why = ""
                if rf_type == "gaussian-DoG-CSS" and model == "pRF_divNorm":
                    why = (" (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS': its "
                           "prfModel's catch-all)")
                mlr.warn("(pRF) Continuing analysis '%s': its voxels were fitted with %s.m%s, so "
                         "the new voxels are fitted with it too -- one analysis holds the fits of "
                         "one model (a new analysis with these settings would fit %s.m)"
                         % (name, model, why, settings))
    if rf_type == "gaussian-DoG-CSS" and "pRF_DoG_CSS" in out.values():
        mlr.warn(M.DOG_CSS_WARNING % "(pRF)" + (M.DOG_CSS_SAVE_NOTE if save else ""))
    return out, old_fits


def _refuse_other_hrf(params, name, sources) -> bool:
    """True -- the reason said -- when a continued run (``params.mergeAnalysis``) concerns
    analyses holding fits of another HRF setting than these settings' hrfType, or of two:
    ``sources`` are :func:`_scan_models`' (who, analysis) pairs -- the file saveAnalysis' Merge
    joins the run with, the view's analysis --, each one holding fits counted with its params'
    hrfType (merge.analysis_hrf_type: 'canonical' also without the field, as MATLAB makes
    analyses). One analysis holds the fits of one HRF setting: saveAnalysis' Merge would refuse
    after the computation (merge.py HRFMismatch). (pRFGUI's 'Continue existing analysis?'
    continues with the analysis' own params: only params given otherwise -- a script -- or a
    file that disagrees with the view meet this.)"""
    from . import merge as MG
    held = [(who, MG.analysis_hrf_type(a.get("params"))) for who, a in sources
            if MG.fits_of(who, a.get("params"), a.get("d"))]
    for (who1, h1), (who2, h2) in zip(held, held[1:]):
        if h1 != h2:
            mlr.warn("(pRF) Analysis '%s' cannot be continued: %s holds fits made with hrfType "
                     "'%s', %s holds fits made with hrfType '%s' -- one analysis holds the fits "
                     "of one HRF setting. Nothing was computed. (Save the view's analysis under "
                     "another name -- File > Analysis > Save -- or load the file's, and continue "
                     "that one.)" % (name, who1, h1, who2, h2))
            return True
    settings = hrf_type_of(params)
    if held and held[0][1] != settings:
        mlr.warn("(pRF) Analysis '%s' cannot be continued with these settings: its voxels were "
                 "fitted with hrfType '%s' and these settings have hrfType '%s' -- one analysis "
                 "holds the fits of one HRF setting. Nothing was computed."
                 % (name, held[0][1], settings))
        return True
    return False


def _refuse_hrf_type(fit_type_params, models=None, *, matlab=False) -> bool:
    """True -- the reason said (mlr.warn) -- when the run's hrfType cannot be run: a value that
    is neither 'canonical' nor 'GLMsingle library', or the library with a model that fits its own
    HRF (rfType 'gaussian-hdr': fit.LIBRARY_REFUSAL) -- fit.check_hrf_type, which pRFFit would
    raise in every call. ``models``: the scans' model files ({scan: model}); None: the rfType's
    dispatch. Said as '(pRF) ...' followed by 'Nothing was computed.'"""
    from . import fit as FIT
    names = [None] if models is None else sorted(set(models.values()))
    for model in names:
        try:
            FIT.check_hrf_type(fit_type_params, model, matlab=matlab)
        except ValueError as e:
            text = str(e)
            if text.startswith("(pRFFit) "):
                text = "(pRF) " + text[len("(pRFFit) "):]
            mlr.warn(text + ". Nothing was computed.")
            return True
    return False


def _refuse_other_parameters(params, old_fits, scan, model, params_info) -> bool:
    """True -- the reason said -- when a continued run's parameters for ``scan`` (the paramNames
    of prepare_fit_constraints' paramsInfo) are not those of the fits the analysis holds
    (``old_fits``: :func:`_scan_models`): saveAnalysis' Merge would refuse to join them after
    the computation (e.g. gaussian-hdr with diffOfGamma switched: 8 parameters against 5)."""
    if not old_fits:
        return False
    from . import merge as MG
    from . import models as M
    rf_type = str(_get(_fit_params(params), "rfType", "") or "gaussian")
    names = tuple(M.param_names(params_info.get("paramNames") if params_info is not None
                                else None))
    new = ("these settings", scan, rf_type, (model, names, len(names) if names else None))
    bad = MG.first_mismatch(old_fits + [new])
    if bad is None:
        return False
    old = bad[0] if bad[1] is new else bad[1]
    mlr.warn("(pRF) Analysis '%s' cannot be continued with these settings: %s holds %s, these "
             "settings would add %s -- saveAnalysis' Merge would not join them (one analysis "
             "holds the fits of one model and parameter set). Nothing was computed."
             % (str(_get(params, "saveName", "")), old[0], MG.describe_fits(old),
                MG.describe_fits(new)))
    return True


# ------------------------------------------------------------------ the port's own nested start
def _refuse_nested_start(fit_type_params) -> bool:
    """True -- the reason said (mlr.warn) -- when the run's nestedStart is not 'auto', 'on' or
    'off' (fit.nested_start_setting), which pRFGUI's popup never gives: a script's value."""
    from .fit import nested_start_setting
    try:
        nested_start_setting(fit_type_params)
    except ValueError as e:
        text = str(e)
        if text.startswith("(pRFFit) "):
            text = "(pRF) " + text[len("(pRFFit) "):]
        mlr.warn(text + ". Nothing was computed.")
        return True
    return False


def _continue_nested(params, scan, sources, nested):
    """A continued run's nested start for ``scan``, against the analysis it continues
    (``sources``: :func:`_scan_models`' (who, analysis) pairs): one analysis holds, for each scan,
    the fits of one fitting procedure -- with the nested start (its d has nestedStartWon:
    merge.nested_start_used) or without --, which saveAnalysis' Merge checks too
    (merge.NestedStartMismatch). ``nested``: what these settings give. Where the analysis' scan
    holds fits made otherwise: params without a nestedStart of their own (MATLAB's analyses,
    the port's before the option, a script's) follow the analysis -- said once --, params with
    one are refused, as are analyses whose view and file disagree (said). Returns the scan's
    nested start, or None (refused: nothing is computed)."""
    from . import merge as MG
    held = []
    for who, a in sources:
        d = a.get("d")
        cells = [] if d is None or is_empty(d) else list(mlab.as_cell_items(d))
        used = MG.nested_start_used(cells[scan - 1]) if len(cells) >= scan else None
        if used is not None:
            held.append((who, used))
    how = {True: "with", False: "without"}
    name = str(_get(params, "saveName", "") or "")
    for (who1, u1), (who2, u2) in zip(held, held[1:]):
        if u1 != u2:
            mlr.warn("(pRF) Analysis '%s' cannot be continued: %s holds fits of scan %i made %s "
                     "the nested start, %s holds fits made %s it -- one analysis holds the fits "
                     "of one fitting procedure. Nothing was computed. (Save the view's analysis "
                     "under another name -- File > Analysis > Save -- or load the file's, and "
                     "continue that one.)" % (name, who1, scan, how[u1], who2, how[u2]))
            return None
    if not held or held[0][1] == bool(nested):
        return bool(nested)
    old = held[0][1]
    if _nested_start_given(params):
        mlr.warn("(pRF) Analysis '%s' cannot be continued with these settings: the voxels of its "
                 "scan %i were fitted %s the nested start and these settings fit %s it "
                 "(%s) -- one analysis holds the fits of one fitting procedure. "
                 "Nothing was computed." % (name, scan, how[old], how[bool(nested)],
                                            _nested_setting_text(params)))
        return None
    mlr.warn("(pRF) Continuing analysis '%s': the voxels of its scan %i were fitted %s the nested "
             "start, so the new voxels are fitted %s it too (these settings have no nestedStart "
             "of their own)" % (name, scan, how[old], how[old]))
    return old


def _continue_coordinates(params, scan, sources, centres):
    """A continued run's stimulus grid for ``scan``, against the analysis it continues
    (``sources``: :func:`_scan_models`' (who, analysis) pairs): one analysis holds, for each scan,
    fits made on one stimulus grid -- the pixel centres (the port's default since 2026-12-08) or
    MATLAB's grid from edge to edge (MATLAB's analyses, the port's before, ``matlab=True``'s), as
    its d.stim says (merge.stim_grid_used) --, which saveAnalysis' Merge checks too
    (merge.StimGridMismatch). ``centres``: what these settings give (stimulus.use_pixel_centres).
    Where the analysis' scan holds fits on the other grid, the new voxels are fitted on the
    analysis' grid -- said once per scan --; analyses whose view and file disagree are refused
    (said). Returns True (the pixel centres) or False (MATLAB's grid), or None (refused: nothing
    is computed)."""
    from . import merge as MG
    from .stimulus import PIXEL_CENTRES
    held = []
    for who, a in sources:
        d = a.get("d")
        cells = [] if d is None or is_empty(d) else list(mlab.as_cell_items(d))
        grid = MG.stim_grid_used(cells[scan - 1]) if len(cells) >= scan else None
        if grid is not None:
            held.append((who, grid))
    name = str(_get(params, "saveName", "") or "")
    for (who1, g1), (who2, g2) in zip(held, held[1:]):
        if g1 != g2:
            mlr.warn("(pRF) Analysis '%s' cannot be continued: %s holds fits of scan %i made on "
                     "%s, %s holds fits made on %s -- one analysis holds the fits of one stimulus "
                     "grid. Nothing was computed. (Save the view's analysis under another name -- "
                     "File > Analysis > Save -- or load the file's, and continue that one.)"
                     % (name, who1, scan, MG.GRID_TEXT[g1], who2, MG.GRID_TEXT[g2]))
            return None
    if not held:
        return bool(centres)
    old = held[0][1] == PIXEL_CENTRES
    if old != bool(centres):
        mlr.warn("(pRF) Continuing analysis '%s': the voxels of its scan %i were fitted on %s, so "
                 "the new voxels are fitted on it too -- one analysis holds the fits of one "
                 "stimulus grid (a new analysis with these settings would use %s)"
                 % (name, scan, MG.GRID_TEXT[held[0][1]],
                    MG.GRID_TEXT[PIXEL_CENTRES if centres else "matlab"]))
    return old


def _first_tasks(n) -> int:
    """How many FitPool tasks a scan of ``n`` voxels' first block makes (compute_prf's
    n_tasks): with more than one, a pool of several workers starts its processes."""
    return -(-min(int(n), BLOCK_SIZE) // CHUNK_VOXELS)


def _nested_notes(params, fit_type_params, scans, rf_type, n_workers=1):
    """What a run says once, at the end of prepare, of the nested start: when it is used,
    :data:`NESTED_START_NOTE` (the setting -- or the continued analysis it follows --, the
    model's nested point, with the library the second re-check, the Gaussian's prefit's size --
    the largest scan's --, and where worker processes fit, its copy in their temporary folder),
    then with plain nelder-mead and a nested point on a bound :data:`NESTED_NELDER_MEAD_WARNING`;
    when 'auto' leaves it off only because of plain nelder-mead, :data:`NESTED_AUTO_OFF_NOTE`;
    with nestedStart 'on' where a scan's model does not contain the Gaussian, or for a
    prefit-only run, why the nested start is not used there. Nothing for a run whose 'auto'
    leaves it off otherwise (MATLAB's models: their messages as before)."""
    from . import fit as FIT
    from . import models as M
    setting = nested_start_of(params)
    used = [sj for sj in scans if sj.nested]
    algorithm = FIT.fit_algorithm(fit_type_params)
    if used:
        big = max(used, key=lambda sj: int(_vec(sj.concat_info.runTransition)[-1]))
        n_frames = int(_vec(big.concat_info.runTransition)[-1])
        nbytes, shape = _prefit_bytes(fit_type_params, n_frames)
        if setting == "auto" and FIT.nested_start_wanted(fit_type_params):
            how = "nestedStart 'auto': on for rfType '%s' with %s" % (rf_type, algorithm)
        elif setting == "auto":
            how = "as the analysis this run continues was fitted"
        else:
            how = "nestedStart '%s'" % setting
        library = NESTED_LIBRARY_COST if HL.hrf_type(fit_type_params) == HL.LIBRARY else ""
        pool = NESTED_POOL_TEXT if (int(n_workers) > 1 and any(
            _first_tasks(sj.x.size) > 1 for sj in used)) else ""
        mlr.warn(NESTED_START_NOTE % ("(pRF)", how, NESTED_POINT_TEXT.get(big.model, "its nested "
                                                                          "point"),
                                      library, _size_text(nbytes),
                                      "scan %i: %s" % (big.scan, shape), pool))
        if algorithm not in FIT.ALGORITHMS_WITH_CONSTRAINTS:
            bounds = list(dict.fromkeys(NESTED_BOUND_TEXT[sj.model] for sj in used
                                        if sj.model in NESTED_BOUND_TEXT))
            if bounds:
                mlr.warn(NESTED_NELDER_MEAD_WARNING % ("(pRF)", "; ".join(bounds)))
    elif FIT.nested_auto_declined(fit_type_params):
        model = scans[0].model if scans else None
        mlr.warn(NESTED_AUTO_OFF_NOTE % ("(pRF)", rf_type, NESTED_BOUND_TEXT.get(
            model, "surround gain 0, its minimum")))
    if setting != "on":
        return
    if bool(_num(_get(fit_type_params, "prefitOnly"), 0)):
        mlr.warn("(pRF) nestedStart 'on' is not used by a prefit-only run (it has no nonlinear "
                 "fit)")
        return
    for sj in scans:
        if sj.nested:
            continue
        if not M.model_by_name(sj.model).nests_gaussian:
            why = ("rfType '%s' is the circular Gaussian itself" % rf_type
                   if sj.model == M.GAUSSIAN_MODEL else
                   "%s.m does not contain the circular Gaussian" % sj.model)
        else:
            why = ("%s.m computes other frames of scan %i than pRF_gaussian (it allocates "
                   "more, or -- with matlab=True, each model file's own junk frames -- drops junk "
                   "frames pRF_gaussian.m keeps), so it does not contain the Gaussian there"
                   % (sj.model, sj.scan))
        mlr.warn("(pRF) nestedStart 'on': scan %i's voxels are fitted from the usual start only "
                 "-- %s" % (sj.scan, why))


# --------------------------------------------------------------------- the model's overlays
def overlay_names(model, hrf_type=None) -> tuple:
    """The overlays of an analysis whose voxels ``model`` fits (a models.Model, or its file's
    name): pRF.m's four (:data:`OVERLAY_NAMES`), then the model's own (``Model.extra_overlays``:
    pRF_elliptical's sigmaRatio, theta and radialDeviation; none for the model files), then --
    with ``hrf_type`` 'GLMsingle library' (the port's own HRF option) -- :data:`HRF_INDEX_OVERLAY`
    (None or 'canonical': none)."""
    from . import models as M
    if isinstance(model, str):
        model = M.model_by_name(model)
    hrf = (HRF_INDEX_OVERLAY,) if hrf_type == HL.LIBRARY else ()
    return OVERLAY_NAMES + tuple(model.extra_overlays) + hrf


def _extra_spec(name):
    """(range, clip, colormap name) of a model's own overlay (:data:`EXTRA_OVERLAY_SPECS`), or
    of :data:`HRF_INDEX_OVERLAY` (:data:`HRF_INDEX_SPEC`)."""
    spec = HRF_INDEX_SPEC if name == HRF_INDEX_OVERLAY else EXTRA_OVERLAY_SPECS.get(name)
    if spec is None:
        raise ValueError("(pRF) The model's overlay %r has no display settings: add them to "
                         "driver.EXTRA_OVERLAY_SPECS" % name)
    return spec


def _scan_model(job, sj):
    """The models.Model a scan's voxels are fitted with: the job's model file of the scan
    (``PRFScanJob.model``: :func:`_scan_models`), else the rfType's (models.get_model)."""
    from . import models as M
    if sj.model is not None:
        return M.model_by_name(sj.model)
    rf_type = str(_get(_fit_params(job.params), "rfType", "") or "gaussian")
    return M.get_model(rf_type, job.matlab)


def _job_overlay_names(job) -> tuple:
    """The overlays of the analysis a job makes: :func:`overlay_names` of its scans' model (one
    analysis holds the fits of one model: every scan's is the same, :func:`_scan_models`) and
    its hrfType."""
    hrf = hrf_type_of(job.params)
    names = {overlay_names(_scan_model(job, sj), hrf) for sj in job.scans}
    if len(names) > 1:
        raise ValueError("(pRF) The scans of one run fit models with different overlays: %s"
                         % sorted(names))
    if names:
        return names.pop()
    return OVERLAY_NAMES + ((HRF_INDEX_OVERLAY,) if hrf == HL.LIBRARY else ())


def _model_notes(params, models, save):
    """What a run of the port's own 'gaussian-elliptical' (its scans' model pRF_elliptical) says
    once, at the end of prepare (mlr.warn, as the other warnings of prepare: the GUI's status bar
    and command window): :data:`ELLIPTICAL_SAVE_NOTE` when it saves its analysis, then
    :data:`ELLIPTICAL_NOISE_WARNING` when it fits -- with any algorithm; not for a prefit-only
    run, whose fits are the prefit's circles (sigmaRatio 1) -- last, so that the status bar keeps
    the one that asks for something. Before them, a run of the port's own hrfType 'GLMsingle
    library' that saves says :data:`LIBRARY_SAVE_NOTE` -- unless its model is one of the port's
    own (:data:`_MATLAB_CANNOT_USE`), whose notes say that MATLAB cannot use the analysis at
    all. A run of the port's own 'divNorm-neural' that saves says :data:`DIVNORM_NEURAL_SAVE_NOTE`;
    a run of pRFv2's divNorm (pRF_divNorm, whatever rfType runs it) whose HRF undershoots
    (:func:`hrf_undershoot`) says :data:`DIVNORM_UNDERSHOOT_WARNING`, last -- prefit-only runs
    too, whose prefit meets the same poles. Nothing for the other models with the canonical
    HRF."""
    if save and _library(params) and not set(models.values()) & set(_MATLAB_CANNOT_USE):
        mlr.warn(LIBRARY_SAVE_NOTE % "(pRF)")
    if save and _DIVNORM_NEURAL in models.values():
        mlr.warn(DIVNORM_NEURAL_SAVE_NOTE % "(pRF)")
    if _DIVNORM in models.values():
        why = hrf_undershoot(params)
        if why:
            mlr.warn(DIVNORM_UNDERSHOOT_WARNING % (
                "(pRF)", divnorm_model_text(_get(_fit_params(params), "rfType", "")), why))
    if _ELLIPTICAL not in models.values():
        return
    fit = _fit_params(params)
    if save:
        mlr.warn(ELLIPTICAL_SAVE_NOTE % "(pRF)")
    if not bool(_num(_get(fit, "prefitOnly"), 0)):
        mlr.warn(ELLIPTICAL_NOISE_WARNING % "(pRF)")


def prepare_prf(v, params, *, save=True, n_workers=None, matlab=False, disp=None):
    """pRF's prepare stage (GUI thread; ``params`` reconciled and checked): per scan the voxel
    restriction, the stimulus, pRFFit's concatInfo, the model's parameters and constraints
    (fit.py prepare_fit_constraints: the constraint dialog when defaultConstraints is off with an
    algorithm that has constraints) -- of the model the scan fits (the rfType's, a continued
    analysis' own: :func:`_scan_models`) --, the frame period, junk frames and time-series file;
    pRF_DoG_CSS's power (models.DOG_CSS_LITERAL_POWER, read here for the whole run); the worker
    processes (``n_workers``, else the params' ``numWorkers``, else :func:`default_workers`),
    the job's params without ``numWorkers`` (:func:`_analysis_params`: the analysis never keeps
    it). Changes nothing in the view. The port's own 'gaussian-elliptical' says its notes once,
    at the end (:func:`_model_notes`), as a run of the port's own hrfType 'GLMsingle library'
    that saves says its note. Returns a :class:`PRFJob`, or None: a scan has no voxels
    (MATLAB's 'No voxels to analyze with current restriction' and return: nothing installed), the
    constraint dialog was cancelled, the analysis to continue holds the fits of another model or
    parameter set than these settings fit (or of two: the view's analysis and its file
    disagree) or of another HRF setting (hrfType), the hrfType cannot be run (neither
    'canonical' nor 'GLMsingle library', or the library with rfType 'gaussian-hdr':
    :func:`_refuse_hrf_type`), or -- with ``save`` -- the window is read-only."""
    from . import fit as FIT
    from . import models as M
    from .fit import prepare_fit_constraints
    from .stimulus import get_stim, use_pixel_centres
    if save and _refuse_read_only(v):
        return None
    n_workers = _worker_count(params, n_workers)
    params = _analysis_params(params)
    disp = disp or mlr.disp
    group = params.groupName
    group_num = job_group_num(v, group)
    fit = _fit_params(params)
    fit_type_params = _compute_fit_params(params)
    if bool(_num(_get(fit, "crossval"), 0)):
        mlr.warn("(pRF) crossval is ignored: leave-one-run-out cross-validation is done only by "
                 "pRFv2's cluster split runner (pRFSplit / pRFRunSplits), which mrPyTools does "
                 "not port; MATLAB's pRF ignores the box too and fits all runs together")
    disp(_header())
    # (num2str(params.scanNum,'%i '): the format's trailing blank is trimmed)
    disp("(pRF) Running on scans %s:%s (restrict %s)" % (
        group, " ".join(mlab.sprintf_i(s) for s in _vec(params.scanNum)), params.restrict))
    scan_list = [int(s) for s in _vec(params.scanNum)]
    # (the HRF option, before anything is asked or computed: its value, and gaussian-hdr -- which
    # fits its own HRF -- refused with the library; again below with the scans' models)
    if _refuse_hrf_type(fit_type_params, matlab=matlab):
        return None
    if _refuse_nested_start(fit_type_params):
        return None
    sources = []
    found = _scan_models(v, params, group_num, scan_list, matlab=matlab, save=save,
                         sources_out=sources)
    if found is None:
        return None
    models, old_fits = found
    if _refuse_hrf_type(fit_type_params, models, matlab=matlab):
        return None
    hrf = hrf_type_of(params)
    continued = bool(_num(_get(params, "mergeAnalysis"), 0))
    prefit_only = bool(_num(_get(fit_type_params, "prefitOnly"), 0))
    scans = []
    for scan in scan_list:
        x, y, z = get_voxel_restriction(v, params, scan, disp=disp)
        if x.size == 0:
            disp("(pRF) No voxels to analyze with current restriction")
            return None
        dims = tuple(int(d) for d in _vec(view_get(v, "scanDims", scan, group_num))[:3])
        ci = first_fit_concat_info(v, scan, group_num, matlab=matlab)
        fp = fit.copy(deep=False)
        fp.concatInfo = ci
        # (the stimulus' coordinates: the pixel centres unless matlab or
        # stimulus.MATLAB_STIM_COORDINATES -- a continued run the analysis' own grid)
        centres = use_pixel_centres(matlab)
        if continued and sources:
            centres = _continue_coordinates(params, scan, sources, centres)
            if centres is None:
                return None
        stim = get_stim(v, scan, fp, matlab=matlab, group_num=group_num, pixel_centres=centres)
        if stim is None:
            return None
        params_info = prepare_fit_constraints(v, scan, fit_type_params, stim, concatInfo=ci,
                                              matlab=matlab, disp=disp, model=models[scan])
        if params_info is None:                  # (no stimulus: MATLAB's pRFFit returns [])
            return None
        if _refuse_other_parameters(params, old_fits, scan, models[scan], params_info):
            return None
        junk_frames = view_get(v, "junkFrames", scan, group_num)
        # (the port's own nested start: where the scan's model contains the Gaussian in the
        # voxels' calls -- a continued run as the analysis' fits have it; never a prefit-only run,
        # which has no nonlinear fit: its fits join either kind, merge.check_models)
        nested = FIT.nested_start_applies(fit_type_params, models[scan], stim, ci, junk_frames,
                                          matlab=matlab)
        if continued and sources and not prefit_only:
            nested = _continue_nested(params, scan, sources, nested)
            if nested is None:
                return None
        nested = bool(nested) and not prefit_only
        if matlab:
            # MATLAB's viewGet(v,'framePeriod'): the current scan's (of the group pRF set)
            frame_period = view_get(v, "framePeriod", _matlab_current_scan(v, group_num),
                                    group_num)
        else:
            frame_period = view_get(v, "framePeriod", scan, group_num)
        scans.append(PRFScanJob(
            scan=scan, x=x, y=y, z=z, scan_dims=dims, stim=stim, concat_info=ci,
            frame_period=_num(frame_period), junk_frames=junk_frames,
            tseries_path=view_get(v, "tseriesPathStr", scan, group_num), params_info=params_info,
            model=models[scan], nested=bool(nested),
            nested_params_info=FIT.nested_params_info(params_info) if nested else None))
    # (the overlays the analysis will have, checked before anything is computed: a model's own
    # overlay without display settings stops here, not at the install after the fits)
    for model in set(models.values()):
        for name in overlay_names(model, hrf)[len(OVERLAY_NAMES):]:
            _extra_spec(name)
    _nested_notes(params, fit_type_params, scans,
                  str(_get(fit, "rfType", "") or "gaussian"), n_workers)
    _model_notes(params, models, save)
    return PRFJob(group_name=group, params=params, n_scans=int(view_get(v, "nScans", group_num)),
                  scans=scans, save=save, n_workers=n_workers,
                  matlab=matlab, literal_power=bool(M.DOG_CSS_LITERAL_POWER),
                  lean=bool(FIT.LEAN_OBJECTIVE), date=datestr_now())


# ---------------------------------------------------------------------------------- the fits
_NAN_MESSAGE = "(pRFFit) Nan found in tSeries for voxel "


def _name_group(msg, group):
    """pRFFit's NaN message names the scan's group -- ``viewGet(v,'groupName')``, which a
    worker's call, without a view, leaves out: put in here."""
    if group and msg.startswith(_NAN_MESSAGE) and " in scan :" in msg:
        return msg.replace(" in scan :", " in scan %s:" % group, 1)
    return msg


def _fit_voxels(static, task):
    """The per-voxel fits of one task (in a worker process or the computing thread): pRF.m's
    parfor body for the voxels ``task`` = (indices (0-based, of the scan's voxels), x, y, z,
    time series rows). Returns (results, messages): per voxel None or (r2, polarAngle,
    eccentricity, std, params, r) -- and, for a fit with hrfType 'GLMsingle library' (it returns
    fit.hrfIndex), its hrfIndex as a seventh value (a float); for a fit with the port's own
    nested start (``static['nested']``: the circular Gaussian's fitTypeParams, prefit,
    paramsInfo, concatInfo and model, :func:`compute_prf`) the voxel's Gaussian fit first --
    quiet: of its warnings only those the model's call for the voxel does not give too --, then
    the model's with it (pRFFit's ``nested``), whose result
    has its hrfIndex (NaN with the canonical HRF) seventh and its nestedStartWon eighth -- only
    these go back from a worker (a prefit-only fit's modelResponse, the whole prefit, stays
    there)."""
    from .fit import pRFFit
    idx, xs, ys, zs, ts = task
    group = static.get("groupName", "")
    nested = static.get("nested")
    msgs = []
    out = []
    for k in range(len(idx)):
        series = np.asarray(ts[k], dtype=float).reshape(-1, 1)
        gauss = None
        gauss_warns = []
        if nested is not None:
            gauss = pRFFit(None, static["scan"], float(xs[k]), float(ys[k]), float(zs[k]),
                           stim=static["stim"], concatInfo=nested["concatInfo"],
                           prefit=nested["prefit"], fitTypeParams=nested["fitTypeParams"],
                           dispIndex=float(idx[k] + 1), dispN=float(static["n"]),
                           tSeries=series, framePeriod=static["framePeriod"],
                           junkFrames=static["junkFrames"], paramsInfo=nested["paramsInfo"],
                           matlab=static["matlab"], model=nested["model"],
                           literal_power=static.get("literalPower"),
                           double=static.get("double"), lean=static.get("lean"),
                           disp=lambda m: None, warn=gauss_warns.append)
        n_before = len(msgs)
        fit = pRFFit(None, static["scan"], float(xs[k]), float(ys[k]), float(zs[k]),
                     stim=static["stim"], concatInfo=static["concatInfo"],
                     prefit=static["prefit"], fitTypeParams=static["fitTypeParams"],
                     dispIndex=float(idx[k] + 1), dispN=float(static["n"]),
                     tSeries=series,
                     framePeriod=static["framePeriod"], junkFrames=static["junkFrames"],
                     paramsInfo=static["paramsInfo"], matlab=static["matlab"],
                     model=static.get("model"), literal_power=static.get("literalPower"),
                     double=static.get("double"), lean=static.get("lean"), nested=gauss,
                     disp=lambda m: msgs.append(("disp", _name_group(m, group))),
                     warn=lambda m: msgs.append(("warn", m)))
        if gauss_warns:
            # (the Gaussian's warnings before the model's, but only those the model's call for
            # the voxel does not give too -- percentTSeries', the scan-length one --: the voxel's
            # warnings as without the nested start)
            said = {m for kind, m in msgs[n_before:] if kind == "warn"}
            msgs[n_before:n_before] = [("warn", m) for m in dict.fromkeys(gauss_warns)
                                       if m not in said]
        if fit is None:
            out.append(None)
            continue
        one = (float(fit.r2), float(np.ravel(fit.polarAngle)[0]),
               float(np.ravel(fit.eccentricity)[0]), float(np.ravel(fit.std)[0]),
               np.asarray(fit.params, dtype=float).ravel(),
               np.asarray(fit.r, dtype=float).ravel())
        if NESTED_WON_FIELD in fit:             # (the nested start: hrfIndex or NaN, which end)
            one += (float(np.ravel(fit.hrfIndex)[0]) if "hrfIndex" in fit else float("nan"),
                    float(np.ravel(fit[NESTED_WON_FIELD])[0]))
        elif "hrfIndex" in fit:                 # (hrfType 'GLMsingle library': the fit's HRF)
            one += (float(np.ravel(fit.hrfIndex)[0]),)
        out.append(one)
    return out, msgs


_WORKER: dict = {}


def _worker_init(static_file):
    """A worker process' start (after core/cpus.py worker_start, its initializer, set its BLAS
    threads and imported this module): the scan's static data -- the stimulus operator's arrays
    and the prefit's model responses memory-mapped from the job's files."""
    with open(static_file, "rb") as f:
        static = pickle.load(f)
    _restore_arrays(static)
    _WORKER.clear()
    _WORKER.update(static)


def _worker_fit(task):
    return _fit_voxels(_WORKER, task)


class _NpyRef:
    """An array saved to a file for the workers (memory-mapped there, read only)."""

    def __init__(self, path):
        self.path = path


class _NpyStim:
    """The stimulus operator (models.StimOperator) saved for the workers: its arrays' files."""

    def __init__(self, paths):
        self.paths = dict(paths)


def _restore_arrays(static):
    from .models import StimOperator
    st = static["stim"]
    if isinstance(st, _NpyStim):
        static["stim"] = StimOperator.from_arrays(
            {name: np.load(path, mmap_mode="r") for name, path in st.paths.items()})
    for pre in (static["prefit"], (static.get("nested") or {}).get("prefit")):
        if pre is not None and isinstance(pre.get("modelResponse"), _NpyRef):
            pre.modelResponse = np.load(pre.modelResponse.path, mmap_mode="r")


def _static_for_workers(static, folder):
    """A copy of ``static`` whose big arrays are .npy files in ``folder``: the stimulus
    operator's arrays (StimOperator.arrays: the frames, and for a double operator the frames in
    double, written once for all workers; the frames without the pixels that are zero in every
    frame only when the workers' fits use the lean objective -- not for a prefit-only run, nor
    with ``static['lean']`` false), the prefit's model responses and, for the port's own nested
    start, the circular Gaussian's prefit's (``static['nested']``: as large as a 'gaussian' run's
    prefit -- 0.76 GB with the GLMsingle library's full prefit at 1,244 frames)."""
    out = dict(static)
    paths = {}
    fit = static.get("fitTypeParams")
    prefit_only = bool(_num(_get(fit, "prefitOnly"), 0)) if fit is not None else False
    pruned = static.get("lean") is not False and not prefit_only
    for name, arr in static["stim"].arrays(pruned=pruned).items():
        path = os.path.join(folder, "stim_%s.npy" % name)
        np.save(path, np.asarray(arr))           # (np.save keeps Fortran order)
        paths[name] = path
    out["stim"] = _NpyStim(paths)
    pre = static["prefit"]
    if pre is not None and "modelResponse" in pre:
        pre2 = pre.copy(deep=False)
        path = os.path.join(folder, "prefitModelResponse.npy")
        np.save(path, np.asarray(pre.modelResponse))
        pre2.modelResponse = _NpyRef(path)
        out["prefit"] = pre2
    nested = static.get("nested")
    if nested is not None and nested.get("prefit") is not None \
            and "modelResponse" in nested["prefit"]:
        pre2 = nested["prefit"].copy(deep=False)
        path = os.path.join(folder, "nestedPrefitModelResponse.npy")
        np.save(path, np.asarray(nested["prefit"].modelResponse))
        pre2.modelResponse = _NpyRef(path)
        out["nested"] = dict(nested, prefit=pre2)
    return out


@contextlib.contextmanager
def _main_hidden():
    """While worker processes start ('spawn'), keep them from importing the parent's main
    script: an unguarded script would run again in every child (and the GUI's would load Qt
    there), and a script that imports numpy would load it before the child's initializer sets
    its BLAS threads (core/cpus.py worker_start). multiprocessing's spawn preparation reads
    __main__'s __spec__ and __file__ when it starts a process: they are hidden meanwhile.
    ProcessPoolExecutor starts its processes as tasks are submitted, so the submissions run
    inside this (:meth:`FitPool._spawning`)."""
    main = sys.modules.get("__main__")
    saved = {}
    if main is not None:
        for attr in ("__spec__", "__file__"):
            if hasattr(main, attr):
                saved[attr] = getattr(main, attr)
    try:
        if main is not None:
            main.__spec__ = None
            if "__file__" in saved:
                del main.__file__
        yield
    finally:
        if main is not None:
            for k, val in saved.items():
                setattr(main, k, val)


def _spawn_executor(n, static_file, blas_threads=1):
    """A concurrent.futures ProcessPoolExecutor of ``n`` 'spawn' processes (started as tasks
    are submitted). Each starts in core/cpus.py worker_start -- which sets its BLAS threads
    (``blas_threads``; 0 or None: as inherited) in the process itself, before numpy is imported
    there -- and then runs :func:`_worker_init`, named as a string so that this module (and
    numpy) is imported only then. A process that dies breaks it: every pending task then raises
    BrokenProcessPool."""
    return _cf.ProcessPoolExecutor(
        max_workers=n, mp_context=multiprocessing.get_context("spawn"),
        initializer=cpus.worker_start,
        initargs=(blas_threads, "%s:%s" % (__name__, _worker_init.__name__), static_file))


def _end_processes(executor):
    """Terminate an executor's processes now (Cancel, an error) and wait for them to end."""
    terminate = getattr(executor, "terminate_workers", None)    # (Python 3.14)
    procs = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    if terminate is not None:
        try:
            terminate()
        except Exception:  # noqa: BLE001  (already shut down: the processes below are ended)
            pass
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        try:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join(5)
        except Exception:  # noqa: BLE001
            pass


class _Batch:
    """The tasks of one :meth:`FitPool.submit` (a block of voxels) -- their futures, or with one
    worker the tasks themselves, fitted when the batch is collected -- and their results as they
    come in."""

    def __init__(self, tasks, on_done, local):
        self.tasks = list(tasks)
        self.on_done = on_done
        self.local = local                  # (one worker: fitted in the collecting thread)
        self.results = [None] * len(self.tasks)
        self.index = {}                     # future -> task number
        self.pending = set()                # futures not taken in yet
        # futures that failed while an earlier batch was collected (the first of them, in task
        # order, raised as soon as this one's collect begins), and the broken pool submit found
        self.failed = []
        self.error = None


class FitPool:
    """The per-voxel fits of one scan: ``n_workers`` 'spawn' processes (a concurrent.futures
    ProcessPoolExecutor) given the scan's static data -- the stimulus operator's arrays and the
    prefit's model responses as memory-mapped files in a temporary folder -- and used for every
    block, or -- one worker -- this thread. ``blas_threads`` (>= 1): the threads of each
    process' BLAS library, which each process sets itself (core/cpus.py worker_start, its
    initializer: :data:`BLAS_THREAD_VARIABLES` in its own environment before numpy is imported
    there; this process' environment is never touched); one by default: the processes are the
    parallelism -- with OpenBLAS (Linux; measured in the Claude sandbox, 4 CPUs) BLAS threads
    on top of them made 4 workers ~10x slower, while on the user's Mac (Apple M1 Ultra,
    Accelerate) pinned and default threads were within ~5 % for 1 to 20 workers --; 0 or None
    leaves each process' environment as inherited. One worker fits in this thread with this
    process' own BLAS threads (several by default on Linux: OpenBLAS starts one per CPU), so 1
    against N workers could differ at rounding level wherever a BLAS result depends on its
    thread count: OpenBLAS' float64 dot of 27,456 elements (a 143 x 192 frame's pixels)
    differs between 1 and 4 threads, gemv and gemm at the fits' sizes did not, and the fits of
    1, 2 and 3 workers in test_pool_gives_the_same_numbers came out equal also with OpenBLAS
    unpinned in the test process (2026-12-03) -- the sandbox's test runs pin
    OPENBLAS_NUM_THREADS=1 in every process, so they cannot show such a difference. :meth:`submit`
    queues a block's tasks and returns at once, :meth:`collect` waits for them -- so the next
    block's tasks can be queued before a block's results are taken in --; :meth:`run` does
    both. A context manager: leaving it ends the processes and removes the folder (so does a
    failure while it starts)."""

    def __init__(self, static, n_workers, n_tasks_hint=None, *, blas_threads=1):
        self.static = static
        self.n_workers = int(n_workers)
        self.blas_threads = blas_threads
        self.executor = None
        self.folder = None
        self._n_processes = 0
        self._open = []                     # batches submitted, not collected
        if self.n_workers > 1 and (n_tasks_hint is None or n_tasks_hint > 1):
            n = self.n_workers if n_tasks_hint is None else min(self.n_workers, n_tasks_hint)
            try:
                self.folder = tempfile.mkdtemp(prefix="mrpy_prf_")
                static_file = os.path.join(self.folder, "static.pkl")
                with open(static_file, "wb") as f:
                    pickle.dump(_static_for_workers(static, self.folder), f,
                                protocol=pickle.HIGHEST_PROTOCOL)
                self.executor = _spawn_executor(n, static_file, blas_threads=blas_threads)
                self._n_processes = n
            except BaseException:
                self.close(terminate=True)
                raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(terminate=exc[0] is not None)
        return False

    def close(self, terminate=False):
        """End the processes -- at once with ``terminate``, else after their tasks --, remove
        the temporary folder and let the static data go (``static``: None -- its prefits, with
        the nested start two of them, 0.76 GB each with the GLMsingle library's full prefit at
        1,244 frames, would stay alive with the pool object until the next scan's pool replaces
        it). A pool is not used after it is closed."""
        executor, self.executor = self.executor, None
        self._open = []
        self.static = None
        try:
            if executor is not None:
                if terminate:
                    _end_processes(executor)
                else:
                    executor.shutdown(wait=True)
        finally:
            if self.folder is not None:
                shutil.rmtree(self.folder, ignore_errors=True)
                self.folder = None

    @contextlib.contextmanager
    def _spawning(self):
        """Around submissions: while the executor may still start processes -- it starts them
        in submit, up to its number --, __main__ hidden (:func:`_main_hidden`); once all have
        started, nothing. (The processes' BLAS threads are set by the processes themselves:
        this process' environment is not touched.)"""
        procs = getattr(self.executor, "_processes", None)
        if isinstance(procs, dict) and len(procs) >= self._n_processes:
            yield
            return
        with _main_hidden():
            yield

    def submit(self, tasks, *, on_done=None):
        """Queue ``tasks`` (:func:`_fit_voxels`' tasks) on the processes and return at once:
        the batch :meth:`collect` takes. ``on_done(k, result)`` as task k ends -- always in the
        collecting thread, from :meth:`collect` of this batch or of an earlier one (whose last
        tasks may end after this batch's first ones). With one worker the tasks are fitted when
        the batch is collected. A pool found broken here (a worker died) is reported by
        collect, where the batch's results were awaited."""
        batch = _Batch(tasks, on_done, local=self.executor is None)
        if batch.local:
            return batch
        try:
            with self._spawning():
                for k, task in enumerate(batch.tasks):
                    f = self.executor.submit(_worker_fit, task)
                    batch.index[f] = k
                    batch.pending.add(f)
        except _cf.process.BrokenProcessPool as e:
            batch.error = e
        self._open.append(batch)
        return batch

    def collect(self, batch, *, cancelled):
        """The results of ``batch``'s tasks in their order, once all have ended. ``cancelled()``
        is polled while waiting (a Cancel terminates the processes and raises
        :class:`~mrpytools.core.jobs.Cancelled`); the ``on_done`` of every batch queued is
        called as its tasks end. A worker's error in one of this batch's tasks is raised here:
        at once when tasks of it failed while an earlier batch was collected (the first of
        them in task order -- the order the tasks are dispatched in --, without waiting for
        the batch's other tasks), else as it comes in; one in a later batch's task when that
        batch is collected: whatever this batch's results lead to comes first, as when the
        batches ran one after the other. A worker that died raises RuntimeError
        (:data:`BROKEN_POOL_MESSAGE`). Either way the processes are terminated."""
        if batch.local:
            for k, task in enumerate(batch.tasks):
                check_cancelled(cancelled)
                batch.results[k] = _fit_voxels(self.static, task)
                if batch.on_done is not None:
                    batch.on_done(k, batch.results[k])
            return batch.results
        if self.executor is None:
            raise RuntimeError("(pRF) FitPool.collect: the processes have been ended")
        try:
            if batch.error is not None:
                raise batch.error
            if batch.failed:                # (failed while an earlier batch was collected)
                min(batch.failed, key=batch.index.get).result()
            while batch.pending:
                if cancelled():
                    raise Cancelled()
                watched = set().union(*(b.pending for b in self._open))
                done, _ = _cf.wait(watched, timeout=0.1, return_when=_cf.FIRST_COMPLETED)
                for b in list(self._open):
                    for f in sorted(done & b.pending, key=b.index.get):
                        b.pending.discard(f)
                        if b is not batch and f.exception() is not None:
                            b.failed.append(f)              # (raised by its own collect)
                            continue
                        k = b.index[f]
                        b.results[k] = f.result()           # (this batch's error: raised)
                        if b.on_done is not None:
                            b.on_done(k, b.results[k])
        except _cf.process.BrokenProcessPool as e:
            self.close(terminate=True)
            raise RuntimeError(BROKEN_POOL_MESSAGE) from e
        except BaseException:
            self.close(terminate=True)
            raise
        self._open.remove(batch)
        return batch.results

    def run(self, tasks, *, cancelled, on_done=None):
        """The results of ``tasks`` (:func:`_fit_voxels`' tasks) in their order:
        :meth:`submit`, then :meth:`collect` (Cancel, a worker's error, a dead worker: the
        processes terminated)."""
        try:
            batch = self.submit(tasks, on_done=on_done)
        except BaseException:
            self.close(terminate=True)
            raise
        return self.collect(batch, cancelled=cancelled)


def fit_pool(static, tasks, n_workers, *, cancelled, on_done=None):
    """:class:`FitPool` for one list of tasks (the processes end when it returns)."""
    with FitPool(static, n_workers, len(tasks)) as pool:
        return pool.run(tasks, cancelled=cancelled, on_done=on_done)


class _ScanMessages:
    """What compute says for one scan (the job's Messages): pRFFit's scan-length warning, which
    every voxel's call gives -- the workers' too --, once per text."""

    def __init__(self, messages):
        from .fit import SCAN_LENGTH_WARNING
        self._messages = messages
        self._prefix = SCAN_LENGTH_WARNING
        self._said = set()

    def disp(self, msg):
        self._messages.disp(msg)

    def warn(self, msg):
        if msg.startswith(self._prefix):
            if msg in self._said:
                return
            self._said.add(msg)
        self._messages.warn(msg)


def _canonical(job, sj, state, x, y, z, raw_params, ts_of, static, messages, hrf_index=None,
               fitted=None):
    """The canonical model after a block (pRF.m:264-289, MATLAB's ``global canonIdx`` in
    ``state['canonIdx']``): pRFFit's getModelResponse on voxel canonIdx; when that fails, the
    next voxels until one gives a fit. Returns the canonical (MatStruct) or None. ``hrf_index``
    (hrfType 'GLMsingle library': the scan's voxels' hrfIndex, NaN where none) gives the call
    the HRF of the voxel tried, which getModelResponse with the library needs: the canonical is
    then that voxel's kernel as pRFFit keeps it (the response it convolves with, sampled at the
    frame period), with ``matlab`` too, whose calls get the first voxel's params, MATLAB's
    ``rawParams(:,1)``. A voxel without a finite hrfIndex -- its fit
    gave nothing, or it is not fitted yet -- gives no canonical, without a call or a message, as
    a voxel whose time series holds a NaN gives none with the canonical HRF; and the search
    stops at the first voxel not fitted yet (``fitted``: the voxels of the blocks so far),
    canonIdx left on it -- the next block's search starts there, and no warning --, since that
    voxel's HRF is not known yet (the canonical HRF is every voxel's: its search runs on into
    the later blocks' voxels, read from the file)."""
    from .fit import pRFFit
    n = x.size
    say = messages.disp
    # (the library: the voxels whose fits have ended -- beyond them no HRF is known yet)
    known = n if hrf_index is None or fitted is None else min(int(fitted), n)

    def model(idx, guarded=True):
        """pRFFit's getModelResponse on voxel idx; a fit that raises counts as none (MATLAB's
        try/catch; MATLAB's while loop has none: ``matlab`` lets its error through)."""
        if hrf_index is not None and not np.isfinite(hrf_index[idx]):
            return None                 # (the library: no fit, no HRF -- nothing to call)
        try:
            return _model(idx)
        except Exception as e:  # noqa: BLE001
            if job.matlab and not guarded:
                raise
            messages.disp("(pRF) canonical model of voxel [%i %i %i] failed: %s"
                          % (x[idx], y[idx], z[idx], e))
            return None

    def _model(idx):
        p = raw_params[:, 0 if job.matlab else idx]
        # (the library: the HRF of the voxel tried -- finite: model() calls only then)
        hrf = {} if hrf_index is None else {"hrfIndex": float(hrf_index[idx])}
        return pRFFit(None, sj.scan, float(x[idx]), float(y[idx]), float(z[idx]),
                      params=p.reshape(1, -1), stim=static["stim"],
                      concatInfo=static["concatInfo"], prefit=static["prefit"],
                      fitTypeParams=static["fitTypeParams"], dispIndex=float(n),
                      dispN=float(n), framePeriod=sj.frame_period, junkFrames=sj.junk_frames,
                      paramsInfo=static["paramsInfo"], getModelResponse=1,
                      tSeries=ts_of(idx), matlab=job.matlab, model=static.get("model"),
                      literal_power=static.get("literalPower"), double=static.get("double"),
                      disp=messages.disp, warn=messages.warn, **hrf)

    if state.get("canonIdx") is None:
        state["canonIdx"] = 1
    ci = state["canonIdx"]
    fit = None
    if ci <= n:
        say("\n(pRF) Attempting to obtain canonical from voxel [%i %i %i]."
            % (x[ci - 1], y[ci - 1], z[ci - 1]))
        fit = model(ci - 1)
        if fit is not None:
            say("\n(pRF) Using valid voxel: [%i %i %i].\n" % (x[ci - 1], y[ci - 1], z[ci - 1]))
            return fit.canonical
        say("\n(pRF) Current voxel invalid [%i %i %i], attempting to find valid voxel...\n"
            % (x[ci - 1], y[ci - 1], z[ci - 1]))
    elif job.matlab:
        raise IndexError("Index exceeds the number of array elements (canonIdx %i of %i voxels)"
                         % (ci, n))
    else:
        state["canonIdx"] = ci = 1
        fit = model(0)
        if fit is not None:
            return fit.canonical
    while state["canonIdx"] < n:
        idx = state["canonIdx"] - 1
        if idx >= known:
            return None                 # (the library: not fitted yet -- after the next block)
        fit = model(idx, guarded=False)
        state["canonIdx"] += 1
        if fit is not None:
            k = min(state["canonIdx"], n) - 1
            say("\n(pRF) Valid voxel found: [%i %i %i]! Using for the rest of the analysis...\n"
                % (x[k], y[k], z[k]))
            if not job.matlab:
                state["canonIdx"] = idx + 1            # (the voxel found, not the next one)
            return fit.canonical
    if job.matlab:
        raise RuntimeError("(pRF) no voxel gives a canonical model (MATLAB: fit.canonical of "
                           "an empty fit)")
    messages.warn("(pRF) No voxel of scan %i gives a canonical model: canonicalModel left "
                  "empty" % sj.scan)
    return None


def _stim_cell(stim) -> list:
    """The stim cell (a list of stim structs) of what pRFFit returned as ``fit.stim``: the
    structs themselves, or a StimOperator's."""
    from .models import StimOperator
    if isinstance(stim, StimOperator):
        return list(stim.stim)
    return list(stim) if isinstance(stim, (list, tuple)) else list(mlab.as_cell_items(stim))


def _clear_fit_caches():
    """models.clear_caches() -- the fitting core's caches, if it keeps any -- when a job ends."""
    from . import models
    clear = getattr(models, "clear_caches", None)
    if clear is not None:
        clear()


def compute_prf(job, progress, cancelled):
    """pRF's compute stage: per scan the stimulus operator (models.prepare_stim, once: in double
    for 'levenberg-marquardt', fit.fit_in_double), pRFFit's first call (returnPrefit; Cancel is
    polled while the prefit computes), the voxels in blocks of :data:`BLOCK_SIZE` -- in
    loadROITSeries' order, their time series read from the file -- fitted by pRFFit in a
    :class:`FitPool`, the canonical model after each block. Every pRFFit call gets the
    paramsInfo prepare made (no dialog) and dispFit off. Never touches ``mlr``, a view or Qt.
    With hrfType 'GLMsingle library' (in fitTypeParams, which every call gets) the first call's
    prefit is the joint one (HRFs x grid points x frames, float32: the workers memory-map it as
    the canonical prefit), each voxel's hrfIndex comes back with its fit, and each scan's d gets
    ``hrfIndex`` and ``hrfLibrary`` (:func:`hrf_library_record`). Returns a :class:`PRFResult`."""
    from . import models as M
    from .fit import fit_in_double, nested_fit_type_params, pRFFit
    GAUSSIAN_MODEL = M.GAUSSIAN_MODEL
    msgs = job.messages
    fit_params = _compute_fit_params(job.params)
    result = PRFResult(job)
    state: dict = {"canonIdx": None}             # clear global canonIdx
    total = sum(sj.x.size for sj in job.scans)
    done_before = 0
    double = bool(fit_in_double(fit_params, matlab=job.matlab))
    said_workers = False
    try:
        for sj in job.scans:
            check_cancelled(cancelled)
            t_scan = time.time()
            say = _ScanMessages(msgs)
            op = M.prepare_stim(sj.stim, double=double)

            def prefit_progress(fraction=None, text=None):
                check_cancelled(cancelled)             # (Cancel during the prefit)
                progress(None, "(pRFFit) Computing prefit model responses")

            # pRF.m's first call passes no concatInfo: pRFFit makes its own, as prepare did
            # (concatInfoIsOwn: isConcat kept -- false for a scan that is no concatenation)
            first = pRFFit(None, sj.scan, [], [], [], stim=op, concatInfo=sj.concat_info,
                           concatInfoIsOwn=True, fitTypeParams=fit_params, returnPrefit=True,
                           framePeriod=sj.frame_period, junkFrames=sj.junk_frames,
                           paramsInfo=sj.params_info, matlab=job.matlab, model=sj.model,
                           literal_power=job.literal_power, double=double,
                           disp=say.disp, warn=say.warn, progress=prefit_progress)
            if first is None:
                result.aborted = True
                return result
            # (the port's own nested start: the circular Gaussian's own first call -- its prefit,
            # with the library the joint one -- once per scan, for the voxels' Gaussian fits)
            nested = None
            if sj.nested and not bool(_num(_get(fit_params, "prefitOnly"), 0)):
                gftp = nested_fit_type_params(fit_params, sj.model)
                msgs.disp("(pRF) Nested start: computing the circular Gaussian's prefit for scan "
                          "%i" % sj.scan)
                gfirst = pRFFit(None, sj.scan, [], [], [], stim=op, concatInfo=sj.concat_info,
                                concatInfoIsOwn=True, fitTypeParams=gftp, returnPrefit=True,
                                framePeriod=sj.frame_period, junkFrames=sj.junk_frames,
                                paramsInfo=sj.nested_params_info, matlab=job.matlab,
                                model=GAUSSIAN_MODEL, literal_power=job.literal_power,
                                double=double, disp=say.disp, warn=say.warn,
                                progress=prefit_progress)
                if gfirst is None:
                    result.aborted = True
                    return result
                nested = {"fitTypeParams": gftp, "prefit": gfirst.prefit,
                          "paramsInfo": gfirst.paramsInfo, "concatInfo": gfirst.concatInfo,
                          "model": GAUSSIAN_MODEL}
                del gfirst
            x, y, z = sj.x.copy(), sj.y.copy(), sj.z.copy()
            n = x.size
            d = MatStruct()
            d.ver = float(PRF_VERSION)
            d.linearCoords = np.zeros((1, 0))
            d.params = None
            d.stim = _stim_cell(first.stim)
            d.stimX = first.stimX
            d.stimY = first.stimY
            d.stimT = first.stimT
            concat_info = first.concatInfo
            d.concatInfo = concat_info
            prefit = first.prefit
            params_info = first.paramsInfo
            d.paramsInfo = params_info
            n_params = int(_num(first.nParams))
            n_runs = int(_num(concat_info.n))
            raw_params = np.full((n_params, n), np.nan)
            r = np.full((n, n_runs), np.nan)
            # (pRF.m's four overlays, the scan's model's own -- pRF_elliptical's shape -- and,
            # with the GLMsingle library, hrfIndex)
            library = _library(job.params)
            vals = {name: np.full(n, np.nan)
                    for name in overlay_names(_scan_model(job, sj), hrf_type_of(job.params))}
            if nested is not None:
                vals[NESTED_WON_FIELD] = np.full(n, np.nan)     # (d's, not an overlay)
            fit = fit_params
            algorithm = "prefit-only" if bool(_num(_get(fit, "prefitOnly"), 0)) else \
                str(_get(fit, "algorithm", ""))
            if not said_workers:                      # (mrPyTools' own line, once per run)
                msgs.disp(_workers_text(job.n_workers))
                said_workers = True
            msgs.disp(_header())
            msgs.disp("(pRF) Scan %s:%i (restrict %s) running on %i processor(s)"
                      % (job.group_name, sj.scan, job.params.restrict, job.n_workers))
            msgs.disp("(pRF) Computing %s fits using %s for %i voxels"
                      % (_get(fit, "rfType", ""), algorithm, n))
            msgs.disp(_header())
            # (the workers get the model, its power, the fit's precision and the objective as
            # values: the module switches models.DOG_CSS_LITERAL_POWER, fit.MATLAB_LM_SINGLE
            # and fit.LEAN_OBJECTIVE, read here and in prepare, do not reach a spawned process)
            static = {"scan": sj.scan, "groupName": job.group_name, "stim": op,
                      "concatInfo": concat_info, "prefit": prefit, "fitTypeParams": fit_params,
                      "n": n, "framePeriod": sj.frame_period, "junkFrames": sj.junk_frames,
                      "paramsInfo": params_info, "matlab": job.matlab, "model": sj.model,
                      "literalPower": bool(job.literal_power), "double": double,
                      "lean": bool(job.lean)}
            if nested is not None:
                static["nested"] = nested
            lin_all = []
            t0 = time.time()
            n_tasks = -(-min(n, BLOCK_SIZE) // CHUNK_VOXELS)
            check_cancelled(cancelled)                # (before the processes start)
            pool = FitPool(static, job.n_workers, n_tasks)
            try:
                canonical = _fit_blocks(job, sj, pool, static, x, y, z, n, n_params, n_runs,
                                        raw_params, r, vals, lin_all, state, say, progress,
                                        cancelled, done_before, total, t0)
            except BaseException:
                pool.close(terminate=True)
                raise
            pool.close()
            d.linearCoords = np.hstack(lin_all).reshape(1, -1) if lin_all else np.zeros((1, 0))
            d.params = raw_params
            d.r = r
            d.canonicalModel = canonical
            if library:
                # (mrPyTools' own fields: each voxel's library HRF, in d.params' order -- the
                # hrfIndex overlay's values --, and what reproduces the 20 kernels)
                d.hrfIndex = np.array(vals[HRF_INDEX_OVERLAY], dtype=float).reshape(1, -1)
                d.hrfLibrary = hrf_library_record(d.stimT)
            if nested is not None:
                # (mrPyTools' own field: which start's end each voxel's fit kept, d.params' order)
                d[NESTED_WON_FIELD] = np.array(vals.pop(NESTED_WON_FIELD),
                                               dtype=float).reshape(1, -1)
            # (the scan's prefits -- the model's and the nested start's Gaussian's, 0.76 GB each
            # with the library's full prefit on 1,244 frames -- and its stimulus operator let go
            # before the next scan's are computed: the pool's static data went with its close)
            del nested, static, first, prefit, op
            result.scans[sj.scan] = {"x": x, "y": y, "z": z, "vals": vals, "d": d,
                                     "dims": sj.scan_dims}
            msgs.disp("(pRF) Fitting for %s:%i took in total: %s"
                      % (job.group_name, sj.scan, elapsed_text(time.time() - t_scan)))
            done_before += n
    finally:
        _clear_fit_caches()
    return result


@dataclass(eq=False)
class _Block:
    """One block of a scan's voxels, read ahead (:func:`_fit_blocks`): its place among the
    scan's voxels, its coordinates in loadROITSeries' order -- copies: x, y, z themselves are
    reordered at the block's turn --, its time series, its tasks and the batch they were queued
    as; or the error reading or queueing it raised, raised at the block's turn (where the block
    used to be read)."""
    start: int
    end: int
    x: Any = None
    y: Any = None
    z: Any = None
    ts: Any = None
    tasks: Any = None
    batch: Any = None
    error: Any = None


def _fit_blocks(job, sj, pool, static, x, y, z, n, n_params, n_runs, raw_params, r, vals,
                lin_all, state, msgs, progress, cancelled, done_before, total, t0):
    """pRF.m's block loop for one scan (fills raw_params, r, vals, lin_all; x, y, z reordered
    in place as loadROITSeries returns each block). Returns the last block's canonical model.

    The processes never wait for a block's turn: block k+1 is read ahead -- its coordinates
    sorted into copies, its time series read, its tasks queued (:meth:`FitPool.submit`) --
    before block k's results are collected, one block ahead (two blocks' time series in memory
    at most). What shows happens in the old order all the same: block k's results put in, the
    workers' messages in task order, 'Fitting %i voxels took', the canonical model after block
    k -- whose search reads x, y, z and raw_params of voxels outside the block, of later blocks
    in their order before sorting --, and only then block k+1's turn: x, y, z reordered, its
    linear coordinates, its NaN and '% done' messages. Progress counts every voxel whose fit
    ended, whatever its block. The overlay values come from the scan's model (:func:`_put_in`)."""
    fitted = [0]
    model = _scan_model(job, sj)

    def on_done(k, _res, tasks):
        fitted[0] += len(tasks[k][0])
        progress((done_before + fitted[0]) / max(total, 1),
                 "(pRF) Fitting scan %i: %i of %i voxels" % (sj.scan, fitted[0], n))

    def read_ahead(start):
        check_cancelled(cancelled)                  # (Cancel acts at once: not kept)
        blk = _Block(start, min(start + BLOCK_SIZE, n))
        try:
            sl = slice(blk.start, blk.end)
            order = loadroitseries_order(x[sl], y[sl], z[sl])
            blk.x, blk.y, blk.z = x[sl][order], y[sl][order], z[sl][order]
            blk.ts = read_voxels(sj.tseries_path, blk.x, blk.y, blk.z)
            idx = np.arange(blk.start, blk.end)
            blk.tasks = []
            for c in range(0, idx.size, CHUNK_VOXELS):
                sel = slice(c, min(c + CHUNK_VOXELS, idx.size))
                blk.tasks.append((idx[sel], blk.x[sel], blk.y[sel], blk.z[sel], blk.ts[sel]))
            blk.batch = pool.submit(blk.tasks, on_done=lambda k, res, tasks=blk.tasks:
                                    on_done(k, res, tasks))
        except Exception as e:  # noqa: BLE001  (raised at the block's turn)
            blk.error = e
        return blk

    canonical = None
    ahead = read_ahead(0) if n else None
    for block_start in range(0, n, BLOCK_SIZE):
        check_cancelled(cancelled)
        blk, ahead = ahead, None
        if blk.error is not None:
            raise blk.error
        block_end = blk.end
        x[block_start:block_end] = blk.x
        y[block_start:block_end] = blk.y
        z[block_start:block_end] = blk.z
        ts = blk.ts
        nan_vox = np.isnan(ts).any(axis=1)
        if nan_vox.any():
            msgs.disp("(loadROITSeries) %s %s:%i has %i/%i (%0.2f%%) voxels with NaNs in "
                      "timeseries" % ("ROI", job.group_name, sj.scan, int(nan_vox.sum()),
                                      ts.shape[0], 100 * nan_vox.sum() / ts.shape[0]))
        dims = sj.scan_dims
        lin_all.append(_mr_sub2ind(dims, blk.x, blk.y, blk.z))
        if block_start != 0:
            el = time.time() - t0
            msgs.disp(_header("(pRF) %0.1f%% done in %s (Estimated time remaining: %s)" % (
                100 * (block_start + 1) / n, elapsed_text(el),
                elapsed_text(el * n / (block_start + 1) - el))))
        if block_end < n:
            ahead = read_ahead(block_end)           # (queued before this block is collected)
        results = pool.collect(blk.batch, cancelled=cancelled)
        _put_in(blk.tasks, results, msgs, vals, raw_params, r, n_params, n_runs, model=model)
        msgs.disp(_header())
        msgs.disp("(pRF) Fitting %i voxels took %s." % (n, elapsed_text(time.time() - t0)))
        msgs.disp(_header())
        block_ts = {int(i): ts[k] for k, i in enumerate(range(block_start, block_end))}

        def ts_of(i, block_ts=block_ts, path=sj.tseries_path):
            if i in block_ts:
                return np.asarray(block_ts[i], dtype=float).reshape(-1, 1)
            return read_voxels(path, x[i:i + 1], y[i:i + 1], z[i:i + 1]).reshape(-1, 1)

        canonical = _canonical(job, sj, state, x, y, z, raw_params, ts_of, static, msgs,
                               hrf_index=vals.get(HRF_INDEX_OVERLAY), fitted=block_end)
        del blk, ts, results, block_ts, ts_of       # (this block's time series let go)
    return canonical


def _put_in(tasks, results, msgs, vals, raw_params, r, n_params, n_runs, model=None):
    """A block's results taken in, in task order: each task's worker messages, then its voxels'
    overlay values, parameters and r (a voxel whose fit gave nothing stays NaN). r2, polarAngle
    and eccentricity as the fit gives them; rfHalfWidth and the model's own overlays from
    ``model.overlay_values`` of the fit's (canonical) parameters and polarAngle -- for the model
    files params[2], the fit's std that pRF.m stores (the same double); pRF_elliptical's
    equal-area SD, sigmaRatio, theta, radialDeviation. ``model`` None: the fit's std. A library
    fit's hrfIndex (its result's seventh value) into ``vals``' :data:`HRF_INDEX_OVERLAY` (a run
    with hrfType 'GLMsingle library' has it); a nested start's nestedStartWon (its eighth value)
    into ``vals``' :data:`NESTED_WON_FIELD` (a run with the nested start has it: d's, not an
    overlay)."""
    for task, (res, task_msgs) in zip(tasks, results):
        for kind, m in task_msgs:
            (msgs.warn if kind == "warn" else msgs.disp)(m)
        for i, one in zip(task[0], res):
            if one is None:
                continue
            r2, pa, ecc, std, p, rr = one[:6]
            vals["r2"][i], vals["polarAngle"][i], vals["eccentricity"][i] = r2, pa, ecc
            if model is None:
                vals["rfHalfWidth"][i] = std
            else:
                for name, value in model.overlay_values(p, pa).items():
                    vals[name][i] = value
            if len(one) > 6 and HRF_INDEX_OVERLAY in vals:
                vals[HRF_INDEX_OVERLAY][i] = one[6]
            if len(one) > 7 and NESTED_WON_FIELD in vals:
                vals[NESTED_WON_FIELD][i] = one[7]
            raw_params[:, i] = p[:n_params]
            r[i, :] = rr[:n_runs]


def prf_overlays(group_name, n_scans, date, extra=()):
    """pRF.m's four overlay structs (r2, polarAngle, eccentricity, rfHalfWidth) before data:
    their names, ranges, clips, colormaps (hot(312)'s last 256 rows, hsv, copper, pink),
    colormapTypes, interrogator pRFPlot and merge function pRFMergeParams -- then, for an
    analysis whose model has overlays of its own (``extra``: models.Model.extra_overlays,
    pRF_elliptical's sigmaRatio, theta and radialDeviation) or that was fitted with hrfType
    'GLMsingle library' (:data:`HRF_INDEX_OVERLAY`, last), those, with the four's fields and the
    range, clip and colormap :data:`EXTRA_OVERLAY_SPECS` / :data:`HRF_INDEX_SPEC` give
    (colormapType 'normal')."""
    r2 = MatStruct()
    r2.name = "r2"
    r2.groupName = group_name
    r2.function = "pRF"
    r2.reconcileFunction = "defaultReconcileParams"
    r2.data = to_cell([None] * n_scans)
    r2.date = date
    r2.params = to_cell([None] * n_scans)
    r2.range = np.array([[0.0, 1.0]])
    r2.clip = np.array([[0.0, 1.0]])
    r2.colormap = mlab.hot(312)[-256:, :]
    r2.alpha = 1.0
    r2.colormapType = "setRangeToMax"
    r2.interrogator = "pRFPlot"
    r2.mergeFunction = "pRFMergeParams"
    pa = r2.copy(deep=False)
    pa.name = "polarAngle"
    pa.range = np.array([[-np.pi, np.pi]])
    pa.clip = np.array([[-np.pi, np.pi]])
    pa.colormapType = "normal"
    pa.colormap = mlab.hsv(256)
    ecc = r2.copy(deep=False)
    ecc.name = "eccentricity"
    ecc.range = np.array([[0.0, 15.0]])
    ecc.clip = np.array([[0.0, np.inf]])
    ecc.colormapType = "normal"
    ecc.colormap = mlab.copper(256)
    hw = r2.copy(deep=False)
    hw.name = "rfHalfWidth"
    hw.range = np.array([[0.0, 15.0]])
    hw.clip = np.array([[0.0, np.inf]])
    hw.colormapType = "normal"
    hw.colormap = mlab.pink(256)
    out = [r2, pa, ecc, hw]
    for name in extra:
        rng, clip, cmap = _extra_spec(name)
        o = r2.copy(deep=False)
        o.name = name
        o.range = np.array([list(rng)], dtype=float)
        o.clip = np.array([list(clip)], dtype=float)
        o.colormapType = "normal"
        o.colormap = (_COLORMAPS.get(cmap) or getattr(mlab, cmap))(256)
        out.append(o)
    return out


def install_prf(v, result):
    """pRF's install stage (GUI thread): the view on the job's group, the analysis struct and its
    overlays (viewSet newAnalysis: pRF.m's four, the scans' model's own and -- hrfType
    'GLMsingle library' -- hrfIndex, :func:`overlay_names`), its merge function registered when
    nothing registered it (:func:`ensure_merge_function`: a script without the pRFv2 plugin),
    saveAnalysis -- Merge for a continued analysis, without
    touching the overwritePolicy preference; a merge pRFMergeParams refuses (the file holds
    another model's fits, written there since prepare checked) is said and saves nothing, the
    analysis staying in the view --, the redraw. Returns MATLAB's ``d`` (None when MATLAB's pRF
    returned before installing)."""
    from ...io.matfile import MatStructArray
    job = result.job
    if result.aborted:
        return None
    params = job.params
    group_num = int(view_get(v, "groupNum", job.group_name))
    if group_num != int(view_get(v, "curGroup")):
        view_set(v, "curGroup", group_num)
    names = _job_overlay_names(job)
    overlays = prf_overlays(job.group_name, job.n_scans, job.date,
                            extra=names[len(OVERLAY_NAMES):])
    max_scan = max([job.n_scans] + list(result.scans))
    dcell = [None] * max(result.scans) if result.scans else []
    for o in overlays:
        o.data = to_cell([None] * max_scan)
        o.params = to_cell([None] * max_scan)
    for scan, sres in result.scans.items():
        dims = sres["dims"]
        xi = sres["x"].astype(int) - 1
        yi = sres["y"].astype(int) - 1
        zi = sres["z"].astype(int) - 1
        this = MatStruct()
        this.scanNum = float(scan)
        for o in overlays:
            data = np.full(dims, np.nan)
            data[xi, yi, zi] = sres["vals"][o.name]
            cell = o.data.copy()
            cell[0, scan - 1] = data
            o.data = cell
            pc = o.params.copy()
            pc[0, scan - 1] = this
            o.params = pc
        dcell[scan - 1] = sres["d"]
    a = MatStruct()
    a.name = params.saveName
    a.type = "pRFAnal"
    a.groupName = job.group_name
    a.function = "pRF"
    a.reconcileFunction = "defaultReconcileParams"
    a.mergeFunction = "pRFMergeParams"
    a.guiFunction = "pRFGUI"
    a.params = params
    a.overlays = MatStructArray(overlays, overlays[0].fieldnames)
    a.curOverlay = 1.0
    a.date = job.date
    a.d = to_cell(dcell)
    # (its mergeFunction reachable for saveAnalysis' Merge, also where no plugin registered it: a
    # script's second run with the same saveName merges, as in the window and in MATLAB)
    ensure_merge_function()
    view_set(v, "newAnalysis", a)
    if job.save:
        from ...edit.filesave import save_analysis
        merge = bool(_num(_get(params, "mergeAnalysis"), 0))
        save_analysis(v, a.name, method="Merge" if merge else None)
    if view_get(v, "fignum") is not None:
        mlr.refresh_display(view_get(v, "viewNum"))
    out = []
    for i, dd in enumerate(dcell):
        if dd is not None and not job.matlab:
            dd = dd.copy(deep=False)
            dd.r2 = overlays[0].data[0, i]
        out.append(dd)
    if len(out) == 1:
        return out[0]
    return to_cell(out)


def pRF(v, params=None, justGetParams=0, defaultParams=0, scanList=None, groupNum=None, *,
        save=True, progress=None, runner=None, n_workers=None, matlab=False):
    """``[v d] = pRF(v, params, 'justGetParams=..', 'defaultParams=..', 'scanList=..',
    'groupNum=..')``: returns MATLAB's ``d`` (the view is changed in place) -- the params with
    justGetParams --, or None when cancelled, refused or nothing was computed. Without params
    pRFGUI asks (analysis/prf/gui.py). Then prepare / compute / install in this thread, or with a
    job ``runner`` (the GUI's) compute in the background: the started job is returned at once.
    In a window opened read-only (``--read-only``) the analysis, which saves into the session,
    is refused before any dialog (:data:`READ_ONLY_MESSAGE` in the status bar); justGetParams
    and ``save=False`` write nothing and run. ``n_workers``: processes for the fits (default
    :func:`default_workers`); ``progress``: the old ``progress(text, fraction)`` callback
    (mlr.progress by default)."""
    from ...core.jobs import old_style_progress
    from ..reconcile import default_reconcile_params
    from .gui import pRFGUI
    if save and not justGetParams and _refuse_read_only(v):
        return None
    if params is None:
        if groupNum is None:
            groupNum = view_get(v, "curGroup")
        params = pRFGUI(v=v, groupNum=groupNum, defaultParams=defaultParams, scanList=scanList,
                        matlab=matlab)                # (the Display stimulus button's: MATLAB's)
    if justGetParams:
        return params
    if params is None or is_empty(params):
        return None
    params = default_reconcile_params(None, params)[0]
    if params is None or is_empty(params):
        return None
    params = check_prf_params(params)
    job = prepare_prf(v, params, save=save, n_workers=n_workers, matlab=matlab)
    if job is None:
        return None
    return run_task(Task("pRF", v, job, compute_prf, install_prf), runner,
                    old_style_progress(progress))


#: snake_case name of :func:`pRF`
prf = pRF
