"""pRF analysis (v2): the port of the gru plugin pRFv2 (gru/plugins/pRFv2: pRF.m, pRFFit.m,
pRFGUI.m, pRFPlot.m, models/, fminsearch/, helpers/pRFGetStimImageFromStimfile.m, merge/) --
population receptive field fits of retinotopy data, Analysis > "pRF Analysis (v2)". Not
mrTools' own Plugin/pRF (the user's decision, 2026-12-01: port v2, not the main pRF analysis).

Scope (his decisions of 2026-12-01): the analysis -- its dialog, all seven RF models
(gaussian, gaussian-hdr, gaussian-css, gaussian-diffs, gaussian-divs, gaussian-DoG-CSS,
divNorm), the prefit grid, the three fit algorithms ('nelder-mead': MATLAB's fminsearch,
mlab.fminsearch; 'nelder-mead-bnd': fminsearchbnd; 'levenberg-marquardt': MATLAB's lsqnonlin --
with pRFFit's options that is lsqnonlin's default algorithm, to be confirmed by the check
script), continue / merge, the interrogators and their figures; the stimulus images both read
from a stimfile's saved pRFStimImage and drawn from mglRetinotopy's parameters in numpy (no
mgl). Not ported: the cluster splitting (pRFSplit, pRFRunSplits, pRFController, mlrRunPRF,
machines/, merge/pRFMergeSplits). Validation (his rule): model time courses, HRFs, the prefit
grid and the objective equal MATLAB's to rounding, the prefit picks the same grid point, fitted
parameters and r2 within tolerances derived from the objective's conditioning, plus parameter
recovery on synthetic data -- on his 7T retinotopy session (tests: the ``prf_session_dir``
fixture; read only).

Modules (two implementers work in parallel; each owns its files):

* :mod:`.fit` -- pRFFit.m except its stimulus part: ``pRFFit(v, scanNum, x, y, z, **kw)`` with
  MATLAB's varargin names as keywords (stim, concatInfo, prefit, fitTypeParams, dispIndex,
  dispN, tSeries, framePeriod, junkFrames, paramsInfo, returnPrefit, getModelResponse, params,
  ...), returning MATLAB's fit struct (a MatStruct) or None. Given stim, concatInfo, prefit,
  tSeries, framePeriod, junkFrames and paramsInfo it touches neither ``mlr`` nor a view (``v``
  None): pRF.m calls it so per voxel, and the driver runs those calls in worker processes.
  Also the interrogator form and dispModelFit's figure. With :mod:`.models` (the seven
  models/pRF_*.m and pRFModelTemplate.m), :mod:`.hrf` (the HRFs), and :mod:`.optim`
  (fminsearchbnd and the lsqnonlin port; fminsearchcon is not ported: nothing in pRFv2 calls it).
* :mod:`.stimulus` -- pRFGetStimImageFromStimfile.m (the saved pRFStimImage, or mglRetinotopy's
  wedges / rings / bars drawn in numpy) and pRFFit.m's getStim / checkStimForAverages:
  ``get_stim(v, scanNum, fitParams)`` returns MATLAB's stim cell (a list of MatStruct with
  x, y, t, im); :mod:`.fit` imports it lazily when no stim is given.
* :mod:`.driver` -- pRF.m (params, the four overlays, the voxel restriction, blockwise
  time-series loading, the per-voxel fits in a process pool as a prepare / compute / install
  analysis with progress and Cancel, the canonical model, install and saveAnalysis, continue and
  merge); :mod:`.pool` -- the per-voxel fits and their worker processes, shared by the driver,
  :mod:`.crossval` (cross-validation across runs) and the tools: the static data of a scan's
  fits (FitStatic, with the module switches a fit reads), one voxel's result (VoxelFit),
  pRF.m's first call and per-voxel call, the block loop, FitPool; :mod:`.merge` --
  merge/pRFMergeParams.m; :mod:`.signature` -- whether fits can be joined in one analysis or
  compared as two models' fits (every key's policy and message); :mod:`.fields` -- the per-voxel
  fields' table; :mod:`.gui` -- pRFGUI.m; plot/prfplot.py -- pRFPlot.m; the plugin's
  registration (the Analysis menu item, the interrogators).
"""
