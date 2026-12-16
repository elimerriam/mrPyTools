"""pRFv2's pRFFit.m (gru/plugins/pRFv2/pRFFit.m) without its stimulus part: the fit of a
population receptive field model to one voxel -- parseArgs, setFitParams, the prefit,
getModelResidual, the three algorithms, the outputs, dispModelFit -- and its interrogator form.

``pRFFit(v, scanNum, x, y, z, **kw)`` takes MATLAB's varargin names as keywords (``stim``,
``concatInfo``, ``prefit``, ``fitTypeParams``, ``dispIndex``, ``dispN``, ``tSeries``,
``framePeriod``, ``junkFrames``, ``paramsInfo``, ``returnPrefit``, ``getModelResponse``,
``params``, ``justGetStimImage``, ``dispFit``, ``rfType``, ``betaEachScan``, ``verbose``,
``xFlipStimulus``, ``yFlipStimulus``, ``timeShiftStimulus``, ``quickPrefit``) and returns
MATLAB's fit struct (a MatStruct) or None (MATLAB's ``[]``). ``pRFFit(v, overlayNum, scan, x, y,
s, roi)`` -- seven arguments, the sixth a number, as MATLAB's parseArgs tells them apart -- is
the interrogator (MATLAB's pRFv2Plugin installs pRFFit as one): the fit parameters come from the
``fitTypeParams`` keyword, the ones asked before, or pRFGUI's dialog (``shift_down`` asks again,
MATLAB's shift-click), and the fit is drawn as it runs (dispModelFit, the
'pRFFit_getModelResidual' figure). :func:`prf_fit_interrogator` is that call for the
interrogator registry (it returns None: the figure is shown by dispModelFit).

**Worker calls.** Given ``stim``, ``concatInfo``, ``prefit``, ``tSeries``, ``framePeriod``,
``junkFrames`` and ``paramsInfo`` -- pRF.m's per-voxel call -- pRFFit touches neither ``mlr``
nor a view (``v`` may be None): S's driver runs these calls in worker processes (pool.py:
fit_voxel with a scan's FitStatic). Everything such a call needs comes in its arguments (all
picklable: MatStruct, ndarray, lists); messages go to ``disp`` / ``warn`` (callables; default:
``mlr.disp`` / ``mlr.warn`` with a view, the logging module without one). No module-level state
is written on that path; the module switches it reads (MATLAB_LM_SINGLE, LEAN_OBJECTIVE,
optim.MATLAB_QUAD1D, ...: pool.FIT_SWITCHES) reach worker processes through the FitStatic's
snapshot. MATLAB's global
gpRFFitStimImage (getStim's cache of the stimulus image) is S's (analysis/prf/stimulus.py);
MATLAB's global gpRFFitTypeParams (the interrogator's parameters, and the last prefit) is kept
only for the interrogator form, in a registered memo cache (cleared when the session closes),
the prefit keyed by what it was computed from (docs/differences.md). A call without a view
never asks anything and never draws: the constraint dialog it would need raises RuntimeError
(:func:`prepare_fit_constraints` asks on the GUI thread first, and its paramsInfo goes to every
later call), and dispFit draws nothing.

**A model time course outside a fit** (:func:`model_context`, :func:`model_time_course`): the
fitParams pRFFit's parse step and setFitParams make for a call given the stimulus, a
concatInfo, fitTypeParams and paramsInfo, with the call's options, and getModelResidual's
unscaled model of given parameters in it -- crossval.py's held-out predictions.

``stim`` may also be a :class:`~.models.StimOperator` (:func:`.models.prepare_stim`, or
``StimOperator.from_arrays`` of memory-mapped files in a worker): its stim cell is the stimulus
and its matrices are used for the products -- for 'levenberg-marquardt' a double operator
(``prepare_stim(stim, double=fit_in_double(fitTypeParams))``) saves the conversion that a call
given a plain stim cell makes for itself.

Python-only keywords: ``matlab`` (True: MATLAB's behaviour where the port fixes a crash or a data
error, below), ``disp``, ``warn``, ``progress`` (``progress(fraction, text)`` while the prefit's
model responses are computed: MATLAB's disppercent), ``shift_down`` (the interrogator),
``optim_info``, ``concatInfoIsOwn`` (True: the concatInfo given is the one pRFFit would have
made itself -- pRF.m's first call passes none --, so its isConcat is kept, false for a plain
scan, instead of being set true as for a concatInfo passed in), ``model`` (the model file to
fit, e.g. 'pRF_divNorm': one of models.model_candidates(rfType) -- for 'gaussian-DoG-CSS'
pRF_DoG_CSS or pRF_divNorm; the driver and pRFPlot pass an analysis' own), ``literal_power``
(pRF_DoG_CSS's power as its file writes it: None reads models.DOG_CSS_LITERAL_POWER) and
``double`` (the fit's model with double stimulus products: None decides by
:func:`fit_in_double`) -- the driver passes these two to its worker processes, which do not see
the GUI process' module switches --, and ``lean`` (the nonlinear fit's objective evaluated the
lean way, lean.py; None reads :data:`LEAN_OBJECTIVE`): the numbers reported for given
parameters do not change, but the optimizer's path may differ at rounding level, so a fit's
ends -- its params and with them r2, polarAngle, eccentricity, std -- differ within the
optimizer's tolerance (in single precision with an aperture almost every nelder-mead end
moves; along flat directions -- gaussian-divs, pRF_DoG_CSS under 'levenberg-marquardt' -- the
parameters can move a lot at nearly the same r2; for a nelder-mead fit driven far off the
screen, r2 can turn 0 -- a constant scaled model, :func:`_constant_scaled` -- or positive).

**Which model** (models.py): ``model`` when given; else the one the parameters given name --
paramsInfo's paramNames (or their count; for getModelResponse without paramsInfo the count of
``params``), as an analysis' d stores them: a 'gaussian-DoG-CSS' analysis MATLAB made holds
divNorm's eight --; else the rfType's dispatch, models.prf_model_name: 'gaussian-DoG-CSS' runs
pRF_DoG_CSS.m (MATLAB's catch-all runs pRF_divNorm: ``matlab=True`` or models.DOG_CSS_MODEL =
'pRF_divNorm'). A fit that runs pRF_DoG_CSS.m by that dispatch warns once
(models.DOG_CSS_WARNING; the interrogator once per parameters asked).

**'gaussian-elliptical'** (the port's own rfType, model pRF_elliptical; models.py and
docs/differences.md, "the port's own rfType 'gaussian-elliptical'"): AFNI's Conv_PRF_6 v1.2
elliptical Gaussian in this machinery -- the RF from the model (models.Model.rf), everything
else pRF_gaussian's. Its default constraints -- rfWidth at least one stimulus pixel, which
setFitParams leaves unrounded (models.Model.unround_constraints), sigmaRatio at least 1 -- bind
'levenberg-marquardt' and 'nelder-mead-bnd'; 'nelder-mead' ignores them, as MATLAB's. Its prefit
is pRF_gaussian's (circles: sigmaRatio 1, theta 0), and so is a prefitOnly fit's result. A
nonlinear fit then starts at the best of the model's start candidates
(models.Model.start_candidates: the circle and twelve ellipses of the prefit circle's area; for
an algorithm with constraints none on or just above a lower bound of rfWidth or sigmaRatio, where
fminsearchbnd's transformation is flat: the circle at sigmaRatio 1.1), each evaluated with the
optimizer's own objective (:func:`_best_start`; optim_info 'startCandidate'), and the optimizer's
result is taken in the model's canonical form (models.Model.canonical_params: sigmaRatio >= 1,
theta in [-pi/2, pi/2)) before anything is reported -- r2, r, the params, the fields -- unless
that form leaves the constraints of an algorithm that has them where the result does not (a
range of theta the user set): then the result as it is. For the model files these hooks do
nothing (no candidates; the parameters as they are): their fits are what they were, bit for
bit.

**'divNorm-neural'** (the port's own rfType, model pRF_divNormNeural; models.py and
docs/differences.md, "the port's own rfType 'divNorm-neural'"): pRF_divNorm.m with the division
on the neural drives before the HRF (Aqil, Knapen & Dumoulin 2021's / prfpy's order) -- divNorm's
parameters, constraints, start, prefit and junk frames; only where the HRF (canonical or library
kernel) enters differs: after the model's nonlinearity, as for the models that are not
``hrf_first``. Its parameter names are divNorm's: the rfType alone names its model.

**The HRF option** (the port's own, 2026-12-03, the user's decisions; hrflibrary.py and
docs/differences.md, "the port's own HRF option 'GLMsingle library'"): fitParams.hrfType
'canonical' -- pRFv2's gamma HRF, the default, also when the field is missing (MATLAB's analyses,
old scripts): everything as before, bit for bit -- or 'GLMsingle library': each voxel's HRF is
one of GLMsingle's 20 (hrflibrary.prf_library: getcanonicalhrflibrary at the stimulus' time
step), for every rfType but gaussian-hdr, which fits its own HRF (refused: ValueError,
:data:`LIBRARY_REFUSAL`; :func:`check_hrf_type` for a driver). The library kernel enters where
the canonical HRF does (_model_time_courses, getModelResidual, the lean objective,
getModelResponse, dispModelFit): before the nonlinearity for the models that convolve first
(pRF_DoG_CSS, pRF_divNorm), after it for the others. The voxel's HRF is chosen by a **joint
prefit**: the prefit grid's responses with each of the 20 HRFs (:func:`prefit_model_responses`:
the stimulus products once per grid point, the model's respond() with each kernel; HRFs x grid
points x frames, stored as float32) and the best (grid point, HRF) pair (:func:`best_prefit_pair`)
starts the nonlinear fit with that HRF fixed -- for pRF_elliptical after its shape grid,
evaluated with that HRF --; after the fit (in the canonical form) the optimizer's own objective
is evaluated at the fitted parameters with each of the 20 HRFs (the **re-check**; ties keep the
fit's HRF, NaN is never chosen), and where another is better the fit is redone once from the
fitted parameters with it, the end with the better objective kept; the outputs are
getModelResidual's with the final HRF, and ``fit.hrfIndex`` (1-based, float) names it (absent with
'canonical'); canonicalModel (and getModelResponse's canonical, dispModelFit's HRF panel) is that
kernel's response function sampled at the frame period, as MATLAB's canonicalModel is the
canonical gamma there (:meth:`_Ctx.library_hrf_shown`); the re-check's evaluations draw nothing.
``hrfIndex=`` (a MATLAB-style argument) forces an HRF: getModelResponse of a
stored voxel needs it; a fit given it uses that HRF throughout (its prefit's slab, no re-check:
a script's option -- pRFPlot's fits choose the HRF again). prefitOnly returns the joint prefit's
pair (its r2 and r the fit's there, with that HRF: 'Fixes by default' below). The interrogator's
kept prefit is keyed by hrfType too; its dialog's answer is refused
before it is kept where pRFFit would refuse it (gaussian-hdr with the library).

**The nested start** (the port's own, 2026-12-04, the user's decision; docs/differences.md, "the
port's own option nestedStart"): a model that contains the circular Gaussian as a special case
(models.Model.nests_gaussian: divNorm and divNorm-neural at surround gain 0, gaussian-css at
exponent 1, ...) can end its fit in a local optimum below the Gaussian it contains. Given the
voxel's Gaussian fit (``nested``: a normal pRFFit of rfType 'gaussian' with the same settings --
the driver and crossval.py make it, :func:`nested_fit_type_params`: with the model's HRF, and for
an algorithm with constraints a start off a positive width floor), pRFFit fits the model from
its usual start (prefit, start candidates) AND from the model's nested point at the Gaussian's
parameters (models.nested_point: the Gaussian's time course up to scale and offset; with the
GLMsingle library the Gaussian's HRF fixed); with the library each end then gets the re-check
of the 20 HRFs (at most one refit), as a fit without ``nested`` does; and the end with the lower
objective is kept (the algorithm's own: levenberg-marquardt's sum of squares, nelder-mead's
-corr, as getModelResidual computes it, each end with its own final HRF; ties keep the usual
start's end). Every optimizer and the re-check only accept improvements, so the kept fit's
objective is at most the nested point's, which is the Gaussian's to rounding -- its r2 is at
least the Gaussian's (rounding aside) --, and at most the usual start's end's: never worse than
the fit without ``nested``. ``fit.nestedStartWon`` says which end was kept. Without ``nested``
(MATLAB's models under the option's default 'auto', every existing caller) nothing changes, bit
for bit. The option itself (fitParams.nestedStart: 'auto' -- on for 'divNorm-neural' with an
algorithm that honours the constraints --, 'on', 'off'; :func:`nested_start_wanted`,
:func:`nested_start_applies`) is resolved by the callers -- pRFFit does not fit the Gaussian
itself; its interrogator (and pRFPlot's fit of a voxel the analysis does not hold) fits from the
usual start only.

**Numerics** (models.py): the stimulus products are single precision as in MATLAB (stim.im is
single), the sums in another order, so model time courses agree with MATLAB's to single
precision rounding; everything after them is double, in MATLAB's order of operations.

Fixes by default (``matlab=True`` gives MATLAB's), docs/differences.md:

* 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m, the model its name says (the user's decision of
  2026-12-02) -- MATLAB's prfModel runs pRF_divNorm for it (its catch-all) --, with that file's
  two bugs fixed (models.py: each run of a concatenation its own frames; the power of the drive
  sign-preserving, ``sign(drive)*|drive|^exp``, where MATLAB's is complex for a negative drive
  and a non-integer exponent -- his decision of 2026-12-02 too: models.DOG_CSS_LITERAL_POWER,
  ``literal_power=True`` or ``matlab=True`` give the file's formula, NaN there). ``matlab=True``
  or models.DOG_CSS_MODEL = 'pRF_divNorm' give MATLAB's divNorm; parameters given (paramsInfo)
  keep their own model;
* 'levenberg-marquardt': the fit's model is computed with the stimulus products in double --
  MATLAB's single stimulus image makes lsqnonlin's finite-difference Jacobian rounding noise
  (its columns off by several hundred percent on the user's data) and the fits stop early at
  worse points; the prefit and the other algorithms stay single, as MATLAB. MATLAB's single
  precision: ``MATLAB_LM_SINGLE = True`` (alone: without matlab=True's crashes), or
  ``matlab=True`` (``double=False`` for one call);
* gaussian-hdr (pRF_gaussianhdr.m) on a concatenation: the model of run 2 and on was given as
  many frames as the run's END index, and MATLAB stops with an index error -- the run's frames;
* the interrogator reused the last prefit for any scan of any group (MATLAB's global): wrong
  start points, or an error between scans of different lengths -- reused only for the same
  scan and settings (``MATLAB_INTERROGATOR_PREFIT`` gives MATLAB's reuse, but never across
  models: MATLAB has one model per rfType);
* MATLAB's pRF.m run also stored its prefit in that global, which made the next pRFFit
  interrogator click fail (the global then held only the prefit) -- not ported;
* setFitParams' constraint dialog for divNorm (which sets no paramMin / paramMax) -- MATLAB
  stops there -- shows no limits (pRF_DoG_CSS.m sets them: its dialog shows them);
* an unknown rfType / a model longer than the stimulus times: MATLAB's errors, raised;
* a missing 'algorithm' field with default constraints: MATLAB stops before setting its
  default 'nelder-mead-bnd' -- the default is set first (an empty one does not stop MATLAB:
  its constraints-ignored message names no algorithm, then the default is set);
* betaEachScan with applyFiltering off and a model that needs resampling: MATLAB's resample
  gives the run's model as a column (squeeze of the timeseries' Data; prffit_check part A
  records it, misc.resampleRowData), scaleAndOffset gets it transposed to a row and
  ``pinv(designMatrix)*tSeries`` stops (incorrect dimensions) -- every run is a column here,
  so it fits.

* the junk frames of the model (models.Model.junk; 2026-12-08): the stimulus covers every
  volume of a run's stimfile, junk ones included, and MATLAB's model files disagree on what they
  drop -- pRF_gaussian.m none (its model of a run with junk frames is resampled from t = 0, NaN
  there, which a concatenation's filter spreads: every fit fails), pRF_css / diffGaussian /
  divGaussian junkFrames(i) of a concatenation (none for a concatenation of averages),
  pRF_gaussianhdr / DoG_CSS / divNorm totalJunkedFrames(i) --; every model drops the run's
  totalJunkedFrames(i) (each file's own rule with ``matlab=True``). With it the scan-length
  warning compares the run's frames with the stimulus' less the junk frames the model drops (it
  says when the model is resampled: stimulus and run do not pair), adding "less its N junk
  frames" when there are some; MATLAB's compares them with the stimulus' frames, so it warns for
  every run with junk frames (``matlab=True``).
* a prefit-only fit's r2 and r (2026-12-08; found by tutorial 7): MATLAB reports the prefit's
  inner product ``maxr`` and its square (pRFFit.m lines 192-208), whose series is divided by
  its norm before the mean is taken out -- the correlation for a single scan (percentTSeries
  made it mean 0), but on a concatenation filtered with 'Detrend and highpass' (its concatInfo
  has hipassfilter: pRFFit skips percentTSeries) concatTSeries' percent signal is around 1, and
  r2 comes out some ten thousand times smaller than the fit's (5e-5 against 0.34-0.52 on the
  tutorial's responding voxels): an overlay no threshold can be read on. By default a prefit-only
  fit reports what the nonlinear fit reports, at the prefit's point -- getModelResidual's r2 by
  the algorithm's formula and its per-run r (:func:`_prefit_only_r2`); the point itself, the
  parameters and the other outputs are MATLAB's. ``matlab=True``: MATLAB's maxr^2 and maxr.
* dispModelFit's RF panel (2026-12-09, with pRFPlot's: docs/differences.md, "pRFPlot"): drawn
  right side up with the stimulus' y as its y axis' labels; MATLAB's ``imagesc(...,
  flipud(rfModel'))`` leaves the axes' YDir 'reverse', so its picture is right side up but its
  y ticks run from -h/2 at the top to +h/2 at the bottom (``matlab=True``: so).
* the r2 of a scaled model that is constant (2026-12-11; found by tutorial 7's tests on the
  user's Mac; :func:`_constant_scaled`): where scaleAndOffset clips the slope at 0 or pinv
  drops the model's column (an RF the stimulus does not reach -- a voxel without a response can
  end there, or start there from the prefit), the fit's r2 is 0/0 up to rounding: NaN where the
  constant's mean comes out exact, a rounding value where it does not -- which one depends on
  the arithmetic (MATLAB's reference runs gave correlations of a few 1e-18 to 1e-17; the port
  NaN on the Mac's numpy 2.5 where the sandbox's numpy 2.2 gave ~1e-15). A
  NaN passes an r2 threshold (maskOverlay lets NaN through a clip), so such a voxel showed in
  thresholded maps on one computer and not on another. Reported as 0 (the model explains
  nothing), whatever the algorithm -- the fit's and a prefit-only fit's r2; the optimizer's
  objective, the parameters and r are unchanged. ``matlab=True``: the computation's own value.

Kept as MATLAB (visible behaviour): 'levenberg-marquardt' runs lsqnonlin's default
trust-region-reflective algorithm (optim.py); a concatInfo passed in is marked ``isConcat =
true`` even for a single scan (pRF.m passes the first call's back), which changes which junk
frames some model files drop (with ``matlab=True``: their own rules);
the nelder-mead fits pass ``(tSeries-mean(tSeries))/var(tSeries.^2)``; the prefit normalises by
the norm of the un-centred response and series (the grid point it picks is MATLAB's: each run's
model is centred, and the series' factor is common to every grid point); the 'quickPrefit'
argument is read but only fitTypeParams' field is used; the scan-length warning is given at every
call (a driver shows each text once per scan: :data:`SCAN_LENGTH_WARNING`).
"""

from __future__ import annotations

import logging
import time as _time

import numpy as np

from ...io.matfile import MatStruct, is_empty
from ...mlab import fminsearch, mcolon, sprintf_i
from . import hrflibrary as HL
from . import models as M
from .hrf import get_canonical_hrf
from .optim import fminsearchbnd, lsqnonlin

__all__ = ["pRFFit", "prf_fit", "prf_fit_interrogator", "set_fit_params", "get_model_residual",
           "prefit_grid", "prefit_model_responses", "best_prefit", "best_prefit_pair",
           "get_fit_params", "disp_model_fit", "clear_interrogator_state",
           "prepare_fit_constraints", "check_hrf_type", "fit_in_double", "lm_single_applies",
           "LIBRARY_REFUSAL",
           "MATLAB_INTERROGATOR_PREFIT", "MATLAB_LM_SINGLE", "PREFIT_BATCH",
           "ALGORITHMS_WITH_CONSTRAINTS", "SCAN_LENGTH_WARNING", "LEAN_OBJECTIVE",
           "NESTED_START_VALUES", "NESTED_AUTO_RF_TYPES", "nested_start_setting",
           "nested_start_wanted", "nested_start_applies", "nested_fit_type_params",
           "nested_params_info", "nested_parts", "voxel_concat_info", "fit_algorithm",
           "nested_auto_declined", "model_context", "model_time_course", "ModelContext"]

_log = logging.getLogger(__name__)

#: True: the interrogator reuses its last prefit whenever quickPrefit matches, as MATLAB's
#: global gpRFFitTypeParams.prefit (for any scan of any group) -- but only one of the same model
#: (MATLAB has one model per rfType); False (default): only for the same scan, group and
#: settings.
MATLAB_INTERROGATOR_PREFIT = False

#: True: 'levenberg-marquardt' computes the fit's model with MATLAB's single-precision stimulus
#: products, whose finite-difference Jacobian is rounding noise (MATLAB's fits stop early at
#: worse points); False (default): in double (:func:`fit_in_double`). ``matlab=True`` gives
#: single precision too, but also MATLAB's crashes; this switch gives only the numerics. (The
#: driver reads it in the GUI process and tells its workers: pRFFit's ``double``.)
MATLAB_LM_SINGLE = False

#: How many prefit model responses are computed at once (memory: about 2 x 8 bytes x pixels per
#: response for the RFs, e.g. 256 x 20736 pixels x 8 = 42 MB, plus the responses).
PREFIT_BATCH = 256

#: True (default): the optimizers of the nonlinear fit evaluate the objective the lean way
#: (lean.py: separable RFs on the pixels the stimulus ever covers, the linear steps as
#: matrices, scaleAndOffset and corr in closed form where they provably agree with
#: getModelResidual, which is taken everywhere else). The numbers reported for given
#: parameters do not change (getModelResidual computes them); the optimizer's path may differ
#: at rounding level, so a fit's ends (params, r2, polarAngle, eccentricity, std) differ within
#: the optimizer's tolerance -- along flat directions of a model by a lot at nearly the same r2
#: (the module docstring, ``lean``). False: getModelResidual at every evaluation. pRFFit's
#: ``lean`` keyword overrides it for one call (a driver passes it to its worker processes, where
#: a switch set in the GUI process does not reach).
LEAN_OBJECTIVE = True

#: setFitParams' algorithmsWithConstraints.
ALGORITHMS_WITH_CONSTRAINTS = ("levenberg-marquardt", "nelder-mead-bnd")

#: How pRFFit's scan-length warning (mrWarnDlg) starts. Every call with a mismatch gives it --
#: the first call and every voxel's (MATLAB: once per voxel) --, with the same text for every
#: voxel of a scan: a driver relays each warning text once per scan.
SCAN_LENGTH_WARNING = "(pRFFit) Data length of "


# ----------------------------------------------------------------------------------------------
# small MATLAB helpers
# ----------------------------------------------------------------------------------------------
def _empty(x) -> bool:
    """MATLAB isempty (None, '', [], an empty array or list)."""
    if x is None:
        return True
    if isinstance(x, (MatStruct,)):
        return False
    if isinstance(x, (list, tuple, str)):
        return len(x) == 0
    try:
        return is_empty(x)
    except Exception:  # noqa: BLE001
        return False


def _isfield(s, name) -> bool:
    return s is not None and not isinstance(s, (np.ndarray, list)) and name in s


def _true(x) -> bool:
    """MATLAB's ``if x``: false for empty; true when every element is nonzero."""
    if x is None:
        return False
    if isinstance(x, str):
        return len(x) > 0 and all(c != "\0" for c in x)
    a = np.asarray(x)
    if a.size == 0:
        return False
    if a.dtype == object:
        return all(_true(v) for v in a.ravel())
    return bool(np.all(a != 0))


def _scalar(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def _row(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def _isnumeric(x) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return False                      # MATLAB: logical is not numeric
    if isinstance(x, (int, float, np.integer, np.floating)):
        return True
    if isinstance(x, np.ndarray):
        return x.dtype.kind in "iuf" or (x.size == 0 and x.dtype != object)
    return False


def _fmt_f(x) -> str:
    """sprintf('%f', x) with MATLAB's spelling of Inf / NaN."""
    x = float(x)
    if x != x:
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%f" % x


def _cell_list(c) -> list:
    if c is None:
        return []
    if isinstance(c, M.StimOperator):
        return list(c.stim)
    if isinstance(c, (list, tuple)):
        return list(c)
    if isinstance(c, np.ndarray) and c.dtype == object:
        return list(c.ravel(order="F"))
    return [c]


class _Abort(Exception):
    """parseArgs set v = [] (the interrogator's dialog cancelled, or bad arguments)."""


class _Ctx:
    """What one pRFFit call carries besides fitParams: the Python-only options, the stimulus
    as matrices (built once per call), the HRF of the last evaluation and the display state."""

    def __init__(self, matlab, disp, warn, progress, interrogator=False):
        self.matlab = bool(matlab)
        self.disp = disp
        self.warn = warn
        self.progress = progress
        self.interrogator = interrogator
        self.has_view = False                   # a view given: dialogs and figures allowed
        self.concat_info_is_own = False         # concatInfoIsOwn (contract with the driver)
        self.double = False                     # the fit's model in double (LM, fit.py doc)
        self.given_op = None                    # a StimOperator passed as stim
        self.ops = {}
        self._hrf_key = None
        self._hrf = None
        self.figure = None
        self.pending_spec = None
        self.last_draw = 0.0
        self.optim_info = None
        self.model_name = None                  # the ``model`` keyword (an explicit model file)
        self.fit_type_params = None             # the interrogator's parameters (its warning)
        self.literal_power = None               # pRF_DoG_CSS's power: the file's (None: the switch)
        self.double_given = None                # the ``double`` keyword (None: fit_in_double)
        self.lean = False                       # the lean objective (pRFFit's ``lean``)
        self.hrf_type = HL.CANONICAL            # fitParams.hrfType (hrflibrary.hrf_type)
        self.hrf_index = None                   # the library HRF of the evaluations (1-based)
        self.hrf_forced = None                  # the ``hrfIndex`` argument (1-based; None)
        self.hrf_index_given = None             # (its value as given, checked by pRFFit)
        self._library = {}                      # the library kernels used, by time step, index
        self.draw = True                        # dispFit's figure at each evaluation (False:
        #                                         the library's re-check, :func:`_hrf_values`)
        self.nested = None                      # the ``nested`` keyword: the Gaussian's fit
        self.pixel_centres = None               # the ``pixel_centres`` keyword (getStim's)

    def stim_operator(self, fp, double=None):
        """The stimulus as matrices, single as MATLAB's or double (default: the call's
        precision for the fit, ``self.double``): the StimOperator passed in when it has that
        precision, else one made for this call (from its stim cell: views of single frames, a
        copy for double)."""
        double = self.double if double is None else bool(double)
        op = self.ops.get(double)
        if op is None:
            given = self.given_op
            if given is None and isinstance(fp.get("stim"), M.StimOperator):
                given = self.given_op = fp.stim          # (a caller's fitParams holding one)
            if given is not None and given.matches(double):
                op = given
            else:
                op = M.StimOperator(given.stim if given is not None else fp.stim, double=double)
            self.ops[double] = op
        return op

    def hrf(self, canonical, sample_rate):
        """getCanonicalHRF(p.canonical, stimDeltaT) -- the same arguments give the same HRF, so
        the last one is kept (pRFFit computes it again for every run of every evaluation)."""
        key = (sample_rate,) + tuple(
            (k, _hashable(v)) for k, v in canonical.items())
        if key != self._hrf_key:
            self._hrf = get_canonical_hrf(canonical, sample_rate)
            self._hrf_key = key
        return self._hrf

    @property
    def library(self) -> bool:
        """hrfType 'GLMsingle library' (the port's own HRF option, hrflibrary.py)."""
        return self.hrf_type == HL.LIBRARY

    def library_hrf(self, sample_rate, index, tr=None):
        """The GLMsingle library's kernel ``index`` (1-based) at the stimulus' time step
        ``sample_rate`` (hrflibrary.library_hrf: time and hrf rows) -- the same response sampled
        at ``tr`` when given --, kept for the call."""
        key = (float(sample_rate), None if tr is None else float(tr), int(index))
        h = self._library.get(key)
        if h is None:
            h = self._library[key] = HL.library_hrf(sample_rate, index, tr)
        return h

    def library_hrf_shown(self, fp, index):
        """The library kernel ``index`` as canonicalModel keeps it and the figures draw it --
        MATLAB's canonicalModel is getCanonicalHRF(fit.canonical, framePeriod): the gamma that
        the fit samples at the stimulus' time step, sampled at the frame period. So here the
        kernel the fit uses, the response to a stimulus lasting one time step (stimDeltaT, as
        _model_time_courses computes it), sampled at the frame period:
        getcanonicalhrflibrary(stimDeltaT, framePeriod) (the fit's own kernel where the time
        step is the frame period)."""
        return self.library_hrf(M.median(np.diff(_row(fp.stimT))), index,
                                _scalar(fp.framePeriod))

    def model_hrf(self, p, sample_rate, hrf_index=None):
        """The HRF of an evaluation: getCanonicalHRF(p.canonical, stimDeltaT) (:meth:`hrf`) --
        with hrfType 'GLMsingle library' the library's kernel ``hrf_index`` (None: the call's
        current one, ``self.hrf_index``) at that time step."""
        if self.hrf_type == HL.LIBRARY:
            return self.library_hrf(sample_rate, self.hrf_index if hrf_index is None
                                    else hrf_index)
        return self.hrf(p.canonical, sample_rate)


def _hashable(v):
    if isinstance(v, np.ndarray):
        return (v.shape, v.dtype.str, v.tobytes())
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, MatStruct):
        return tuple((k, _hashable(x)) for k, x in v.items())
    return v


# ----------------------------------------------------------------------------------------------
# which model (models.py: the dispatch, and the model of parameters given)
# ----------------------------------------------------------------------------------------------
def _rf_type(fp) -> str:
    rf = fp.get("rfType") if hasattr(fp, "get") else None
    return "gaussian" if rf is None or _empty(rf) else str(rf)


def _model_name(fp, ctx=None, model=None) -> str:
    """The model file of fitParams ``fp``: ``model`` (or the call's ``model`` keyword, in
    ``ctx``) when given; else the one its parameters name -- paramNames and the count of
    initParams, which the model's setParams set or paramsInfo gave (an analysis' own: a
    'gaussian-DoG-CSS' analysis MATLAB made names divNorm's eight) --; else the rfType's
    dispatch (models.prf_model_name; MATLAB's with ``ctx.matlab``)."""
    explicit = model if model is not None else (ctx.model_name if ctx is not None else None)
    if explicit is not None:
        return explicit
    rf = _rf_type(fp)
    names = fp.get("paramNames") if _isfield(fp, "paramNames") else None
    init = fp.get("initParams") if _isfield(fp, "initParams") else None
    n = _row(init).size if init is not None and not _empty(init) else None
    name = M.model_from_params(rf, names, n) if (names is not None or n is not None) else None
    if name is None:
        name = M.prf_model_name(rf, matlab=bool(ctx.matlab) if ctx is not None else False)
    return name


def _check_model(fp, model):
    """An explicit ``model`` must be one the rfType can run (models.model_candidates) and agree
    with the parameters given (paramsInfo), if any."""
    if model is None:
        return
    rf = _rf_type(fp)
    cands = M.model_candidates(rf)
    if model not in cands:
        raise ValueError("(pRFFit) rfType '%s' cannot run the model %s (it runs %s)"
                         % (rf, model, " or ".join(cands)))
    if _isfield(fp, "initParams"):
        names = fp.get("paramNames") if _isfield(fp, "paramNames") else None
        given = M.model_from_params(rf, names, _row(fp.initParams).size)
        if given is not None and given != model:
            raise ValueError("(pRFFit) the parameters given (paramsInfo: %s) are %s's, not the "
                             "model asked for, %s's" % (
                                 " ".join(M.param_names(names)) or "%i values"
                                 % _row(fp.initParams).size, given, model))


def _warn_dog_css(fp, ctx):
    """models.DOG_CSS_WARNING when 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m by the dispatch: once
    per call -- the interrogator once per parameters asked (MATLAB's global gpRFFitTypeParams
    keeps them for the next clicks)."""
    if _rf_type(fp) != "gaussian-DoG-CSS" or _model_name(fp, ctx) != "pRF_DoG_CSS":
        return
    if ctx.interrogator and ctx.fit_type_params is not None:
        if _state_get("dogCssWarned") is ctx.fit_type_params:
            return
        _state_put("dogCssWarned", ctx.fit_type_params)
    ctx.warn(M.DOG_CSS_WARNING % "(pRFFit)")


def _default_disp(v):
    if v is None:
        return _log.info
    from ...core.mlr import mlr
    return mlr.disp


def _default_warn(v):
    if v is None:
        return _log.warning
    from ...core.mlr import mlr
    return mlr.warn


# ----------------------------------------------------------------------------------------------
# the interrogator's state (MATLAB's global gpRFFitTypeParams)
# ----------------------------------------------------------------------------------------------
_STATE = None


def _state():
    """The interrogator's memo cache: 'fitTypeParams' (the dialog's answer) and 'prefit'
    (key, prefit); cleared by close_session (core/memo.py)."""
    global _STATE
    if _STATE is None:
        from ...core import memo
        _STATE = memo.registered().get("pRFFit interrogator") or memo.register(
            "pRFFit interrogator", limit=4)
    return _STATE


def clear_interrogator_state():
    """MATLAB's ``global gpRFFitTypeParams; gpRFFitTypeParams = []``."""
    st = _state()
    st.clear()


def _state_get(name):
    st = _state()
    return st.get(name) if hasattr(st, "get") else None


def _state_put(name, value):
    st = _state()
    if hasattr(st, "put"):
        st.put(name, value)
    else:
        st[name] = value


# ----------------------------------------------------------------------------------------------
# parseArgs
# ----------------------------------------------------------------------------------------------
_NORMAL_DEFAULTS = (("dispFit", 0.0), ("stim", None), ("getModelResponse", 0.0),
                    ("params", None), ("concatInfo", None), ("prefit", None),
                    ("xFlipStimulus", 0.0), ("yFlipStimulus", 0.0), ("timeShiftStimulus", 0.0),
                    ("rfType", "gaussian"), ("betaEachScan", 0.0), ("fitTypeParams", None),
                    ("justGetStimImage", None), ("verbose", 1.0), ("dispIndex", None),
                    ("dispN", None), ("returnPrefit", 0.0), ("quickPrefit", 0.0),
                    ("tSeries", None), ("junkFrames", None), ("framePeriod", None),
                    ("paramsInfo", None), ("hrfIndex", None))


def _copy_fields(dst, src):
    """``fitParams.(f) = src.(f)`` for every field of a struct (or dict)."""
    if src is None:
        return
    items = src.items() if hasattr(src, "items") else []
    for k, v in items:
        dst[k] = v


def prefit_grid(quick_prefit) -> MatStruct:
    """parseArgs' prefit grid, as fractions of the stimulus size: ``[prefitx prefity
    prefitrfHalfWidth] = ndgrid(-0.4:0.025:0.4, -0.4:0.025:0.4, [0.0125 0.025 0.05 0.1 0.25 0.5
    0.75])`` (7623 points), or with quickPrefit ``ndgrid(-0.375:0.125:0.375, ..., [0.025 0.05 0.15
    0.4])`` (196). Returns the prefit struct: quickPrefit, n, x, y, rfHalfWidth (columns, x
    varying fastest as MATLAB's ``(:)``)."""
    if _true(quick_prefit):
        xs = mcolon(-0.375, 0.125, 0.375).ravel()
        ws = np.array([0.025, 0.05, 0.15, 0.4])
    else:
        xs = mcolon(-0.4, 0.025, 0.4).ravel()
        ws = np.array([0.0125, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75])
    gx, gy, gw = np.meshgrid(xs, xs, ws, indexing="ij")
    pre = MatStruct()
    pre.quickPrefit = quick_prefit
    pre.n = float(gx.size)
    pre.x = gx.ravel(order="F").reshape(-1, 1)
    pre.y = gy.ravel(order="F").reshape(-1, 1)
    pre.rfHalfWidth = gw.ravel(order="F").reshape(-1, 1)
    return pre


def _parse_args(args, kw, ctx, shift_down):
    """parseArgs: returns (v, scanNum, x, y, z, fitParams, tSeries)."""
    fp = MatStruct()
    t_series = None
    if len(args) >= 7 and _isnumeric(args[5]):
        # the interrogator's calling convention: (v, overlayNum, scan, x, y, s, roi)
        v, _overlay, scan_num, x, y, z, _roi = args[:7]
        ctx.interrogator = True
        fp.dispFit = True
        fp.optimDisplay = "final"
        fp.algorithm = "nelder-mead"
        fp.getModelResponse = False
        fp.prefit = None
        fp.xFlipStimulus = 0.0
        fp.yFlipStimulus = 0.0
        fp.timeShiftStimulus = 0.0
        fp.betaEachScan = False
        fp.justGetStimImage = False
        fp.returnPrefit = False
        fp.verbose = 1.0
        fp.timelag = 1.0
        fp.tau = 0.6
        fp.exponent = 6.0
        fit_type_params = kw.get("fitTypeParams")
        if _empty(fit_type_params):
            # the parameters asked for before (MATLAB's global gpRFFitTypeParams); shift asks again
            if shift_down:
                _state_put("fitTypeParams", None)
                _state_put("dogCssWarned", None)
            fit_type_params = _state_get("fitTypeParams")
            if _empty(fit_type_params):
                fit_type_params = _ask_fit_type_params(v, matlab=ctx.matlab)
                if _empty(fit_type_params):
                    raise _Abort()
                # (what pRFFit refuses -- hrfType 'GLMsingle library' with a model that fits its
                # own HRF -- refused here, before it is kept: the next click asks again)
                check_hrf_type(fit_type_params, ctx.model_name, matlab=ctx.matlab)
                _state_put("fitTypeParams", fit_type_params)
            else:
                ctx.disp("(pRFFit) Using already set parameters to compute pRFFit. If you want to "
                         "use different parameters, hold shift down as you click the next voxel")
        ctx.fit_type_params = fit_type_params
        _copy_fields(fp, fit_type_params)
        ctx.hrf_index_given = kw.get("hrfIndex")
    elif len(args) >= 5:
        v, scan_num, x, y, z = args[:5]
        known = {name for name, _ in _NORMAL_DEFAULTS}
        a = {name: kw.get(name, default) for name, default in _NORMAL_DEFAULTS}
        unknown = [k for k in kw if k not in known]
        if unknown:
            # MATLAB's getArgs makes any name a variable; pRFFit then reads none of these
            _log.debug("pRFFit: arguments not used: %s", unknown)
        fp, t_series = _normal_fit_params(a, ctx)
    else:
        ctx.disp("usage: pRFFit(v,scanNum,x,y,s,<dispFit=0>)")
        raise _Abort()

    _default_fit_params(fp)
    # some info about the scan (from the view: not reached when the caller passes them)
    if not _isfield(fp, "framePeriod") or _empty(fp.framePeriod):
        fp.framePeriod = _view_get(v, "framePeriod")
    if not _isfield(fp, "junkFrames") or _empty(fp.junkFrames):
        fp.junkFrames = _view_get(v, "junkFrames", scan_num)
    # the prefit grid (as fractions of the screen; scaled when the responses are computed)
    pre = fp.prefit if _isfield(fp, "prefit") else None
    if _empty(pre) or (_scalar(pre.quickPrefit) != _scalar(fp.quickPrefit)):
        if _true(fp.quickPrefit) and _true(fp.verbose):
            ctx.disp("(pRFFit) Doing quick prefit")
        fp.prefit = prefit_grid(fp.quickPrefit)
    return v, scan_num, x, y, z, fp, t_series


def _normal_fit_params(a, ctx):
    """parseArgs' fitParams of pRFFit's normal calling convention, from its arguments ``a`` (a
    dict of every name of _NORMAL_DEFAULTS): the fields in parseArgs' order, then paramsInfo's
    and fitTypeParams' fields over them, the voxel's display string, getModelResponse without
    params refused (said). Returns (fitParams, tSeries); records the hrfIndex argument in
    ``ctx``. (:func:`model_context` builds its fitParams with this too.)"""
    fp = MatStruct()
    fp.dispFit = a["dispFit"]
    fp.stim = a["stim"]
    fp.optimDisplay = "off"
    fp.getModelResponse = a["getModelResponse"]
    fp.params = a["params"]
    fp.concatInfo = a["concatInfo"]
    fp.prefit = a["prefit"]
    fp.xFlipStimulus = a["xFlipStimulus"]
    fp.yFlipStimulus = a["yFlipStimulus"]
    fp.timeShiftStimulus = a["timeShiftStimulus"]
    fp.rfType = a["rfType"]
    fp.betaEachScan = a["betaEachScan"]
    fp.justGetStimImage = a["justGetStimImage"]
    fp.verbose = a["verbose"]
    fp.returnPrefit = a["returnPrefit"]
    fp.junkFrames = a["junkFrames"]
    fp.framePeriod = a["framePeriod"]
    t_series = a["tSeries"]
    ctx.hrf_index_given = a["hrfIndex"]
    _copy_fields(fp, a["paramsInfo"])
    _copy_fields(fp, a["fitTypeParams"])
    if not _empty(a["dispIndex"]) and not _empty(a["dispN"]):
        prefit_only_str = " (prefit only)" if (_isfield(fp, "prefitOnly")
                                               and _true(fp.prefitOnly)) else ""
        width = len(sprintf_i(a["dispN"]))
        fp.dispstr = ("Voxel %" + str(width) + ".f/%s%s: ") % (
            _scalar(a["dispIndex"]), sprintf_i(a["dispN"]), prefit_only_str)
    if _true(a["getModelResponse"]) and _empty(a["params"]):
        ctx.disp("(pRFFit) Must pass in params when using getModelResponse")
        fp.getModelResponse = False
    return fp, t_series


def _default_fit_params(fp):
    """parseArgs' 'some default parameters': prefitOnly, dispstr, quickPrefit and verbose where
    they are missing or empty."""
    if not _isfield(fp, "prefitOnly") or _empty(fp.prefitOnly):
        fp.prefitOnly = False
    if not _isfield(fp, "dispstr"):
        fp.dispstr = ""
    if not _isfield(fp, "quickPrefit") or _empty(fp.quickPrefit):
        fp.quickPrefit = False
    if not _isfield(fp, "verbose") or _empty(fp.verbose):
        fp.verbose = True


def _view_get(v, *a):
    if v is None:
        raise ValueError(f"pRFFit: no view to get {a[0]!r} from (pass it as an argument: the "
                         "worker calls pass stim, concatInfo, prefit, tSeries, framePeriod, "
                         "junkFrames and paramsInfo)")
    from ...core.view import view_get
    return view_get(v, *a)


def _ask_fit_type_params(v, *, matlab=False):
    """``pRFGUI('pRFFitParamsOnly=1','v',v)`` (S's analysis/prf/gui.py); ``matlab`` reaches its
    Display stimulus button (MATLAB's flip: gui.py stimulus_volume)."""
    try:
        from . import gui as _gui
    except ImportError as e:  # pragma: no cover - until S's module exists
        raise RuntimeError("(pRFFit) the pRF dialog (analysis/prf/gui.py) is not available") from e
    fn = getattr(_gui, "pRFGUI", None) or getattr(_gui, "prf_gui", None)
    if fn is None:  # pragma: no cover
        raise RuntimeError("(pRFFit) analysis/prf/gui.py has no pRFGUI")
    return fn(pRFFitParamsOnly=1, v=v, matlab=matlab)


# ----------------------------------------------------------------------------------------------
# setFitParams
# ----------------------------------------------------------------------------------------------
def set_fit_params(fp, *, matlab=False, disp=None, allow_dialog=True, model=None):
    """pRFFit.m's ``fitParams = setFitParams(fitParams)`` (modifies and returns ``fp``): rfType
    default, the stimulus grid and extents, the model's parameters (setParams) with the
    constraints rounded to 0.1 and -- for the algorithms with constraints when
    defaultConstraints is off -- the constraint dialog (mlr.ui.params_dialog), nParams, the
    algorithm default and optimParams, nFrames, the flip / shift defaults. ``allow_dialog``
    False (pRFFit without a view): where the dialog would be shown, RuntimeError instead.
    ``model``: the model file whose setParams runs (default: the rfType's dispatch,
    models.prf_model_name with ``matlab``); with parameters given (initParams: paramsInfo) it
    must be theirs."""
    disp = disp or _log.info
    _stim_fields(fp)
    _check_model(fp, model)
    stim = _cell_list(fp.stim)
    if not _isfield(fp, "initParams"):
        _set_params_and_constraints(fp, matlab=matlab, disp=disp, allow_dialog=allow_dialog,
                                    model=model)
    fp.nParams = float(_row(fp.initParams).size)
    if not _isfield(fp, "algorithm") or _empty(fp.algorithm):
        fp.algorithm = "nelder-mead-bnd"
        disp("(pRFFit) No algorithm provided. Using Default: Nelder-Mead-Bnd")
    fp.optimParams = {"MaxIter": np.inf, "Display": fp.optimDisplay}
    fp.nFrames = float(np.shape(stim[0]["im"])[2] if np.ndim(stim[0]["im"]) >= 3 else 1)
    for name in ("xFlip", "yFlip", "timeShiftStimulus"):
        if not _isfield(fp, name) or _empty(fp[name]):
            fp[name] = 0.0
    return fp


def _stim_fields(fp):
    """setFitParams' rfType default, stimX / stimY / stimT and the stimulus extents."""
    if not _isfield(fp, "rfType") or _empty(fp.rfType):
        fp.rfType = "gaussian"
    stim = _cell_list(fp.stim)
    fp.stimX = stim[0]["x"]
    fp.stimY = stim[0]["y"]
    fp.stimT = stim[0]["t"]
    sx = np.asarray(fp.stimX, dtype=float)
    sy = np.asarray(fp.stimY, dtype=float)
    ext = np.array([sx.min(), sy.min(), sx.max(), sy.max()])
    fp.stimExtents = ext.reshape(1, -1)
    fp.stimWidth = float(ext[2] - ext[0])
    fp.stimHeight = float(ext[3] - ext[1])


def _set_params_and_constraints(fp, *, matlab, disp, allow_dialog, model=None):
    """setFitParams' ``if ~isfield(fitParams,'initParams')`` block: the model's setParams (of
    ``model``, default the rfType's dispatch), the constraints rounded, the constraint dialog
    (algorithms with constraints, defaultConstraints off) and the printed constraints -- or the
    constraints-ignored message."""
    if not _isfield(fp, "algorithm"):
        if matlab:
            raise KeyError("Reference to non-existent field 'algorithm'. (MATLAB's setFitParams "
                           "reads it before setting its default)")
        algorithm = "nelder-mead-bnd"
    elif _empty(fp.algorithm):
        # (MATLAB: strcmp([],...) is false -- the message names no algorithm; the default is set
        # after the block)
        algorithm = "" if matlab else "nelder-mead-bnd"
    else:
        algorithm = str(fp.algorithm)
    the_model = M.model_by_name(model) if model is not None else M.get_model(fp.rfType, matlab)
    the_model.set_params(fp)
    exact = (fp.minParams, fp.maxParams)
    fp.minParams = M.round_constraint(fp.minParams)
    fp.maxParams = M.round_constraint(fp.maxParams)
    # (the model's own constraints that must not be rounded -- pRF_elliptical's rfWidth minimum,
    # one stimulus pixel --; the model files' hook does nothing)
    the_model.unround_constraints(fp, *exact)
    if any(algorithm == a for a in ALGORITHMS_WITH_CONSTRAINTS):
        if _isfield(fp, "defaultConstraints") and not _true(fp.defaultConstraints):
            if not allow_dialog:
                raise RuntimeError(
                    "(pRFFit) defaultConstraints is off: the 'Set parameter constraints' dialog "
                    "needs the GUI, and this pRFFit call has no view (a worker or compute stage). "
                    "Call fit.prepare_fit_constraints(v, scanNum, fitTypeParams, stim) on the GUI "
                    "thread first and pass the paramsInfo it returns to every pRFFit call.")
            _constraint_dialog(fp, matlab=matlab, disp=disp)
        names = list(fp.paramNames)
        for k, name in enumerate(names):
            disp("(pRFFit) Parameter %s [min:%s max:%s] (%i:%s)" % (
                name, _fmt_f(_row(fp.minParams)[k]), _fmt_f(_row(fp.maxParams)[k]), k + 1,
                fp.paramDescriptions[k]))
    else:
        if _isfield(fp, "verbose") and not _empty(fp.verbose) and _scalar(fp.verbose) == 1:
            disp("(pRFFit) !!! Fit constraints ignored for algorithm: %s (if you want to "
                 "constrain the fits, then use: %s) !!!" % (
                     algorithm, "".join(ALGORITHMS_WITH_CONSTRAINTS)))


#: What :func:`prepare_fit_constraints` returns (pRFFit's fit.paramsInfo).
_PARAMS_INFO_FIELDS = ("minParams", "maxParams", "initParams", "paramNames", "paramDescriptions")


def prepare_fit_constraints(v, scanNum, fitTypeParams, stim, concatInfo=None, *, matlab=False,
                            disp=None, model=None):
    """The constraints of pRF.m's run, asked for on the GUI thread before the fits: setFitParams
    up to and including the model's setParams and the 'Set parameter constraints' dialog (when
    defaultConstraints is off and the algorithm allows constraints: 'levenberg-marquardt',
    'nelder-mead-bnd'), with MATLAB's printed '(pRFFit) Parameter x [min:... max:...] (1:...)'
    lines (or the constraints-ignored message) -- what MATLAB's first pRFFit call does inside
    pRF.m. Returns the paramsInfo (minParams, maxParams, initParams, paramNames,
    paramDescriptions) to pass as ``paramsInfo=`` to every later pRFFit call of the run (the
    first call too), which then neither asks nor prints them again (MATLAB's setFitParams skips
    the block when initParams is given). Cancel in the dialog keeps the default constraints, as
    MATLAB ('(pRFFit) Using default constraints'). None when there is no stimulus (MATLAB's
    pRFFit returns [] before setFitParams).

    ``stim``: the stim cell or a StimOperator; ``scanNum`` and ``concatInfo`` are not read
    (setFitParams does not need them; accepted to mirror the first call). Without a view (``v``
    None) a dialog that would be needed raises RuntimeError. ``model``: the model file whose
    parameters these are (default: the rfType's dispatch, models.prf_model_name with
    ``matlab``) -- the driver passes a continued analysis' own; the paramsInfo returned names
    it (its paramNames), and the later calls given it fit that model."""
    disp = disp or _default_disp(v)
    stim_list = stim.stim if isinstance(stim, M.StimOperator) else _cell_list(stim)
    if _empty(stim_list):
        return None
    fp = MatStruct()
    fp.rfType = "gaussian"                    # (parseArgs' defaults, which fitTypeParams override)
    fp.verbose = 1.0
    _copy_fields(fp, fitTypeParams)
    fp.stim = stim_list
    fp.optimDisplay = "off"
    _stim_fields(fp)
    _check_model(fp, model)
    if not _isfield(fp, "initParams"):
        _set_params_and_constraints(fp, matlab=matlab, disp=disp, allow_dialog=v is not None,
                                    model=model)
    info = MatStruct()
    for name in _PARAMS_INFO_FIELDS:
        info[name] = fp[name]
    return info


def lm_single_applies(fitTypeParams, matlab=False) -> bool:
    """Whether :data:`MATLAB_LM_SINGLE` decides the precision of a fit with ``fitTypeParams``
    (:func:`fit_in_double`): a 'levenberg-marquardt' fit without ``matlab`` -- the other fits'
    models are single whatever the switch says (pool.FitStatic writes its precision into the
    switch's entry of its snapshot only for such a fit)."""
    algorithm = fitTypeParams.get("algorithm") if hasattr(fitTypeParams, "get") else None
    return (not matlab) and \
        str(algorithm if algorithm is not None else "").lower() == "levenberg-marquardt"


def fit_in_double(fitTypeParams, matlab=False) -> bool:
    """Whether pRFFit computes the nonlinear fit's model with the stimulus products in double:
    for 'levenberg-marquardt' (its finite-difference Jacobian; module docstring), unless
    ``matlab`` or :data:`MATLAB_LM_SINGLE` (:func:`lm_single_applies`). A driver prepares the
    stimulus so: ``models.prepare_stim(stim, double=fit_in_double(fitTypeParams, matlab))``."""
    return lm_single_applies(fitTypeParams, matlab) and (not MATLAB_LM_SINGLE)


#: What pRFFit (and :func:`check_hrf_type`) says when hrfType 'GLMsingle library' meets a model
#: that fits its own HRF (``%s``: the rfType).
LIBRARY_REFUSAL = ("(pRFFit) rfType '%s' fits its own HRF (its timelag and tau): it cannot be "
                   "combined with hrfType 'GLMsingle library' (use hrfType 'canonical', or "
                   "another rfType)")


def check_hrf_type(fitTypeParams, model=None, *, matlab=False) -> str:
    """The HRF option of ``fitTypeParams`` (or fitParams), its field hrfType: 'canonical' --
    pRFv2's gamma HRF, also when the field is missing (MATLAB's analyses, old scripts) -- or
    'GLMsingle library' (hrflibrary.py: each voxel's HRF chosen from GLMsingle's 20). ValueError
    for any other value (naming the two), and for 'GLMsingle library' with a model that fits its
    own HRF (gaussian-hdr: :data:`LIBRARY_REFUSAL`). ``model``: the model file the fits run
    (default: the rfType's dispatch, models.prf_model_name with ``matlab``). pRFFit refuses the
    same; a driver calls this before it computes anything."""
    t = HL.hrf_type(fitTypeParams)
    if t == HL.LIBRARY:
        name = model if model is not None and not _empty(model) else \
            M.prf_model_name(_rf_type(fitTypeParams), matlab=matlab)
        if M.model_by_name(str(name)).hrf_fitted:
            raise ValueError(LIBRARY_REFUSAL % _rf_type(fitTypeParams))
    return t


def _constraint_dialog(fp, *, matlab, disp):
    """setFitParams' 'Set parameter constraints' dialog (mrParamsDialog through mlr.ui)."""
    from ...core.mlr import mlr
    names = list(fp.paramNames)
    inc = _row(fp.paramIncDec)
    has_limits = _isfield(fp, "paramMin") and _isfield(fp, "paramMax")
    if not has_limits and matlab:
        raise KeyError("Unrecognized field name \"paramMin\". (the model sets no paramMin)")
    pmin = _row(fp.paramMin) if has_limits else np.full(len(names), -np.inf)
    pmax = _row(fp.paramMax) if has_limits else np.full(len(names), np.inf)
    info = []
    for k, name in enumerate(names):
        incdec = "incdec=[%s %s]" % (_fmt_f(-inc[k]), _fmt_f(inc[k]))
        minmax = "minmax=[%s %s]" % (_fmt_f(pmin[k]), _fmt_f(pmax[k]))
        info.append(["min%s" % name, float(_row(fp.minParams)[k]),
                     "Minimum for parameter %s (%s)" % (name, fp.paramDescriptions[k]), incdec,
                     minmax])
        info.append(["max%s" % name, float(_row(fp.maxParams)[k]),
                     "Maximum for parameter %s (%s)" % (name, fp.paramDescriptions[k]), incdec,
                     minmax])
    params = mlr.ui.params_dialog("Set parameter constraints", info)
    if params is None:
        disp("(pRFFit) Using default constraints")
        return
    lo = _row(fp.minParams).copy()
    hi = _row(fp.maxParams).copy()
    for k, name in enumerate(names):
        lo[k] = _scalar(params["min%s" % name])
        hi[k] = _scalar(params["max%s" % name])
    fp.minParams = lo.reshape(1, -1)
    fp.maxParams = hi.reshape(1, -1)


# ----------------------------------------------------------------------------------------------
# getFitParams, the model time courses, getModelResidual
# ----------------------------------------------------------------------------------------------
def get_fit_params(params, fp, model=None) -> MatStruct:
    """pRFFit.m's ``p = getFitParams(params,fitParams)``: the model's getFitParams -- of
    ``model``, default the model of ``fp`` (its parameters' names, else the rfType's
    dispatch)."""
    return M.model_by_name(_model_name(fp, None, model)).get_fit_params(fp, params)


_KNOWN_RF = ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
             "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical", "divNorm-neural")


def _model_time_courses(P, fp, ctx, double=None, hrf_index=None):
    """getModelResidual's loop for ``justGetModel``: for parameter vector(s) ``P`` (nParams, or a
    B x nParams batch) the model time course of every run -- the model file's response, a
    resample when its length is not the run's, the concatenation's filtering (or the mean
    removed) -- concatenated. ``double``: the stimulus products in double (None: the call's
    choice, ctx.double). Returns (modelResponse (B x T), rfModel, p, runTransition). The RF is
    the model's (models.Model.rf: makeRFGaussian for every model file, pRF_elliptical's
    elliptical Gaussian). The HRF: fitParams' canonical (getCanonicalHRF at the stimulus' time
    step) -- with hrfType 'GLMsingle library' the library's kernel ``hrf_index`` (None: the
    call's current one, ctx.hrf_index), where the canonical one would enter."""
    model = M.model_by_name(_model_name(fp, ctx))
    p = model.get_fit_params(fp, P)
    if fp.rfType not in _KNOWN_RF:
        ctx.disp("")
        ctx.disp("(pRFFit:getRFModel) Unknown rfType: %s" % fp.rfType)
        raise ValueError("(pRFFit:getRFModel) Unknown rfType: %s" % fp.rfType)
    rf = model.rf(fp, p)
    op = ctx.stim_operator(fp, double)
    ci = fp.concatInfo
    n_runs = int(_scalar(ci.n))
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    stim_t = _row(fp.stimT)
    stim_delta_t = M.median(np.diff(stim_t))
    hrf = ctx.model_hrf(p, stim_delta_t, hrf_index)
    pieces = []
    apply_filtering = _isfield(fp, "applyFiltering") and _true(fp.applyFiltering)
    for i in range(1, n_runs + 1):
        resp = model.get_model_response(fp, rf, hrf, p, i, op, matlab=ctx.matlab,
                                        literal_power=ctx.literal_power)
        pieces.append(_run_time_course(resp, i, fp, ctx, ci, rt, stim_t, apply_filtering))
    out = np.concatenate(pieces, axis=1)
    return out, rf, p, rt


def _run_time_course(resp, i, fp, ctx, ci, rt, stim_t, apply_filtering):
    """Run ``i``'s model response as getModelResidual takes it on: resampled to the run's
    volumes when its length is not the run's, then the concatenation's filtering (or the mean
    removed)."""
    n_vols = int(rt[i - 1, 1] - rt[i - 1, 0] + 1)
    if resp.shape[1] != n_vols:
        times = stim_t if ctx.matlab else _row(_cell_list(fp.stim)[i - 1]["t"])
        if resp.shape[1] > times.size:
            raise IndexError("Index exceeds the number of array elements. Index must not "
                             "exceed %i. (pRFFit:getModelResidual: the model of run %i has "
                             "%i frames, the stimulus times %i)"
                             % (times.size, i, resp.shape[1], times.size))
        new_t = mcolon(0, 1, n_vols - 1).ravel() * _scalar(fp.framePeriod)
        resp = M.resample_timeseries(resp, times[:resp.shape[1]], new_t)
    if apply_filtering:
        resp = M.apply_concat_filtering(resp, ci, i, disp=ctx.disp)
    else:
        resp = resp - np.mean(resp, axis=1, keepdims=True)
    return resp


def _library_time_courses(P, fp, ctx, hrf_indices, double=None):
    """:func:`_model_time_courses` for each of the library kernels ``hrf_indices`` (1-based) --
    the stimulus products (models.Model.drives) computed once per run, the model's respond()
    with each kernel: for each kernel the same numbers as _model_time_courses with it. Returns
    a list of B x T arrays, one per kernel (the prefit's joint evaluation)."""
    model = M.model_by_name(_model_name(fp, ctx))
    p = model.get_fit_params(fp, P)
    if fp.rfType not in _KNOWN_RF:
        ctx.disp("")
        ctx.disp("(pRFFit:getRFModel) Unknown rfType: %s" % fp.rfType)
        raise ValueError("(pRFFit:getRFModel) Unknown rfType: %s" % fp.rfType)
    rf = model.rf(fp, p)
    op = ctx.stim_operator(fp, double)
    ci = fp.concatInfo
    n_runs = int(_scalar(ci.n))
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    stim_t = _row(fp.stimT)
    stim_delta_t = M.median(np.diff(stim_t))
    hrfs = [ctx.library_hrf(stim_delta_t, k) for k in hrf_indices]
    pieces = [[] for _ in hrfs]
    apply_filtering = _isfield(fp, "applyFiltering") and _true(fp.applyFiltering)
    for i in range(1, n_runs + 1):
        drives = model.drives(fp, rf, p, i, op, ctx.matlab)
        for j, hrf in enumerate(hrfs):
            resp = model.respond(fp, drives, hrf, p, i, matlab=ctx.matlab,
                                 literal_power=ctx.literal_power)
            pieces[j].append(_run_time_course(resp, i, fp, ctx, ci, rt, stim_t,
                                              apply_filtering))
    return [np.concatenate(pc, axis=1) for pc in pieces]


def get_model_residual(params, tseries, fp, just_get_model=False, *, ctx=None, hrf_index=None):
    """pRFFit.m's ``[residual modelResponse rfModel r] = getModelResidual(params,tSeries,
    fitParams,justGetModel)``.

    For one parameter vector: the model time courses (:func:`_model_time_courses`), each run's
    correlation with its part of ``tseries`` (``r``), the model scaled to the time series
    (scaleAndOffset, per run with betaEachScan), dispModelFit when ``fitParams.dispFit``, and
    for nelder-mead(-bnd) the residual ``-corr(modelResponse, tSeries)``; for
    levenberg-marquardt the residual vector. ``justGetModel``: the model time courses only
    (residual and r None). modelResponse is 1-D (MATLAB's column), r a 1-D row. ``hrf_index``:
    with hrfType 'GLMsingle library' (ctx.hrf_type) the library kernel to use (1-based; None:
    the call's current one, ctx.hrf_index); ignored for the canonical HRF."""
    if ctx is None:
        ctx = _Ctx(False, _log.info, _log.warning, None)
    P = np.asarray(params, dtype=float).ravel()
    model_response, rf, p, rt = _model_time_courses(P, fp, ctx, hrf_index=hrf_index)
    model_response = model_response[0]
    if just_get_model:
        return None, model_response, rf, None
    ts = np.asarray(tseries, dtype=float).ravel()
    n_runs = rt.shape[0]
    r = np.zeros(n_runs)
    residual_pieces = []
    model_pieces = []
    start = 0
    for i in range(n_runs):
        # run i's part of the model (each run's model is resampled to the run's length)
        n_vols = int(rt[i, 1] - rt[i, 0] + 1)
        this_model = model_response[start:start + n_vols]
        start += n_vols
        this_ts = ts[int(rt[i, 0]) - 1:int(rt[i, 1])]
        this_ts = this_ts - np.mean(this_ts)
        if this_ts.size != this_model.size:
            msg = ("(pRFFit:getModelResidual) Voxel tSeries length of %i does not match model "
                   "length of %i. This can happen, for instance, if the tSense factor was not set "
                   "correctly or junk frames was not set correctly." % (this_ts.size, this_model.size))
            ctx.disp(msg)
            raise ValueError(msg)            # (MATLAB stops in the debugger: keyboard)
        r[i] = M.corr(this_ts, this_model)
        if _true(fp.betaEachScan):
            this_model, this_res = M.scale_and_offset(this_model, this_ts)
            residual_pieces.append(this_res)
        model_pieces.append(this_model)
    model_response = np.concatenate(model_pieces) if model_pieces else np.zeros(0)
    residual = np.concatenate(residual_pieces) if residual_pieces else np.zeros(0)
    if not _true(fp.betaEachScan):
        model_response, residual = M.scale_and_offset(model_response, ts)
    if _true(fp.get("dispFit")) and ctx.has_view and ctx.draw:
        # (never without a view: a worker or compute stage draws nothing; nor the library's
        # re-check, whose 20 evaluations are no steps of the fit)
        disp_model_fit(P, fp, model_response, ts, rf, ctx=ctx, hrf_index=hrf_index)
    if str(fp.algorithm).lower() in ("nelder-mead", "nelder-mead-bnd"):
        residual = -M.corr(model_response, ts)
    return residual, model_response, rf, r


class ModelContext:
    """What a model time course of given parameters is computed with outside a pRFFit call
    (:func:`model_context`): ``fp`` -- fitParams as pRFFit's parse step and setFitParams make them
    -- and ``ctx`` -- the call context (the stimulus operator, the model file, pRF_DoG_CSS's power,
    the precision of the stimulus products, the HRF option). :func:`model_time_course` uses it;
    one context serves any number of parameter vectors (crossval keeps one per
    sub-concatenation)."""

    __slots__ = ("fp", "ctx")

    def __init__(self, fp, ctx):
        self.fp = fp
        self.ctx = ctx

    @property
    def hrf_type(self) -> str:
        """The context's HRF option: 'canonical' or 'GLMsingle library' (hrflibrary.py)."""
        return self.ctx.hrf_type


def model_context(stim, concat_info, fit_type_params, params_info, *, frame_period,
                  model=None, matlab=False, double=None, literal_power=None,
                  junk_frames=0.0) -> ModelContext:
    """The context of a voxel's model time courses (:func:`model_time_course`) as pRFFit has it
    for a call given ``stim`` (a models.StimOperator -- its stim cell and matrices -- or a stim
    cell), ``concat_info`` (a concatInfo passed in: copied, marked isConcat true as pRFFit marks
    it), ``fit_type_params`` (the run's pRFFit parameters), ``params_info`` (the constraints:
    paramsInfo, whose paramNames name the model where ``model`` does not), ``frame_period`` and
    ``junk_frames`` (a concatenation's: 0): pRFFit's parse step (the normal calling convention's
    fitParams, :func:`_normal_fit_params`, and its defaults) and setFitParams -- no view, no
    dialog, quiet --, and the call's options: ``model`` (the model file; None: the one the
    parameters name, else the rfType's dispatch), ``matlab``, ``double`` (the stimulus products
    in double; None: pRFFit's choice, :func:`fit_in_double` -- double for 'levenberg-marquardt'
    unless ``matlab`` or :data:`MATLAB_LM_SINGLE`), ``literal_power`` (pRF_DoG_CSS's power as its
    file writes it; None: pRFFit's choice, models.DOG_CSS_LITERAL_POWER). The HRF option is
    fitTypeParams' hrfType."""
    ctx = _Ctx(matlab, _quiet, _quiet, None)
    op = stim if isinstance(stim, M.StimOperator) else None
    ci = concat_info.copy(deep=False)
    ci.isConcat = True                          # (pRFFit's copy of a concatInfo passed in)
    a = {name: default for name, default in _NORMAL_DEFAULTS}
    a.update(stim=list(op.stim) if op is not None else _cell_list(stim), concatInfo=ci,
             junkFrames=junk_frames, framePeriod=frame_period, paramsInfo=params_info,
             fitTypeParams=fit_type_params)
    fp, _ts = _normal_fit_params(a, ctx)
    _default_fit_params(fp)
    model = None if model is None or _empty(model) else str(model)
    set_fit_params(fp, matlab=matlab, disp=_quiet, allow_dialog=False, model=model)
    ctx.given_op = op
    ctx.model_name = model
    # (pRFFit's choices where none is given: the switches, as its own call reads them)
    ctx.literal_power = bool(M.DOG_CSS_LITERAL_POWER) if literal_power is None \
        else bool(literal_power)
    ctx.double = fit_in_double(fp, matlab=ctx.matlab) if double is None else bool(double)
    ctx.hrf_type = HL.hrf_type(fp)
    return ModelContext(fp, ctx)


def model_time_course(context, params, hrf_index=None) -> np.ndarray:
    """A model time course of the parameters ``params`` in ``context`` (:func:`model_context`):
    unscaled -- what pRFFit's getModelResidual computes before scaleAndOffset (justGetModel: each
    run's model, resampled where its length is not the run's, its concatenation filtering or its
    mean removed), the runs concatenated --, with the library HRF ``hrf_index`` (1-based; needed
    with hrfType 'GLMsingle library', ignored with 'canonical'). 1-D, the concatInfo's frames."""
    fp, ctx = context.fp, context.ctx
    k = HL.check_hrf_index(hrf_index)
    if ctx.library and k is None:
        raise ValueError("(pRFFit) a model time course with hrfType 'GLMsingle library' needs "
                         "hrfIndex: the voxel's library HRF, 1 to %i" % HL.LIBRARY_SIZE)
    ctx.hrf_index = k
    _res, m, _rf, _r = get_model_residual(np.asarray(params, dtype=float).ravel(), None, fp,
                                          True, ctx=ctx, hrf_index=k)
    return np.asarray(m, dtype=float).ravel()


def _quiet(_msg):
    pass


# ----------------------------------------------------------------------------------------------
# the prefit
# ----------------------------------------------------------------------------------------------
def prefit_model_responses(fp, ctx=None, *, batch=None, progress=None, hrf_indices=None,
                           dtype=None) -> np.ndarray:
    """The prefit's model responses (pRFFit.m's parfor loop over the grid): for each grid point
    the model with ``[prefit.x(i) prefit.y(i) prefit.rfHalfWidth(i) initParams(4:end)]``
    (getModelResidual with justGetModel), normalised as MATLAB does,
    ``(modelResponse-mean(modelResponse))./sqrt(sum(modelResponse.^2))`` -- the norm of the
    response before the mean is taken out. ``fp.prefit`` must hold the grid already scaled to
    the stimulus. Returns n x T; computed ``batch`` grid points at a time (PREFIT_BATCH).

    With hrfType 'GLMsingle library' (ctx.hrf_type) the joint prefit: for each batch of grid
    points the stimulus products once, the model's respond() with each library kernel
    (``hrf_indices``, 1-based; default all 20) -- K x n x T, slab k the grid's responses with
    the k-th of ``hrf_indices`` (the numbers of the canonical prefit's computation with that
    HRF), stored as ``dtype`` (default float32: 7623 x 20 x 1,244 frames take 0.76 GB, 1.5 GB in
    float64; the prefit only picks the start, :func:`best_prefit_pair`)."""
    ctx = ctx or _Ctx(False, _log.info, _log.warning, None)
    if ctx.library:
        return _prefit_library(fp, ctx, batch, progress, hrf_indices,
                               np.float32 if dtype is None else dtype)
    pre = fp.prefit
    n = int(_scalar(pre.n))
    px, py, pw = _row(pre.x), _row(pre.y), _row(pre.rfHalfWidth)
    init = _row(fp.initParams)
    rest = init[3:]
    batch = int(batch or PREFIT_BATCH)
    rt = np.asarray(fp.concatInfo.runTransition, dtype=float).reshape(-1, 2)
    out = np.full((n, int(rt[-1, -1])), np.nan)
    verbose = _isfield(fp, "verbose") and _true(fp.verbose)
    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        P = np.column_stack([px[b0:b1], py[b0:b1], pw[b0:b1]]
                            + [np.full(b1 - b0, v) for v in rest])
        # (single precision as MATLAB's: the prefit only picks the start)
        m, _rf, _p, _rt = _model_time_courses(P, fp, ctx, double=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.sqrt(np.sum(m ** 2, axis=1))
            out[b0:b1, :m.shape[1]] = (m - np.mean(m, axis=1, keepdims=True)) / norm[:, None]
        if verbose:
            for i in range(b0, b1):
                ctx.disp("(pRFFit) Computing prefit model response %i/%i: Center [%6.2f,%6.2f] "
                         "rfHalfWidth=%5.2f" % (i + 1, n, px[i], py[i], pw[i]))
        if progress is not None:
            progress(b1 / n, "(pRFFit) Computing %i prefit model responses" % n)
    return out


def _prefit_library(fp, ctx, batch, progress, hrf_indices, dtype):
    """:func:`prefit_model_responses` with the GLMsingle library (its docstring)."""
    pre = fp.prefit
    n = int(_scalar(pre.n))
    px, py, pw = _row(pre.x), _row(pre.y), _row(pre.rfHalfWidth)
    init = _row(fp.initParams)
    rest = init[3:]
    batch = int(batch or PREFIT_BATCH)
    ks = list(range(1, HL.LIBRARY_SIZE + 1)) if hrf_indices is None else \
        [int(k) for k in np.ravel(hrf_indices)]
    rt = np.asarray(fp.concatInfo.runTransition, dtype=float).reshape(-1, 2)
    out = np.full((len(ks), n, int(rt[-1, -1])), np.nan, dtype=dtype)
    verbose = _isfield(fp, "verbose") and _true(fp.verbose)
    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        P = np.column_stack([px[b0:b1], py[b0:b1], pw[b0:b1]]
                            + [np.full(b1 - b0, v) for v in rest])
        # (single precision as MATLAB's: the prefit only picks the start)
        courses = _library_time_courses(P, fp, ctx, ks, double=False)
        for j, m in enumerate(courses):
            with np.errstate(divide="ignore", invalid="ignore"):
                norm = np.sqrt(np.sum(m ** 2, axis=1))
                out[j, b0:b1, :m.shape[1]] = (m - np.mean(m, axis=1, keepdims=True)) \
                    / norm[:, None]
        if verbose:
            for i in range(b0, b1):
                ctx.disp("(pRFFit) Computing prefit model response %i/%i: Center [%6.2f,%6.2f] "
                         "rfHalfWidth=%5.2f" % (i + 1, n, px[i], py[i], pw[i]))
        if progress is not None:
            progress(b1 / n, "(pRFFit) Computing %i prefit model responses with %i GLMsingle "
                     "library HRFs" % (n, len(ks)))
    return out


def best_prefit(model_response, t_series):
    """``r = prefit.modelResponse*tSeriesNorm; [maxr bestModel] = max(r)`` with ``tSeriesNorm =
    (tSeries-mean(tSeries))/sqrt(sum(tSeries.^2))``: MATLAB's max leaves NaN out and takes the
    first of equal values (bestModel 1-based; NaN, 1 when every r is NaN). Returns (maxr,
    bestModel, r)."""
    ts = np.asarray(t_series, dtype=float).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        ts_norm = (ts - np.mean(ts)) / np.sqrt(np.sum(ts ** 2))
    r = np.asarray(model_response, dtype=float) @ ts_norm
    ok = ~np.isnan(r)
    if not np.any(ok):
        return float("nan"), 1, r
    idx = int(np.flatnonzero(ok)[np.argmax(r[ok])])
    return float(r[idx]), idx + 1, r


_U32 = 2.0 ** -24                               # float32's unit roundoff
_RECHECK_ROWS = 4096                            # (best_prefit_pair: rows per double block)


def best_prefit_pair(model_response, t_series, hrf_indices=None, only=None):
    """The best (grid point, HRF) pair of a joint prefit (hrfType 'GLMsingle library': the K x
    n x T responses of :func:`prefit_model_responses`, slab j the HRF ``hrf_indices[j]``,
    default 1..K): ``r`` = each response times best_prefit's ``tSeriesNorm =
    (tSeries-mean(tSeries))/sqrt(sum(tSeries.^2))``, the largest taken -- NaN left out, the
    first of equal values in the order of the slabs and then of the grid (the lowest hrfIndex
    first, then MATLAB's first grid point); NaN, the first grid point and HRF when every r is
    NaN. ``only``: the HRF (1-based, one of ``hrf_indices``) the choice is restricted to (a
    forced hrfIndex).

    Float32 storage (the default for the joint prefit): r is computed with float32 products
    (BLAS), whose rounding is bounded by ``(T+2)*u/(1-(T+2)*u)``, u = 2^-24 (every response and
    tSeriesNorm have norms of at most 1: |r32 - r| <= that, whatever the order of the sums), and
    every pair within twice that bound of the largest float32 value is computed again in
    double -- so the choice is the double-precision best of the stored responses, whose own
    float32 rounding moves each r by at most u (6e-8): a float64 prefit could choose another
    pair only where two pairs' r lie within about 1e-7 of each other. Returns (maxr, bestModel
    (1-based grid index), hrfIndex (1-based), r (K' x n, float64: the double values for those
    pairs, the float32 ones elsewhere; K' the slabs considered))."""
    mr = model_response
    if np.ndim(mr) != 3:
        raise ValueError("(pRFFit) the prefit given was not computed with hrfType 'GLMsingle "
                         "library' (its model responses are not grid points x HRFs x frames)")
    K, n, T = (int(s) for s in mr.shape)
    ks = list(range(1, K + 1)) if hrf_indices is None else [int(k) for k in np.ravel(hrf_indices)]
    if len(ks) != K:
        raise ValueError("(pRFFit) the prefit holds %i HRFs, its hrfIndices %i" % (K, len(ks)))
    slabs = list(range(K)) if only is None else [ks.index(int(only))]
    ts = np.asarray(t_series, dtype=float).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        ts_norm = (ts - np.mean(ts)) / np.sqrt(np.sum(ts ** 2))
    single = mr.dtype == np.float32
    r = np.empty((len(slabs), n))
    if single:
        ts32 = ts_norm.astype(np.float32)
        for a, j in enumerate(slabs):
            r[a] = np.asarray(mr[j] @ ts32, dtype=float)
    else:
        for a, j in enumerate(slabs):
            r[a] = np.asarray(mr[j], dtype=float) @ ts_norm
    flat = r.reshape(-1)
    ok = ~np.isnan(flat)
    if not np.any(ok):
        return float("nan"), 1, ks[slabs[0]], r
    if single:
        bound = (T + 2) * _U32 / (1 - (T + 2) * _U32)
        cand = np.flatnonzero(ok & (flat >= np.max(flat[ok]) - 2 * bound))
        for a in range(len(slabs)):
            rows = cand[(cand >= a * n) & (cand < (a + 1) * n)] - a * n
            for c0 in range(0, rows.size, _RECHECK_ROWS):
                g = rows[c0:c0 + _RECHECK_ROWS]
                flat[a * n + g] = np.asarray(mr[slabs[a]][g], dtype=float) @ ts_norm
        ok = ~np.isnan(flat)
    idx = int(np.flatnonzero(ok)[np.argmax(flat[ok])])
    a, g = divmod(idx, n)
    return float(flat[idx]), g + 1, ks[slabs[a]], r


def _fit_r2(residual, model_response, t_series, algorithm) -> float:
    """pRFFit.m's r2 of a fit (its lines 242-249) from getModelResidual's outputs at the fit's
    parameters with the unscaled ``t_series``: for 'levenberg-marquardt' ``1 -
    sum((residual-mean(residual)).^2)/sum((tSeries-mean(tSeries)).^2)``, for 'nelder-mead(-bnd)'
    ``residual^2`` (the residual is ``-corr(modelResponse,tSeries)``, the model scaled and offset
    to the series). An algorithm pRFFit does not know -- only a prefit-only call gets that far:
    the nonlinear fit stops before (MATLAB's too) -- the nelder-mead form,
    ``corr(modelResponse,tSeries)^2``."""
    if algorithm == "levenberg-marquardt":
        res = np.asarray(residual, dtype=float).ravel()
        return float(1 - np.sum((res - np.mean(res)) ** 2)
                     / np.sum((t_series - np.mean(t_series)) ** 2))
    if algorithm in ("nelder-mead", "nelder-mead-bnd"):
        return float(residual) ** 2
    return float(M.corr(model_response, t_series)) ** 2


_TINY = float(np.finfo(float).tiny)


def _constant_scaled(model_response, fp) -> bool:
    """Whether getModelResidual's scaled model (scaleAndOffset's; with betaEachScan each run's
    part) is constant up to rounding: its slope clipped at 0 (``max(beta(1),0)``: the model
    correlates negatively with the series), or the model's column under pinv's tolerance (a model
    tiny against sqrt(T): an RF the stimulus does not reach). The fit's r2 there is MATLAB's 0/0
    up to rounding -- NaN where the constant's mean comes out exact, a rounding value (~1e-17
    correlations) where it does not, which depends on the computer's arithmetic --; by default it
    is reported as 0 (the module docstring's 'Fixes by default'). A model with a NaN or Inf is
    not constant here (its r2 stays NaN)."""
    m = np.asarray(model_response, dtype=float).ravel()
    if m.size == 0 or not np.all(np.isfinite(m)):
        return False
    pieces = [m]
    if _true(fp.get("betaEachScan")):
        rt = np.asarray(fp.concatInfo.runTransition, dtype=float).reshape(-1, 2)
        lengths = (rt[:, 1] - rt[:, 0] + 1).astype(int)
        if int(lengths.sum()) == m.size:
            pieces = np.split(m, np.cumsum(lengths)[:-1])
    return all(float(np.ptp(p)) <= 8 * float(np.spacing(max(float(np.max(np.abs(p))), _TINY)))
               for p in pieces)


def _prefit_only_r2(fp, t_series, ctx):
    """A prefit-only fit's (r2, r) -- fixed by default, the module docstring's 'Fixes by
    default': what the nonlinear fit reports (:func:`_fit_r2` of getModelResidual, and its per-run
    correlations ``r``, 1 x runs), at the prefit's point (``fp.initParams``, the best grid
    point's x, y and rfHalfWidth with the model's initParams(4:end): the prefit's own model,
    whose normalised time course the prefit compared; with hrfType 'GLMsingle library' with the
    joint prefit's HRF, ctx.hrf_index). getModelResidual's model of the point -- in the fit's
    precision (ctx.double: 'levenberg-marquardt' in double), never drawn (a prefit-only call of
    the interrogator draws no fit, as MATLAB's) --, not the stored prefit row, which only picks
    the point. MATLAB's ``maxr^2`` (``matlab=True``) is the prefit's inner product of the row with
    the series divided by its norm before the mean is taken out (pRFFit.m line 192): the
    correlation for a single scan, whose series pRFFit made mean 0 (percentTSeries, line 70), but
    on a concatenation filtered with 'Detrend and highpass' -- which carries concatInfo.hipassfilter,
    so that pRFFit skips percentTSeries (line 69) -- its series is concatTSeries' percent signal,
    divided by its mean and not centred (values around 1), and the correlation is multiplied by
    std/rms of the series, about the percent signal change (0.01 for 1 %): r2 some ten thousand
    times smaller than the fit's."""
    draw, ctx.draw = ctx.draw, False
    try:
        residual, model_response, _rf, r = get_model_residual(fp.initParams, t_series, fp,
                                                              ctx=ctx)
    finally:
        ctx.draw = draw
    r2 = _fit_r2(residual, model_response, t_series, str(fp.algorithm).lower())
    if _constant_scaled(model_response, fp):
        r2 = 0.0                                # (0/0 up to rounding: _constant_scaled)
    return r2, np.asarray(r, dtype=float).reshape(1, -1)


# ----------------------------------------------------------------------------------------------
# dispModelFit
# ----------------------------------------------------------------------------------------------
def disp_model_fit(params, fp, model_response, t_series, rf_model, *, ctx=None, show=True,
                   hrf_index=None, matlab=None):
    """pRFFit.m's dispModelFit as a FigureSpec in the 'pRFFit_getModelResidual' window
    (mlrSmartfig reuse): the time series (black) and the model (red) over subplot(4,4,[1:3 5:7
    9:11 13:15]) with the parameters as title, the RF (``imagesc(stimX(:,1), stimY(1,:),
    flipud(rfModel'))``, axis image, hline(0) / vline(0)) in subplot(4,4,[8 12 16]), the HRF
    at the frame period in subplot(4,4,4). Called at every evaluation of a fit with dispFit
    (the interrogator): with a GUI the window is redrawn at most 20 times a second (MATLAB at
    every evaluation), and the last evaluation's figure is always shown; without one only the
    last is kept. With hrfType 'GLMsingle library' (``ctx``) the title's second line names the
    library HRF of the evaluation (``hrf_index``; None: the call's current one) and the HRF
    panel shows that kernel as canonicalModel keeps it (its response function sampled at the
    frame period: :meth:`_Ctx.library_hrf_shown`). The RF is drawn right side up with the
    stimulus' y as the y axis' labels; ``matlab`` (None: the call's, ``ctx.matlab``; False
    without ``ctx``) draws MATLAB's flipud(rfModel') in imagesc's axis ij, right side up but its
    y labels upside down (plot/prfplot.py stimulus_grid_image; docs/differences.md, "pRFPlot").
    Returns the spec."""
    from ...io.mlrimage import mlrnum2str
    from ...plot.figure import BLACK, RED, FigureSpec, Image, Panel, Trace
    from ...plot.prfplot import stimulus_grid_image
    if matlab is None:
        matlab = bool(ctx.matlab) if ctx is not None else False
    p = get_fit_params(params, fp, model=_model_name(fp, ctx))
    c = p.canonical
    title = "x: %s y: %s rfHalfWidth: %s" % (mlrnum2str(p.x), mlrnum2str(p.y), mlrnum2str(p.std))
    the_model = M.model_by_name(_model_name(fp, ctx))
    if the_model.extra_overlays:
        # (pRF_elliptical: its overlays -- rfHalfWidth the equal-area SD, the shape)
        ov = the_model.overlay_values(params, M.cart2pol(p.x, p.y)[0])
        title = "x: %s y: %s rfHalfWidth: %s %s" % (
            mlrnum2str(p.x), mlrnum2str(p.y), mlrnum2str(ov["rfHalfWidth"]),
            " ".join("%s: %s" % (k, mlrnum2str(ov[k])) for k in the_model.extra_overlays))
    library_index = None
    if ctx is not None and ctx.library:
        library_index = ctx.hrf_index if hrf_index is None else hrf_index
    if library_index is not None:
        title += "\n(GLMsingle library HRF %i)" % int(library_index)
    else:
        title += "\n(timelag: %s tau: %s exponent: %s)" % (
            mlrnum2str(c.timelag), mlrnum2str(c.tau), mlrnum2str(c.exponent))
        if _true(c.diffOfGamma):
            title += " - %s x (timelag2: %s tau2: %s exponent2: %s)" % (
                mlrnum2str(c.amplitudeRatio), mlrnum2str(c.timelag2), mlrnum2str(c.tau2),
                mlrnum2str(c.exponent2))
    ts = np.asarray(t_series, dtype=float).ravel()
    mr = np.asarray(model_response, dtype=float).ravel()
    t1 = np.arange(1, ts.size + 1, dtype=float)
    t2 = np.arange(1, mr.size + 1, dtype=float)
    p1 = Panel(0, 0, rowspan=4, colspan=3, title=title, xlabel="Time (sec)",
               ylabel="BOLD (% sig change)",
               traces=[Trace(t1, ts, "line", BLACK), Trace(t2, mr, "line", RED)])
    sx = np.asarray(fp.stimX, dtype=float)
    sy = np.asarray(fp.stimY, dtype=float)
    rf = np.asarray(rf_model, dtype=float)
    data, ydir = stimulus_grid_image(rf, matlab=matlab)
    img = Image(data, cmap=_parula(), xdata=(float(sx[0, 0]), float(sx[-1, 0])),
                ydata=(float(sy[0, 0]), float(sy[0, -1])))
    p2 = Panel(1, 3, rowspan=3, image=img, ydir=ydir, equal=True, hlines=[(0.0, BLACK, ":")],
               vlines=[(0.0, BLACK, ":")])
    if library_index is not None:
        canonical = ctx.library_hrf_shown(fp, library_index)
    else:
        canonical = get_canonical_hrf(c, _scalar(fp.framePeriod))
    p3 = Panel(0, 3, traces=[Trace(_row(canonical.time), _row(canonical.hrf), "line", BLACK)])
    spec = FigureSpec("pRFFit_getModelResidual", 4, 4, [p1, p2, p3])
    if show:
        _show_fit_figure(spec, ctx)
    return spec


_PARULA = []


def _parula():
    """MATLAB's default colormap (imagesc in a new figure): plot/prfplot.py's parula, which
    pRFPlot's RF panel uses too ('gray' if that module cannot be imported -- any other error
    there is raised, not hidden behind other colours); made once."""
    if not _PARULA:
        try:
            from ...plot.prfplot import parula
        except ImportError:
            return "gray"
        _PARULA.append(parula(256))
    return _PARULA[0]


def _show_fit_figure(spec, ctx, final=False):
    from ...core.mlr import mlr
    ui = mlr.ui
    if ctx is None:
        ui.show_figure(spec, name="pRFFit_getModelResidual")
        return
    ctx.pending_spec = spec
    now = _time.monotonic()
    if not final and not getattr(ui, "draws", False):
        return                                  # no GUI: only the last is shown
    if not final and now - ctx.last_draw < 0.05:
        return
    ctx.last_draw = now
    ctx.pending_spec = None
    if ctx.figure is not None and not getattr(ctx.figure, "closed", False):
        ctx.figure.update(spec, drawnow=True)
    else:
        ctx.figure = ui.show_figure(spec, name="pRFFit_getModelResidual")


def _flush_fit_figure(ctx):
    if ctx is not None and ctx.pending_spec is not None:
        _show_fit_figure(ctx.pending_spec, ctx, final=True)


# ----------------------------------------------------------------------------------------------
# pRFFit
# ----------------------------------------------------------------------------------------------
def pRFFit(*args, matlab=False, disp=None, warn=None, progress=None, shift_down=False,
           optim_info=None, concatInfoIsOwn=False, model=None, literal_power=None, double=None,
           lean=None, nested=None, pixel_centres=None, **kw):
    """pRFFit(v, scanNum, x, y, z, **kw) -> fit (MatStruct) or None; or the interrogator form
    pRFFit(v, overlayNum, scan, x, y, s, roi, fitTypeParams=..., shift_down=...). See the module
    docstring. ``optim_info``: a dict the nonlinear fit fills with what the optimizer reported
    (MATLAB's other outputs, which pRFFit drops): 'fval' or 'resnorm', 'exitflag', 'output'
    (iterations, funcCount, ...) and 'lean' (the lean objective's evaluations and the ones it
    left to getModelResidual -- together funcCount --, and after how many evaluations it took
    getModelResidual directly for the rest of the fit, lean.GIVE_UP_AFTER fallbacks in a row:
    ``{'evaluations': n, 'fallbacks': k, 'gaveUpAfter': j or None}``; None without it) -- and,
    for a model with start candidates (pRF_elliptical's shape grid), 'startCandidate' (the
    index, 0-based, of the candidate the optimizer started at; None when every candidate's value
    was NaN: the prefit's point) and 'startCandidateValues' (their objective values; NaN for one
    outside the constraints) -- the candidates' evaluations are not in 'lean' or funcCount.
    With hrfType 'GLMsingle library' also (module docstring, 'The HRF option'): 'hrfIndexPrefit'
    (the HRF the fit started with: the joint prefit's, or the forced one), 'hrfForced' (hrfIndex
    given: no re-check), 'hrfRecheckValues' (the optimizer's objective at the fitted parameters
    with each of the 20 HRFs; None when forced), 'hrfRefit' (whether the fit was redone with
    another HRF), 'refit' (that optimizer's 'fval' or 'resnorm', 'exitflag', 'output', 'lean';
    None), 'hrfRefitKept' (whether its end was kept: the better objective) and 'hrfIndex' (the
    final HRF, the fit's) -- 'fval' / 'resnorm', 'exitflag', 'output' and 'lean' are the first
    optimizer call's; the re-check's evaluations are in no count.
    ``hrfIndex`` (a MATLAB-style argument, keyword ``hrfIndex=``; 1-based): with hrfType
    'GLMsingle library' the library HRF -- for getModelResponse (required there: a stored
    voxel's d.hrfIndex), and for a fit, which then uses that HRF throughout (its prefit's slab,
    no re-check; a script's option: pRFPlot passes none to a fit); None or NaN: not given; with
    hrfType 'canonical' only None or NaN.
    ``concatInfoIsOwn``: the ``concatInfo`` given is the one this
    call would have made itself (the driver's first call: pRF.m passes none), so its isConcat is
    kept; without it a concatInfo passed in is marked isConcat true, as MATLAB marks the one
    pRF.m passes to the voxels' calls. ``model``: the model file to fit (module docstring,
    'Which model'). ``literal_power``: pRF_DoG_CSS's power as the file writes it, NaN where
    MATLAB's is complex (None: models.DOG_CSS_LITERAL_POWER; ``matlab=True`` too). ``double``:
    the fit's model with the stimulus products in double (None: :func:`fit_in_double`).
    ``lean``: the nonlinear fit's objective evaluated the lean way (lean.py; None:
    :data:`LEAN_OBJECTIVE`; what it changes: there). A driver passes these explicitly to its
    worker processes, where module switches set in the GUI process do not reach.
    ``nested`` (the port's own nested start, module docstring 'The nested start'): the
    Gaussian's fit of this voxel -- a pRFFit struct of rfType 'gaussian' (or a dict) with
    ``params`` and, with hrfType 'GLMsingle library', ``hrfIndex`` (``r2`` is reported when
    given), or its parameter vector [x y rfWidth] --; None (default): the usual start only, as
    before. Given, the fit also starts from the model's nested point at the Gaussian's
    parameters (models.nested_point) and keeps the better end -- with the GLMsingle library each
    end re-checked against the 20 HRFs first --; the fit struct then gets
    ``nestedStartWon`` (1 the nested start's end, 0 the usual start's, NaN no nested point) and
    optim_info 'nestedStart', 'nestedStartWon', 'nestedStartClipped' (the nested point moved
    into the constraints where that changes its time course), 'nestedHrfIndex', 'nestedValues'
    (the objectives of the two ends compared: the usual and the nested end's, each with its own
    final HRF), 'nested' (that optimizer's 'fval' / 'resnorm', 'exitflag', 'output', 'lean', for a
    model with start candidates 'startCandidate' / 'startCandidateValues', with the library the
    nested end's re-check -- 'hrfRecheckValues', 'hrfRefit', 'refit', 'hrfRefitKept', 'hrfIndex'
    --; 'error' where the nested fit raised: the usual end is kept) and 'gaussianR2'; with the
    library the top-level re-check fields are the usual end's and 'hrfIndex' the kept end's.
    Ignored for prefitOnly, returnPrefit and getModelResponse.
    ``pixel_centres``: where pRFFit reads the stimulus itself (no ``stim`` given: getStim), its
    x / y at the drawn pixels' centres or on MATLAB's grid (stimulus.get_stim's; None: the
    reader's default, the centres unless ``matlab`` or stimulus.MATLAB_STIM_COORDINATES) -- for a
    caller fitting a voxel of an analysis on that analysis' grid (merge.stim_grid_used)."""
    v0 = args[0] if args else None
    ctx = _Ctx(matlab, disp or _default_disp(v0), warn or _default_warn(v0), progress)
    ctx.optim_info = optim_info
    ctx.has_view = v0 is not None
    ctx.concat_info_is_own = bool(concatInfoIsOwn)
    ctx.model_name = None if model is None or _empty(model) else str(model)
    ctx.literal_power = bool(M.DOG_CSS_LITERAL_POWER) if literal_power is None \
        else bool(literal_power)
    ctx.double_given = None if double is None else bool(double)
    ctx.lean = bool(LEAN_OBJECTIVE) if lean is None else bool(lean)
    ctx.nested = nested
    ctx.pixel_centres = pixel_centres
    try:
        return _prf_fit(args, kw, ctx, shift_down)
    except _Abort:
        return None
    finally:
        _flush_fit_figure(ctx)


prf_fit = pRFFit


def prf_fit_interrogator(v, overlay_num, scan, x, y, s, roi=None, shift_down=False, **kw):
    """The pRFFit interrogator (pRFv2Plugin's ``mlrAdjustGUI(v,'add','interrogator',
    {'pRFFit'})``) for the interrogator registry: pRFFit in its interrogator form on the clicked
    voxel; returns None (dispModelFit shows the 'pRFFit_getModelResidual' figure). Keywords
    (``matlab``, ``model``, ...) go to pRFFit."""
    pRFFit(v, overlay_num, scan, x, y, s, roi if roi is not None else [],
           shift_down=shift_down, **kw)
    return None


def _prf_fit(args, kw, ctx, shift_down):
    v, scan_num, x, y, z, fp, t_series = _parse_args(args, kw, ctx, shift_down)
    # the HRF option (the port's own; hrflibrary.py): fitParams.hrfType -- 'canonical' when
    # missing -- and the hrfIndex argument, checked before anything is computed
    ctx.hrf_type = HL.hrf_type(fp)
    ctx.hrf_forced = HL.check_hrf_index(ctx.hrf_index_given)
    if ctx.hrf_forced is not None and not ctx.library:
        raise ValueError("(pRFFit) hrfIndex (%r) is for hrfType 'GLMsingle library'; this fit's "
                         "hrfType is 'canonical'" % (ctx.hrf_index_given,))
    ctx.hrf_index = ctx.hrf_forced

    # concatInfo (a copy: MATLAB's structs are values, the caller's is shared by every voxel)
    ci = fp.get("concatInfo")
    if _empty(ci):
        ci = _view_get(v, "concatInfo", scan_num)
    if _empty(ci):
        n_frames = int(_scalar(_view_get(v, "nFrames", scan_num)))
        ci = MatStruct()
        ci.isConcat = False
        ci.n = 1.0
        ci.whichScan = np.ones((1, n_frames))
        ci.whichVolume = mcolon(1, 1, n_frames)
        ci.runTransition = np.array([[1.0, float(n_frames)]])
        ci.junkFrames = _view_get(v, "junkFrames")
        tjf = _view_get(v, "totalJunkedFrames", scan_num)
        ci.totalJunkedFrames = tjf
        if not _empty(tjf):                     # length(totalJunkedFrames > 1): always, if any
            vals = _row(tjf)
            if np.unique(vals).size > 1:
                ctx.disp("(pRFFit) totalJunkedFrames are different for different members of "
                         "component scans - could be an average in which different scans with "
                         "different number of junked frames were removed. This could cause a "
                         "problem in computing what the stimulus was for the average. The total "
                         "junked frames count was: %s, but we will use %i as the actual value "
                         "for computing the stimulus" % (
                             " ".join("%g" % q for q in vals), int(np.floor(M.median(vals)))))
            ci.totalJunkedFrames = float(np.floor(M.median(vals)))
    else:
        ci = ci.copy(deep=False)
        if not (ctx.concat_info_is_own and _isfield(ci, "isConcat")):
            # (MATLAB marks a concatInfo passed in -- pRF.m's for the voxels' calls -- a
            # concatenation; one the caller made as this call would have keeps its value)
            ci.isConcat = True
        if not _isfield(ci, "totalJunkedFrames"):
            ci.totalJunkedFrames = _view_get(v, "totalJunkedFrames", scan_num)
    fp.concatInfo = ci

    # the stimulus (S's getStim when not passed in; a StimOperator: its stim cell, and its
    # matrices for the products)
    if isinstance(fp.get("stim"), M.StimOperator):
        ctx.given_op = fp.stim
        fp.stim = ctx.given_op.stim
    if not _isfield(fp, "stim") or _empty(fp.stim):
        from .stimulus import get_stim
        fp.stim = get_stim(v, scan_num, fp, matlab=ctx.matlab, pixel_centres=ctx.pixel_centres)
    if _empty(fp.stim):
        return None
    fp.stim = _cell_list(fp.stim)
    if _true(fp.get("justGetStimImage")):
        return fp.stim

    # the time series
    if not _empty(x):
        if _empty(t_series):
            from ...io.tseries import load_tseries
            group = _view_get(v, "curGroup")
            t_series = np.ravel(load_tseries(v, scan_num, z, None, x, y, group=group))
        t_series = np.asarray(t_series, dtype=float).ravel()
        if not _isfield(ci, "hipassfilter"):
            t_series = percent_tseries_linear(t_series, warn=ctx.warn)
        if np.any(np.isnan(t_series)):
            if _true(fp.verbose):
                group_name = _view_get(v, "groupName") if v is not None else ""
                ctx.disp("(pRFFit) Nan found in tSeries for voxel [%s %s %s] in scan %s:%s. "
                         "Abandoning fit" % (sprintf_i(x), sprintf_i(y), sprintf_i(z),
                                             group_name, sprintf_i(scan_num)))
            return None
    else:
        t_series = np.zeros(0)

    # junk frames not junked yet
    junk = fp.get("junkFrames")
    if not _empty(junk) and not (np.size(junk) == 1 and _scalar(junk) == 0):
        nj = int(_scalar(junk))
        ctx.disp("(pRFFit) Dropping %s junk frames" % sprintf_i(junk))
        t_series = t_series[nj:]
        if not _isfield(ci, "totalJunkedFramesIncludesJunked"):
            ci.totalJunkedFrames = np.asarray(ci.totalJunkedFrames, dtype=float) + _scalar(junk)
            ci.totalJunkedFramesIncludesJunked = 1.0

    # (fitParams.nVols = viewGet(v,'nFrames',scanNum): never used; not read)
    # the model: the one asked for, the one the parameters given name (paramsInfo; for
    # getModelResponse without it, the count of the params: an old analysis without
    # d.paramsInfo), else the rfType's dispatch (module docstring, 'Which model')
    given_params = _isfield(fp, "initParams")
    if ctx.model_name is None and not given_params and _true(fp.get("getModelResponse")) \
            and not _empty(fp.get("params")):
        ctx.model_name = M.model_from_params(_rf_type(fp), None, _row(fp.params).size) \
            if len(M.model_candidates(_rf_type(fp))) > 1 else None
    set_fit_params(fp, matlab=ctx.matlab, disp=ctx.disp, allow_dialog=ctx.has_view,
                   model=ctx.model_name)
    if not given_params and ctx.model_name is None and not _true(fp.getModelResponse):
        _warn_dog_css(fp, ctx)
    model_name = _model_name(fp, ctx)
    if ctx.library and M.model_by_name(model_name).hrf_fitted:
        raise ValueError(LIBRARY_REFUSAL % fp.rfType)
    # the fit's model in double for 'levenberg-marquardt' (MATLAB: single, from the single
    # stimulus image -- its finite-difference Jacobian is then rounding noise; module docstring);
    # a driver's workers are told (``double``), as the GUI process' MATLAB_LM_SINGLE is not theirs
    ctx.double = fit_in_double(fp, matlab=ctx.matlab) if ctx.double_given is None \
        else ctx.double_given

    # just the model response for already calculated params
    if _true(fp.getModelResponse):
        if ctx.library and ctx.hrf_index is None:
            raise ValueError("(pRFFit) getModelResponse with hrfType 'GLMsingle library' needs "
                             "hrfIndex: the voxel's library HRF, 1 to %i (an analysis' "
                             "d.hrfIndex)" % HL.LIBRARY_SIZE)
        fit = MatStruct()
        _res, model_response, rf, _r = get_model_residual(fp.params, t_series, fp, ctx=ctx)
        fit.modelResponse = model_response.reshape(-1, 1)
        fit.rfModel = rf
        fit.p = get_fit_params(fp.params, fp, model=model_name)
        if ctx.library:
            # (the voxel's kernel -- the fit's response function -- at the frame period, as
            # getCanonicalHRF's here: _Ctx.library_hrf_shown)
            fit.canonical = ctx.library_hrf_shown(fp, ctx.hrf_index)
        else:
            fit.canonical = get_canonical_hrf(fit.p.canonical, _scalar(fp.framePeriod))
        fit.tSeries = t_series.reshape(-1, 1)
        if ctx.library:
            fit.hrfIndex = float(ctx.hrf_index)
        return fit

    fit = MatStruct()
    fit.stim = fp.stim
    fit.stimX = fp.stimX
    fit.stimY = fp.stimY
    fit.stimT = fp.stimT
    fit.concatInfo = fp.concatInfo
    fit.nParams = fp.nParams
    info = MatStruct()
    for name in ("minParams", "maxParams", "initParams", "paramNames", "paramDescriptions"):
        info[name] = fp[name]
    fit.paramsInfo = info

    # scan lengths against stimulus lengths (MATLAB compares the run's frames with the stimulus'
    # -- which always differ for a run with junk frames, whose volumes the stimulus covers --;
    # the port with the stimulus' frames less the junk frames the model drops: the warning says
    # when the model will be resampled, i.e. when stimulus and run do not pair; matlab=True:
    # MATLAB's comparison)
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    check_model = M.model_by_name(model_name)
    for i in range(int(_scalar(ci.n))):
        s_length = rt[i, 1] - rt[i, 0] + 1
        n_stim = int(np.shape(fp.stim[i]["im"])[2]) if np.ndim(fp.stim[i]["im"]) >= 3 else 1
        drop = 0
        if not ctx.matlab:
            try:
                drop = int(check_model.junk(fp, i + 1) or 0)
            except (IndexError, ValueError, TypeError):
                drop = 0                        # (a concatInfo the model cannot read: it stops)
        if s_length != n_stim - drop:
            ctx.warn("(pRFFit) Data length of %s for scan %s (concatNum:%i) does not match "
                     "stimfile length %i" % (sprintf_i(rt[i, 1]), sprintf_i(scan_num), i + 1, n_stim)
                     + (" less its %i junk frames" % drop if drop else ""))

    # the prefit
    if _isfield(fp, "prefit") and not _empty(fp.prefit):
        pre = fp.prefit.copy(deep=False)
        fp.prefit = pre
        key = None
        reused = False
        if ctx.interrogator and not _isfield(pre, "modelResponse"):
            key = _interrogator_prefit_key(v, scan_num, fp, model_name, _literal(ctx, model_name))
            kept = _state_get("prefit")
            if kept is not None and _scalar(kept[1].quickPrefit) == _scalar(fp.quickPrefit) and (
                    kept[0] == key or (MATLAB_INTERROGATOR_PREFIT
                                       and _key_model(kept[0]) == _key_model(key))):
                # (MATLAB's reuse -- whenever quickPrefit matches -- never meets another model:
                # MATLAB has one per rfType; the model stays part of the key under the switch)
                pre = kept[1]
                fp.prefit = pre
                reused = True
        if _isfield(pre, "modelResponse"):
            _check_prefit_kind(pre, ctx)
        if not _isfield(pre, "modelResponse"):
            if _isfield(fp, "verbose") and not _empty(fp.verbose) and _scalar(fp.verbose) == 1:
                if ctx.library:
                    ctx.disp("(pRFFit) Computing %i prefit model responses with each of %i "
                             "GLMsingle library HRFs using %i processors"
                             % (int(_scalar(pre.n)), _library_prefit_size(ctx), 1))
                else:
                    ctx.disp("(pRFFit) Computing %i prefit model responses using %i processors"
                             % (int(_scalar(pre.n)), 1))
            pre.x = np.asarray(pre.x, dtype=float) * fp.stimWidth
            pre.y = np.asarray(pre.y, dtype=float) * fp.stimHeight
            pre.rfHalfWidth = np.asarray(pre.rfHalfWidth, dtype=float) * max(fp.stimWidth,
                                                                             fp.stimHeight)
            if ctx.library:
                # the joint prefit (every HRF; a forced HRF's alone outside the interrogator,
                # whose kept prefit serves its next clicks)
                ks = None if _library_prefit_size(ctx) == HL.LIBRARY_SIZE else [ctx.hrf_forced]
                pre.modelResponse = prefit_model_responses(fp, ctx, progress=ctx.progress,
                                                           hrf_indices=ks)
                pre.hrfIndices = np.arange(1.0, HL.LIBRARY_SIZE + 1).reshape(1, -1) \
                    if ks is None else np.array([[float(ctx.hrf_forced)]])
            else:
                pre.modelResponse = prefit_model_responses(fp, ctx, progress=ctx.progress)
        elif ctx.library and ctx.hrf_forced is not None \
                and ctx.hrf_forced not in _prefit_hrfs(pre):
            # (a library prefit given without the forced HRF: its responses made for this call)
            pre = pre.copy(deep=False)
            fp.prefit = pre
            pre.modelResponse = prefit_model_responses(fp, ctx, progress=ctx.progress,
                                                       hrf_indices=[ctx.hrf_forced])
            pre.hrfIndices = np.array([[float(ctx.hrf_forced)]])
        if ctx.interrogator and not reused:
            _state_put("prefit", (key if key is not None else
                                  _interrogator_prefit_key(v, scan_num, fp, model_name,
                                                           _literal(ctx, model_name)), pre))
        fit.prefit = pre
        if _true(fp.returnPrefit):
            return fit
        if ctx.library:
            # the best (grid point, HRF) pair (only the forced HRF's grid with hrfIndex)
            maxr, best, ctx.hrf_index, _r = best_prefit_pair(
                pre.modelResponse, t_series, _prefit_hrfs(pre), only=ctx.hrf_forced)
        else:
            maxr, best, _r = best_prefit(pre.modelResponse, t_series)
        init = _row(fp.initParams).copy()
        init[0] = _row(pre.x)[best - 1]
        init[1] = _row(pre.y)[best - 1]
        init[2] = _row(pre.rfHalfWidth)[best - 1]
        fp.initParams = init.reshape(1, -1)
        if _true(fp.prefitOnly):
            # (pRF_elliptical: the circular prefit's point -- sigmaRatio 1, theta 0 --; the shape
            # grid belongs to the nonlinear fit)
            fit = get_fit_params(fp.initParams, fp, model=model_name)
            fit.modelResponse = pre.modelResponse
            fit.tSeries = t_series.reshape(-1, 1)
            fit.rfType = fp.rfType
            fit.params = fp.initParams
            if ctx.matlab:
                # MATLAB's: the prefit's inner product, whose series is divided by the norm of
                # the series before its mean is taken out -- on a concatenation (values around
                # 1) the correlation times about the percent signal change (module docstring)
                fit.r2 = maxr ** 2
                fit.r = maxr
            else:
                # what the nonlinear fit reports, at the prefit's point (module docstring)
                fit.r2, fit.r = _prefit_only_r2(fp, t_series, ctx)
            fit.bestFitVoxel = float(best)
            fit.polarAngle, fit.eccentricity = M.cart2pol(fit.x, fit.y)
            if ctx.library:
                fit.canonicalModel = ctx.library_hrf_shown(fp, ctx.hrf_index)
                fit.hrfIndex = float(ctx.hrf_index)
            else:
                fit.canonicalModel = get_canonical_hrf(fit.canonical, _scalar(fp.framePeriod))
            if _true(fp.verbose):
                ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                         "rfHalfWidth=%6.1f" % (fp.dispstr, _num(x), _num(y), _num(z), fit.r2,
                                                M.r2d(fit.polarAngle), fit.eccentricity, fit.std)
                         + _hrf_suffix(ctx))
            return fit

    # the nonlinear fit
    algorithm = str(fp.algorithm).lower()
    init = np.asarray(fp.initParams, dtype=float).reshape(1, -1)
    model = M.model_by_name(model_name)

    def objective(prm, ts, fparams):
        return get_model_residual(prm, ts, fparams, ctx=ctx)[0]

    if algorithm == "levenberg-marquardt":
        series = t_series
    elif algorithm in ("nelder-mead", "nelder-mead-bnd"):
        series = _nelder_mead_tseries(t_series)
    else:
        ctx.disp("(pRFFit) Unknown optimization algorithm: %s" % fp.algorithm)
        return fit
    fit_info = {}
    if ctx.library:
        # (each library HRF's objective: getModelResidual's with it, or the lean one)
        objectives = _LibraryObjectives(fp, ctx, algorithm, series)
        if ctx.hrf_index is None:
            # (no prefit chose one -- pRFFit always has a prefit grid --: the HRF whose
            # objective is lowest at the start)
            values = _hrf_values(objectives, init, series, fp, algorithm)
            ctx.hrf_index = _recheck_choice(values, 1)
        fun, lean_obj = objectives.get(ctx.hrf_index)
        fit_info["hrfIndexPrefit"] = ctx.hrf_index
    else:
        lean_obj = _lean_objective(objective, fp, ctx, algorithm, series)
        fun = lean_obj or objective
    bounded = algorithm in ALGORITHMS_WITH_CONSTRAINTS
    # the shape grid (pRF_elliptical; None for the model files: the prefit's point): the start
    # candidate with the best value of the optimizer's own objective -- for an algorithm with
    # constraints none on or just above a lower bound of rfWidth or sigmaRatio (models.py)
    cands = model.start_candidates(init.ravel(), _row(fp.minParams) if bounded else None)
    if cands is not None:
        init, which, values = _best_start(fun, cands, init, series, fp, algorithm)
        if lean_obj is not None:
            lean_obj.restart()                  # (its counts: the optimizer's evaluations)
        fit_info["startCandidate"] = which
        fit_info["startCandidateValues"] = values
    elif bounded and _true(fp.get("nestedGaussian")):
        # (the nested start's Gaussian -- nested_fit_type_params --, fitted within the model's
        # constraints on x, y and the width: pRF_elliptical's floor of one stimulus pixel. Its
        # start raised off a positive floor as pRF_elliptical's start candidates are, so that
        # lsqnonlin does not replace a prefit width below the floor by the box's centre, nor
        # fminsearchbnd start where its transformation is flat; a floor of 0 -- every other
        # model's default -- changes nothing)
        init = _start_off_floor(init, fp)
    params, info = _optimize(algorithm, fun, init, fp, series, ctx)
    fit_info.update(info)
    fit_info["lean"] = _lean_counts(lean_obj)

    # (everything reported is getModelResidual's at the optimizer's parameters -- in the model's
    # canonical form: pRF_elliptical's sigmaRatio >= 1 and theta in [-pi/2, pi/2), the same
    # ellipse; the model files' parameters as they are -- unless the canonical form of an
    # algorithm with constraints lies outside them where the optimizer's end does not:
    # pRF_elliptical's theta wrapped out of a range the user set; then the end as it is)
    params = _canonical_end(model, params, fp, bounded)
    if ctx.library:
        # the 20 HRFs again at the fitted parameters; a better one: one refit with it (with a
        # nested start this is the usual start's end; _nested_fit re-checks its own end too,
        # before the two are compared)
        params = _library_recheck(objectives, model, params, series, fp, algorithm, ctx,
                                  fit_info, bounded)
    nested_won = None
    if ctx.nested is not None:
        # the port's own nested start: the model also fitted from its nested point at the
        # Gaussian's parameters (with the Gaussian's HRF), the better end kept (ties: the usual)
        params, nested_won = _nested_fit(ctx.nested, model, params, fun,
                                         objectives if ctx.library else None, series, fp,
                                         algorithm, ctx, fit_info, bounded)
    fit = get_fit_params(params, fp, model=model_name)
    fit.rfType = fp.rfType
    fit.params = params
    if ctx.library:
        fit.hrfIndex = float(ctx.hrf_index)
        fit.canonicalModel = ctx.library_hrf_shown(fp, ctx.hrf_index)
    else:
        fit.canonicalModel = get_canonical_hrf(fit.canonical, _scalar(fp.framePeriod))
    if ctx.nested is not None:
        fit.nestedStartWon = float("nan") if nested_won is None else float(nested_won)
    residual, model_response, _rf, r = get_model_residual(params, t_series, fp, ctx=ctx)
    fit.r = np.asarray(r, dtype=float).reshape(1, -1)
    fit.r2 = _fit_r2(residual, model_response, t_series, algorithm)
    if not ctx.matlab and _constant_scaled(model_response, fp):
        fit.r2 = 0.0                            # (0/0 up to rounding: _constant_scaled)
    fit.polarAngle, fit.eccentricity = M.cart2pol(fit.x, fit.y)
    if ctx.optim_info is not None:
        ctx.optim_info.update(fit_info)

    if _true(fp.verbose):
        # (with the GLMsingle library the line ends with the fit's hrfIndex; with a nested start
        # with which start's end was kept)
        suffix = _hrf_suffix(ctx) + _nested_suffix(nested_won, fit_info)
        if fp.rfType == "gaussian-css":
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "rfHalfWidth=%6.1f exp=%f" % (fp.dispstr, _num(x), _num(y), _num(z), fit.r2,
                                                   M.r2d(fit.polarAngle), fit.eccentricity,
                                                   fit.std, fit.css) + suffix)
        elif fp.rfType in ("divNorm", "divNorm-neural"):
            # (the port's own 'divNorm-neural': divNorm's parameters, divNorm's line)
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "stdCenter=%6.1f stdSurround=%6.1f gainCenter=%6.1f gainSurround=%6.1f "
                     "actC=%6.1f divC=%6.1f" % (
                         fp.dispstr, _num(x), _num(y), _num(z), fit.r2, M.r2d(fit.polarAngle),
                         fit.eccentricity, fit.std, fit.stdSurround, fit.gainCenter,
                         fit.gainSurround, fit.actConst, fit.divConst) + suffix)
        elif fp.rfType == "gaussian-elliptical":
            # (rfHalfWidth the overlay's: the equal-area SD; theta in degrees, NaN for a circle)
            ov = model.overlay_values(params, fit.polarAngle)
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "rfHalfWidth=%6.1f sigmaRatio=%5.2f theta=%6.1f" % (
                         fp.dispstr, _num(x), _num(y), _num(z), fit.r2, M.r2d(fit.polarAngle),
                         fit.eccentricity, ov["rfHalfWidth"], ov["sigmaRatio"], ov["theta"])
                     + suffix)
        else:
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "rfHalfWidth=%6.1f" % (fp.dispstr, _num(x), _num(y), _num(z), fit.r2,
                                            M.r2d(fit.polarAngle), fit.eccentricity, fit.std)
                     + suffix)
    return fit


def _optimize(algorithm, fun, init, fp, series, ctx):
    """One run of the fit's optimizer from ``init``: (params, {'resnorm' or 'fval', 'exitflag',
    'output'})."""
    if algorithm == "levenberg-marquardt":
        params, resnorm, _res, exitflag, output, _lam, _jac = lsqnonlin(
            fun, init, fp.minParams, fp.maxParams, fp.optimParams, series, fp, disp=ctx.disp,
            matlab=True if ctx.matlab else None)
        return params, {"resnorm": resnorm, "exitflag": exitflag, "output": output}
    if algorithm == "nelder-mead":
        params, fval, exitflag, output = fminsearch(fun, init, fp.optimParams, series, fp,
                                                    disp=ctx.disp)
        return params, {"fval": fval, "exitflag": exitflag, "output": output}
    params, fval, exitflag, output = fminsearchbnd(fun, init, fp.minParams, fp.maxParams,
                                                   fp.optimParams, series, fp, disp=ctx.disp)
    return params, {"fval": fval, "exitflag": exitflag, "output": output}


def _lean_counts(lean_obj):
    """optim_info's 'lean' of an objective (None without the lean one)."""
    return None if lean_obj is None else {"evaluations": lean_obj.n_lean,
                                          "fallbacks": lean_obj.n_fallback,
                                          "gaveUpAfter": lean_obj.gave_up}


def _canonical_end(model, params, fp, bounded):
    """An optimizer's end in the model's canonical form (models.Model.canonical_params) -- the
    end as it is where that form leaves the constraints of an algorithm with constraints while
    the end does not."""
    raw = np.asarray(params, dtype=float).reshape(1, -1)
    out = model.canonical_params(raw)
    if bounded and out is not raw and _outside(out, fp) and not _outside(raw, fp):
        out = raw
    return out


# ----------------------------------------------------------------------------------------------
# hrfType 'GLMsingle library' (hrflibrary.py): each HRF's objective, the re-check
# ----------------------------------------------------------------------------------------------
_NO_KEY = object()


class _LibraryObjectives:
    """The nonlinear fit's objective with each of the GLMsingle library's HRFs: getModelResidual's
    with that HRF, or its lean form (lean.py, as :func:`_lean_objective`: the fit's fingerprint
    made once, each HRF's constants in their own entry of the operator's cache). ``get(k)`` ->
    (the objective, the lean objective or None), made at the first use and kept for the call."""

    def __init__(self, fp, ctx, algorithm, series):
        self.fp = fp
        self.ctx = ctx
        self.algorithm = algorithm
        self.series = series
        self._made = {}
        self._base = _NO_KEY                    # (the fit's fingerprint, made once)
        self._shared = None                     # (operator, model, the stimulus' time step)

    def get(self, k):
        k = int(k)
        made = self._made.get(k)
        if made is None:
            ctx = self.ctx

            def objective(prm, ts, fparams, _k=k):
                return get_model_residual(prm, ts, fparams, ctx=ctx, hrf_index=_k)[0]

            lean_obj = self._lean(objective, k)
            made = self._made[k] = (lean_obj or objective, lean_obj)
        return made

    def _lean(self, objective, k):
        ctx, fp = self.ctx, self.fp
        if not ctx.lean or (_true(fp.get("dispFit")) and ctx.has_view):
            return None
        from . import lean
        if self._base is _NO_KEY:
            self._shared = (ctx.stim_operator(fp), M.model_by_name(_model_name(fp, ctx)),
                            M.median(np.diff(_row(fp.stimT))))
            try:
                self._base = lean.fingerprint(fp, self._shared[0], self._shared[1],
                                              self.algorithm, matlab=ctx.matlab,
                                              literal_power=ctx.literal_power)
            except Exception:  # noqa: BLE001 -- getModelResidual then, as lean.objective's
                self._base = None
        if self._base is None:
            return None
        op, model, sample_rate = self._shared
        h = ctx.library_hrf(sample_rate, k)
        try:
            hkey = (HL.LIBRARY, HL.TSV_SHA256, k, lean._key(np.asarray(h.hrf)))
        except Exception:  # noqa: BLE001
            return None
        return lean.objective(fp, op, model, self.algorithm, self.series, objective,
                              matlab=ctx.matlab, literal_power=ctx.literal_power,
                              hrf=(hkey, h), base_key=self._base)


def _objective_value(fun, P, series, fp, algorithm) -> float:
    """The optimizer's own objective at ``P`` (as :func:`_best_start` compares it): nelder-mead's
    -corr, levenberg-marquardt's sum of squares of the residual vector."""
    v = fun(np.asarray(P, dtype=float).reshape(1, -1), series, fp)
    if algorithm == "levenberg-marquardt":
        res = np.asarray(v, dtype=float).ravel()
        v = res @ res
    return float(v)


def _hrf_values(objectives, P, series, fp, algorithm) -> np.ndarray:
    """The optimizer's objective at ``P`` with each of the library's 20 HRFs (index k-1: HRF
    k): each HRF's objective's value -- the lean ones computed together, their stimulus
    products shared (lean.evaluate_hrfs: the values their own calls give), getModelResidual's
    with that HRF where an objective has no lean value (as its own call would take it). Nothing
    is drawn: with dispFit (the interrogator, where the objectives are getModelResidual's) the
    figure stays the fit's, not each HRF's in turn."""
    P = np.asarray(P, dtype=float).reshape(1, -1)
    ctx = objectives.ctx
    drawing, ctx.draw = ctx.draw, False
    try:
        made = [objectives.get(k) for k in range(1, HL.LIBRARY_SIZE + 1)]
        vals = [None] * len(made)
        lean_objs = [(j, m[1]) for j, m in enumerate(made)
                     if m[1] is not None and m[1].gave_up is None]
        if lean_objs:
            from . import lean
            got = lean.evaluate_hrfs([o for _j, o in lean_objs], P)
            for (j, _o), val in zip(lean_objs, got):
                vals[j] = val
        out = np.empty(len(made))
        for j, (fun, lean_obj) in enumerate(made):
            val = vals[j]
            if val is None:
                val = (lean_obj.fallback if lean_obj is not None else fun)(P, series, fp)
            if algorithm == "levenberg-marquardt":
                res = np.asarray(val, dtype=float).ravel()
                val = res @ res
            out[j] = float(val)
        return out
    finally:
        ctx.draw = drawing


def _recheck_choice(values, k) -> int:
    """The HRF (1-based) with the lowest of ``values`` (index k-1: HRF k) -- the current HRF
    ``k`` wherever it ties with the lowest (or every value is NaN); among others the first of
    equal values; NaN never chosen."""
    ok = ~np.isnan(values)
    if not np.any(ok):
        return int(k)
    best = float(np.min(values[ok]))
    cur = values[int(k) - 1]
    if cur == cur and cur <= best:
        return int(k)
    return int(np.flatnonzero(ok & (values == best))[0]) + 1


def _library_recheck(objectives, model, params, series, fp, algorithm, ctx, fit_info, bounded):
    """After the nonlinear fit with the GLMsingle library: the optimizer's own objective at the
    fitted parameters ``params`` with each of the 20 HRFs; where another HRF is better than the
    fit's (:func:`_recheck_choice`), the fit is redone once from ``params`` with that HRF (its end
    in the canonical form too) and the end with the better objective kept (the first on a tie or
    a NaN). Not for a forced HRF (hrfIndex given). Sets ctx.hrf_index to the HRF kept, fills
    ``fit_info`` and returns the parameters kept."""
    k = ctx.hrf_index
    fit_info.update({"hrfForced": ctx.hrf_forced is not None, "hrfRecheckValues": None,
                     "hrfRefit": False, "refit": None, "hrfRefitKept": False})
    if ctx.hrf_forced is None:
        values = _hrf_values(objectives, params, series, fp, algorithm)
        fit_info["hrfRecheckValues"] = values
        k2 = _recheck_choice(values, k)
        if k2 != k:
            fun2, lean2 = objectives.get(k2)
            if lean2 is not None:
                lean2.restart()                 # (its counts: the refit's evaluations)
            p2, info2 = _optimize(algorithm, fun2, params, fp, series, ctx)
            info2["lean"] = _lean_counts(lean2)
            p2 = _canonical_end(model, p2, fp, bounded)
            f2 = _objective_value(fun2, p2, series, fp, algorithm)
            f1 = values[k - 1]
            fit_info["hrfRefit"] = True
            fit_info["refit"] = info2
            if f2 < f1 or (f1 != f1 and f2 == f2):
                params, k = p2, k2
                fit_info["hrfRefitKept"] = True
    ctx.hrf_index = k
    fit_info["hrfIndex"] = k
    return params


# ----------------------------------------------------------------------------------------------
# the port's own nested start (the option nestedStart: driver.py, crossval.py)
# ----------------------------------------------------------------------------------------------
def nested_parts(nested):
    """The Gaussian's fit given as pRFFit's ``nested``: (params (1-D), hrfIndex (1-based int)
    or None, r2 or None). ``nested``: a pRFFit struct or dict with ``params`` (and ``hrfIndex``,
    ``r2``), or the parameter vector itself."""
    if isinstance(nested, (MatStruct, dict)):
        prm = nested.get("params")
        k = HL.check_hrf_index(nested.get("hrfIndex"))
        r2 = nested.get("r2")
        r2 = None if r2 is None or _empty(r2) else _scalar(r2)
    else:
        prm, k, r2 = nested, None, None
    prm = np.zeros(0) if prm is None else np.asarray(prm, dtype=float).ravel()
    return prm, k, r2


def _residual_value(P, series, fp, algorithm, ctx, hrf_index=None) -> float:
    """The optimizer's own objective at ``P`` as getModelResidual computes it (what pRFFit
    reports: nelder-mead's -corr on its scaled series, levenberg-marquardt's sum of squares of
    the residual vector), with the library HRF ``hrf_index`` (None: the canonical HRF). Nothing
    is drawn."""
    drawing, ctx.draw = ctx.draw, False
    try:
        v = get_model_residual(np.asarray(P, dtype=float).ravel(), series, fp, ctx=ctx,
                               hrf_index=hrf_index)[0]
    finally:
        ctx.draw = drawing
    if algorithm == "levenberg-marquardt":
        res = np.asarray(v, dtype=float).ravel()
        v = res @ res
    return float(v)


def _nested_fit(nested, model, params, fun, objectives, series, fp, algorithm, ctx, fit_info,
                bounded):
    """The nested start (module docstring, 'The nested start'): after the usual start's fit
    ``params`` (in the canonical form; with the GLMsingle library already re-checked against the
    20 HRFs, ctx.hrf_index its final HRF), the model's nested point at the Gaussian's parameters
    (models.nested_point: None -- the model does not contain the Gaussian in this fit -- leaves
    the usual fit alone), for an algorithm with constraints moved into them by the least amount
    (clipped onto a bound it lies beyond; recorded where that changes its time course: it is then
    no longer exactly the Gaussian's), the fit run from it -- for a model with start candidates
    (pRF_elliptical's shape grid) from the best of the point itself and the candidates made around
    it, as the usual start's --, with the Gaussian's HRF fixed under hrfType 'GLMsingle library'
    (a forced hrfIndex: that one), its end in the canonical form and -- with the library -- re-
    checked against the 20 HRFs as the usual end was (:func:`_library_recheck`, at most one
    refit); then the two ends compared by the optimizer's own objective as getModelResidual
    computes it, each with its own final HRF, the lower kept -- the usual end on a tie or where
    the nested one is NaN, the nested where only the usual is NaN. An error in the nested fit or
    its re-check keeps the usual end. Sets ctx.hrf_index to the kept end's HRF, fills
    ``fit_info`` and returns (params kept, 1 / 0 / None: the nested end kept / the usual / no
    nested point)."""
    g_params, g_hrf, g_r2 = nested_parts(nested)
    fit_info.update({"nestedStart": None, "nestedStartWon": None, "nestedStartClipped": False,
                     "nestedHrfIndex": None, "nestedValues": None, "nested": None,
                     "gaussianR2": g_r2})
    start = M.nested_point(model, fp, g_params, _row(fp.initParams), matlab=ctx.matlab)
    if start is None:
        return params, None
    k_usual = ctx.hrf_index
    if ctx.library:
        k_nested = ctx.hrf_forced if ctx.hrf_forced is not None else g_hrf
        if k_nested is None:
            raise ValueError("(pRFFit) the nested start with hrfType 'GLMsingle library' needs the "
                             "Gaussian fit's hrfIndex (1-%i)" % HL.LIBRARY_SIZE)
        fun_n, lean_n = objectives.get(k_nested)
        fit_info["nestedHrfIndex"] = int(k_nested)
    else:
        k_nested = None
        fun_n = fun
        lean_n = fun if getattr(fun, "restart", None) is not None else None
    if bounded:
        lo, hi = _row(fp.minParams), _row(fp.maxParams)
        moved = np.minimum(np.maximum(start, lo), hi)
        if np.any(moved != start):
            # (only a move that changes the time course takes the point off the Gaussian: not
            # pRF_elliptical's theta at sigmaRatio 1, a surround ratio at surround gain 0, nor a
            # gain or constant that only scales it)
            fit_info["nestedStartClipped"] = not _same_time_course(start, moved, fp, ctx,
                                                                   k_nested)
            start = moved
    info_n = {}
    init_n = start.reshape(1, -1)
    cands = model.start_candidates(start, _row(fp.minParams) if bounded else None)
    if cands is not None:
        # (the point itself first: on a tie it is taken, and the start is never worse than it)
        rows = np.vstack([start.reshape(1, -1), np.asarray(cands, dtype=float)])
        init_n, which, values = _best_start(fun_n, rows, init_n, series, fp, algorithm)
        info_n["startCandidate"] = which
        info_n["startCandidateValues"] = values
    fit_info["nestedStart"] = init_n.ravel().copy()
    if lean_n is not None:
        lean_n.restart()                        # (its counts: the nested fit's evaluations)
    ctx.hrf_index = k_nested if ctx.library else k_usual
    try:
        p_n, opt = _optimize(algorithm, fun_n, init_n, fp, series, ctx)
        info_n.update(opt)
        info_n["lean"] = _lean_counts(lean_n)
        p_n = _canonical_end(model, p_n, fp, bounded)
        if ctx.library:
            # (the nested end's own re-check, before the two ends are compared: compared first,
            # the kept end could finish below what the other would reach after its re-check)
            p_n = _library_recheck(objectives, model, p_n, series, fp, algorithm, ctx, info_n,
                                   bounded)
        k_n = ctx.hrf_index if ctx.library else None
    except Exception as e:  # noqa: BLE001 -- the nested start never costs the usual fit
        info_n["error"] = "%s: %s" % (type(e).__name__, e)
        fit_info["nested"] = info_n
        fit_info["nestedStartWon"] = False
        return params, 0
    finally:
        ctx.hrf_index = k_usual
    fit_info["nested"] = info_n
    f_u = _residual_value(params, series, fp, algorithm, ctx, k_usual if ctx.library else None)
    f_n = _residual_value(p_n, series, fp, algorithm, ctx, k_n)
    fit_info["nestedValues"] = (f_u, f_n)
    won = 1 if (f_n < f_u or (f_u != f_u and f_n == f_n)) else 0
    fit_info["nestedStartWon"] = bool(won)
    if won:
        params = p_n
        if ctx.library:
            ctx.hrf_index = k_n
            fit_info["hrfIndex"] = k_n
    return params, won


def _same_time_course(P1, P2, fp, ctx, hrf_index=None) -> bool:
    """Whether the model's time courses at ``P1`` and ``P2`` (getModelResidual's justGetModel,
    with the library HRF ``hrf_index``) are the same up to a positive scale and an offset: each
    centred and divided by its norm, within 1e-9 of each other. Not where either holds a NaN or
    an Inf, nor where one is constant and the other not. Nothing is drawn."""
    drawing, ctx.draw = ctx.draw, False
    try:
        a = get_model_residual(P1, None, fp, True, ctx=ctx, hrf_index=hrf_index)[1]
        b = get_model_residual(P2, None, fp, True, ctx=ctx, hrf_index=hrf_index)[1]
    finally:
        ctx.draw = drawing
    a, b = _row(a), _row(b)
    if a.size != b.size or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False
    a, b = a - np.mean(a), b - np.mean(b)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return na == nb
    return float(np.max(np.abs(a / na - b / nb))) <= 1e-9


def _start_off_floor(init, fp):
    """The start of the nested start's Gaussian fit (fitParams.nestedGaussian) for an algorithm
    with constraints: its width at least (1 + pRF_elliptical's START_MARGIN) times a positive
    minimum -- what pRF_elliptical's start candidates do (models.py) -- else as it is (a minimum of
    0, every model's default but pRF_elliptical's: unchanged). x and y as they are, as the
    candidates' (a start outside a range the user set for them: lsqnonlin's box centre)."""
    P = np.array(init, dtype=float).reshape(1, -1)
    lo = _row(fp.minParams)
    if lo.size > 2 and np.isfinite(lo[2]) and lo[2] > 0:
        margin = M.model_by_name("pRF_elliptical").START_MARGIN
        P[0, 2] = np.maximum(P[0, 2], lo[2] * (1 + margin))
    return P


def _nested_suffix(won, fit_info) -> str:
    """The verbose line's end with a nested start: which end was kept and the Gaussian's r2
    ('' without one, or without a nested point)."""
    if won is None:
        return ""
    r2 = fit_info.get("gaussianR2")
    return " nestedStartWon=%i" % int(won) + ("" if r2 is None else " (Gaussian r2=%0.2f)" % r2)


#: fitParams.nestedStart's values (pRFGUI's row nestedStart, the port's own): 'auto' (the
#: default, also for a missing or empty field) -- on for :data:`NESTED_AUTO_RF_TYPES` with an
#: algorithm that honours the constraints (:data:`ALGORITHMS_WITH_CONSTRAINTS`), off for every
#: other rfType, so that MATLAB's models are fitted as MATLAB fits them --, 'on', 'off'
NESTED_START_VALUES = ("auto", "on", "off")
#: the rfTypes whose fits 'auto' starts from the nested Gaussian too -- with levenberg-marquardt or
#: nelder-mead-bnd: plain nelder-mead ignores the bound its nested point sits on (surround gain 0,
#: the minimum), and from there its fits walked into negative surround gains, with poles kept --:
#: the port's own 'divNorm-neural' (notes/08: its fits ended below the Gaussian it contains in up
#: to 8 % of the simulation's folds)
NESTED_AUTO_RF_TYPES = ("divNorm-neural",)


def nested_start_setting(fitTypeParams) -> str:
    """fitTypeParams' (or fitParams') nestedStart: 'auto' -- also when the field is missing,
    None, '' or empty (MATLAB's analyses, old scripts) --, 'on' or 'off' (case and surrounding
    blanks ignored). ValueError for any other value, naming the three."""
    v = fitTypeParams.get("nestedStart") if hasattr(fitTypeParams, "get") else None
    if v is None or _empty(v):
        return "auto"
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.ravel()[0]
    s = str(v).strip().lower() if isinstance(v, str) else None
    if s not in NESTED_START_VALUES:
        raise ValueError("(pRFFit) nestedStart must be 'auto', 'on' or 'off', not %r" % (v,))
    return s


def nested_start_wanted(fitTypeParams) -> bool:
    """Whether a run with ``fitTypeParams`` fits from the nested start where its model contains
    the Gaussian: nestedStart 'on', or 'auto' with an rfType of :data:`NESTED_AUTO_RF_TYPES` and
    an algorithm that honours the constraints (:func:`fit_algorithm` one of
    :data:`ALGORITHMS_WITH_CONSTRAINTS`: not plain nelder-mead, :func:`nested_auto_declined`) --
    never for prefitOnly (no nonlinear fit)."""
    setting = nested_start_setting(fitTypeParams)
    if _true(fitTypeParams.get("prefitOnly")):
        return False
    if setting == "auto":
        return (_rf_type(fitTypeParams) in NESTED_AUTO_RF_TYPES
                and fit_algorithm(fitTypeParams) in ALGORITHMS_WITH_CONSTRAINTS)
    return setting == "on"


def fit_algorithm(fitTypeParams) -> str:
    """The algorithm of a nonlinear fit with ``fitTypeParams`` as pRFFit runs it: the field
    'algorithm' in lower case, 'nelder-mead-bnd' where it is missing or empty (setFitParams'
    default)."""
    v = fitTypeParams.get("algorithm") if hasattr(fitTypeParams, "get") else None
    if v is None or _empty(v):
        return "nelder-mead-bnd"
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.ravel()[0]
    return str(v).lower()


def nested_auto_declined(fitTypeParams) -> bool:
    """Whether nestedStart 'auto' leaves the nested start off for ``fitTypeParams`` only because
    of the algorithm: an rfType of :data:`NESTED_AUTO_RF_TYPES`, no prefitOnly, and an algorithm
    that ignores the constraints -- plain nelder-mead, which ignores the bound the nested point
    sits on (the driver says so: driver.NESTED_AUTO_OFF_NOTE)."""
    return (nested_start_setting(fitTypeParams) == "auto"
            and not _true(fitTypeParams.get("prefitOnly"))
            and _rf_type(fitTypeParams) in NESTED_AUTO_RF_TYPES
            and fit_algorithm(fitTypeParams) not in ALGORITHMS_WITH_CONSTRAINTS)


def voxel_concat_info(concat_info, junk_frames=None):
    """The concatInfo the voxels' pRFFit calls work with, from the one pRF.m's first call is
    given (driver.first_fit_concat_info) and the scan's junk frames: a copy marked isConcat true
    (pRFFit marks a concatInfo passed in so), its totalJunkedFrames plus the junk frames where
    pRFFit adds them (junk frames not junked yet, unless totalJunkedFramesIncludesJunked)."""
    ci = concat_info.copy(deep=False)
    junk = junk_frames
    if not _empty(junk) and not (np.size(junk) == 1 and _scalar(junk) == 0) \
            and not _isfield(ci, "totalJunkedFramesIncludesJunked"):
        ci.totalJunkedFrames = np.asarray(ci.get("totalJunkedFrames", 0.0), dtype=float) \
            + _scalar(junk)
        ci.totalJunkedFramesIncludesJunked = 1.0
    ci.isConcat = True
    return ci


def nested_start_applies(fitTypeParams, model, stim, concat_info, junk_frames=None, *,
                         matlab=False) -> bool:
    """Whether the voxels' fits of a scan start from the nested Gaussian too:
    :func:`nested_start_wanted` and the scan's model file ``model`` contains pRF_gaussian in the
    voxels' calls (models.nests_gaussian_in: a nested point, and the Gaussian's frames with this
    stimulus -- a stim cell or StimOperator -- and :func:`voxel_concat_info` of ``concat_info``
    and the scan's junk frames)."""
    if not nested_start_wanted(fitTypeParams):
        return False
    fp = MatStruct()
    fp.stim = stim.stim if isinstance(stim, M.StimOperator) else _cell_list(stim)
    fp.concatInfo = voxel_concat_info(concat_info, junk_frames)
    return M.nests_gaussian_in(str(model), fp, matlab)


def nested_fit_type_params(fitTypeParams, model=None):
    """The Gaussian's fitTypeParams for a nested start: a copy of the model's run's
    (algorithm, hrfType, quickPrefit, the HRF, filtering and stimulus settings) with rfType
    'gaussian', dispFit and verbose off (its lines would double every voxel's: the model's line
    names the Gaussian's r2), nestedStart 'off' and ``nestedGaussian`` 1 (pRFFit: for an
    algorithm with constraints the start raised off a positive width floor, as pRF_elliptical's
    start candidates are -- with pRF_elliptical's floor of one stimulus pixel; every other model's
    floor is 0: nothing changes). The HRF is the model's: fitParams' canonicalFunction and
    canonicalParams (a script's -- MATLAB's mlrRunPRF.m sets 'rmHrfTwoGammas' --), which
    pRF_gaussian uses but most models ignore, are dropped unless ``model`` uses them too
    (models.Model.uses_canonical_function: pRF_elliptical), so that the nested point's time
    course is the Gaussian's. ``model``: the model file the run fits (a name or models.Model;
    default the rfType's)."""
    if model is None:
        try:
            model = M.get_model(_rf_type(fitTypeParams))
        except Exception:  # noqa: BLE001  (an unknown rfType: the fit itself refuses it)
            model = None
    elif isinstance(model, str):
        model = M.model_by_name(model)
    keep_hrf = model is not None and bool(model.uses_canonical_function)
    out = MatStruct()
    for key, value in (fitTypeParams.items() if hasattr(fitTypeParams, "items") else []):
        if keep_hrf or key not in ("canonicalFunction", "canonicalParams"):
            out[key] = value
    out.rfType = "gaussian"
    out.dispFit = 0.0
    out.verbose = 0.0
    out.nestedStart = "off"
    out.nestedGaussian = 1.0
    return out


def nested_params_info(params_info):
    """The Gaussian's paramsInfo for a nested start: the model's constraints on its first three
    parameters -- x, y and the width, every model's first three -- with pRF_gaussian's names and
    descriptions, so that the Gaussian is fitted within the model's own constraints there (its
    point then lies inside them; with the default constraints pRF_gaussian's own, but for
    pRF_elliptical's floor of one stimulus pixel on the width) and no second constraint dialog
    is asked."""
    g = M.model_by_name(M.GAUSSIAN_MODEL)
    info = MatStruct()
    for name in ("minParams", "maxParams", "initParams"):
        info[name] = _row(params_info[name])[:3].reshape(1, -1)
    info.paramNames = list(g.param_names)
    info.paramDescriptions = list(g.descriptions)
    return info


def _check_prefit_kind(pre, ctx):
    """A prefit given (or kept) must have been computed with this fit's HRF option: n x T for
    'canonical', K x n x T for 'GLMsingle library'."""
    nd = np.ndim(pre.modelResponse)
    if ctx.library and nd != 3:
        raise ValueError("(pRFFit) the prefit given was computed with hrfType 'canonical'; this "
                         "fit's hrfType is 'GLMsingle library'")
    if not ctx.library and nd == 3:
        raise ValueError("(pRFFit) the prefit given was computed with hrfType 'GLMsingle "
                         "library'; this fit's hrfType is 'canonical'")


def _prefit_hrfs(pre) -> list:
    """The library HRFs (1-based) of a joint prefit's slabs: its hrfIndices, else 1..K."""
    h = pre.get("hrfIndices") if hasattr(pre, "get") else None
    if h is not None and np.size(h):
        return [int(k) for k in np.ravel(np.asarray(h, dtype=float))]
    return list(range(1, int(np.shape(pre.modelResponse)[0]) + 1))


def _library_prefit_size(ctx) -> int:
    """How many library HRFs a prefit computed by this call holds: all 20, but the forced HRF's
    alone for a call given hrfIndex (outside the interrogator, whose prefit is kept for its next
    clicks)."""
    return HL.LIBRARY_SIZE if (ctx.hrf_forced is None or ctx.interrogator) else 1


def _hrf_suffix(ctx) -> str:
    """The verbose line's end with the GLMsingle library: the fit's hrfIndex ('' otherwise)."""
    return " hrfIndex=%i" % ctx.hrf_index if ctx.library and ctx.hrf_index is not None else ""


def _best_start(fun, cands, init, series, fp, algorithm):
    """The start of the nonlinear fit among the model's start candidates (rows of ``cands``):
    each evaluated with the optimizer's own objective ``fun`` on its own series -- nelder-mead's
    -corr on the scaled series, levenberg-marquardt's residual vector, whose sum of squares
    (lsqnonlin's ``fvec'*fvec``) is compared --, the lowest value taken, the first of equal ones;
    NaN is never taken. A candidate outside the constraints of an algorithm that has them
    (levenberg-marquardt, nelder-mead-bnd: minParams / maxParams) is not evaluated -- NaN --: its
    optimizer would never start there (fminsearchbnd moves it onto the bound, lsqnonlin replaces
    an infeasible start by the box centre); pRF_elliptical's candidates are made above the lower
    bounds of rfWidth and sigmaRatio for such an algorithm (models.py), so that only a range the
    user set excludes any. Returns (start row, the candidate's index (0-based) or None when every
    value is NaN -- the prefit's start ``init`` kept --, the values)."""
    rows = np.asarray(cands, dtype=float)
    values = np.full(rows.shape[0], np.nan)
    lm = algorithm == "levenberg-marquardt"
    bounded = algorithm in ALGORITHMS_WITH_CONSTRAINTS
    lo, hi = _row(fp.minParams), _row(fp.maxParams)
    for k in range(rows.shape[0]):
        c = rows[k].reshape(1, -1)
        if bounded and (np.any(c.ravel() < lo) or np.any(c.ravel() > hi)):
            continue
        v = fun(c, series, fp)
        if lm:
            res = np.asarray(v, dtype=float).ravel()
            v = res @ res
        values[k] = float(v)
    ok = ~np.isnan(values)
    if not np.any(ok):
        return init, None, values
    k = int(np.flatnonzero(ok)[np.argmin(values[ok])])
    return rows[k].reshape(1, -1).copy(), k, values


def _outside(params, fp) -> bool:
    """Whether a parameter vector lies outside fitParams' constraints (below a minParams or above
    a maxParams value; NaN is outside neither)."""
    P = _row(params)
    return bool(np.any(P < _row(fp.minParams)) or np.any(P > _row(fp.maxParams)))


def _num(x) -> float:
    """A coordinate for '%2.f' (MATLAB prints nothing for an empty one; NaN here)."""
    if _empty(x):
        return float("nan")
    return _scalar(x)


def percent_tseries_linear(t_series, *, warn=None):
    """``percentTSeries(tSeries,'detrend','Linear','spatialNormalization','Divide by mean',
    'subtractMean','Yes','temporalNormalization','No')`` of one series, as pRFFit converts a
    single scan's voxel: divided by its mean (a warning for a negative mean), the linear trend
    taken out (``model\\ptSeries``, model = [1:n; 1]), the mean taken out, times 100. The same
    arithmetic as analysis/signalproc.percent_tseries, here so that a worker process imports
    nothing of mlr."""
    ts = np.asarray(t_series, dtype=float).ravel()
    n = ts.size
    dc = np.mean(ts)
    if dc < 0:
        (warn or _log.warning)("(percentTSeries) Dividing some time-series by a negative value "
                               "during spatial normalization. Is that really what you want ?")
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = ts / dc
    model = np.column_stack([np.arange(1, n + 1, dtype=float), np.ones(n)])
    if np.all(np.isfinite(pt)):
        wgts = np.linalg.lstsq(model, pt, rcond=None)[0]
        pt = pt - model @ wgts
    else:
        pt = np.full(n, np.nan)                    # (MATLAB's backslash of NaN data: NaN)
    pt = pt - np.mean(pt)
    return 100 * pt


def _nelder_mead_tseries(t_series):
    """``(tSeries-mean(tSeries))/var(tSeries.^2)`` -- what pRFFit passes to fminsearch /
    fminsearchbnd as the time series (MATLAB's var: normalised by n-1)."""
    ts = np.asarray(t_series, dtype=float).ravel()
    sq = ts ** 2
    n = sq.size
    var = np.sum(np.abs(sq - np.sum(sq) / n) ** 2) / (n - 1) if n > 1 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ts - np.mean(ts)) / var


def _lean_objective(objective, fp, ctx, algorithm, series):
    """The optimizers' objective the lean way (lean.py), or None: getModelResidual's
    ``objective`` then. Not with ``ctx.lean`` off, nor where every evaluation is drawn (dispFit
    with a view: the interrogator's live figure), nor for a fit lean.py has no path for (a
    resampled model, a filter of another length, ...)."""
    if not ctx.lean or (_true(fp.get("dispFit")) and ctx.has_view):
        return None
    from . import lean
    return lean.objective(fp, ctx.stim_operator(fp), M.model_by_name(_model_name(fp, ctx)),
                          algorithm, series, objective, matlab=ctx.matlab,
                          literal_power=ctx.literal_power)


def _literal(ctx, model_name):
    """Whether this call computes pRF_DoG_CSS's power as the file writes it (None for the other
    models, which have no such choice)."""
    if model_name != "pRF_DoG_CSS":
        return None
    literal = M.DOG_CSS_LITERAL_POWER if ctx.literal_power is None else ctx.literal_power
    return bool(ctx.matlab or literal)


def _key_model(key):
    """The model part of an interrogator prefit key: the model file, its power choice and the
    HRF option (hrfType)."""
    return key[2:5]


def _interrogator_prefit_key(v, scan_num, fp, model=None, literal=None):
    """What the interrogator's prefit was computed from (the port keeps it for these only): the
    group, scan, the model file (default: fp's) and -- pRF_DoG_CSS -- its power (``literal``),
    the HRF option (hrfType: 'canonical' or 'GLMsingle library', whose prefit is the joint one),
    the settings that shape the model responses."""
    group = None
    if v is not None:
        try:
            group = int(_scalar(_view_get(v, "curGroup")))
        except Exception:  # noqa: BLE001
            group = None
    names = ("rfType", "quickPrefit", "xFlipStimulus", "yFlipStimulus", "timeShiftStimulus",
             "applyFiltering", "timelag", "tau", "exponent", "diffOfGamma", "amplitudeRatio",
             "timelag2", "tau2", "exponent2", "canonicalFunction", "canonicalParams",
             "junkFrames")
    vals = tuple((n, _hashable(fp.get(n))) for n in names)
    return (group, _scalar(scan_num) if not _empty(scan_num) else None,
            model if model is not None else _model_name(fp), literal, HL.hrf_type(fp),
            _hashable(_row(fp.initParams)[3:])) + vals
