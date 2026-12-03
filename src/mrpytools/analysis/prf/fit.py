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
nor a view (``v`` may be None): S's driver runs these calls in worker processes. Everything such
a call needs comes in its arguments (all picklable: MatStruct, ndarray, lists); messages go to
``disp`` / ``warn`` (callables; default: ``mlr.disp`` / ``mlr.warn`` with a view, the logging
module without one). No module-level state is read or written on that path. MATLAB's global
gpRFFitStimImage (getStim's cache of the stimulus image) is S's (analysis/prf/stimulus.py);
MATLAB's global gpRFFitTypeParams (the interrogator's parameters, and the last prefit) is kept
only for the interrogator form, in a registered memo cache (cleared when the session closes),
the prefit keyed by what it was computed from (docs/differences.md). A call without a view
never asks anything and never draws: the constraint dialog it would need raises RuntimeError
(:func:`prepare_fit_constraints` asks on the GUI thread first, and its paramsInfo goes to every
later call), and dispFit draws nothing.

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
screen, r2 can turn NaN or finite).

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

Kept as MATLAB (visible behaviour): 'levenberg-marquardt' runs lsqnonlin's default
trust-region-reflective algorithm (optim.py); a concatInfo passed in is marked ``isConcat =
true`` even for a single scan (pRF.m passes the first call's back), which changes which junk
frames some models drop;
the nelder-mead fits pass ``(tSeries-mean(tSeries))/var(tSeries.^2)``; the prefit normalises by
the norm of the un-centred response; the 'quickPrefit' argument is read but only fitTypeParams'
field is used; the scan-length warning is given at every call (a driver shows each text once
per scan: :data:`SCAN_LENGTH_WARNING`).
"""

from __future__ import annotations

import logging
import time as _time

import numpy as np

from ...io.matfile import MatStruct, is_empty
from ...mlab import fminsearch, mcolon, sprintf_i
from . import models as M
from .hrf import get_canonical_hrf
from .optim import fminsearchbnd, lsqnonlin

__all__ = ["pRFFit", "prf_fit", "prf_fit_interrogator", "set_fit_params", "get_model_residual",
           "prefit_grid", "prefit_model_responses", "best_prefit", "get_fit_params",
           "disp_model_fit", "clear_interrogator_state", "prepare_fit_constraints",
           "fit_in_double", "MATLAB_INTERROGATOR_PREFIT", "MATLAB_LM_SINGLE", "PREFIT_BATCH",
           "ALGORITHMS_WITH_CONSTRAINTS", "SCAN_LENGTH_WARNING", "LEAN_OBJECTIVE"]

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
                    ("paramsInfo", None))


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
                fit_type_params = _ask_fit_type_params(v)
                if _empty(fit_type_params):
                    raise _Abort()
                _state_put("fitTypeParams", fit_type_params)
            else:
                ctx.disp("(pRFFit) Using already set parameters to compute pRFFit. If you want to "
                         "use different parameters, hold shift down as you click the next voxel")
        ctx.fit_type_params = fit_type_params
        _copy_fields(fp, fit_type_params)
    elif len(args) >= 5:
        v, scan_num, x, y, z = args[:5]
        known = {name for name, _ in _NORMAL_DEFAULTS}
        a = {name: kw.get(name, default) for name, default in _NORMAL_DEFAULTS}
        unknown = [k for k in kw if k not in known]
        if unknown:
            # MATLAB's getArgs makes any name a variable; pRFFit then reads none of these
            _log.debug("pRFFit: arguments not used: %s", unknown)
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
    else:
        ctx.disp("usage: pRFFit(v,scanNum,x,y,s,<dispFit=0>)")
        raise _Abort()

    # some default parameters
    if not _isfield(fp, "prefitOnly") or _empty(fp.prefitOnly):
        fp.prefitOnly = False
    if not _isfield(fp, "dispstr"):
        fp.dispstr = ""
    if not _isfield(fp, "quickPrefit") or _empty(fp.quickPrefit):
        fp.quickPrefit = False
    if not _isfield(fp, "verbose") or _empty(fp.verbose):
        fp.verbose = True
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


def _view_get(v, *a):
    if v is None:
        raise ValueError(f"pRFFit: no view to get {a[0]!r} from (pass it as an argument: the "
                         "worker calls pass stim, concatInfo, prefit, tSeries, framePeriod, "
                         "junkFrames and paramsInfo)")
    from ...core.view import view_get
    return view_get(v, *a)


def _ask_fit_type_params(v):
    """``pRFGUI('pRFFitParamsOnly=1','v',v)`` (S's analysis/prf/gui.py)."""
    try:
        from . import gui as _gui
    except ImportError as e:  # pragma: no cover - until S's module exists
        raise RuntimeError("(pRFFit) the pRF dialog (analysis/prf/gui.py) is not available") from e
    fn = getattr(_gui, "pRFGUI", None) or getattr(_gui, "prf_gui", None)
    if fn is None:  # pragma: no cover
        raise RuntimeError("(pRFFit) analysis/prf/gui.py has no pRFGUI")
    return fn(pRFFitParamsOnly=1, v=v)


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


def fit_in_double(fitTypeParams, matlab=False) -> bool:
    """Whether pRFFit computes the nonlinear fit's model with the stimulus products in double:
    for 'levenberg-marquardt' (its finite-difference Jacobian; module docstring), unless
    ``matlab`` or :data:`MATLAB_LM_SINGLE`. A driver prepares the stimulus so:
    ``models.prepare_stim(stim, double=fit_in_double(fitTypeParams, matlab))``."""
    algorithm = fitTypeParams.get("algorithm") if hasattr(fitTypeParams, "get") else None
    return (not matlab) and (not MATLAB_LM_SINGLE) and \
        str(algorithm if algorithm is not None else "").lower() == "levenberg-marquardt"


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
             "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical")


def _model_time_courses(P, fp, ctx, double=None):
    """getModelResidual's loop for ``justGetModel``: for parameter vector(s) ``P`` (nParams, or a
    B x nParams batch) the model time course of every run -- the model file's response, a
    resample when its length is not the run's, the concatenation's filtering (or the mean
    removed) -- concatenated. ``double``: the stimulus products in double (None: the call's
    choice, ctx.double). Returns (modelResponse (B x T), rfModel, p, runTransition). The RF is
    the model's (models.Model.rf: makeRFGaussian for every model file, pRF_elliptical's
    elliptical Gaussian)."""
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
    hrf = ctx.hrf(p.canonical, stim_delta_t)
    pieces = []
    apply_filtering = _isfield(fp, "applyFiltering") and _true(fp.applyFiltering)
    for i in range(1, n_runs + 1):
        resp = model.get_model_response(fp, rf, hrf, p, i, op, matlab=ctx.matlab,
                                        literal_power=ctx.literal_power)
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
        pieces.append(resp)
    out = np.concatenate(pieces, axis=1)
    return out, rf, p, rt


def get_model_residual(params, tseries, fp, just_get_model=False, *, ctx=None):
    """pRFFit.m's ``[residual modelResponse rfModel r] = getModelResidual(params,tSeries,
    fitParams,justGetModel)``.

    For one parameter vector: the model time courses (:func:`_model_time_courses`), each run's
    correlation with its part of ``tseries`` (``r``), the model scaled to the time series
    (scaleAndOffset, per run with betaEachScan), dispModelFit when ``fitParams.dispFit``, and
    for nelder-mead(-bnd) the residual ``-corr(modelResponse, tSeries)``; for
    levenberg-marquardt the residual vector. ``justGetModel``: the model time courses only
    (residual and r None). modelResponse is 1-D (MATLAB's column), r a 1-D row."""
    if ctx is None:
        ctx = _Ctx(False, _log.info, _log.warning, None)
    P = np.asarray(params, dtype=float).ravel()
    model_response, rf, p, rt = _model_time_courses(P, fp, ctx)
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
    if _true(fp.get("dispFit")) and ctx.has_view:
        # (never without a view: a worker or compute stage draws nothing)
        disp_model_fit(P, fp, model_response, ts, rf, ctx=ctx)
    if str(fp.algorithm).lower() in ("nelder-mead", "nelder-mead-bnd"):
        residual = -M.corr(model_response, ts)
    return residual, model_response, rf, r


# ----------------------------------------------------------------------------------------------
# the prefit
# ----------------------------------------------------------------------------------------------
def prefit_model_responses(fp, ctx=None, *, batch=None, progress=None) -> np.ndarray:
    """The prefit's model responses (pRFFit.m's parfor loop over the grid): for each grid point
    the model with ``[prefit.x(i) prefit.y(i) prefit.rfHalfWidth(i) initParams(4:end)]``
    (getModelResidual with justGetModel), normalised as MATLAB does,
    ``(modelResponse-mean(modelResponse))./sqrt(sum(modelResponse.^2))`` -- the norm of the
    response before the mean is taken out. ``fp.prefit`` must hold the grid already scaled to
    the stimulus. Returns n x T; computed ``batch`` grid points at a time (PREFIT_BATCH)."""
    ctx = ctx or _Ctx(False, _log.info, _log.warning, None)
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


# ----------------------------------------------------------------------------------------------
# dispModelFit
# ----------------------------------------------------------------------------------------------
def disp_model_fit(params, fp, model_response, t_series, rf_model, *, ctx=None, show=True):
    """pRFFit.m's dispModelFit as a FigureSpec in the 'pRFFit_getModelResidual' window
    (mlrSmartfig reuse): the time series (black) and the model (red) over subplot(4,4,[1:3 5:7
    9:11 13:15]) with the parameters as title, the RF (``imagesc(stimX(:,1), stimY(1,:),
    flipud(rfModel'))``, axis image, hline(0) / vline(0)) in subplot(4,4,[8 12 16]), the HRF
    at the frame period in subplot(4,4,4). Called at every evaluation of a fit with dispFit
    (the interrogator): with a GUI the window is redrawn at most 20 times a second (MATLAB at
    every evaluation), and the last evaluation's figure is always shown; without one only the
    last is kept. Returns the spec."""
    from ...io.mlrimage import mlrnum2str
    from ...plot.figure import BLACK, RED, FigureSpec, Image, Panel, Trace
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
    img = Image(np.flipud(rf.T), cmap=_parula(), xdata=(float(sx[0, 0]), float(sx[-1, 0])),
                ydata=(float(sy[0, 0]), float(sy[0, -1])))
    p2 = Panel(1, 3, rowspan=3, image=img, equal=True, hlines=[(0.0, BLACK, ":")],
               vlines=[(0.0, BLACK, ":")])
    canonical = get_canonical_hrf(c, _scalar(fp.framePeriod))
    p3 = Panel(0, 3, traces=[Trace(_row(canonical.time), _row(canonical.hrf), "line", BLACK)])
    spec = FigureSpec("pRFFit_getModelResidual", 4, 4, [p1, p2, p3])
    if show:
        _show_fit_figure(spec, ctx)
    return spec


_PARULA = []


def _parula():
    """MATLAB's default colormap (imagesc in a new figure): plot/prfplot.py's parula, which
    pRFPlot's RF panel uses too ('gray' if that module is not there); made once."""
    if not _PARULA:
        try:
            from ...plot.prfplot import parula
            _PARULA.append(parula(256))
        except Exception:  # noqa: BLE001
            return "gray"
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
           lean=None, **kw):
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
    ``concatInfoIsOwn``: the ``concatInfo`` given is the one this
    call would have made itself (the driver's first call: pRF.m passes none), so its isConcat is
    kept; without it a concatInfo passed in is marked isConcat true, as MATLAB marks the one
    pRF.m passes to the voxels' calls. ``model``: the model file to fit (module docstring,
    'Which model'). ``literal_power``: pRF_DoG_CSS's power as the file writes it, NaN where
    MATLAB's is complex (None: models.DOG_CSS_LITERAL_POWER; ``matlab=True`` too). ``double``:
    the fit's model with the stimulus products in double (None: :func:`fit_in_double`).
    ``lean``: the nonlinear fit's objective evaluated the lean way (lean.py; None:
    :data:`LEAN_OBJECTIVE`; what it changes: there). A driver passes these explicitly to its
    worker processes, where module switches set in the GUI process do not reach."""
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
        fp.stim = get_stim(v, scan_num, fp, matlab=ctx.matlab)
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
    # the fit's model in double for 'levenberg-marquardt' (MATLAB: single, from the single
    # stimulus image -- its finite-difference Jacobian is then rounding noise; module docstring);
    # a driver's workers are told (``double``), as the GUI process' MATLAB_LM_SINGLE is not theirs
    ctx.double = fit_in_double(fp, matlab=ctx.matlab) if ctx.double_given is None \
        else ctx.double_given

    # just the model response for already calculated params
    if _true(fp.getModelResponse):
        fit = MatStruct()
        _res, model_response, rf, _r = get_model_residual(fp.params, t_series, fp, ctx=ctx)
        fit.modelResponse = model_response.reshape(-1, 1)
        fit.rfModel = rf
        fit.p = get_fit_params(fp.params, fp, model=model_name)
        fit.canonical = get_canonical_hrf(fit.p.canonical, _scalar(fp.framePeriod))
        fit.tSeries = t_series.reshape(-1, 1)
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

    # scan lengths against stimulus lengths
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    for i in range(int(_scalar(ci.n))):
        s_length = rt[i, 1] - rt[i, 0] + 1
        n_stim = int(np.shape(fp.stim[i]["im"])[2]) if np.ndim(fp.stim[i]["im"]) >= 3 else 1
        if s_length != n_stim:
            ctx.warn("(pRFFit) Data length of %s for scan %s (concatNum:%i) does not match "
                     "stimfile length %i" % (sprintf_i(rt[i, 1]), sprintf_i(scan_num), i + 1, n_stim))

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
        if not _isfield(pre, "modelResponse"):
            if _isfield(fp, "verbose") and not _empty(fp.verbose) and _scalar(fp.verbose) == 1:
                ctx.disp("(pRFFit) Computing %i prefit model responses using %i processors"
                         % (int(_scalar(pre.n)), 1))
            pre.x = np.asarray(pre.x, dtype=float) * fp.stimWidth
            pre.y = np.asarray(pre.y, dtype=float) * fp.stimHeight
            pre.rfHalfWidth = np.asarray(pre.rfHalfWidth, dtype=float) * max(fp.stimWidth,
                                                                             fp.stimHeight)
            pre.modelResponse = prefit_model_responses(fp, ctx, progress=ctx.progress)
        if ctx.interrogator and not reused:
            _state_put("prefit", (key if key is not None else
                                  _interrogator_prefit_key(v, scan_num, fp, model_name,
                                                           _literal(ctx, model_name)), pre))
        fit.prefit = pre
        if _true(fp.returnPrefit):
            return fit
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
            fit.r2 = maxr ** 2
            fit.r = maxr
            fit.bestFitVoxel = float(best)
            fit.polarAngle, fit.eccentricity = M.cart2pol(fit.x, fit.y)
            fit.canonicalModel = get_canonical_hrf(fit.canonical, _scalar(fp.framePeriod))
            if _true(fp.verbose):
                ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                         "rfHalfWidth=%6.1f" % (fp.dispstr, _num(x), _num(y), _num(z), fit.r2,
                                                M.r2d(fit.polarAngle), fit.eccentricity, fit.std))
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
    lean_obj = _lean_objective(objective, fp, ctx, algorithm, series)
    fun = lean_obj or objective
    fit_info = {}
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
    if algorithm == "levenberg-marquardt":
        params, resnorm, _res, exitflag, output, _lam, _jac = lsqnonlin(
            fun, init, fp.minParams, fp.maxParams, fp.optimParams, series, fp, disp=ctx.disp,
            matlab=True if ctx.matlab else None)
        fit_info.update({"resnorm": resnorm, "exitflag": exitflag, "output": output})
    elif algorithm == "nelder-mead":
        params, fval, exitflag, output = fminsearch(fun, init, fp.optimParams, series, fp,
                                                    disp=ctx.disp)
        fit_info.update({"fval": fval, "exitflag": exitflag, "output": output})
    else:
        params, fval, exitflag, output = fminsearchbnd(fun, init, fp.minParams, fp.maxParams,
                                                       fp.optimParams, series, fp,
                                                       disp=ctx.disp)
        fit_info.update({"fval": fval, "exitflag": exitflag, "output": output})
    fit_info["lean"] = None if lean_obj is None else {"evaluations": lean_obj.n_lean,
                                                      "fallbacks": lean_obj.n_fallback,
                                                      "gaveUpAfter": lean_obj.gave_up}

    # (everything reported is getModelResidual's at the optimizer's parameters -- in the model's
    # canonical form: pRF_elliptical's sigmaRatio >= 1 and theta in [-pi/2, pi/2), the same
    # ellipse; the model files' parameters as they are -- unless the canonical form of an
    # algorithm with constraints lies outside them where the optimizer's end does not:
    # pRF_elliptical's theta wrapped out of a range the user set; then the end as it is)
    raw = np.asarray(params, dtype=float).reshape(1, -1)
    params = model.canonical_params(raw)
    if bounded and params is not raw and _outside(params, fp) and not _outside(raw, fp):
        params = raw
    fit = get_fit_params(params, fp, model=model_name)
    fit.rfType = fp.rfType
    fit.params = params
    fit.canonicalModel = get_canonical_hrf(fit.canonical, _scalar(fp.framePeriod))
    residual, _model, _rf, r = get_model_residual(params, t_series, fp, ctx=ctx)
    fit.r = np.asarray(r, dtype=float).reshape(1, -1)
    if algorithm == "levenberg-marquardt":
        res = np.asarray(residual, dtype=float).ravel()
        fit.r2 = float(1 - np.sum((res - np.mean(res)) ** 2)
                       / np.sum((t_series - np.mean(t_series)) ** 2))
    else:
        fit.r2 = float(residual) ** 2
    fit.polarAngle, fit.eccentricity = M.cart2pol(fit.x, fit.y)
    if ctx.optim_info is not None:
        ctx.optim_info.update(fit_info)

    if _true(fp.verbose):
        if fp.rfType == "gaussian-css":
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "rfHalfWidth=%6.1f exp=%f" % (fp.dispstr, _num(x), _num(y), _num(z), fit.r2,
                                                   M.r2d(fit.polarAngle), fit.eccentricity,
                                                   fit.std, fit.css))
        elif fp.rfType == "divNorm":
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "stdCenter=%6.1f stdSurround=%6.1f gainCenter=%6.1f gainSurround=%6.1f "
                     "actC=%6.1f divC=%6.1f" % (
                         fp.dispstr, _num(x), _num(y), _num(z), fit.r2, M.r2d(fit.polarAngle),
                         fit.eccentricity, fit.std, fit.stdSurround, fit.gainCenter,
                         fit.gainSurround, fit.actConst, fit.divConst))
        elif fp.rfType == "gaussian-elliptical":
            # (rfHalfWidth the overlay's: the equal-area SD; theta in degrees, NaN for a circle)
            ov = model.overlay_values(params, fit.polarAngle)
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "rfHalfWidth=%6.1f sigmaRatio=%5.2f theta=%6.1f" % (
                         fp.dispstr, _num(x), _num(y), _num(z), fit.r2, M.r2d(fit.polarAngle),
                         fit.eccentricity, ov["rfHalfWidth"], ov["sigmaRatio"], ov["theta"]))
        else:
            ctx.disp("%s[%2.f %2.f %2.f] r2=%0.2f polarAngle=%6.1f eccentricity=%6.1f "
                     "rfHalfWidth=%6.1f" % (fp.dispstr, _num(x), _num(y), _num(z), fit.r2,
                                            M.r2d(fit.polarAngle), fit.eccentricity, fit.std))
    return fit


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
    """The model part of an interrogator prefit key: the model file and its power choice."""
    return key[2:4]


def _interrogator_prefit_key(v, scan_num, fp, model=None, literal=None):
    """What the interrogator's prefit was computed from (the port keeps it for these only): the
    group, scan, the model file (default: fp's) and -- pRF_DoG_CSS -- its power (``literal``),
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
            model if model is not None else _model_name(fp), literal,
            _hashable(_row(fp.initParams)[3:])) + vals
