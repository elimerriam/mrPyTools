"""The pRF models of pRFv2 (gru/plugins/pRFv2/models/pRF_*.m, pRFModelTemplate.m explains the
interface) and pRFFit.m's model plumbing: ``prfModel`` (which model file an rfType runs),
``makeRFGaussian``, ``convolveModelWithStimulus``, ``convolveModelResponseWithHRF``,
``scaleAndOffset``, ``applyConcatFiltering`` and MATLAB's ``corr`` / ``pinv`` as pRFFit uses
them.

Which model an rfType runs (:func:`prf_model_name`): prfModel's switch, except that
'gaussian-DoG-CSS' runs pRF_DoG_CSS.m (:data:`DOG_CSS_MODEL`; the user's decision of
2026-12-02) where MATLAB's catch-all runs pRF_divNorm (``matlab=True`` or DOG_CSS_MODEL =
'pRF_divNorm' reproduce it) -- with a sign-preserving power where the file's would be complex
(:func:`dog_css_power`; his decision of 2026-12-02 too: :data:`DOG_CSS_LITERAL_POWER` or
``matlab=True`` give the file's formula, NaN there). An analysis' own fits name their model by
their parameters (:func:`model_from_params`, :func:`analysis_model`): the callers compute an
analysis with the model its voxels were fitted with.

**'gaussian-elliptical'** (2026-12-03, the user's decision) is mrPyTools' own rfType -- there is
no MATLAB file: 'pRF_elliptical' is the port's name for it. MATLAB's pRFv2 cannot fit it (its
prfModel's ``otherwise`` would run pRF_divNorm), and MATLAB's pRFPlot (a voxel's figure) and its
Continue cannot use an analysis of it (they run pRF_divNorm and stop); MATLAB loads the analysis
and shows its overlays. Its RF is the elliptical Gaussian of Silson, Reynolds, Kravitz & Baker
(2018, J Neurosci 38:2294) as corrected (J Neurosci 38:9303): the shape and parameters of AFNI's
Conv_PRF_6 version 1.2 (20 Jun 2018) as its documentation defines them, in degrees --
:func:`elliptical_rf`: x, y, the minor axis' SD (Conv_PRF_6's sigma), the ratio of the major SD
to the minor (its sigrat, >= 1) and the counter-clockwise angle of the major axis from +x
(theta, radians) -- fitted by pRFv2's own machinery (the prefit, the HRF, the filtering, the
three optimizers, scaleAndOffset / corr) so that it compares with the other rfTypes. Everything
but the RF is pRF_gaussian's, so 'gaussian-elliptical' at sigmaRatio 1 and theta 0 IS 'gaussian'
(nested models: the same model responses, bit for bit). Its default constraints: rfWidth at
least one stimulus pixel (:func:`stimulus_pixel`; the user's decision of 2026-12-03),
sigmaRatio at least 1 (levenberg-marquardt and nelder-mead-bnd; plain nelder-mead ignores
constraints, as MATLAB's). Its fits need five hooks the other models leave at their defaults
(:class:`Model`): :meth:`Model.rf` (the RF from ``p``), ``separable_rf`` (lean.py's separable RF
only for the Gaussians; for the others :meth:`Model.rf_widths` guards lean.py's RF on the kept
pixels), :meth:`Model.unround_constraints` (constraints setFitParams must not round to 0.1),
:meth:`Model.start_candidates` (a shape grid after the circular prefit: pRFFit evaluates its
candidates and starts the optimizer at the best) and :meth:`Model.canonical_params` (sigmaRatio
>= 1 and theta in [-pi/2, pi/2): the same ellipse), and two for the driver's overlays,
``extra_overlays`` and :meth:`Model.overlay_values` (rfHalfWidth the equal-area SD, sigmaRatio,
theta and radialDeviation in degrees). docs/differences.md, "the port's own rfType
'gaussian-elliptical'".

**'divNorm-neural'** (2026-12-04, the user's decision) is mrPyTools' own rfType too -- no MATLAB
file: 'pRF_divNormNeural' is the port's name for it. pRF_divNorm.m's formula, parameters,
constraints and start, with the division on the neural drives BEFORE the HRF: per run
``(gc*p+ + ac)/(gs*p- + dc) - ac/dc`` of the raw stimulus products (the centre's and the
surround's unnormalised Gaussians times each frame, summed over the pixels), then convolved with
the HRF (fitParams' canonical, or a GLMsingle library kernel), then totalJunkedFrames dropped --
the order of Aqil, Knapen & Dumoulin (2021, PNAS 118:e2108713118) and of prfpy's
Norm_Iso2DGaussianModel. pRF_divNorm.m convolves the two drives first and then divides: with an
HRF that undershoots (17 of the library's 20, the canonical one with diffOfGamma) the convolved
surround drive dips below 0 and its denominator crosses 0 (poles); here the denominator is
``gs*p- + dc >= dc`` (p- >= 0: a non-negative stimulus), whatever the HRF. It is
:class:`_DivNorm` with ``hrf_first`` False and nothing else changed (:class:`_DivNormNeural`):
the same parameter names as divNorm, so only the saved rfType tells an analysis of it from a
divNorm one -- never the parameters' names or count (:func:`model_from_params`). MATLAB's pRFv2
does not know the rfType (its prfModel's ``otherwise`` would run pRF_divNorm, which convolves
first). docs/differences.md, "the port's own rfType 'divNorm-neural'".

**The HRF option 'GLMsingle library'** (2026-12-03, the port's own; fit.py and hrflibrary.py):
the HRF a model's response is given -- ``hrf`` of :meth:`Model.get_model_response` /
:meth:`Model.respond`, a struct with an ``hrf`` row -- is fitParams' canonical HRF or one of
GLMsingle's 20 library kernels; the models do not tell them apart: the kernel enters exactly
where the canonical HRF does, before the nonlinearity for the ``hrf_first`` models (pRF_DoG_CSS,
pRF_divNorm), after it for the others. pRF_gaussianhdr, whose HRF is fitted (``hrf_fitted``),
cannot be given one (pRFFit refuses). :meth:`Model.drives` -- the first half of
get_model_response, the stimulus products -- lets the prefit compute them once per grid point
and respond with each of the 20 kernels.

Each model file answers three commands, here three methods of a :class:`Model`:

* ``setParams``  -- :meth:`Model.set_params`: paramNames, paramDescriptions, paramIncDec,
  paramMin, paramMax, minParams, maxParams, initParams (rows) into fitParams;
* ``getFitParams`` -- :meth:`Model.get_fit_params`: the parameter vector as the struct ``p``
  (x, y, std, the model's own fields and the ``canonical`` HRF parameters);
* ``getModelResponse`` -- :meth:`Model.get_model_response`: run ``i``'s model time course --
  the RF(s) times each stimulus frame, the model's combination, the HRF convolution and the
  junk frames dropped (``literal_power``: pRF_DoG_CSS's power, the others ignore it).

**Junk frames** (:meth:`Model.junk`; fixed by default 2026-12-08, docs/differences.md): the
stimulus images cover every volume of a run's stimfile, the junk ones too, and the data of a run
lack its junk frames (a concatenation's runs: concatInfo.totalJunkedFrames; a scan's own
junkFrames, which pRFFit adds to totalJunkedFrames once). By default every model -- MATLAB's
files and the port's own -- drops the run's totalJunkedFrames(i) from its response
(:func:`total_junked_frames`: the stimfile's volumes before the run's first frame of data, in
every case -- a scan, a concatenation of scans or of averages --, getStimvol's count too), so
that its response is the run's frames. MATLAB's files disagree (:meth:`Model.file_junk`, what
``matlab=True`` runs): pRF_gaussian.m drops none (its line commented out, "Maybe uncomment this
later") -- on runs with junk frames its model is longer than the run, resampled from t = 0,
before the stimulus' first time (NaN there, which a concatenation's filter spreads over the
run: every fit fails) --, pRF_css / pRF_diffGaussian / pRF_divGaussian drop junkFrames(i) of a
concatenation (0 for a concatenation of averages: shifted, resampled), pRF_gaussianhdr /
pRF_DoG_CSS / pRF_divNorm (and pRFModelTemplate) totalJunkedFrames(i); the port's own
pRF_elliptical keeps pRF_gaussian's rule there (none) and pRF_divNormNeural pRF_divNorm's.

The model responses are computed for a *batch* of parameter sets at once (one row each): the
prefit's 7623 grid points go through the same code as one evaluation of a fit (a batch of
one), so the two cannot drift apart. Each model's formula is written once, as the pieces of
:class:`Model` -- which Gaussian RFs it needs (:meth:`Model.surround_std`), how many frames it
allocates (:meth:`Model.n_alloc`), whether the HRF convolution comes before its nonlinearity
(``hrf_first``) or after it, how it combines the stimulus responses (:meth:`Model.combine`),
which junk frames it drops (:meth:`Model.junk`) -- and :meth:`Model.get_model_response` runs
them in the file's order; the lean objective of the nonlinear fits (lean.py) uses the same
pieces, with the linear steps as matrices. The stimulus products are a matrix product
(:class:`StimOperator`): MATLAB's ``sum(sum(rfModel.*stim.im(:,:,frameNum)))`` frame by frame.
**Precision**: ``stim.im`` is single in MATLAB (pRFGetStimImageFromStimfile saves it so), and
MATLAB's ``double .* single`` is single -- the RF is rounded to single and the products and
sums are single precision. The port does the same (the RF rounded to float32, the sums in
float32 by BLAS); only the order of the sums differs, so a model time course agrees with
MATLAB's to single-precision rounding (about 1e-7 of its scale), not bit for bit. A double
stimulus (synthetic tests) is computed in double. A double StimOperator (``prepare_stim(stim,
double=True)``: the frames converted once, by the caller) computes them in double: pRFFit's
'levenberg-marquardt' (fit.py). No process-wide cache (``clear_caches``): what is kept across
calls belongs to the caller's StimOperator -- its matrices, the frames without the pixels that
are zero in every frame (:meth:`StimOperator.pruned`, for the lean objective) and the lean
objective's per-fit constants (lean.py).

Pure numpy, no mlr and no view: pRFFit's worker calls (S's driver, in processes) use this.
"""

from __future__ import annotations

import numpy as np

from ...io.matfile import MatStruct
from ...mlab import mround

__all__ = ["RF_TYPES", "MODEL_FILES", "DOG_CSS_MODEL", "DOG_CSS_WARNING", "DOG_CSS_SAVE_NOTE",
           "DOG_CSS_LITERAL_POWER", "dog_css_power", "prf_model_name",
           "get_model", "model_candidates", "model_from_params", "analysis_model",
           "param_names", "Model", "StimOperator", "prepare_stim", "clear_caches",
           "make_rf_gaussian", "gaussian_rf", "elliptical_rf", "stimulus_pixel",
           "convolve_model_with_stimulus",
           "convolve_model_response_with_hrf", "scale_and_offset", "apply_concat_filtering",
           "event_related_detrend", "corr", "pinv", "resample_timeseries", "median", "cart2pol",
           "r2d", "round_constraint"]

#: pRFGUI's rfType choices, in its order -- and the port's own 'gaussian-elliptical' and
#: 'divNorm-neural' at the end (no MATLAB files; module docstring).
RF_TYPES = ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
            "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical", "divNorm-neural")

#: pRFFit.m prfModel's switch: the model file each rfType runs -- and the port's own
#: 'gaussian-elliptical' and 'divNorm-neural', whose models 'pRF_elliptical' and
#: 'pRF_divNormNeural' have no MATLAB file (MATLAB's prfModel would run its catch-all,
#: pRF_divNorm, for them; ``matlab=True`` does not change it here).
MODEL_FILES = {"gaussian": "pRF_gaussian", "gaussian-hdr": "pRF_gaussianhdr",
               "gaussian-diffs": "pRF_diffGaussian", "gaussian-divs": "pRF_divGaussian",
               "gaussian-css": "pRF_css", "gaussian-elliptical": "pRF_elliptical",
               "divNorm-neural": "pRF_divNormNeural"}

#: What 'gaussian-DoG-CSS' runs: models/pRF_DoG_CSS.m, the model its name says (the user's
#: decision of 2026-12-02), with that file's two bugs fixed -- each run of a concatenation gets
#: its own frame count (:func:`_alloc_frames`), and the power keeps the drive's sign
#: (:func:`dog_css_power`; the user's decision of 2026-12-02, :data:`DOG_CSS_LITERAL_POWER`).
#: MATLAB's pRFv2 runs pRF_divNorm for it: prfModel's ``otherwise`` (its
#: comment says ``otherwise % 'gaussian-DoG-CSS'``, but its next line, "Only need to change
#: this line to specify a new model", was changed to @pRF_divNorm when divNorm was added), so
#: every analysis MATLAB made with this rfType holds divNorm fits. "pRF_divNorm" -- or
#: ``matlab=True`` (pRFFit's, pRF's) -- reproduces MATLAB. Where an analysis already holds fits,
#: its own model (its parameter names tell it: :func:`analysis_model`) is used whatever this
#: says: pRFPlot, Continue and saveAnalysis' Merge never mix two models (docs/differences.md).
DOG_CSS_MODEL = "pRF_DoG_CSS"

#: pRF_DoG_CSS.m's power, ``power(pPlus*p.B1 + pMinus*p.B2, p.exp)``, applied after the HRF
#: convolution: wherever that drive is negative -- a surround that outweighs the centre, the
#: undershoot of a difference-of-gammas HRF -- a non-integer exponent gives a complex number in
#: MATLAB. False (default; the user's decision of 2026-12-02): the sign-preserving power
#: ``sign(drive)*abs(drive)^exponent`` (:func:`dog_css_power`), still after the HRF -- equal to
#: the file's wherever MATLAB's is real with an odd integer exponent (1 included), and wherever
#: the drive is not negative; different for a negative drive with an even integer exponent
#: (MATLAB's ``|drive|^exponent``) and where MATLAB's is complex. True: the file's formula, NaN
#: where MATLAB's power is complex (the rest of pRFFit is real; a run's model is then NaN after
#: its mean is removed, so a fit cannot use such parameters: with a difference-of-gammas HRF
#: every fit failed, and a negative surround amplitude was never fitted) -- also with
#: ``matlab=True``. The driver reads it when a run is prepared and passes it to its worker
#: processes (pRFFit's ``literal_power``), where a switch set in the GUI process does not reach.
DOG_CSS_LITERAL_POWER = False

#: What a run says once when 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m (``%s``: who says it, e.g.
#: '(pRF)', '(pRFFit)').
DOG_CSS_WARNING = ("%s 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m; MATLAB's pRFv2 fits the divNorm "
                   "model for this rfType (its prfModel's catch-all), so analyses made by MATLAB "
                   "with it are divNorm fits (models.DOG_CSS_MODEL = 'pRF_divNorm' reproduces "
                   "MATLAB)")

#: What pRF's prepare adds to :data:`DOG_CSS_WARNING` when the run saves its analysis: MATLAB
#: cannot use it (its pRFPlot -- pRF_divNorm's getFitParams reads params(8) -- stops on the
#: seven parameters, and its Continue fits divNorm and stops at the merge).
DOG_CSS_SAVE_NOTE = (". MATLAB's pRFPlot and its Continue cannot use the analysis this run saves "
                     "(its pRFPlot computes divNorm from these seven parameters and stops; its "
                     "Continue fits divNorm and stops at the merge)")


def dog_css_power(drive, exponent, literal=False):
    """pRF_DoG_CSS.m's ``power(drive, exponent)`` (rows of ``drive``; ``exponent`` a scalar or
    a column of one per row). Default: the sign-preserving power ``sign(drive)*|drive|^exponent``
    (:data:`DOG_CSS_LITERAL_POWER` False) -- computed as ``|drive|^exponent`` negated where the
    drive is negative, so that a drive of exactly 0 gives the file's ``0^exponent`` (1 for an
    exponent of 0, Inf below 0) where ``sign(0)`` would give 0 or NaN. ``literal``: the file's
    formula, NaN where MATLAB's power is complex (a negative drive, an exponent that is no
    integer). NaN drives stay NaN."""
    d = np.asarray(drive, dtype=float)
    e = np.asarray(exponent, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if literal:
            return np.power(d, e)
        a = np.power(np.abs(d), e)
        return np.where(d < 0, -a, a)


def prf_model_name(rf_type: str, matlab: bool = False) -> str:
    """The model file ``rf_type`` runs: pRFFit.m prfModel's switch, its ``otherwise``
    (pRF_divNorm) for every other rfType -- except 'gaussian-DoG-CSS', which runs
    :data:`DOG_CSS_MODEL` (pRF_DoG_CSS.m) unless ``matlab`` (MATLAB's pRF_divNorm). The port's own
    'gaussian-elliptical' and 'divNorm-neural' run pRF_elliptical and pRF_divNormNeural
    (:data:`MODEL_FILES`), with ``matlab`` too."""
    name = MODEL_FILES.get(rf_type)
    if name is not None:
        return name
    if rf_type == "gaussian-DoG-CSS" and not matlab:
        return DOG_CSS_MODEL
    return "pRF_divNorm"


def model_candidates(rf_type) -> tuple:
    """The model files an analysis of ``rf_type`` can hold fits of: the one its dispatch runs --
    for 'gaussian-DoG-CSS' two: pRF_DoG_CSS (the port's default) and pRF_divNorm (MATLAB's
    pRFv2, and the port with DOG_CSS_MODEL = 'pRF_divNorm' or matlab=True)."""
    name = MODEL_FILES.get(rf_type)
    if name is not None:
        return (name,)
    if rf_type == "gaussian-DoG-CSS":
        out = []
        for n in (DOG_CSS_MODEL, "pRF_DoG_CSS", "pRF_divNorm"):
            if n in _MODELS and n not in out:
                out.append(n)
        return tuple(out)
    return ("pRF_divNorm",)


def param_names(x) -> list:
    """A paramNames value (a MATLAB cell of strings: an object array, a list) as a list of
    str; [] for None or anything else."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    if isinstance(x, np.ndarray):
        items = list(x.ravel(order="F")) if x.dtype == object else (
            [str(s) for s in x.ravel()] if x.dtype.kind in "US" else [])
    elif isinstance(x, (list, tuple)):
        items = list(x)
    else:
        return []
    return [str(s) for s in items]


def model_from_params(rf_type, names=None, n_params=None):
    """The model file whose fits parameters are: among :func:`model_candidates` of
    ``rf_type`` -- the only one; for 'gaussian-DoG-CSS' the one whose parameter names are
    ``names`` (paramsInfo.paramNames), else the one with ``n_params`` parameters (pRF_DoG_CSS
    7, pRF_divNorm 8). None when neither tells (nothing given, or no candidate matches).
    pRF_divNormNeural ('divNorm-neural') has divNorm's eight names: only its rfType names it --
    it is no rfType's second candidate, so neither names nor a count ever give it for another
    rfType."""
    cands = model_candidates(rf_type)
    if len(cands) == 1:
        return cands[0]
    got = param_names(names)
    if got:
        for c in cands:
            if got == list(_MODELS[c].param_names):
                return c
    if n_params is not None:
        hits = [c for c in cands if len(_MODELS[c].param_names) == int(n_params)]
        if len(hits) == 1:
            return hits[0]
    return None


def analysis_model(rf_type, d):
    """The model file the voxels of one scan of a pRF analysis were fitted with: from the
    scan's ``d`` -- :func:`model_from_params` of ``d.paramsInfo.paramNames`` and the number of
    parameters (the rows of ``d.params``, else the length of paramsInfo.initParams) --, what
    pRFPlot, Continue and the merge compute with (an analysis made by MATLAB's pRFv2 with
    'gaussian-DoG-CSS' holds divNorm fits: eight parameters named as divNorm's). None when
    ``d`` holds neither (no fits) and the rfType has two candidates."""
    if d is None or not hasattr(d, "get"):
        return model_from_params(rf_type)
    info = d.get("paramsInfo")
    names = info.get("paramNames") if hasattr(info, "get") else None
    n = None
    prm = d.get("params")
    if prm is not None and np.size(prm):
        a = np.asarray(prm)
        n = int(a.shape[0]) if a.ndim == 2 else int(a.size)
    elif hasattr(info, "get") and info.get("initParams") is not None \
            and np.size(info.get("initParams")):
        n = int(np.size(info.get("initParams")))
    return model_from_params(rf_type, names, n)


# ----------------------------------------------------------------------------------------------
# MATLAB helpers
# ----------------------------------------------------------------------------------------------
def _scalar(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def _row(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def median(x) -> float:
    """MATLAB ``median`` of a real vector: the middle value, or for an even count the mean of
    the two middle values as MATLAB's meanof computes it, ``a + (b-a)/2`` (``(a+b)/2`` when
    they differ in sign or one is infinite); NaN if any value is NaN."""
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = x.size
    if n == 0 or np.isnan(x[-1]):
        return float("nan")
    if n % 2:
        return float(x[n // 2])
    a, b = float(x[n // 2 - 1]), float(x[n // 2])
    if (np.sign(a) != np.sign(b)) or np.isinf(a) or np.isinf(b):
        return (a + b) / 2
    return a + (b - a) / 2


def round_constraint(x) -> np.ndarray:
    """setFitParams' ``round(x*10)/10`` (MATLAB's round)."""
    return np.asarray(mround(np.asarray(x, dtype=float) * 10) / 10, dtype=float)


def cart2pol(x, y):
    """MATLAB ``[th, r] = cart2pol(x, y)``: ``atan2(y, x)`` and ``hypot(x, y)``."""
    return float(np.arctan2(y, x)), float(np.hypot(x, y))


def r2d(angle):
    """pRFFit.m's ``r2d``: radians to degrees, ``(angle/(2*pi))*360``, brought within +-360."""
    degrees = (np.asarray(angle, dtype=float) / (2 * np.pi)) * 360
    while np.sum(degrees > 360):
        degrees = degrees - (degrees > 360) * 360
    while np.sum(degrees < -360):
        degrees = degrees + (degrees < -360) * 360
    return float(degrees) if np.ndim(degrees) == 0 else degrees


def corr(a, b) -> float:
    """The Statistics Toolbox's ``corr(x, y)`` of two vectors (Pearson): the columns centred
    (``x - sum(x)/n``), ``x'*y`` over the product of their norms, limited to [-1, 1]; NaN for a
    constant vector (0/0), as MATLAB. Floating-point exceptions are quiet: a model that ran off
    (gaussian-css' exponent of hundreds on a voxel without a response, nelder-mead) has values
    whose sums of squares overflow, or Inf / NaN, and gives NaN or a limited value here -- what
    the fit then handles (an objective of NaN), as MATLAB's corr gives without a word."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = a.size
    if b.size != n:
        raise ValueError("X and Y must have the same number of rows.")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        a = a - np.sum(a) / n
        b = b - np.sum(b) / n
        coef = float(np.float64(a @ b) / np.sqrt(np.float64(a @ a)) / np.sqrt(np.float64(b @ b)))
    if abs(coef) > 1:
        coef = coef / abs(coef)
    return coef


def pinv(A) -> np.ndarray:
    """MATLAB ``pinv(A)``: by the SVD, singular values above ``max(size(A))*eps(norm(s,inf))``
    kept (numpy's default cut-off is ``max(size)*eps*s(1)``, up to twice MATLAB's)."""
    A = np.asarray(A, dtype=float)
    if A.size == 0:
        return np.zeros(A.T.shape)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tol = max(A.shape) * np.spacing(s.max()) if s.size else 0.0
    r = int(np.sum(s > tol))
    if r == 0:
        return np.zeros(A.T.shape)
    return (Vt[:r].T * (1.0 / s[:r])[None, :]) @ U[:, :r].T


def scale_and_offset(model_response, tseries):
    """pRFFit.m's ``[modelResponse residual] = scaleAndOffset(modelResponse,tSeries)``: the
    model and a constant regressed on the time series (``pinv(designMatrix)*tSeries``), the
    model's weight clipped at 0 (``max(beta(1),0)``); returns the scaled model and the residual
    (columns, 1-D here). A model with a NaN or Inf is left as it is and the residual is the
    time series itself."""
    m = np.asarray(model_response, dtype=float).ravel()
    t = np.asarray(tseries, dtype=float).ravel()
    if np.any(np.isnan(m)) or np.any(np.isinf(m)):
        return m, t.copy()
    design = np.column_stack([m, np.ones(m.size)])
    beta = pinv(design) @ t
    b0 = beta[0]
    beta[0] = 0.0 if b0 != b0 else max(b0, 0.0)        # max(NaN, 0) is 0 in MATLAB
    m = design @ beta
    return m, t - m


def event_related_detrend(data, demean=False):
    """mrTools' ``eventRelatedDetrend(data,demean)`` as written: ``A = [(0:1/(n-1):1)'
    ones(n,1)]`` (MATLAB's colon, bit for bit), ``regcoef = ((A'*A)^-1)*A'*data`` and the slope
    taken out (the offset too with ``demean``). Columns of ``data`` are series; a 1-D series
    is one column. (signalproc.event_related_detrend computes the same regression another way.)"""
    from ...mlab import mcolon
    a = np.asarray(data, dtype=float)
    vec = a.ndim == 1
    if vec:
        a = a[:, None]
    n = a.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = mcolon(0, 1 / (n - 1), 1).ravel() if n > 1 else np.zeros(0)
    if ramp.size != n:
        # n == 1: 0:1/0:1 is 0 (one element); anything else MATLAB would refuse (dimensions)
        ramp = np.resize(ramp, n) if ramp.size else np.zeros(n)
    A = np.column_stack([ramp, np.ones(n)])
    with np.errstate(divide="ignore", invalid="ignore"):
        regcoef = (np.linalg.inv(A.T @ A) @ A.T) @ a
    out = a - A @ regcoef if demean else a - np.outer(A[:, 0], regcoef[0])
    return out[:, 0] if vec else out


def apply_concat_filtering(tseries, concat_info, runnum: int, *, disp=None):
    """pRFFit.m's ``applyConcatFiltering(tSeries,concatInfo,runnum)`` for a batch of series (rows
    of ``tseries``, or one 1-D series): the filtering concatTSeries applied to run ``runnum``
    (1-based) -- the linear trend taken out (eventRelatedDetrend) when concatInfo has no
    filterType or one with 'detrend' in it, the stored ``hipassfilter{runnum}`` applied in the
    frequency domain (``real(ifft(fft(tSeries).*filter'))``; a length mismatch is reported and
    skipped), the mean vector of ``projection{runnum}`` projected out -- then the mean removed.
    Returns the same rank as the input (MATLAB returns a row). Floating-point exceptions are
    quiet: a model that ran off (gaussian-css' exponent of hundreds, nelder-mead on a voxel
    without a response) overflows the FFT's sums or holds Inf, and comes out with Inf / NaN,
    which getModelResidual handles (scaleAndOffset leaves such a model, corr gives NaN) -- as
    MATLAB's fft and arithmetic do without a word."""
    a = np.asarray(tseries, dtype=float)
    vec = a.ndim == 1
    cols = (a[:, None] if vec else a.T).copy()            # frames x series, as MATLAB's tSeries(:)
    filter_type = _get(concat_info, "filterType")
    with np.errstate(over="ignore", invalid="ignore"):
        if filter_type is None or "detrend" in str(filter_type).lower():
            cols = event_related_detrend(cols)
        hipass = _cell_item(_get(concat_info, "hipassfilter"), runnum)
        if hipass is not None and np.size(hipass):
            f = np.asarray(hipass, dtype=float).ravel()
            if f.size != cols.shape[0]:
                (disp or (lambda s: None))(
                    "(pRFFit:applyConcatFiltering) Mismatch dimensions of tSeries (length: %i) "
                    "and concat filter (length: %i)" % (cols.shape[0], f.size))
            else:
                cols = np.real(np.fft.ifft(np.fft.fft(cols, axis=0) * f[:, None], axis=0))
        projection = _cell_item(_get(concat_info, "projection"), runnum)
        if projection is not None and not (isinstance(projection, np.ndarray)
                                           and projection.size == 0):
            smv = np.asarray(_get(projection, "sourceMeanVector"), dtype=float).ravel()
            weight = smv[None, :] @ cols                  # sourceMeanVector * tSeries
            cols = cols - smv[:, None] @ weight
        cols = cols - np.mean(cols, axis=0)[None, :]
    return cols[:, 0] if vec else cols.T


def _get(s, name, default=None):
    if s is None:
        return default
    if isinstance(s, dict):
        return s.get(name, default)
    try:
        return s.get(name, default)
    except AttributeError:
        return getattr(s, name, default)


_MISSING = object()


def _need(s, name):
    """``fitParams.(name)`` as MATLAB reads it: the value -- None for MATLAB's ``[]``, e.g.
    pRFGUI's amplitudeRatio / timelag2 / tau2 / exponent2 while diffOfGamma is off (a
    contingent field switched off is []) -- and MATLAB's error only when the field is missing."""
    v = _get(s, name, _MISSING)
    if v is _MISSING:
        raise KeyError(f"Unrecognized field name \"{name}\". (pRFFit: fitParams has no {name})")
    return v


def _cell_item(c, k: int):
    """``c{k}`` (1-based) of a MATLAB cell (object array or list); None when ``c`` is missing."""
    if c is None:
        return None
    if isinstance(c, np.ndarray) and c.dtype == object:
        items = list(c.ravel(order="F"))
    elif isinstance(c, (list, tuple)):
        items = list(c)
    else:
        items = [c]
    if k - 1 >= len(items):
        raise IndexError(f"Index exceeds the number of array elements. Index must not exceed "
                         f"{len(items)}.")
    return items[k - 1]


def resample_timeseries(data, time, new_time):
    """``squeeze(resample(timeseries(data,time),newTime).Data)`` as pRFFit uses it (a model
    response whose length is not the run's): linear interpolation at the new times, NaN outside
    the original time range (timeseries' default 'linear' interpolation does not extrapolate;
    recorded by validation/prffit_check.m part A to confirm)."""
    d = np.asarray(data, dtype=float)
    t = np.asarray(time, dtype=float).ravel()
    nt = np.asarray(new_time, dtype=float).ravel()
    rows = d[None, :] if d.ndim == 1 else d
    out = np.empty((rows.shape[0], nt.size))
    inside = (nt >= t.min()) & (nt <= t.max()) if t.size else np.zeros(nt.size, bool)
    for k in range(rows.shape[0]):
        out[k] = np.interp(nt, t, rows[k])
    out[:, ~inside] = np.nan
    return out[0] if d.ndim == 1 else out


# ----------------------------------------------------------------------------------------------
# the stimulus
# ----------------------------------------------------------------------------------------------
def _stim_field(st, name):
    v = _get(st, name)
    if v is None:
        raise KeyError(f"stim has no field {name!r}")
    return v


def prepare_stim(stim, double=False):
    """The stim cell (a list of structs with x, y, t, im) prepared for the matrix products, as a
    :class:`StimOperator`: each ``im`` Fortran-ordered (pixel index fastest, as MATLAB's
    ``im(:,:,k)``), single kept single, anything else as double (arrays already so are kept: no
    copy) -- and with ``double`` the frames converted to double here, once (the fit's model
    for 'levenberg-marquardt': fit.fit_in_double). A driver that hands the same stimulus to
    many fits calls this once and passes the operator as pRFFit's ``stim`` (in a worker:
    :meth:`StimOperator.from_arrays` of the arrays it saved with :meth:`StimOperator.arrays`).
    A StimOperator given comes back as it is when it already has that precision. The frames
    without the pixels that are zero in every frame (:meth:`StimOperator.pruned`: what the lean
    objective multiplies, lean.py) are not made here: only where the lean objective runs, at
    its first use (a prefit-only run, the GUI process of a run in worker processes and
    LEAN_OBJECTIVE off never hold them)."""
    if isinstance(stim, StimOperator):
        if stim.double == bool(double):
            return stim
        stim = stim.stim
    out = []
    for st in _cell_list(stim):
        im = np.asarray(_stim_field(st, "im"))
        dtype = np.float32 if im.dtype == np.float32 else np.float64
        if im.dtype != dtype or not im.flags.f_contiguous:
            im = np.asfortranarray(im, dtype=dtype)
            st = st.copy(deep=False) if isinstance(st, MatStruct) else MatStruct(dict(st))
            st["im"] = im
        out.append(st)
    op = StimOperator(out, double=double)
    for i in range(1, len(op) + 1):
        op.matrix(i)                        # (the double copies are made here, once)
    return op


def _cell_list(c) -> list:
    if c is None:
        return []
    if isinstance(c, StimOperator):
        return list(c.stim)
    if isinstance(c, (list, tuple)):
        return list(c)
    if isinstance(c, np.ndarray) and c.dtype == object:
        return list(c.ravel(order="F"))
    return [c]


class StimOperator:
    """The stimulus frames of each run as a matrix (pixels x frames) for MATLAB's
    ``sum(sum(rfModel.*stim{i}.im(:,:,frameNum)))``: :meth:`response` multiplies a batch of RFs
    (rows) with run ``i``'s frames. ``stim`` is the stim cell it was made from (the structs'
    x, y, t, im). A single ``im`` makes the products single precision with the RF rounded to
    single, as MATLAB's mixed ``double .* single`` (module docstring) -- unless ``double``: then
    the products are double, the single frames converted to double by this operator (once, at
    the first use; :func:`prepare_stim` does it at once) -- what pRFFit uses for
    'levenberg-marquardt', whose finite-difference Jacobian single precision spoils (fit.py).
    Nothing is cached beyond the operator: a caller that fits many voxels makes one operator
    (prepare_stim) and passes it to every call; pRFFit given a plain stim cell makes its own for
    that call (for 'levenberg-marquardt' a double copy of the frames at every call).

    For the lean objective of the nonlinear fits (lean.py) the operator also holds each run's
    frames without the pixels that are exactly 0 in every frame (:meth:`pruned`; made at the
    lean objective's first use, or memory-mapped from the files :meth:`arrays` wrote), and the
    lean objective keeps its per-fit constants on the operator (a few entries, keyed by
    everything they depend on): one operator per scan -- in a worker process one for the whole
    scan -- serves every voxel."""

    def __init__(self, stim, double=False, _mats=None, _pruned=None):
        self.stim = _cell_list(stim)
        self.double = bool(double)
        self._mats = list(_mats) if _mats is not None else [None] * len(self.stim)
        self._pruned = list(_pruned) if _pruned is not None else [None] * len(self.stim)
        self._lean = {}                     # lean.py's per-operator and per-fit constants

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_lean"] = {}                 # (derived; made again where it is needed)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("_pruned", [None] * len(self.stim))
        self.__dict__.setdefault("_lean", {})

    def __len__(self):
        return len(self.stim)

    def matches(self, double) -> bool:
        """Whether this operator computes the products in the precision asked for: its own, or
        either when no run has single frames (a double stimulus is double either way)."""
        if self.double == bool(double):
            return True
        return all(np.asarray(_stim_field(st, "im")).dtype != np.float32 for st in self.stim)

    def matrix(self, i: int) -> np.ndarray:
        """Run ``i``'s (1-based) frames, pixels x frames (a view of ``im`` when it is
        Fortran-ordered single or double; a double copy for a double operator on single
        frames)."""
        m = self._mats[i - 1]
        if m is None:
            im_in = np.asarray(_stim_field(self.stim[i - 1], "im"))
            im = im_in[:, :, None] if im_in.ndim == 2 else im_in
            dtype = np.float32 if im.dtype == np.float32 else np.float64
            m = np.reshape(np.asarray(im, dtype=dtype), (im.shape[0] * im.shape[1], -1),
                           order="F")
            if self.double and m.dtype == np.float32:
                m = np.asfortranarray(m, dtype=np.float64)
            self._mats[i - 1] = m
        return m

    def n_frames(self, i: int) -> int:
        """``size(stim{i}.im,3)``."""
        im = _stim_field(self.stim[i - 1], "im")
        return int(im.shape[2]) if np.ndim(im) >= 3 else 1

    def response(self, i: int, rf) -> np.ndarray:
        """``rf`` (B x nx x ny, or nx x ny) times run ``i``'s frames: B x nFrames, double."""
        m = self.matrix(i)
        rf = np.asarray(rf, dtype=float)
        # each RF's pixels in MATLAB's order (column-major: x fastest), as the matrix's rows
        if rf.ndim == 2:
            flat = rf.ravel(order="F")[None, :]
        else:
            flat = rf.transpose(0, 2, 1).reshape(rf.shape[0], -1)
        if flat.shape[1] != m.shape[0]:
            raise ValueError("Matrix dimensions must agree. (pRFFit: the RF and stimulus "
                             f"images differ in size: {flat.shape[1]} and {m.shape[0]} pixels)")
        if m.dtype == np.float32:
            out = flat.astype(np.float32) @ m
        else:
            out = flat @ m
        return np.asarray(out, dtype=float)

    def pruned(self, i: int):
        """Run ``i``'s (1-based) frames without the pixels that are exactly 0 in every frame
        (a NaN pixel is kept): ``(keep, mat)`` -- the kept pixels' indices (rows of
        :meth:`matrix`, MATLAB's column-major pixel order) and their frames, kept pixels x
        frames in the matrix' precision (a copy -- Fortran-ordered for single frames, so that
        each frame's sum is a dot product as :meth:`response`'s, with its rounding; C-ordered
        for double, the faster layout there --; :meth:`matrix` itself when no pixel is
        dropped). What the lean objective multiplies (lean.py: the dropped pixels' products are
        exact zeros, though the sums run in another order); :meth:`response` keeps the full
        matrix. Made at the first call and kept on the operator: only the lean objective calls
        this -- in a worker process on the frames :meth:`arrays` wrote (memory-mapped, no
        copy), in the computing thread (one worker) made here, once per scan."""
        pr = self._pruned[i - 1]
        if pr is None or pr[1] is None:
            pr = self._prune(i)
            self._pruned[i - 1] = pr
        return pr

    def _prune(self, i: int):
        """:meth:`pruned`'s ``(keep, mat)`` of run ``i``, made (or the kept one), not kept."""
        pr = self._pruned[i - 1]
        if pr is not None and pr[1] is not None:
            return pr
        m = self.matrix(i)
        if pr is None:
            keep = np.flatnonzero(np.any(m != 0, axis=1))
        else:
            keep = np.asarray(pr[0])               # (from_arrays: 'keep{i}' without 'pmat{i}')
        if keep.size == m.shape[0]:
            return keep, m
        if m.dtype == np.float32:
            return keep, np.asfortranarray(m[keep])
        return keep, np.ascontiguousarray(m[keep])

    # -- for worker processes: the operator as files ------------------------------------------
    def arrays(self, pruned=True) -> dict:
        """The operator as named arrays, to be written once per job (``np.save``) and
        memory-mapped by the workers (``np.load(path, mmap_mode='r')``, then
        :meth:`from_arrays`): per run ``i`` (1-based) ``'x{i}'``, ``'y{i}'``, ``'t{i}'``,
        ``'im{i}'`` (the frames, Fortran order: single kept single), for a double operator
        on single frames ``'mat{i}'`` (the frames as double, pixels x frames, Fortran order),
        ``'keep{i}'`` (the pixels :meth:`pruned` keeps) and, when it drops any, ``'pmat{i}'``
        (the pruned frames, in :meth:`pruned`'s order). The pruned frames are made here for the
        dict (or taken from the operator where it holds them), not kept on the operator: the
        process that writes the files does not hold them afterwards. ``pruned=False`` leaves
        out 'keep{i}' and 'pmat{i}' -- for workers that do not run the lean objective (a
        prefit-only run, LEAN_OBJECTIVE off); a worker that does would make its own copy. The
        structs' other fields are not kept."""
        d = {}
        for i, st in enumerate(self.stim, 1):
            for name in ("x", "y", "t"):
                d[f"{name}{i}"] = np.asarray(_stim_field(st, name))
            im = np.asarray(_stim_field(st, "im"))
            d[f"im{i}"] = im if im.flags.f_contiguous else np.asfortranarray(im)
            m = self.matrix(i)
            if self.double and im.dtype == np.float32:
                d[f"mat{i}"] = m
            if pruned:
                keep, mat = self._prune(i)
                d[f"keep{i}"] = keep
                if mat is not m:
                    d[f"pmat{i}"] = mat
        return d

    @classmethod
    def from_arrays(cls, d) -> "StimOperator":
        """The operator back from :meth:`arrays`' dict (the arrays may be np.memmap: nothing is
        copied when they are laid out as arrays() gives them). A dict without 'keep{i}'
        (``arrays(pruned=False)``, or made before the pruned frames existed) gives an operator
        that makes them at the first use."""
        stim, mats, pruned = [], [], []
        i = 1
        while f"im{i}" in d:
            stim.append(MatStruct(x=d[f"x{i}"], y=d[f"y{i}"], t=d[f"t{i}"], im=d[f"im{i}"]))
            mats.append(d.get(f"mat{i}"))
            keep = d.get(f"keep{i}")
            pruned.append(None if keep is None else (keep, d.get(f"pmat{i}")))
            i += 1
        if not stim:
            raise ValueError("StimOperator.from_arrays: no 'im1' (not an arrays() dict)")
        return cls(stim, double=any(m is not None for m in mats), _mats=mats, _pruned=pruned)


def clear_caches():
    """Empty the fitting core's caches (the driver calls this when a job ends). The core keeps
    no process-wide cache -- since 2026-12-02 the double-precision copies of the stimulus belong
    to the caller's :class:`StimOperator` (:func:`prepare_stim`), not to a process-wide cache
    (which had kept up to ~1.7 GB in the GUI process and ~210 MB in each worker) --, so there is
    nothing to empty. What the lean objective keeps across voxels (since 2026-12-03: the pruned
    frames, the separable grid, each fit's matrices and HRF: lean.py) belongs to the operator
    too -- a few entries per operator, keyed by every input they depend on, gone with the
    operator when the job ends. A process-wide cache added later must be registered in
    core/memo.py and listed in ``_MEMO_NAMES``, which this empties."""
    if not _MEMO_NAMES:
        return
    from ...core import memo
    for name in _MEMO_NAMES:
        cache = memo.registered().get(name)
        if cache is not None:
            cache.clear()


#: The registered memo caches of the fitting core that :func:`clear_caches` empties (none).
_MEMO_NAMES: tuple = ()


# ----------------------------------------------------------------------------------------------
# RFs and convolutions
# ----------------------------------------------------------------------------------------------
def gaussian_rf(stim_x, stim_y, x, y, s):
    """``exp(-(((stimX-x).^2)/(2*(s^2))+((stimY-y).^2)/(2*(s^2))))`` -- makeRFGaussian's
    formula, which the models with a surround use for it too. ``x``, ``y``, ``s`` scalars (an
    nx x ny RF) or arrays of B values (B x nx x ny)."""
    X = np.asarray(stim_x, dtype=float)
    Y = np.asarray(stim_y, dtype=float)
    x, y, s = (np.asarray(v, dtype=float) for v in (x, y, s))
    if x.ndim == 0 and y.ndim == 0 and s.ndim == 0:
        d = 2 * (s ** 2)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.exp(-(((X - x) ** 2) / d + ((Y - y) ** 2) / d))
    x, y, s = np.broadcast_arrays(x.ravel(), y.ravel(), s.ravel())
    d = (2 * (s ** 2))[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.exp(-(((X[None] - x[:, None, None]) ** 2) / d
                        + ((Y[None] - y[:, None, None]) ** 2) / d))


def make_rf_gaussian(p, fit_params):
    """pRFFit.m's ``rfModel = makeRFGaussian(params,fitParams)``: the Gaussian of ``p.x``,
    ``p.y``, ``p.std`` on the stimulus grid ``fitParams.stimX`` / ``stimY``."""
    return gaussian_rf(_get(fit_params, "stimX"), _get(fit_params, "stimY"), _get(p, "x"),
                       _get(p, "y"), _get(p, "std"))


def elliptical_rf(stim_x, stim_y, x, y, s, ratio, theta):
    """The RF of the port's 'gaussian-elliptical' (pRF_elliptical; no MATLAB file): the
    elliptical Gaussian of AFNI's Conv_PRF_6 v1.2 as its documentation defines it, in degrees,
    ``exp(-(u^2/(2*(ratio*s)^2) + v^2/(2*s^2)))`` with ``u = dx*cos(theta) + dy*sin(theta)``,
    ``v = -dx*sin(theta) + dy*cos(theta)``, ``dx = stimX - x``, ``dy = stimY - y``: ``s`` the
    SD along the minor axis (Conv_PRF_6's sigma), ``ratio`` the SD along the major axis over
    ``s`` (its sigrat), ``theta`` the counter-clockwise angle of the major axis from +x, radians (x
    right, y up: the direction (cos(theta), sin(theta)) is the major axis). ``x``, ``y``, ``s``,
    ``ratio``, ``theta`` scalars (an RF of the grid's shape, nx x ny for pRFFit's stimX / stimY)
    or arrays of B values (B x the grid's shape), as :func:`gaussian_rf`; the grid may be any
    shape (lean.py passes the kept pixels' coordinates).

    Bit for bit :func:`gaussian_rf` where ``ratio`` is 1 and ``theta`` 0: cos(0) = 1 and sin(0) =
    0 exactly, so ``u = dx*1`` and ``v = dy*1`` are dx and dy, ``ratio*s`` is s, and the rest is
    gaussian_rf's arithmetic in its order (``d1 = 2*((ratio*s)^2)``, ``d2 = 2*(s^2)``). Where
    sin(theta) is exactly 0 the cross terms are left out -- an infinite dx or dy times 0 would be
    NaN where gaussian_rf gives 0 --, so non-finite parameters give what gaussian_rf gives there
    (NaN propagates; an infinite centre or width: 0 or 1; s = 0: 0, NaN at a pixel on the
    centre); floating-point exceptions are quiet, as gaussian_rf's."""
    X = np.asarray(stim_x, dtype=float)
    Y = np.asarray(stim_y, dtype=float)
    x, y, s, ratio, theta = (np.asarray(v, dtype=float) for v in (x, y, s, ratio, theta))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if x.ndim == 0 and y.ndim == 0 and s.ndim == 0 and ratio.ndim == 0 and theta.ndim == 0:
            c, sn = np.cos(theta), np.sin(theta)
            dx = X - x
            dy = Y - y
            if sn == 0:
                u = dx * c
                v = dy * c
            else:
                u = dx * c + dy * sn
                v = dy * c - dx * sn
            # (np.asarray: an array's ** 2 is np.square, as gaussian_rf's s ** 2 -- a numpy
            # scalar's would be C's pow)
            d1 = 2 * (np.asarray(ratio * s) ** 2)
            d2 = 2 * (s ** 2)
            return np.exp(-((u ** 2) / d1 + (v ** 2) / d2))
        x, y, s, ratio, theta = np.broadcast_arrays(x.ravel(), y.ravel(), s.ravel(), ratio.ravel(),
                                                    theta.ravel())
        lead = (slice(None),) + (None,) * X.ndim          # B values against the grid's axes
        c = np.cos(theta)
        sn = np.sin(theta)
        dx = X[None] - x[lead]
        dy = Y[None] - y[lead]
        u = dx * c[lead]
        v = dy * c[lead]
        cross = sn != 0
        if np.any(cross):
            k = np.flatnonzero(cross)
            snk = sn[k][lead]
            u[k] = u[k] + dy[k] * snk
            v[k] = v[k] - dx[k] * snk
        d1 = (2 * ((ratio * s) ** 2))[lead]
        d2 = (2 * (s ** 2))[lead]
        return np.exp(-((u ** 2) / d1 + (v ** 2) / d2))


def stimulus_pixel(fp) -> float:
    """One stimulus pixel, in degrees: the smallest spacing of the stimulus grid -- of its x and
    of its y coordinates (pixel to pixel along each image axis), over every run of fitParams'
    ``stim`` (pRFFit computes every run's products with the first run's stimX / stimY; else, with
    no stim, fitParams' stimX / stimY) -- for the user's stimulus images (192 x 108 pixels at
    the drawn pixels' centres, the reader's default since 2026-12-08: 0.148732 deg apart in x and
    y, mgl's default square pixels) 0.148732 deg (on MATLAB's grid, stimulus.py
    MATLAB_STIM_COORDINATES / matlab=True: x 0.14993 and y 0.15166 apart, 0.14993). 0 when no
    axis has two pixels.
    pRF_elliptical's default minimum of rfWidth (the user's decision of 2026-12-03)."""
    runs = _cell_list(_get(fp, "stim"))
    grids = [(_get(st, "x"), _get(st, "y")) for st in runs] or [(_get(fp, "stimX"),
                                                                 _get(fp, "stimY"))]
    best = np.inf
    for grid in grids:
        for g in grid:
            if g is None:
                continue
            a = np.asarray(g, dtype=float)
            for axis in range(a.ndim):
                if a.shape[axis] < 2:
                    continue
                d = np.abs(np.diff(a, axis=axis)).ravel()
                d = d[np.isfinite(d) & (d > 0)]            # (an ndgrid's other axis: exact copies)
                if d.size:
                    best = min(best, float(d.min()))
    return best if np.isfinite(best) else 0.0


def convolve_model_with_stimulus(op: StimOperator, rf, i: int, n_frames=None) -> np.ndarray:
    """The model files' ``convolveModelWithStimulus(rfModel,stim{i},nFrames)``: B x n, the RF
    times each stimulus frame. ``n_frames`` None: ``zeros(1,nStimFrames)`` (pRF_gaussian,
    pRF_css, pRF_diffGaussian, pRF_divGaussian, pRF_divNorm); a number: ``zeros(1,nFrames)``
    filled at 1:nStimFrames (pRF_gaussianhdr, pRF_DoG_CSS) -- longer than the stimulus when
    nFrames is, MATLAB growing the array when it is shorter."""
    resp = op.response(i, rf)
    if n_frames is not None:
        n_frames = int(n_frames)
        if n_frames > resp.shape[1]:
            resp = np.concatenate([resp, np.zeros((resp.shape[0], n_frames - resp.shape[1]))],
                                  axis=1)
    return resp


def convolve_model_response_with_hrf(model, hrf) -> np.ndarray:
    """``convolveModelResponseWithHRF(modelTimecourse,hrf)``: ``conv(m, hrf.hrf)`` cut to the
    length of ``m`` -- for each row of a B x n batch (or one 1-D series)."""
    m = np.asarray(model, dtype=float)
    vec = m.ndim == 1
    if vec:
        m = m[None, :]
    h = np.asarray(_get(hrf, "hrf"), dtype=float).ravel()
    n = m.shape[1]
    out = np.zeros_like(m)
    with np.errstate(invalid="ignore", over="ignore"):      # (Inf * 0: NaN, as MATLAB's conv)
        for j in range(min(h.size, n)):
            out[:, j:] += m[:, :n - j] * h[j]
    return out[0] if vec else out


# ----------------------------------------------------------------------------------------------
# the model files
# ----------------------------------------------------------------------------------------------
class Model:
    """One model file (models/pRF_*.m). Subclasses define ``param_names``, ``descriptions``,
    ``inc_dec``, ``param_min``, ``param_max`` (None where the file sets none), :meth:`limits`
    (minParams, maxParams, initParams from the stimulus extents), :meth:`fields` (the model's
    own fields of ``p``) and the pieces of the file's getModelResponse -- its formula, written
    once: :meth:`surround_std` (a second Gaussian RF), :meth:`n_alloc` (the frames allocated),
    ``hrf_first`` (the HRF convolution before the nonlinearity, else after it), ``hrf_fitted``
    (the HRF among the fitted parameters), :meth:`combine` (the nonlinearity: how the stimulus
    responses make the response) and :meth:`junk` (the junk frames dropped).
    :meth:`get_model_response` runs them in the file's order; the lean objective of the
    nonlinear fits (lean.py) runs the same pieces, the linear ones as matrices.

    Hooks for the port's own pRF_elliptical (module docstring), whose defaults keep every model
    file bit for bit what it was: :meth:`rf` (the RF from ``p``: makeRFGaussian),
    ``separable_rf`` (True: lean.py may build the RF separably), :meth:`rf_widths` (the SDs the
    RF divides by: [p.std]), :meth:`unround_constraints` (nothing: setFitParams' rounding of the
    constraints stands), :meth:`canonical_params` (the fit's parameters as they are),
    :meth:`start_candidates` (None: the optimizer starts at the prefit's point),
    ``extra_overlays`` (none) and :meth:`overlay_values` (rfHalfWidth = the width, fit.std)."""

    name = ""
    param_names: tuple = ()
    descriptions: tuple = ()
    inc_dec: tuple = ()
    param_min: tuple | None = ()
    param_max: tuple | None = ()
    #: the HRF convolution comes before the model's nonlinearity (each stimulus response
    #: convolved, then combined: pRF_DoG_CSS, pRF_divNorm), else after it
    hrf_first = False
    #: the HRF's parameters are fitted (pRF_gaussianhdr), else the HRF is fitParams'
    hrf_fitted = False
    #: the RF is a circular Gaussian of p.x, p.y, p.std (and the surround's, :meth:`surround_std`)
    #: -- :meth:`rf` is makeRFGaussian --, which lean.py builds separably on a separable grid;
    #: False: lean.py builds it with :meth:`rf` (pRF_elliptical)
    separable_rf = True
    #: the overlays the model adds to pRF.m's four (r2, polarAngle, eccentricity, rfHalfWidth),
    #: in the driver's order; their values: :meth:`overlay_values`
    extra_overlays: tuple = ()
    #: the model contains pRF_gaussian -- the circular Gaussian -- as a special case: at the
    #: point :meth:`nested_params` gives, its time course is the Gaussian's up to scale and offset
    #: (the port's own nested start, :func:`nested_point`); False: it does not (pRF_gaussian
    #: itself, which is the Gaussian: nothing to nest)
    nests_gaussian = False
    #: the HRF is fitParams' canonicalFunction / canonicalParams where fitParams has them (a
    #: script's: MATLAB's mlrRunPRF.m sets 'rmHrfTwoGammas'): pRF_gaussian's getFitParams passes
    #: them, the other model files ignore them (their HRF is the gamma of timelag, tau, ...) -- the
    #: nested start's Gaussian takes the model's HRF (fit.nested_fit_type_params)
    uses_canonical_function = False

    # the RF, and the hooks of pRF_elliptical (the defaults: every model file's)
    def rf(self, fp, p):
        """pRFFit's ``rfModel`` for the parameters ``p`` (getFitParams' struct; a batch's fields
        give B RFs) on fitParams' ``stimX`` / ``stimY``: makeRFGaussian -- what pRFFit's
        getModelResidual computes for every model file (:func:`make_rf_gaussian`, the same call).
        pRF_elliptical: :func:`elliptical_rf`."""
        return make_rf_gaussian(p, fp)

    def rf_widths(self, p) -> list:
        """The SDs whose ``2*sd^2`` :meth:`rf` divides by: [p.std]. lean.py uses the RF of a
        model that is not separable (``separable_rf`` False) on the kept pixels only where each
        gives a positive, finite ``2*sd^2`` -- the RF then has no NaN at any pixel, dropped ones
        included. pRF_elliptical: [p.std, p.sigmaRatio*p.std] (the minor and major SDs)."""
        return [_get(p, "std")]

    def canonical_params(self, params):
        """The canonical form of a fit's parameters, which pRFFit takes for the optimizer's
        result before it computes what it reports (getFitParams, getModelResidual, r2): here
        ``params`` itself, the same object. pRF_elliptical: a copy with sigmaRatio >= 1 and theta
        in [-pi/2, pi/2) (the same ellipse)."""
        return params

    def unround_constraints(self, fp, min_params, max_params):
        """setFitParams rounds the constraints setParams made to 0.1 (``round(x*10)/10``,
        MATLAB's, for every model file); this puts back the model's own values that must not be
        rounded, from ``min_params`` / ``max_params`` (setParams' minParams / maxParams before
        the rounding) into ``fp``: here nothing. pRF_elliptical: rfWidth's minimum, one stimulus
        pixel (0.148732 deg -- 0.14993 on MATLAB's grid -- would be rounded to 0.1)."""

    def start_candidates(self, init, lower=None):
        """Start points for the nonlinear fit from the prefit's start ``init`` (a parameter
        vector), of which pRFFit starts the optimizer at the one with the best objective value:
        None here -- the optimizer starts at the prefit's point, as MATLAB's. ``lower``: the
        minParams of an algorithm with constraints (levenberg-marquardt, nelder-mead-bnd), None
        for one without. pRF_elliptical: the shape grid (its docstring)."""
        return None

    def overlay_values(self, params, polar_angle) -> dict:
        """The overlay values of one fit -- 'rfHalfWidth' and each of ``extra_overlays`` --
        from its (canonical) parameter vector ``params`` and its polarAngle (radians, cart2pol's
        ``atan2(y, x)``): here ``{'rfHalfWidth': params[2]}``, the width -- what pRF.m stores
        (fit.std)."""
        return {"rfHalfWidth": float(np.asarray(params, dtype=float).ravel()[2])}

    def nested_params(self, gauss, init):
        """The port's nested start (:func:`nested_point`, which checks the frames and calls
        this): the model's parameter vector at which its time course is pRF_gaussian's with the
        parameters ``gauss`` = [x y rfWidth] (rfWidth >= 0) up to scale and offset, the model's
        other parameters at their start values ``init`` (its initParams) where they do not
        matter there -- or None when the model does not contain the Gaussian (``nests_gaussian``
        False: here). Each model's point: its class (docs/differences.md, "the port's own option
        nestedStart")."""
        return None

    # setParams
    def set_params(self, fp):
        """``fitParams = <model>('setParams', fitParams)``: modifies and returns ``fp``."""
        fp.paramNames = list(self.param_names)
        fp.paramDescriptions = list(self.descriptions)
        fp.paramIncDec = np.asarray(self.inc_dec, dtype=float).reshape(1, -1)
        if self.param_min is not None:
            fp.paramMin = np.asarray(self.param_min, dtype=float).reshape(1, -1)
        if self.param_max is not None:
            fp.paramMax = np.asarray(self.param_max, dtype=float).reshape(1, -1)
        ext = _row(fp.stimExtents)
        lo, hi, init = self.limits(fp, ext)
        fp.minParams = np.asarray(lo, dtype=float).reshape(1, -1)
        fp.maxParams = np.asarray(hi, dtype=float).reshape(1, -1)
        fp.initParams = np.asarray(init, dtype=float).reshape(1, -1)
        return fp

    def limits(self, fp, ext):
        raise NotImplementedError

    # getFitParams
    def get_fit_params(self, fp, params) -> MatStruct:
        """``p = <model>('getFitParams', fitParams, params)``. ``params`` one parameter vector
        (scalar fields) -- a row, a column (pRF.m passes ``rawParams(:,1)``: MATLAB's
        ``params(k)`` indexes either) or 1-D -- or a B x nParams batch (fields of B values; the
        HRF parameters must then be the same in every row: the prefit's)."""
        P = np.asarray(params, dtype=float)
        if P.ndim == 2 and (P.shape[0] == 1 or P.shape[1] == 1):
            P = P.ravel()                                # a row or a column is one vector
        batch = P.ndim == 2
        if P.ndim == 1:
            col = lambda k: float(P[k]) if k < P.size else _index_error(k + 1, P.size)  # noqa: E731
        else:
            col = lambda k: P[:, k] if k < P.shape[1] else _index_error(k + 1, P.shape[1])  # noqa: E731
        p = MatStruct()
        p.rfType = _get(fp, "rfType")
        p.x = col(0)
        p.y = col(1)
        p.std = col(2)
        self.fields(p, col)
        p.canonical = self.canonical(fp, col, batch)
        return p

    def fields(self, p, col):
        pass

    def canonical(self, fp, col, batch) -> MatStruct:
        """The ``p.canonical`` of the files with a fixed HRF (pRF_gaussian also passes
        ``canonicalFunction`` / ``canonicalParams`` when fitParams has them). Every field is
        copied as it is -- MATLAB's ``[]`` (None) too: pRFGUI's amplitudeRatio, timelag2, tau2
        and exponent2 while diffOfGamma is off, which getGammaHRF then never reads --; a
        missing field is MATLAB's error."""
        c = MatStruct()
        c.type = "gamma"
        c.lengthInSeconds = 25.0
        c.timelag = _need(fp, "timelag")
        c.tau = _need(fp, "tau")
        c.exponent = _need(fp, "exponent")
        c.offset = 0.0
        c.diffOfGamma = _need(fp, "diffOfGamma")
        c.amplitudeRatio = _need(fp, "amplitudeRatio")
        c.timelag2 = _need(fp, "timelag2")
        c.tau2 = _need(fp, "tau2")
        c.exponent2 = _need(fp, "exponent2")
        c.offset2 = 0.0
        return c

    # getModelResponse
    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        """``<model>('getModelResponse', fitParams, rfModel, hrf, p, i)``: run ``i``'s model
        time course(s), B x frames -- the RF (and the surround's, :meth:`surround_std`) times
        each stimulus frame (:meth:`n_alloc` frames: :meth:`drives`), then :meth:`respond`.
        ``matlab``: the file's own frame count and (pRF_DoG_CSS) power; ``literal_power``:
        pRF_DoG_CSS's power, the file's formula (None: the module switch
        :data:`DOG_CSS_LITERAL_POWER`) -- the other models ignore it."""
        drives = self.drives(fp, rf, p, i, op, matlab)
        return self.respond(fp, drives, hrf, p, i, matlab=matlab, literal_power=literal_power)

    def drives(self, fp, rf, p, i, op, matlab=False) -> list:
        """The stimulus responses of run ``i`` (B x frames each, :meth:`n_alloc` frames): the
        RF's and, for a model with a surround (:meth:`surround_std`), the surround Gaussian's,
        times each stimulus frame -- the first half of :meth:`get_model_response`, which
        :meth:`respond` completes with an HRF. pRFFit's prefit with the GLMsingle library
        (fit.py) computes them once per grid point and responds with each of the 20 HRFs."""
        rfs = [rf]
        s2 = self.surround_std(p)
        if s2 is not None:
            rfs.append(gaussian_rf(fp.stimX, fp.stimY, p.x, p.y, s2))
        n = self.n_alloc(fp, i, op, matlab)
        return [convolve_model_with_stimulus(op, r, i, n) for r in rfs]

    def respond(self, fp, drives, hrf, p, i, *, matlab=False, literal_power=None):
        """What the file does with its stimulus responses ``drives`` (the centre's, and the
        surround's; B x frames each): :meth:`before` each, :meth:`combine`, :meth:`after`.
        ``hrf``: the HRF (a struct with an ``hrf`` row) -- fitParams' canonical, or with
        hrfType 'GLMsingle library' one of the library's kernels (hrflibrary.py), which enters
        exactly where the canonical one does (before the nonlinearity for the ``hrf_first``
        models, after it for the others). ``drives`` is not changed (the prefit with the
        library responds to the same drives with each HRF). ``matlab``: the file's own junk
        frames (:meth:`junk`) and, for pRF_DoG_CSS, its power."""
        drives = [self.before(d, hrf) for d in drives]
        return self.after(fp, self.combine(fp, drives, p, matlab, literal_power), hrf, i,
                          matlab)

    def before(self, x, hrf):
        """The steps before the nonlinearity: the HRF convolution when ``hrf_first``."""
        return convolve_model_response_with_hrf(x, hrf) if self.hrf_first else x

    def after(self, fp, x, hrf, i, matlab=False):
        """The steps after the nonlinearity: the HRF convolution (unless ``hrf_first``), then
        the junk frames dropped (:meth:`drop_junk`; ``matlab``: the file's own count)."""
        if not self.hrf_first:
            x = convolve_model_response_with_hrf(x, hrf)
        return self.drop_junk(fp, x, i, matlab)

    def drop_junk(self, fp, x, i, matlab=False):
        """``thisModelResponse(junk+1:end)`` with :meth:`junk`'s count (nothing when None)."""
        k = self.junk(fp, i, matlab)
        return x if k is None else _drop(x, k)

    # the formula's pieces (the defaults: pRF_gaussian's)
    def surround_std(self, p):
        """The std of the model's second (surround) Gaussian RF, from ``p``; None: no
        surround."""
        return None

    def n_alloc(self, fp, i, op, matlab):
        """convolveModelWithStimulus' ``nFrames`` for run ``i``: None (the stimulus' frames)
        or a number (:func:`convolve_model_with_stimulus`)."""
        return None

    def combine(self, fp, drives, p, matlab=False, literal_power=None):
        """The model's nonlinearity: its response from the stimulus responses ``drives`` (B x
        frames each, convolved with the HRF when ``hrf_first``)."""
        return drives[0]

    def junk(self, fp, i, matlab=False):
        """How many junk frames the model drops from run ``i``'s response (None: none). By
        default -- every model, MATLAB's files and the port's own -- the run's
        ``concatInfo.totalJunkedFrames(i)`` (:func:`total_junked_frames`): the volumes of the
        run's stimfile before its first frame of data, which the stimulus images cover and the
        data do not. ``matlab``: the file's own rule (:meth:`file_junk`), on which MATLAB's
        model files disagree -- pRF_gaussian drops none (its line is commented out, "Maybe
        uncomment this later"), pRF_css / pRF_diffGaussian / pRF_divGaussian drop
        ``junkFrames(i)`` of a concatenation, pRF_gaussianhdr / pRF_DoG_CSS / pRF_divNorm (and
        pRFModelTemplate) ``totalJunkedFrames(i)`` -- so that on runs with junk frames
        pRF_gaussian's model is shifted by them (its first sample NaN: resampled from before the
        stimulus' first time) and the junkFrames rule drops none for a concatenation of averages
        (their junkFrames 0). docs/differences.md, "pRF analysis (v2)"."""
        if matlab:
            return self.file_junk(fp, i)
        return total_junked_frames(fp, i)

    def file_junk(self, fp, i):
        """The model file's own count of junk frames dropped from run ``i``'s response (what
        :meth:`junk` gives with ``matlab``); None: none -- pRF_gaussian's (and pRF_elliptical's,
        which is pRF_gaussian's model with another RF)."""
        return None


def total_junked_frames(fp, i) -> int:
    """The port's junk frames of run ``i`` (every model's, :meth:`Model.junk`):
    ``fitParams.concatInfo.totalJunkedFrames(i)`` -- 0 when concatInfo has no totalJunkedFrames
    or an empty one (viewGet's own default: no frame junked), its one value for every run when it
    holds one (pRFFit's concatInfo of a scan), MATLAB's index error past the end of a longer one.
    The count per case (pRFFit's concatInfo: driver.first_fit_concat_info, fit.voxel_concat_info):
    a scan that is no concatenation -- its totalJunkedFrames (an average's: the junk frames
    averageTSeries dropped) plus its own junkFrames, which pRFFit adds once
    (totalJunkedFramesIncludesJunked); a concatenation -- concatTSeries' per run, each run's
    junkFrames plus the frames junked before it (a run that is an average: averageTSeries'
    count), the concatenation's own junkFrames 0. In each case the volumes of the run's stimfile
    before the run's first frame of data -- mrTools' convention, which getStimvol uses too (it
    takes the same count off each run's events)."""
    a = _get(_ci(fp), "totalJunkedFrames")
    if a is None or np.size(a) == 0:
        return 0
    if np.size(a) == 1:
        return int(np.asarray(a, dtype=float).ravel()[0])
    return _ci_item(fp, "totalJunkedFrames", i)


def _index_error(k, n):
    raise IndexError(f"Index exceeds the number of array elements. Index must not exceed {n}.")


def _ci(fp):
    return _get(fp, "concatInfo")


def _is_concat(fp) -> bool:
    v = _get(_ci(fp), "isConcat")
    return bool(np.asarray(v).ravel()[0]) if v is not None and np.size(v) else False


def _ci_item(fp, name, i) -> int:
    """``fitParams.concatInfo.<name>(i)`` as an int (MATLAB's index error past the end)."""
    a = np.asarray(_get(_ci(fp), name), dtype=float).ravel()
    if i - 1 >= a.size:
        _index_error(i, a.size)
    return int(a[i - 1])


def _run_transition(fp):
    rt = np.asarray(_get(_ci(fp), "runTransition"), dtype=float)
    return rt.reshape(-1, 2) if rt.size else rt.reshape(0, 2)


def _drop(resp, k):
    """``thisModelResponse(k+1:end)``."""
    return resp[:, int(k):]


def _at_gaussian(init, gauss):
    """A copy of the start vector ``init`` with x, y and the width of ``gauss`` (the nested
    start's base: :meth:`Model.nested_params`)."""
    P = np.array(_row(init), dtype=float)
    P[:3] = _row(gauss)[:3]
    return P


def _alloc_frames(fp, i, op, matlab):
    """pRF_gaussianhdr's / pRF_DoG_CSS's ``nFrames = fitParams.concatInfo.runTransition(i,2)``:
    the END of run i in the concatenation -- right for one run, but for run 2 and on of a
    concatenation the model gets that many frames (zeros after the stimulus), its length no
    longer the run's, and getModelResidual's resample then indexes past the end of stimT: MATLAB
    stops there ("Index exceeds the number of array elements"). Fixed: the run's own frame count
    (``runTransition(i,2)-runTransition(i,1)+1``; the same for a single scan); ``matlab=True``
    keeps MATLAB's."""
    rt = _run_transition(fp)
    if matlab:
        return int(rt[i - 1, 1])
    return int(rt[i - 1, 1] - rt[i - 1, 0] + 1)


class _Gaussian(Model):
    name = "pRF_gaussian"
    param_names = ("x", "y", "rfWidth")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)")
    inc_dec = (1, 1, 1)
    param_min = (-np.inf, -np.inf, 0)
    param_max = (np.inf, np.inf, np.inf)
    uses_canonical_function = True              # (:meth:`canonical`; pRF_elliptical inherits it)

    def limits(self, fp, ext):
        return [ext[0], ext[1], 0], [ext[2], ext[3], np.inf], [0, 0, 4]

    def canonical(self, fp, col, batch):
        c = MatStruct()
        if _get(fp, "canonicalFunction") is not None:
            c.function = _get(fp, "canonicalFunction")
            c.params = _get(fp, "canonicalParams")
        base = Model.canonical(self, fp, col, batch)
        for k, v in base.items():
            c[k] = v
        return c

    # getModelResponse: the RF times the stimulus, convolved with the HRF, the run's
    # totalJunkedFrames dropped (Model.junk; the file drops none -- thisModelResponse(1:end) when
    # isConcat --: Model.file_junk, matlab=True) -- Model's defaults


class _GaussianHdr(Model):
    name = "pRF_gaussianhdr"
    param_names = ("x", "y", "rfWidth", "timelag", "tau")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)",
                    "Time before start of rise of hemodynamic function",
                    "Width of the hemodynamic function (tau parameter of gamma)")
    inc_dec = (1, 1, 1, 0.1, 0.5)
    param_min = (-np.inf, -np.inf, 0, 0, 0)
    param_max = (np.inf, np.inf, np.inf, np.inf, np.inf)
    hrf_fitted = True
    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: x, y, rfWidth the Gaussian's, the HRF's parameters at their
        start values -- fitParams' timelag and tau (and with diffOfGamma amplitudeRatio,
        timelag2, tau2): the canonical HRF the Gaussian is fitted with. (hrfType 'GLMsingle
        library' is refused for this model.)"""
        return _at_gaussian(init, gauss)

    def set_params(self, fp):
        Model.set_params(self, fp)
        if _flag(fp, "diffOfGamma"):
            fp.paramNames = fp.paramNames + ["amp2", "timelag2", "tau2"]
            fp.paramDescriptions = fp.paramDescriptions + [
                "Amplitude of second gamma for HDR", "Timelag for second gamma for HDR",
                "tau for second gamma for HDR"]
            fp.paramIncDec = np.concatenate([_row(fp.paramIncDec), [0.1, 0.1, 0.5]]).reshape(1, -1)
            fp.paramMin = np.concatenate([_row(fp.paramMin), [0, 0, 0]]).reshape(1, -1)
            fp.paramMax = np.concatenate([_row(fp.paramMax), [np.inf] * 3]).reshape(1, -1)
            fp.minParams = np.concatenate([_row(fp.minParams), [0, 0, 0]]).reshape(1, -1)
            fp.maxParams = np.concatenate([_row(fp.maxParams), [np.inf, 6, np.inf]]).reshape(1, -1)
            fp.initParams = np.concatenate([_row(fp.initParams), [
                _scalar(fp.amplitudeRatio), _scalar(fp.timelag2), _scalar(fp.tau2)]]).reshape(1, -1)
        return fp

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 0, 0], [ext[2], ext[3], np.inf, 3, np.inf],
                [0, 0, 4, _scalar(fp.timelag), _scalar(fp.tau)])

    def canonical(self, fp, col, batch):
        c = MatStruct()
        c.type = "gamma"
        c.lengthInSeconds = 25.0
        c.timelag = col(3)
        c.tau = col(4)
        c.exponent = _need(fp, "exponent")
        c.offset = 0.0
        c.diffOfGamma = _need(fp, "diffOfGamma")
        if _flag(fp, "diffOfGamma"):
            c.amplitudeRatio = col(5)
            c.timelag2 = col(6)
            c.tau2 = col(7)
            c.exponent2 = _need(fp, "exponent2")
            c.offset2 = 0.0
        return c

    # getModelResponse: the RF times the stimulus in nFrames = runTransition(i,2) frames (the
    # run's own count unless matlab: _alloc_frames), convolved with the HRF, totalJunkedFrames
    # dropped (the file's rule too)
    def n_alloc(self, fp, i, op, matlab):
        return _alloc_frames(fp, i, op, matlab)

    def file_junk(self, fp, i):
        return _ci_item(fp, "totalJunkedFrames", i)


class _CSS(Model):
    name = "pRF_css"
    param_names = ("x", "y", "rfWidth", "css")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)",
                    "Spatial summation exponent")
    inc_dec = (1, 1, 1, 1)
    param_min = (-np.inf, -np.inf, 0, 0)
    param_max = (np.inf, np.inf, np.inf, np.inf)

    def limits(self, fp, ext):
        return [ext[0], ext[1], 0, 0], [ext[2], ext[3], np.inf, 5], [0, 0, 4, 1]

    def fields(self, p, col):
        p.css = col(3)

    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: the exponent 1 (``power(x, 1)`` is x)."""
        P = _at_gaussian(init, gauss)
        P[3] = 1.0
        return P

    # getModelResponse: the RF times the stimulus raised to the css exponent (rfType
    # 'gaussian-css' only), convolved with the HRF, the run's totalJunkedFrames dropped (Model.junk;
    # the file drops junkFrames(i) when isConcat: file_junk, matlab=True)
    def combine(self, fp, drives, p, matlab=False, literal_power=None):
        resp = drives[0]
        if _get(fp, "rfType") == "gaussian-css":
            # if ~isnan(thisModelResponse): true only when no value is NaN
            ok = ~np.any(np.isnan(resp), axis=1)
            css = np.broadcast_to(np.asarray(p.css, dtype=float).reshape(-1, 1),
                                  (resp.shape[0], 1))
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                powered = np.power(resp, css)
            resp = np.where(ok[:, None], powered, resp)
        return resp

    def file_junk(self, fp, i):
        return _ci_item(fp, "junkFrames", i) if _is_concat(fp) else None


class _DiffGaussian(Model):
    name = "pRF_diffGaussian"
    param_names = ("x", "y", "rfWidth", "surroundRatio", "centerGain", "surroundGain")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)",
                    "Ratio of surround width to center width", "Center Gain", "Surround Gain")
    inc_dec = (1, 1, 1, 1, 1, 1)
    param_min = (-np.inf, -np.inf, 0, 0, -np.inf, -np.inf)
    param_max = (np.inf,) * 6

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 1, 0, 0], [ext[2], ext[3], np.inf, np.inf, np.inf, np.inf],
                [0, 0, 4, 2, 1, 1])

    def fields(self, p, col):
        p.stdRatio = col(3)
        p.B1 = col(4)
        p.B2 = col(5)

    # getModelResponse: centre minus surround (std*stdRatio), each times the stimulus and
    # weighted, convolved with the HRF, the run's totalJunkedFrames dropped (Model.junk; the file
    # drops junkFrames(i) when isConcat: file_junk, matlab=True)
    def surround_std(self, p):
        return np.asarray(p.std, dtype=float) * np.asarray(p.stdRatio, dtype=float)

    def combine(self, fp, drives, p, matlab=False, literal_power=None):
        r_plus, r_minus = drives
        b1 = np.asarray(p.B1, dtype=float).reshape(-1, 1)
        b2 = np.asarray(p.B2, dtype=float).reshape(-1, 1)
        return r_plus * b1 - r_minus * b2

    def file_junk(self, fp, i):
        return _ci_item(fp, "junkFrames", i) if _is_concat(fp) else None

    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: the surround gain 0 (``rPlus*B1 - rMinus*0``: the centre times
        B1), the centre gain and the surround ratio at their start values (1, 2); None for a
        start centre gain that is not positive (the Gaussian negated or 0)."""
        P = _at_gaussian(init, gauss)
        if not P[4] > 0:
            return None
        P[5] = 0.0
        return P


class _DivGaussian(Model):
    name = "pRF_divGaussian"
    param_names = ("x", "y", "rfWidth", "surroundRatio", "surroundGain")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)",
                    "Ratio of surround width to center width", "Surround Gain")
    inc_dec = (1, 1, 1, 1, 1)
    param_min = (-np.inf, -np.inf, 0, 0, -np.inf)
    # (MATLAB's file: paramMax = [inf inf inf inf -inf] -- the surround gain's maximum -Inf, a
    # typo that only the constraint dialog shows, as minmax=[-Inf -Inf])
    param_max = (np.inf, np.inf, np.inf, np.inf, -np.inf)

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 1, 0], [ext[2], ext[3], np.inf, np.inf, np.inf],
                [0, 0, 4, 2, 1])

    def fields(self, p, col):
        p.stdRatio = col(3)
        p.b1 = col(4)

    # getModelResponse: centre over (1 + gain times surround (std*stdRatio)), each times the
    # stimulus, convolved with the HRF, the run's totalJunkedFrames dropped (Model.junk; the file
    # drops junkFrames(i) when isConcat: file_junk, matlab=True)
    def surround_std(self, p):
        return np.asarray(p.std, dtype=float) * np.asarray(p.stdRatio, dtype=float)

    def combine(self, fp, drives, p, matlab=False, literal_power=None):
        r_plus, r_minus = drives
        b1 = np.asarray(p.b1, dtype=float).reshape(-1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return r_plus / (1 + b1 * r_minus)

    def file_junk(self, fp, i):
        return _ci_item(fp, "junkFrames", i) if _is_concat(fp) else None

    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: the surround gain 0 (``rPlus./(1 + 0*rMinus)`` is rPlus), the
        surround ratio at its start value (2)."""
        P = _at_gaussian(init, gauss)
        P[4] = 0.0
        return P


class _DoGCSS(Model):
    """models/pRF_DoG_CSS.m (what 'gaussian-DoG-CSS' runs: :data:`DOG_CSS_MODEL`): a centre
    and a surround Gaussian, each times the stimulus and convolved with the HRF, weighted (B1,
    B2) and summed -- the drive --, raised to the exponent (the file's ``power(pPlus*p.B1 +
    pMinus*p.B2, p.exp)``), the junk frames dropped. Two fixes: each run of a concatenation is
    given its own frame count (MATLAB's runTransition(i,2): ``matlab=True``,
    :func:`_alloc_frames`), and the power keeps the drive's sign, ``sign(drive)*|drive|^exp``
    (:func:`dog_css_power`), where MATLAB's is complex for a negative drive and a non-integer
    exponent -- the file's formula, NaN there, with ``literal_power`` (None: the module switch
    :data:`DOG_CSS_LITERAL_POWER`) or ``matlab=True``. Its file sets paramMin / paramMax (the
    constraint dialog shows them)."""
    name = "pRF_DoG_CSS"
    param_names = ("x", "y", "rfWidth", "surroundWidth", "centerAmplitude",
                   "surroundAmplitude", "exponent")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)",
                    "RF width of surround pool", "Beta weight amplitude of positive Gaussian",
                    "Beta weight amplitude for negative Gaussian", "Exponent static nonlinearity")
    inc_dec = (1,) * 7
    param_min = (-np.inf, -np.inf, 0, 0, -np.inf, -np.inf, -np.inf)
    param_max = (np.inf,) * 7
    hrf_first = True

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 0, 0, -np.inf, -5], [ext[2], ext[3], np.inf, np.inf, np.inf, 0, 5],
                [0, 0, 4, 4, 1, 0, 1])

    def fields(self, p, col):
        p.std2 = col(3)
        p.B1 = col(4)
        p.B2 = col(5)
        p.exp = col(6)

    # getModelResponse: centre and surround (std2), each times the stimulus in nFrames frames
    # (_alloc_frames) and convolved with the HRF, weighted and summed -- the drive --, raised to
    # the exponent (dog_css_power), totalJunkedFrames dropped (the file's rule too)
    def surround_std(self, p):
        return p.std2

    def n_alloc(self, fp, i, op, matlab):
        return _alloc_frames(fp, i, op, matlab)

    def combine(self, fp, drives, p, matlab=False, literal_power=None):
        p_plus, p_minus = drives
        b1 = np.asarray(p.B1, dtype=float).reshape(-1, 1)
        b2 = np.asarray(p.B2, dtype=float).reshape(-1, 1)
        e = np.asarray(p.exp, dtype=float).reshape(-1, 1)
        literal = bool(matlab) or (DOG_CSS_LITERAL_POWER if literal_power is None
                                   else bool(literal_power))
        return dog_css_power(p_plus * b1 + p_minus * b2, e, literal=literal)

    def file_junk(self, fp, i):
        return _ci_item(fp, "totalJunkedFrames", i)

    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: the surround amplitude 0 and the exponent 1 -- the drive
        ``conv(p+)*B1 + conv(p-)*0`` raised to 1 is the centre's convolved drive times B1, with
        the sign-preserving power and with the file's (an exponent of 1 is an integer: real
        everywhere) --, the centre amplitude and the surround width at their start values (1,
        4). (The start values themselves are B2 = 0 and exponent 1: this model's prefit is the
        Gaussian's.) None for a start centre amplitude that is not positive."""
        P = _at_gaussian(init, gauss)
        if not P[4] > 0:
            return None
        P[5] = 0.0
        P[6] = 1.0
        return P


class _DivNorm(Model):
    name = "pRF_divNorm"
    param_names = ("x", "y", "centerWidth", "surroundWidth", "centerAmplitude",
                   "surroundAmplitude", "actConst", "divConst")
    descriptions = ("RF x position", "RF y position", "RF width of pRF center gaussian (std)",
                    "Width of surround gaussian (std)", "Beta weight amplitude of center Gaussian",
                    "Beta weight amplitude of surround Gaussian", "Activation constant",
                    "Divisive constant")
    inc_dec = (1,) * 8
    # (the file sets no paramMin / paramMax: its lines are commented out)
    param_min = None
    param_max = None
    hrf_first = True

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 0, 0, 0, 0, 0], [ext[2], ext[3]] + [np.inf] * 6,
                [0, 0, 4, 4, 1, 1, 10, 100])

    def fields(self, p, col):
        p.stdSurround = col(3)
        p.gainCenter = col(4)
        p.gainSurround = col(5)
        p.actConst = col(6)
        p.divConst = col(7)

    # getModelResponse: centre and surround (stdSurround), each times the stimulus and convolved
    # with the HRF, divisively normalised, totalJunkedFrames dropped (the file's rule too)
    def surround_std(self, p):
        return p.stdSurround

    def combine(self, fp, drives, p, matlab=False, literal_power=None):
        p_plus, p_minus = drives
        gc, gs, ac, dc = (np.asarray(v, dtype=float).reshape(-1, 1)
                          for v in (p.gainCenter, p.gainSurround, p.actConst, p.divConst))
        with np.errstate(divide="ignore", invalid="ignore"):
            return (gc * p_plus + ac) / (gs * p_minus + dc) - ac / dc

    def file_junk(self, fp, i):
        return _ci_item(fp, "totalJunkedFrames", i)

    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: the surround gain 0 -- ``(gc*p+ + ac)/(0*p- + dc) - ac/dc`` is
        ``(gc/dc)*p+`` to rounding (before the HRF for 'divNorm-neural', after it for
        'divNorm': linear either way) --, centerWidth the Gaussian's width, the surround width,
        centre gain and the two constants at their start values (4, 1, 10, 100). None for a
        start centre gain or divisive constant that is not positive (the Gaussian negated, 0 or
        divided by 0)."""
        P = _at_gaussian(init, gauss)
        if not (P[4] > 0 and P[7] > 0):
            return None
        P[5] = 0.0
        return P


class _DivNormNeural(_DivNorm):
    """The port's own rfType 'divNorm-neural' (no MATLAB file: 'pRF_divNormNeural' is
    mrPyTools' name; the user's decision of 2026-12-04): models/pRF_divNorm.m with the division
    on the neural drives BEFORE the HRF -- the order of Aqil, Knapen & Dumoulin (2021) and of
    prfpy's Norm_Iso2DGaussianModel (the neural time course from the stimulus through the two
    Gaussians, then convolved with the HRF). Per run: the centre's and the surround's
    (stdSurround) unnormalised Gaussians times each stimulus frame, summed over the pixels --
    pRF_divNorm's drives, its frames (``zeros(1,nStimFrames)``) --, divisively normalised,
    ``(gc*p+ + ac)./(gs*p- + dc) - ac/dc``, THEN convolved with the HRF (fitParams' canonical, or
    with hrfType 'GLMsingle library' the voxel's library kernel) and totalJunkedFrames dropped,
    as pRF_divNorm.m drops them. Its parameters -- names, descriptions, the stimulus extents for
    x and y, widths, gains and constants >= 0, initParams [0 0 4 4 1 1 10 100], no paramMin /
    paramMax -- are pRF_divNorm.m's, in pRFv2's units (the drives are sums over pixels; prfpy's
    are integrals, the sum times the pixel's area), and so is what they identify: the time course
    depends on x, y, the two widths, gs/dc and ac/gc (scaleAndOffset absorbs the factor gc/dc and
    the constant). The only difference is ``hrf_first`` False: :meth:`Model.respond` combines the
    raw drives, :meth:`Model.after` convolves. With a stimulus that is never negative the
    denominator is at least dc, so the model has no poles with any HRF -- pRF_divNorm's, whose
    surround drive is convolved first, crosses 0 where the HRF undershoots (the library's
    kernels, the canonical difference of gammas). docs/differences.md, "the port's own rfType
    'divNorm-neural'"."""

    name = "pRF_divNormNeural"
    hrf_first = False

    # getModelResponse: centre and surround (stdSurround), each times the stimulus, divisively
    # normalised, convolved with the HRF, totalJunkedFrames dropped -- _DivNorm's pieces


def _wrap_angle(a, period):
    """``a`` minus the multiple of ``period`` that brings it into [-period/2, period/2) --
    values already there unchanged (so the wrap is idempotent), NaN and Inf as they are."""
    a = np.asarray(a, dtype=float)
    half = period / 2
    out = np.isfinite(a) & ((a < -half) | (a >= half))
    if not np.any(out):
        return a.copy()
    w = np.remainder(a + half, period) - half
    w = np.where(w >= half, w - period, w)          # (remainder can round up to the period)
    w = np.where(w < -half, w + period, w)
    return np.where(out, w, a)


class _Elliptical(_Gaussian):
    """The port's own rfType 'gaussian-elliptical' (no MATLAB file: 'pRF_elliptical' is
    mrPyTools' name; the user's decision of 2026-12-03): Silson, Reynolds, Kravitz & Baker (2018)
    as corrected -- AFNI's Conv_PRF_6 v1.2 shape as its documentation defines it,
    :func:`elliptical_rf` -- in pRFv2's machinery. Parameters x, y, rfWidth (the minor axis' SD:
    Conv_PRF_6's sigma), sigmaRatio (the major SD over the minor: its sigrat) and theta (the major
    axis' counter-clockwise angle from +x, radians). Everything but the RF is pRF_gaussian's --
    the frames, the HRF after the RF (with canonicalFunction / canonicalParams), the junk frames
    (the run's totalJunkedFrames by default; with matlab=True pRF_gaussian.m's rule, none) --, so
    at sigmaRatio 1 and theta 0 it IS pRF_gaussian, bit for bit: its
    initParams(4:end) = [1 0] make the prefit pRF_gaussian's (circles: the prefit grid has no
    shapes, and at sigmaRatio 1 the fit has no gradient in theta), and the shape comes from
    :meth:`start_candidates` (the shape grid) and the nonlinear fit. Its fits are reported in the
    canonical form (:meth:`canonical_params`); its overlays (:meth:`overlay_values`): rfHalfWidth
    the equal-area SD ``rfWidth*sqrt(sigmaRatio)``, sigmaRatio, theta and radialDeviation in
    degrees.

    Its constraints (minParams; levenberg-marquardt and nelder-mead-bnd honour them, pRFv2's
    plain nelder-mead ignores them, as MATLAB's): **rfWidth at least one stimulus pixel**
    (:func:`stimulus_pixel`; the user's decision of 2026-12-03, "Floor at 1 pixel": a needle --
    a minor SD far below a pixel, which noise often gives small pRFs -- becomes an ellipse with a
    minor SD of one pixel), not rounded to 0.1 as setFitParams rounds the others
    (:meth:`unround_constraints`); its paramMin stays 0, the absolute limit, so the constraint
    dialog can lower the floor. **sigmaRatio at least 1**, AFNI's domain (paramMin 1 too): the
    canonical form then never swaps the axes of a bounded fit -- a swap would report rfWidth*R,
    below rfWidth's bound, for an end with R < 1 (with a minimum of 0, as here before 2026-12-03,
    a 0.6-deg circle fitted with rfWidth >= 1 and sigmaRatio <= 1.5 came back with an rfWidth of
    0.35-0.52). At the bound fminsearchbnd's transformation ``sigmaRatio = 1 + z^2`` is flat (z = 0
    is a stationary point of nelder-mead-bnd's objective, not a barrier), and fminsearch's
    initial simplex moves a coordinate that is 0 by only 0.00025: a start exactly at sigmaRatio
    1 usually stays a circle. So :meth:`start_candidates` puts a bounded algorithm's candidates
    :data:`START_MARGIN` above the lower bounds of rfWidth and sigmaRatio -- the circle at
    sigmaRatio 1.1. A simplex that comes down to sigmaRatio 1 from above can still stop there:
    nelder-mead-bnd returns a circle for a few mild ellipses (docs/differences.md, "the port's
    own rfType 'gaussian-elliptical'")."""

    name = "pRF_elliptical"
    param_names = ("x", "y", "rfWidth", "sigmaRatio", "theta")
    descriptions = ("RF x position", "RF y position",
                    "RF width (std of gaussian along its minor axis, Conv_PRF_6's sigma; its "
                    "default minimum is one stimulus pixel, 0 allows needles narrower than a "
                    "pixel)",
                    "Ratio of the std along the major axis to the std along the minor axis "
                    "(Conv_PRF_6's sigrat, at least 1)",
                    "Orientation of the major axis (radians counter-clockwise from the "
                    "horizontal, +x: Conv_PRF_6's theta, Silson et al. 2018, corrected)")
    inc_dec = (1, 1, 1, 0.5, 0.1)
    param_min = (-np.inf, -np.inf, 0, 1, -np.inf)
    param_max = (np.inf,) * 5
    separable_rf = False
    extra_overlays = ("sigmaRatio", "theta", "radialDeviation")
    #: the shape grid (:meth:`start_candidates`): the circle's theta (not 0: fminsearch's initial
    #: simplex moves a coordinate that is 0 by only 0.00025, one that is not by 5 %), the ratios
    #: and the orientations (degrees; 45 degrees apart, every orientation within 22.5 of one)
    CIRCLE_THETA = np.pi / 8
    SHAPE_RATIOS = (1.5, 2.0, 3.0)
    SHAPE_ANGLES = (-67.5, -22.5, 22.5, 67.5)
    #: how far above a positive lower bound a bounded algorithm's start candidates put rfWidth
    #: and sigmaRatio: at least (1 + START_MARGIN) times the minimum -- the circle at sigmaRatio
    #: 1.1 (:meth:`start_candidates`; the choice: docs/differences.md)
    START_MARGIN = 0.1

    def limits(self, fp, ext):
        # (rfWidth's minimum one stimulus pixel, sigmaRatio's 1: the class docstring)
        return ([ext[0], ext[1], stimulus_pixel(fp), 1, -np.inf],
                [ext[2], ext[3], np.inf, np.inf, np.inf], [0, 0, 4, 1, 0])

    nests_gaussian = True

    def nested_params(self, gauss, init):
        """pRF_gaussian's point: the circle, sigmaRatio 1 and theta 0 (the RF is
        makeRFGaussian's bit for bit: :func:`elliptical_rf`). pRFFit starts its nested fit at
        the best of this point and the shape grid made around it (:meth:`start_candidates`)."""
        P = _at_gaussian(init, gauss)
        P[3] = 1.0
        P[4] = 0.0
        return P

    def unround_constraints(self, fp, min_params, max_params):
        lo = np.array(_row(fp.minParams), dtype=float)
        lo[2] = _row(min_params)[2]                     # (one pixel, as limits gave it)
        fp.minParams = lo.reshape(1, -1)

    def fields(self, p, col):
        p.sigmaRatio = col(3)
        p.theta = col(4)

    def rf(self, fp, p):
        return elliptical_rf(_get(fp, "stimX"), _get(fp, "stimY"), _get(p, "x"), _get(p, "y"),
                             _get(p, "std"), _get(p, "sigmaRatio"), _get(p, "theta"))

    def rf_widths(self, p) -> list:
        # (elliptical_rf's d2 = 2*(s^2) and d1 = 2*((ratio*s)^2): the same product)
        return [_get(p, "std"), _get(p, "sigmaRatio") * _get(p, "std")]

    def canonical_params(self, params):
        """A canonical copy of ``params`` (one vector -- 1-D, a row or a column -- or B x 5
        rows), the same shape, describing the same ellipse: rfWidth -> |rfWidth|, sigmaRatio ->
        |sigmaRatio| (the RF depends on their squares); where 0 < sigmaRatio < 1 the axes are
        swapped -- rfWidth <- rfWidth*sigmaRatio, sigmaRatio <- 1/sigmaRatio, theta <- theta +
        pi/2 --; theta wrapped into [-pi/2, pi/2) (a rotation by pi is no change). NaN, Inf and 0
        are left as they are (no swap for a sigmaRatio of 0, NaN or Inf; no wrap of a NaN or
        infinite theta). A canonical vector comes back unchanged (in-range values are not
        touched). (Only an unconstrained fit -- plain nelder-mead -- ends with sigmaRatio below
        1: under the default constraints sigmaRatio's minimum is 1.)"""
        P = np.array(params, dtype=float)               # (a copy)
        shape = P.shape
        V = P.reshape(1, -1) if (P.ndim == 1 or (P.ndim == 2 and 1 in P.shape)) else P
        s = np.abs(V[:, 2])
        r = np.abs(V[:, 3])
        th = V[:, 4]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            swap = (r > 0) & (r < 1)
            s = np.where(swap, s * r, s)
            th = np.where(swap, th + np.pi / 2, th)
            r = np.where(swap, 1 / r, r)
        V[:, 2] = s
        V[:, 3] = r
        V[:, 4] = _wrap_angle(th, np.pi)
        return V.reshape(shape)

    def start_candidates(self, init, lower=None):
        """The shape grid after the circular prefit: from the prefit's start ``init`` = [x0 y0
        s0 ...] (sigmaRatio 1: a circle) the rows [x0 y0 s0 1 pi/8] -- the circle, with a theta
        that is not 0 (:data:`CIRCLE_THETA`) -- and, for sigmaRatio R in 1.5, 2, 3 and theta in
        -67.5, -22.5, 22.5, 67.5 degrees, [x0 y0 s0/sqrt(R) R theta] (the prefit circle's area:
        minor SD times major SD = s0^2): 13 x 5. pRFFit evaluates them with the optimizer's own
        objective and starts at the best. ``lower``: the minParams of an algorithm with
        constraints (levenberg-marquardt, nelder-mead-bnd) -- each candidate's rfWidth and
        sigmaRatio are then at least (1 + :data:`START_MARGIN`) times their minimum where that
        is positive, so that none starts on or just above a lower bound, where nelder-mead-bnd's
        transformation is flat (the class docstring): with the default constraints the circle
        at sigmaRatio 1.1, and an rfWidth of at least 1.1 pixel (the user's stimulus: never
        reached, its prefit's smallest s0/sqrt(3) is 1.4 pixel; a coarse grid's, or a raised
        minimum's, is). None (nelder-mead): the grid as it is."""
        P = np.asarray(init, dtype=float).ravel()
        x0, y0, s0 = P[0], P[1], P[2]
        rows = [[x0, y0, s0, 1.0, self.CIRCLE_THETA]]
        for r in self.SHAPE_RATIOS:
            for deg in self.SHAPE_ANGLES:
                rows.append([x0, y0, s0 / np.sqrt(r), r, np.deg2rad(deg)])
        rows = np.array(rows, dtype=float)
        if lower is not None:
            lo = _row(lower)
            for k in (2, 3):                            # rfWidth, sigmaRatio
                if np.isfinite(lo[k]) and lo[k] > 0:
                    rows[:, k] = np.maximum(rows[:, k], lo[k] * (1 + self.START_MARGIN))
        return rows

    def overlay_values(self, params, polar_angle) -> dict:
        """The overlays of one fit, from its parameters (taken in the canonical form) and its
        polarAngle (radians): 'rfHalfWidth' the SD of the circle of the same area,
        ``rfWidth*sqrt(sigmaRatio)``; 'sigmaRatio'; 'theta' in degrees counter-clockwise from the
        horizontal, in [-90, 90); 'radialDeviation' -- theta minus the polar angle of the RF's
        centre, in degrees wrapped to [-90, 90): 0 where the major axis points at the fovea
        (radial), +-90 where it is tangential. theta and radialDeviation are NaN where the
        orientation is undefined: sigmaRatio exactly 1 (a circle), or 0 or NaN."""
        P = self.canonical_params(np.asarray(params, dtype=float).ravel())
        s, r, th = float(P[2]), float(P[3]), float(P[4])
        with np.errstate(invalid="ignore", over="ignore"):
            half_width = float(s * np.sqrt(r))
        if r > 1:
            theta = float(_wrap_angle(np.degrees(th), 180.0))
            dev = float(_wrap_angle(np.degrees(th - float(polar_angle)), 180.0))
        else:
            theta = dev = float("nan")
        return {"rfHalfWidth": half_width, "sigmaRatio": r, "theta": theta,
                "radialDeviation": dev}


def _flag(fp, name) -> bool:
    """MATLAB's ``if fitParams.(name)``: false for ``[]`` (None) or a zero, MATLAB's error when
    the field is missing."""
    a = np.asarray(_need(fp, name), dtype=object)
    if a.size == 0 or a.ravel()[0] is None:
        return False
    return bool(np.all(np.asarray(a, dtype=float) != 0))


_MODELS = {m.name: m for m in (_Gaussian(), _GaussianHdr(), _CSS(), _DiffGaussian(),
                               _DivGaussian(), _DoGCSS(), _DivNorm(), _Elliptical(),
                               _DivNormNeural())}


def get_model(rf_type: str, matlab: bool = False) -> Model:
    """The :class:`Model` ``rf_type`` runs (:func:`prf_model_name`; ``matlab``: MATLAB's
    pRF_divNorm for 'gaussian-DoG-CSS')."""
    return _MODELS[prf_model_name(rf_type, matlab)]


def model_by_name(name: str) -> Model:
    """The :class:`Model` of a model file by its MATLAB name ('pRF_gaussian', ...)."""
    return _MODELS[name]


# ----------------------------------------------------------------------------------------------
# the port's own nested start (fit.py, driver.py, crossval.py: the option nestedStart)
# ----------------------------------------------------------------------------------------------
#: The model that every nested model contains: pRF_gaussian, the circular Gaussian.
GAUSSIAN_MODEL = "pRF_gaussian"


def _stim_frames(fp, i) -> int:
    """``size(stim{i}.im,3)`` of fitParams' stimulus (a stim cell or a StimOperator)."""
    st = _cell_list(_get(fp, "stim"))[i - 1]
    im = _stim_field(st, "im")
    return int(np.shape(im)[2]) if np.ndim(im) >= 3 else 1


def gaussian_frames(model, fp, matlab=False) -> bool:
    """Whether ``model`` computes, in fitParams ``fp`` (the concatInfo and stimulus of the
    fit's calls), the frames pRF_gaussian computes there: in every run as many frames as the
    stimulus has (pRF_gaussian's ``zeros(1,nStimFrames)``; pRF_gaussianhdr's and pRF_DoG_CSS's
    allocation of the run's frames is padded with zeros where it is longer) and the same junk
    frames dropped -- by default every model drops the run's totalJunkedFrames (Model.junk); with
    ``matlab`` each file's own rule: pRF_gaussian drops none (its line is commented out),
    pRF_css / diffGaussian / divGaussian junkFrames(i) of a concatenation, pRF_DoG_CSS / divNorm /
    gaussianhdr totalJunkedFrames(i). Where they differ the model does not contain the Gaussian
    in this fit (its time course is another length, resampled differently, or shifted by the junk
    frames). False too where the concatInfo cannot be read for a run (the model itself would stop
    there)."""
    if isinstance(model, str):
        model = model_by_name(model)
    gauss = _MODELS[GAUSSIAN_MODEL]
    try:
        n_runs = int(_scalar(_get(_ci(fp), "n")))
        for i in range(1, n_runs + 1):
            if (model.junk(fp, i, matlab) or 0) != (gauss.junk(fp, i, matlab) or 0):
                return False
            n_stim = _stim_frames(fp, i)
            alloc = model.n_alloc(fp, i, None, matlab)
            if (n_stim if alloc is None else max(int(alloc), n_stim)) != n_stim:
                return False
    except Exception:  # noqa: BLE001  (a concatInfo the model cannot read: no nested start)
        return False
    return True


def nests_gaussian_in(model, fp, matlab=False) -> bool:
    """Whether ``model`` contains pRF_gaussian in the fit of fitParams ``fp``: the model has a
    nested point (``Model.nests_gaussian``) and computes the Gaussian's frames there
    (:func:`gaussian_frames`)."""
    if isinstance(model, str):
        model = model_by_name(model)
    return bool(model.nests_gaussian) and gaussian_frames(model, fp, matlab)


def nested_point(model, fp, gauss, init=None, matlab=False):
    """The port's nested start: ``model``'s parameter vector at which its time course is
    pRF_gaussian's with the parameters ``gauss`` (x, y, rfWidth: a Gaussian fit's params) up to
    scale and offset -- :meth:`Model.nested_params` of x, y and |rfWidth| (the RF depends on the
    width's square: the same RF), the other parameters at their start values ``init`` (default
    fitParams' initParams) --, or None: the model does not contain the Gaussian
    (``nests_gaussian`` False: pRF_gaussian itself), not in this fit's frames
    (:func:`gaussian_frames`), or ``gauss`` is not three finite numbers."""
    if isinstance(model, str):
        model = model_by_name(model)
    if not model.nests_gaussian:
        return None
    g = np.asarray(gauss, dtype=float).ravel() if gauss is not None else np.zeros(0)
    if g.size < 3 or not np.all(np.isfinite(g[:3])):
        return None
    if not gaussian_frames(model, fp, matlab):
        return None
    init = _row(_get(fp, "initParams")) if init is None else _row(init)
    P = model.nested_params(np.array([g[0], g[1], abs(g[2])]), init)
    return None if P is None else np.asarray(P, dtype=float).ravel()


__all__ += ["model_by_name", "GAUSSIAN_MODEL", "gaussian_frames", "nests_gaussian_in",
            "nested_point"]
