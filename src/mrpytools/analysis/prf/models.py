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

Each model file answers three commands, here three methods of a :class:`Model`:

* ``setParams``  -- :meth:`Model.set_params`: paramNames, paramDescriptions, paramIncDec,
  paramMin, paramMax, minParams, maxParams, initParams (rows) into fitParams;
* ``getFitParams`` -- :meth:`Model.get_fit_params`: the parameter vector as the struct ``p``
  (x, y, std, the model's own fields and the ``canonical`` HRF parameters);
* ``getModelResponse`` -- :meth:`Model.get_model_response`: run ``i``'s model time course --
  the RF(s) times each stimulus frame, the model's combination, the HRF convolution and the
  junk frames dropped, as the file does (``literal_power``: pRF_DoG_CSS's power, the others
  ignore it).

The model responses are computed for a *batch* of parameter sets at once (one row each): the
prefit's 7623 grid points go through the same code as one evaluation of a fit (a batch of
one), so the two cannot drift apart. The stimulus products are a matrix product
(:class:`StimOperator`): MATLAB's ``sum(sum(rfModel.*stim.im(:,:,frameNum)))`` frame by frame.
**Precision**: ``stim.im`` is single in MATLAB (pRFGetStimImageFromStimfile saves it so), and
MATLAB's ``double .* single`` is single -- the RF is rounded to single and the products and
sums are single precision. The port does the same (the RF rounded to float32, the sums in
float32 by BLAS); only the order of the sums differs, so a model time course agrees with
MATLAB's to single-precision rounding (about 1e-7 of its scale), not bit for bit. A double
stimulus (synthetic tests) is computed in double. A double StimOperator (``prepare_stim(stim,
double=True)``: the frames converted once, by the caller) computes them in double: pRFFit's
'levenberg-marquardt' (fit.py). Nothing is cached across calls (``clear_caches``).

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
           "make_rf_gaussian", "gaussian_rf", "convolve_model_with_stimulus",
           "convolve_model_response_with_hrf", "scale_and_offset", "apply_concat_filtering",
           "event_related_detrend", "corr", "pinv", "resample_timeseries", "median", "cart2pol",
           "r2d", "round_constraint"]

#: pRFGUI's rfType choices, in its order.
RF_TYPES = ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
            "gaussian-DoG-CSS", "divNorm")

#: pRFFit.m prfModel's switch: the model file each rfType runs.
MODEL_FILES = {"gaussian": "pRF_gaussian", "gaussian-hdr": "pRF_gaussianhdr",
               "gaussian-diffs": "pRF_diffGaussian", "gaussian-divs": "pRF_divGaussian",
               "gaussian-css": "pRF_css"}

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
    :data:`DOG_CSS_MODEL` (pRF_DoG_CSS.m) unless ``matlab`` (MATLAB's pRF_divNorm)."""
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
    7, pRF_divNorm 8). None when neither tells (nothing given, or no candidate matches)."""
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
    constant vector (0/0), as MATLAB."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = a.size
    if b.size != n:
        raise ValueError("X and Y must have the same number of rows.")
    a = a - np.sum(a) / n
    b = b - np.sum(b) / n
    with np.errstate(invalid="ignore", divide="ignore"):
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
    Returns the same rank as the input (MATLAB returns a row)."""
    a = np.asarray(tseries, dtype=float)
    vec = a.ndim == 1
    cols = (a[:, None] if vec else a.T).copy()            # frames x series, as MATLAB's tSeries(:)
    filter_type = _get(concat_info, "filterType")
    if filter_type is None or "detrend" in str(filter_type).lower():
        cols = event_related_detrend(cols)
    hipass = _cell_item(_get(concat_info, "hipassfilter"), runnum)
    if hipass is not None and np.size(hipass):
        f = np.asarray(hipass, dtype=float).ravel()
        if f.size != cols.shape[0]:
            (disp or (lambda s: None))(
                "(pRFFit:applyConcatFiltering) Mismatch dimensions of tSeries (length: %i) and "
                "concat filter (length: %i)" % (cols.shape[0], f.size))
        else:
            cols = np.real(np.fft.ifft(np.fft.fft(cols, axis=0) * f[:, None], axis=0))
    projection = _cell_item(_get(concat_info, "projection"), runnum)
    if projection is not None and not (isinstance(projection, np.ndarray) and projection.size == 0):
        smv = np.asarray(_get(projection, "sourceMeanVector"), dtype=float).ravel()
        weight = smv[None, :] @ cols                      # sourceMeanVector * tSeries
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
    A StimOperator given comes back as it is when it already has that precision."""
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
    that call (for 'levenberg-marquardt' a double copy of the frames at every call)."""

    def __init__(self, stim, double=False, _mats=None):
        self.stim = _cell_list(stim)
        self.double = bool(double)
        self._mats = list(_mats) if _mats is not None else [None] * len(self.stim)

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

    # -- for worker processes: the operator as files ------------------------------------------
    def arrays(self) -> dict:
        """The operator as named arrays, to be written once per job (``np.save``) and
        memory-mapped by the workers (``np.load(path, mmap_mode='r')``, then
        :meth:`from_arrays`): per run ``i`` (1-based) ``'x{i}'``, ``'y{i}'``, ``'t{i}'``,
        ``'im{i}'`` (the frames, Fortran order: single kept single) and, for a double operator
        on single frames, ``'mat{i}'`` (the frames as double, pixels x frames, Fortran order).
        The structs' other fields are not kept."""
        d = {}
        for i, st in enumerate(self.stim, 1):
            for name in ("x", "y", "t"):
                d[f"{name}{i}"] = np.asarray(_stim_field(st, name))
            im = np.asarray(_stim_field(st, "im"))
            d[f"im{i}"] = im if im.flags.f_contiguous else np.asfortranarray(im)
            m = self.matrix(i)
            if self.double and im.dtype == np.float32:
                d[f"mat{i}"] = m
        return d

    @classmethod
    def from_arrays(cls, d) -> "StimOperator":
        """The operator back from :meth:`arrays`' dict (the arrays may be np.memmap: nothing is
        copied when they are laid out as arrays() gives them)."""
        stim, mats = [], []
        i = 1
        while f"im{i}" in d:
            stim.append(MatStruct(x=d[f"x{i}"], y=d[f"y{i}"], t=d[f"t{i}"], im=d[f"im{i}"]))
            mats.append(d.get(f"mat{i}"))
            i += 1
        if not stim:
            raise ValueError("StimOperator.from_arrays: no 'im1' (not an arrays() dict)")
        return cls(stim, double=any(m is not None for m in mats), _mats=mats)


def clear_caches():
    """Empty the fitting core's caches (the driver calls this when a job ends). Since
    2026-12-02 the core keeps nothing across calls -- the double-precision copies of the
    stimulus belong to the caller's :class:`StimOperator` (:func:`prepare_stim`), not to a
    process-wide cache (which had kept up to ~1.7 GB in the GUI process and ~210 MB in each
    worker) --, so there is nothing to empty; a cache added later must be registered in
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
    own fields of ``p``) and :meth:`get_model_response`."""

    name = ""
    param_names: tuple = ()
    descriptions: tuple = ()
    inc_dec: tuple = ()
    param_min: tuple | None = ()
    param_max: tuple | None = ()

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
        time course(s), B x frames. ``matlab``: the file's own frame count and (pRF_DoG_CSS)
        power; ``literal_power``: pRF_DoG_CSS's power, the file's formula (None: the module
        switch :data:`DOG_CSS_LITERAL_POWER`) -- the other models ignore it."""
        raise NotImplementedError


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

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        resp = convolve_model_with_stimulus(op, rf, i)
        resp = convolve_model_response_with_hrf(resp, hrf)
        # (pRF_gaussian drops no junk frames: thisModelResponse(1:end) when isConcat)
        return resp


class _GaussianHdr(Model):
    name = "pRF_gaussianhdr"
    param_names = ("x", "y", "rfWidth", "timelag", "tau")
    descriptions = ("RF x position", "RF y position", "RF width (std of gaussian)",
                    "Time before start of rise of hemodynamic function",
                    "Width of the hemodynamic function (tau parameter of gamma)")
    inc_dec = (1, 1, 1, 0.1, 0.5)
    param_min = (-np.inf, -np.inf, 0, 0, 0)
    param_max = (np.inf, np.inf, np.inf, np.inf, np.inf)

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

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        resp = convolve_model_with_stimulus(op, rf, i, _alloc_frames(fp, i, op, matlab))
        resp = convolve_model_response_with_hrf(resp, hrf)
        return _drop(resp, _ci_item(fp, "totalJunkedFrames", i))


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

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        resp = convolve_model_with_stimulus(op, rf, i)
        if _get(fp, "rfType") == "gaussian-css":
            # if ~isnan(thisModelResponse): true only when no value is NaN
            ok = ~np.any(np.isnan(resp), axis=1)
            css = np.broadcast_to(np.asarray(p.css, dtype=float).reshape(-1, 1),
                                  (resp.shape[0], 1))
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                powered = np.power(resp, css)
            resp = np.where(ok[:, None], powered, resp)
        resp = convolve_model_response_with_hrf(resp, hrf)
        if _is_concat(fp):
            resp = _drop(resp, _ci_item(fp, "junkFrames", i))
        return resp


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

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        rf2 = gaussian_rf(fp.stimX, fp.stimY, p.x, p.y,
                          np.asarray(p.std, dtype=float) * np.asarray(p.stdRatio, dtype=float))
        r_plus = convolve_model_with_stimulus(op, rf, i)
        r_minus = convolve_model_with_stimulus(op, rf2, i)
        b1 = np.asarray(p.B1, dtype=float).reshape(-1, 1)
        b2 = np.asarray(p.B2, dtype=float).reshape(-1, 1)
        resp = r_plus * b1 - r_minus * b2
        resp = convolve_model_response_with_hrf(resp, hrf)
        if _is_concat(fp):
            resp = _drop(resp, _ci_item(fp, "junkFrames", i))
        return resp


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

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        rf2 = gaussian_rf(fp.stimX, fp.stimY, p.x, p.y,
                          np.asarray(p.std, dtype=float) * np.asarray(p.stdRatio, dtype=float))
        r_plus = convolve_model_with_stimulus(op, rf, i)
        r_minus = convolve_model_with_stimulus(op, rf2, i)
        b1 = np.asarray(p.b1, dtype=float).reshape(-1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            resp = r_plus / (1 + b1 * r_minus)
        resp = convolve_model_response_with_hrf(resp, hrf)
        if _is_concat(fp):
            resp = _drop(resp, _ci_item(fp, "junkFrames", i))
        return resp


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

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 0, 0, -np.inf, -5], [ext[2], ext[3], np.inf, np.inf, np.inf, 0, 5],
                [0, 0, 4, 4, 1, 0, 1])

    def fields(self, p, col):
        p.std2 = col(3)
        p.B1 = col(4)
        p.B2 = col(5)
        p.exp = col(6)

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        rf2 = gaussian_rf(fp.stimX, fp.stimY, p.x, p.y, p.std2)
        n = _alloc_frames(fp, i, op, matlab)
        r_plus = convolve_model_with_stimulus(op, rf, i, n)
        r_minus = convolve_model_with_stimulus(op, rf2, i, n)
        p_plus = convolve_model_response_with_hrf(r_plus, hrf)
        p_minus = convolve_model_response_with_hrf(r_minus, hrf)
        b1 = np.asarray(p.B1, dtype=float).reshape(-1, 1)
        b2 = np.asarray(p.B2, dtype=float).reshape(-1, 1)
        e = np.asarray(p.exp, dtype=float).reshape(-1, 1)
        literal = bool(matlab) or (DOG_CSS_LITERAL_POWER if literal_power is None
                                   else bool(literal_power))
        resp = dog_css_power(p_plus * b1 + p_minus * b2, e, literal=literal)
        return _drop(resp, _ci_item(fp, "totalJunkedFrames", i))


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

    def limits(self, fp, ext):
        return ([ext[0], ext[1], 0, 0, 0, 0, 0, 0], [ext[2], ext[3]] + [np.inf] * 6,
                [0, 0, 4, 4, 1, 1, 10, 100])

    def fields(self, p, col):
        p.stdSurround = col(3)
        p.gainCenter = col(4)
        p.gainSurround = col(5)
        p.actConst = col(6)
        p.divConst = col(7)

    def get_model_response(self, fp, rf, hrf, p, i, op, *, matlab=False, literal_power=None):
        rf2 = gaussian_rf(fp.stimX, fp.stimY, p.x, p.y, p.stdSurround)
        r_plus = convolve_model_with_stimulus(op, rf, i)
        r_minus = convolve_model_with_stimulus(op, rf2, i)
        p_plus = convolve_model_response_with_hrf(r_plus, hrf)
        p_minus = convolve_model_response_with_hrf(r_minus, hrf)
        gc, gs, ac, dc = (np.asarray(v, dtype=float).reshape(-1, 1)
                          for v in (p.gainCenter, p.gainSurround, p.actConst, p.divConst))
        with np.errstate(divide="ignore", invalid="ignore"):
            resp = (gc * p_plus + ac) / (gs * p_minus + dc) - ac / dc
        return _drop(resp, _ci_item(fp, "totalJunkedFrames", i))


def _flag(fp, name) -> bool:
    """MATLAB's ``if fitParams.(name)``: false for ``[]`` (None) or a zero, MATLAB's error when
    the field is missing."""
    a = np.asarray(_need(fp, name), dtype=object)
    if a.size == 0 or a.ravel()[0] is None:
        return False
    return bool(np.all(np.asarray(a, dtype=float) != 0))


_MODELS = {m.name: m for m in (_Gaussian(), _GaussianHdr(), _CSS(), _DiffGaussian(),
                               _DivGaussian(), _DoGCSS(), _DivNorm())}


def get_model(rf_type: str, matlab: bool = False) -> Model:
    """The :class:`Model` ``rf_type`` runs (:func:`prf_model_name`; ``matlab``: MATLAB's
    pRF_divNorm for 'gaussian-DoG-CSS')."""
    return _MODELS[prf_model_name(rf_type, matlab)]


def model_by_name(name: str) -> Model:
    """The :class:`Model` of a model file by its MATLAB name ('pRF_gaussian', ...)."""
    return _MODELS[name]


__all__ += ["model_by_name"]
