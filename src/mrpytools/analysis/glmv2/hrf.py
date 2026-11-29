"""GLM_v2's HRF models (Plugin/GLM_v2/newGlmAnalysis): ``hrfDoubleGamma.m`` (with its
subfunctions getModelHrf and dispModelHRF), ``hrfBoxcar.m`` and ``hrfDeconvolution.m``.

Each model is ``[params, hrf] = hrfModel(params, sampleDuration, sampleDelay, defaultParams)``:
it fills the missing parameters with its defaults, shows its own parameter dialog
(mrParamsDialog) unless ``defaultParams``, and returns the parameters as the dialog returns them
-- a struct of the dialog's values plus ``paramInfo`` (mrParamsDefault / mrParamsGet), so
anything else the caller put in ``params`` is dropped -- and the model: one column per component,
sampled every ``sampleDuration`` seconds. glmAnalysis calls the model with ``defaultParams`` on,
in the compute stage: no dialog and nothing of mlr is touched then. hrfFslFlobs (FSL's FLOBS) is
not ported.

hrfDoubleGamma's "Display HRF" button (dispModelHRF) plots the model in a figure named
'hrfDoubleGamma' (``mlr.ui.show_figure``); :func:`model_hrf_figure` builds that figure without
showing it. The figure is closed when the dialog ends, as MATLAB closes it; a call with
``defaultParams`` (no dialog: the compute stage's, in a worker thread) leaves it alone -- MATLAB
resets and closes its global figure there as well, which in its single thread changes nothing.
"""

from __future__ import annotations

import math

import numpy as np

from ...io.matfile import MatOpaque, MatStruct, is_empty
from ...mlab import mcolon, mround
from .numerics import mr_downsample, mrem

__all__ = ["hrf_double_gamma", "hrf_boxcar", "hrf_deconvolution", "get_model_hrf",
           "model_hrf_figure", "disp_model_hrf", "feval_hrf", "HRF_MODELS", "gampdf_glmv2",
           "MODEL_HRF_THRESHOLD"]

#: hrfDoubleGamma's threshold "for removing trailing zeros at the end of the model" (passed to
#: getModelHrf, whose use of it is commented out in MATLAB)
MODEL_HRF_THRESHOLD = 1e-3

# MATLAB's default axes colour order (R2014b+), for plot(t, hrf) with several columns
_LINE_COLORS = ((0.0, 0.4470, 0.7410), (0.8500, 0.3250, 0.0980), (0.9290, 0.6940, 0.1250),
                (0.4940, 0.1840, 0.5560), (0.4660, 0.6740, 0.1880), (0.3010, 0.7450, 0.9330),
                (0.6350, 0.0780, 0.1840))

# hrfDoubleGamma's `global modelHRFFig`: the figure dispModelHRF opened during the current dialog
_MODEL_HRF_FIG = None


# ----------------------------------------------------------------------------------- helpers
def _struct(params) -> MatStruct:
    """The caller's params as a new MatStruct (MATLAB passes structs by value)."""
    if params is None or (not isinstance(params, (MatStruct, dict)) and is_empty(params)):
        return MatStruct()
    if isinstance(params, MatStruct):
        return params.copy(deep=False)
    return MatStruct(dict(params))


def _not_defined(p, name) -> bool:
    """fieldIsNotDefined: the field is missing or empty."""
    return name not in p or is_empty(p[name])


def _scalar(x) -> float:
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return float(np.asarray(x, dtype=float).ravel()[0])


def _numeric_value(x):
    """A dialog value of a numeric or checkbox field as MATLAB holds it: a double (str2num of
    text, as mrParamsDefault does)."""
    if isinstance(x, str):
        from ...core.paramsinfo import parse_numbers
        nums = parse_numbers(x)
        return float(nums[0]) if len(nums) == 1 else (np.asarray(nums, dtype=float).reshape(1, -1)
                                                      if nums else None)
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    a = np.asarray(x, dtype=float)
    return float(a.ravel()[0]) if a.size == 1 else a


def _stored_param_info(info) -> list:
    """paramsInfo as it is kept in params.paramInfo: MATLAB stores the cell it passed to
    mrParamsDialog, whose callbacks are function handles (written to files as [])."""
    return [[MatOpaque("function_handle") if callable(x) and not isinstance(x, str) else
             (list(x) if isinstance(x, tuple) else x) for x in entry] for entry in info]


def _kinds(info) -> dict:
    from ...core.paramsinfo import parse_params_info
    return {p.name: p.kind for p in parse_params_info(info)}


def _params_from_values(info, values) -> MatStruct:
    """mrParamsDefault(paramsInfo) / mrParamsDialog's answer as a struct: each parameter's value
    in paramsInfo order (numeric and checkbox values as doubles), then ``paramInfo``."""
    kinds = _kinds(info)
    out = MatStruct()
    for entry in info:
        name = str(entry[0])
        kind = kinds.get(name)
        if kind == "statictext":
            continue
        v = values.get(name, entry[1] if len(entry) > 1 else None)
        if kind in ("numeric", "checkbox", "pushbutton"):
            v = _numeric_value(v) if v is not None and not is_empty(v) else v
        out[name] = v
    out.paramInfo = _stored_param_info(info)
    return out


def _ask(title, info, default_params):
    """``if defaultParams, mrParamsDefault(paramsInfo), else mrParamsDialog(paramsInfo, title)``:
    the params struct, or None when the user cancels the dialog."""
    if default_params:
        from ...core.paramsinfo import defaults_of, parse_params_info
        return _params_from_values(info, defaults_of(parse_params_info(info)))
    from ...core.mlr import mlr
    values = mlr.ui.params_dialog(title, info, None)
    if values is None:
        return None
    return _params_from_values(info, dict(values))


def gampdf_glmv2(x, a):
    """``gampdf(x, a, 1)`` as getModelHrf calls it: the Statistics Toolbox's gamma density, which
    analysis/glm.py ports (MATLAB's own hrfDiffGamma shares it), plus MATLAB's out-of-range
    shapes: ``a < 0`` gives NaN, ``a == 0`` gives 0 for x > 0 and NaN at x = 0."""
    from ..glm import gampdf
    x = np.asarray(x, dtype=float)
    a = float(a)
    if np.isnan(a) or a < 0:
        return np.full(x.shape, np.nan)
    if a == 0:
        out = np.zeros(x.shape)
        out[x == 0] = np.nan
        out[np.isnan(x)] = np.nan
        return out
    return gampdf(x, a, 1.0)


# ---------------------------------------------------------------------------- hrfDoubleGamma
def get_model_hrf(params, threshold=MODEL_HRF_THRESHOLD, sample_duration=1.0, sample_delay=None):
    """``[params hrf t] = getModelHrf(params, threshold, sampleDuration, sampleDelay)``
    (hrfDoubleGamma.m:75): the difference of two gamma densities ``gampdf(t,x,1) -
    gampdf(t,y,1)/z`` on t = 0:0.05:tmax (tmax = max(3y, 20), or ``params.tmax``), optionally
    shifted by ``params.shift`` seconds, with its derivative as a second component
    (``includeDerivative``: orthogonalised against the model, mean removed, scaled to the
    model's norm), normalised so that the sum of all components is 1, then downsampled with
    constant integral (mrDownsample) to one sample every ``sample_duration`` seconds, the samples
    taken at ``rem(sample_delay, sample_duration)`` into each frame (``floor(...)/0.05 + 1``).

    Returns ``(params, hrf, t)``: params with ``maxModelHrf`` added (sampleDuration/0.05 times
    the maximum of each component of the normalised model: a number, or a (1, k) row), the
    model (n x k), and the sample times as a (1, n) row (NaN-padded to the model's length).
    ``threshold`` is unused (MATLAB's trailing-zeros removal is commented out)."""
    p = _struct(params)
    sample_duration = 1.0 if sample_duration is None or is_empty(sample_duration) \
        else _scalar(sample_duration)
    sample_delay = sample_duration / 2 if sample_delay is None or is_empty(sample_delay) \
        else _scalar(sample_delay)
    x, y, z = _scalar(p.x), _scalar(p.y), _scalar(p.z)

    tmax = max(y * 3, 20)                       # min length of the hrf model in seconds
    if "tmax" in p:
        tmax = _scalar(p.tmax)
    shift = 0.0
    if "shift" in p:
        shift = _scalar(p.shift)
    dt = 0.05
    t = mcolon(0, dt, tmax).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        model = gampdf_glmv2(t, x) - gampdf_glmv2(t, y) / z
    if shift < 0:
        model = np.concatenate([np.zeros(int(math.ceil(-shift / dt))), model])
    elif shift > 0:
        # MATLAB quirk (hrfDoubleGamma.m:98): modelHrf(ceil(shift/dt):end) keeps the sample at
        # index ceil(shift/dt) (1-based), so a shift drops one sample fewer than shift/dt
        model = model[int(math.ceil(shift / dt)) - 1:]

    model = model.reshape(1, -1)
    include_derivative = "includeDerivative" in p and not is_empty(p.includeDerivative) \
        and _scalar(p.includeDerivative) != 0
    if include_derivative:
        h = model[0]
        deriv = np.append(np.diff(h), 0.0)                  # [diff(modelHrf), 0]
        # orthogonalize: modelHrfDerivative/modelHrf is mrdivide of two rows, the least-squares
        # coefficient (d*h')/(h*h') (MATLAB computes it by QR; equal to a few ulps)
        coef = float(deriv @ h) / float(h @ h)
        deriv = deriv - h * coef
        deriv = deriv - np.mean(deriv)                      # remove mean
        deriv = deriv / np.linalg.norm(deriv) * np.linalg.norm(h)   # its norm = the hrf's
        model = np.vstack([h, deriv])

    # normalise so that integral of sum = 1 (sum(modelHrf(:)), column-major)
    model = model / np.sum(model.ravel(order="F"))

    # downsample with constant integral
    ds_factor = float(mround(sample_duration / dt))
    ds_delay = math.floor(mrem(sample_delay, sample_duration) / dt) + 1
    hrf = mr_downsample(model.T, ds_factor, ds_delay)

    # output the max amplitude of the actual model HRF
    mx = sample_duration / dt * np.max(model.T, axis=0)
    p.maxModelHrf = float(mx[0]) if mx.size == 1 else mx.reshape(1, -1)

    # return actual time: t(dsDelay:dsFactor:length(t)), the same length as hrf
    t = t[int(ds_delay) - 1::int(ds_factor)]
    n = hrf.shape[0]
    if t.size < n:
        t = np.concatenate([t, np.full(n - t.size, np.nan)])
    elif t.size > n:
        t = t[:n]
    return p, hrf, t.reshape(1, -1)


def model_hrf_figure(params, threshold=MODEL_HRF_THRESHOLD, sample_duration=1.0,
                     sample_delay=None):
    """The figure dispModelHRF draws (hrfDoubleGamma.m:141): ``plot(t, hrf, 'o-',
    'linewidth', 2)`` of getModelHrf's model in the figure 'hrfDoubleGamma', MATLAB's two-line
    title and axis labels. Returns a :class:`~mrpytools.plot.figure.FigureSpec`."""
    from ...plot.figure import FigureSpec, Panel, Trace
    _, hrf, t = get_model_hrf(params, threshold, sample_duration, sample_delay)
    tt = np.asarray(t, dtype=float).ravel()
    traces = [Trace(tt, np.asarray(hrf[:, k], dtype=float), "linepoints",
                    _LINE_COLORS[k % len(_LINE_COLORS)], 2.0, None, "o")
              for k in range(hrf.shape[1])]
    title = ("Model HRF (under the assumption that points are sampled\n"
             "in the middle of the frame period. This can be changed in the next menu)")
    return FigureSpec("hrfDoubleGamma", 1, 1,
                      [Panel(0, 0, title=title, xlabel="Time (sec)",
                             ylabel="Response magnitude", traces=traces)])


def disp_model_hrf(callback_arg, params):
    """dispModelHRF(callbackArg, params): the "Display HRF" button of hrfDoubleGamma's dialog
    (passParams=1: ``params`` are the dialog's current values; ``callback_arg`` is
    ``{threshold, sampleDuration, sampleDelay}``). Shows :func:`model_hrf_figure` in the
    figure named 'hrfDoubleGamma' (mlrSmartfig's 'reuse') and returns its handle."""
    global _MODEL_HRF_FIG
    from ...core.mlr import mlr
    threshold, sample_duration, sample_delay = (list(callback_arg) + [None, None, None])[:3]
    spec = model_hrf_figure(_struct(params), threshold, sample_duration, sample_delay)
    _MODEL_HRF_FIG = mlr.ui.show_figure(spec, name="hrfDoubleGamma")
    return _MODEL_HRF_FIG


def _close_model_hrf_figure():
    """hrfDoubleGamma.m:58: close the figure that displays the HRF if it is up."""
    global _MODEL_HRF_FIG
    fig, _MODEL_HRF_FIG = _MODEL_HRF_FIG, None
    if fig is not None and not getattr(fig, "closed", False):
        try:
            fig.close()
        except Exception:  # noqa: BLE001  (a window already gone)
            pass


def hrf_double_gamma(params=None, sample_duration=1.0, sample_delay=None, default_params=False,
                     *, nargout=2):
    """``[params, hrf] = hrfDoubleGamma(params, sampleDuration, sampleDelay, defaultParams)``:
    a canonical HRF, the difference of two gamma distribution functions.

    Parameters (defaults): description 'Double Gamma Function', x 6, y 16, z 6 (hrf =
    gampdf(t,x,1) - gampdf(t,y,1)/z), includeDerivative 0. Shows the dialog 'Set model HRF
    parameters' (with a Display HRF button) unless ``default_params``; returns ``(None, None)``
    when it is cancelled. ``sample_delay`` defaults to ``sample_duration/2``.

    The returned params are rebuilt from the dialog (mrParamsDefault / mrParamsDialog): the
    fields description, x, y, z, includeDerivative, displayHRF (0), paramInfo, and
    maxModelHrf (getModelHrf). MATLAB quirk: a ``tmax`` or ``shift`` field of the input
    params is dropped with the rest before getModelHrf reads them, so neither ever applies here
    (get_model_hrf honours them when called directly).

    ``nargout=1`` is MATLAB's ``params = hrfDoubleGamma(...)`` (glmAnalysisGUI's call): it
    returns before computing the model -- ``(params, None)``, without maxModelHrf."""
    global _MODEL_HRF_FIG
    threshold = MODEL_HRF_THRESHOLD
    sample_duration = 1.0 if sample_duration is None or is_empty(sample_duration) \
        else _scalar(sample_duration)
    sample_delay = sample_duration / 2 if sample_delay is None or is_empty(sample_delay) \
        else _scalar(sample_delay)
    p = _struct(params)
    if _not_defined(p, "description"):
        p.description = "Double Gamma Function"
    if _not_defined(p, "x"):
        p.x = 6.0
    if _not_defined(p, "y"):
        p.y = 16.0
    if _not_defined(p, "z"):
        p.z = 6.0
    if _not_defined(p, "includeDerivative"):
        p.includeDerivative = 0.0

    if not default_params:
        # `global modelHRFFig; modelHRFFig = [];` -- only with the dialog: with defaultParams
        # (glmAnalysis' compute stage, a worker thread) the module-global figure belongs to a
        # dialog that may be open in the GUI thread and must not be reset or closed from here
        _MODEL_HRF_FIG = None
    formula = "hrf = gampdf(...,x,1)-gampdf(...,y,1)/z"
    info = [
        ["description", str(p.description), "Comment describing the hdr model"],
        ["x", _scalar(p.x), "Shape parameter of the positive Gamma distribution function; "
         + formula],
        ["y", _scalar(p.y), "Shape parameter of the negative Gamma distribution function; "
         + formula],
        ["z", _scalar(p.z), "Scaling factor between the positive and negative gamma "
         "componenets; " + formula],
        ["includeDerivative", _scalar(p.includeDerivative), "type=checkbox",
         "Includes derivative of the hrf in the model"],
        ["displayHRF", 0, "type=pushbutton", "callback", disp_model_hrf,
         "buttonString=Display HRF", "passParams=1", "callbackArg",
         [threshold, sample_duration, sample_delay], "Display the hrf with current parameters"],
    ]
    p = _ask("Set model HRF parameters", info, default_params)
    if not default_params:
        _close_model_hrf_figure()               # hrfDoubleGamma.m:58 (the dialog's figure)
    if p is None:
        return None, None
    if nargout == 1:
        return p, None
    p, hrf, _ = get_model_hrf(p, threshold, sample_duration, sample_delay)
    return p, hrf


# --------------------------------------------------------------------------------- hrfBoxcar
def hrf_boxcar(params=None, sample_duration=1.0, sample_delay=None, default_params=False, *,
               nargout=2):
    """``[params, hrf] = hrfBoxcar(params, sampleDuration, notUsed, defaultParams)``: a boxcar
    of ``durationS`` seconds after ``delayS`` seconds (defaults: description 'Boxcar', delayS 0,
    durationS = sampleDuration), as a column of round(delayS/sampleDuration) zeros followed by
    round((delayS+durationS)/sampleDuration) - round(delayS/sampleDuration) ones (MATLAB's round:
    halves away from zero). Dialog 'Set Boxcar parameters' unless ``default_params``
    (``(None, None)`` if cancelled); the third argument is not used; ``nargout=1`` returns
    ``(params, None)`` without the model."""
    sample_duration = 1.0 if sample_duration is None or is_empty(sample_duration) \
        else _scalar(sample_duration)
    p = _struct(params)
    if _not_defined(p, "description"):
        p.description = "Boxcar"
    if _not_defined(p, "delayS"):
        p.delayS = 0.0
    if _not_defined(p, "durationS"):
        p.durationS = sample_duration
    info = [["description", str(p.description), "comment describing the hdr model"],
            ["delayS", _scalar(p.delayS), "Delay before start of boxcar, in seconds"],
            ["durationS", _scalar(p.durationS), "Duration of boxcar, in seconds"]]
    p = _ask("Set Boxcar parameters", info, default_params)
    if p is None:
        return None, None
    if nargout == 1:
        return p, None
    delay_s, duration_s = _scalar(p.delayS), _scalar(p.durationS)
    total_duration = int(mround((delay_s + duration_s) / sample_duration))  # in samples
    delay = int(mround(delay_s / sample_duration))                         # in samples
    duration = total_duration - delay
    hrf = np.concatenate([np.zeros(max(delay, 0)), np.ones(max(duration, 0))]).reshape(-1, 1)
    return p, hrf


# -------------------------------------------------------------------------- hrfDeconvolution
def hrf_deconvolution(params=None, sample_duration=1.0, sample_delay=None, default_params=False,
                      *, nargout=2):
    """``[params, hrf] = hrfDeconvolution(params, sampleDuration, notUsed, defaultParams)``: the
    deconvolution "model", the identity matrix of size round(hdrlenS/sampleDuration) -- one
    component per sample of the response (defaults: description 'Deconvolution', hdrlenS 25).
    Dialog 'Set Deconvolution parameters' unless ``default_params`` (``(None, None)`` if
    cancelled); the third argument is not used; ``nargout=1`` returns ``(params, None)``."""
    sample_duration = 1.0 if sample_duration is None or is_empty(sample_duration) \
        else _scalar(sample_duration)
    p = _struct(params)
    if _not_defined(p, "description"):
        p.description = "Deconvolution"
    if _not_defined(p, "hdrlenS"):
        p.hdrlenS = 25.0
    info = [["description", str(p.description), "comment describing the hdr model"],
            ["hdrlenS", _scalar(p.hdrlenS), "length of the HDR to estimate in seconds"]]
    p = _ask("Set Deconvolution parameters", info, default_params)
    if p is None:
        return None, None
    if nargout == 1:
        return p, None
    n = int(mround(_scalar(p.hdrlenS) / sample_duration))
    return p, np.eye(max(n, 0))


# ---------------------------------------------------------------------------------- feval
#: the HRF models glmAnalysisGUI offers that are ported (its menu also lists hrfFslFlobs)
HRF_MODELS = {"hrfDoubleGamma": hrf_double_gamma, "hrfBoxcar": hrf_boxcar,
              "hrfDeconvolution": hrf_deconvolution}


def feval_hrf(name, params, sample_duration, sample_delay=None, default_params=False, *,
              nargout=2):
    """``[params, hrf] = feval(params.hrfModel, params.hrfParams, sampleDuration, sampleDelay,
    defaultParams)``: the named model of :data:`HRF_MODELS`. ``(None, None)`` when the user
    cancels the model's dialog. 'hrfFslFlobs' raises NotImplementedError (it needs FSL); any other
    name ValueError, as MATLAB's feval of an unknown function errors."""
    name = str(name)
    if name == "hrfFslFlobs":
        raise NotImplementedError("(hrfFslFlobs) not ported yet: it needs FSL")
    fn = HRF_MODELS.get(name)
    if fn is None:
        raise ValueError(f"(feval_hrf) Undefined HRF model '{name}' (ported: "
                         f"{', '.join(HRF_MODELS)})")
    return fn(params, sample_duration, sample_delay, default_params, nargout=nargout)
