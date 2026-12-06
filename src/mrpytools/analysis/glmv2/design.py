"""GLM_v2's design matrix and its helpers (Plugin/GLM_v2/newGlmAnalysis): ``makeDesignMatrix.m``,
``stimCell2Mat.m``, ``testDesignMatrix.m``, ``makeContrastNames.m``,
``computeNormalEquations.m`` and ``convertOldGlmParams.m``.

The design is built from getStimvol's ``d.stimvol`` / ``d.stimDurations`` / ``d.stimNames``
(in design samples: frames times ``d.designSupersampling``) and the model ``d.hrf`` (sampled at
``d.tr/d.designSupersampling``): stimulus matrix (stimCell2Mat, durations applied), EV
combination (``scanParams.stimToEVmatrix``), convolution with the HRF run by run, downsampling
to the estimation sampling with constant integral (mrDownsample, at the acquisition delay),
acquisition samples kept, column means removed, and -- for a concatenation -- the runs' high-pass
filter and global-component projection applied as they were to the data.

These run in the compute stage too: nothing here touches mlr when the ``disp`` / ``warn``
callables are given (an analysis passes its job's, core/jobs.py); without them the messages go
to ``mlr.disp`` / ``mlr.warn``.
"""

from __future__ import annotations

import numpy as np

from ...io.matfile import MatStruct, is_empty
from ...mlab import as_cell_items, mround, num2str
from .numerics import (as_index_list, ismember_names, mldivide, mpinv, mr_downsample, mrank,
                       mrem, minv, row)

__all__ = ["make_design_matrix", "stim_cell2mat", "test_design_matrix", "make_contrast_names",
           "compute_normal_equations", "convert_old_glm_params"]


# ----------------------------------------------------------------------------------- helpers
def _disp(disp):
    if disp is not None:
        return disp
    from ...core.mlr import mlr
    return mlr.disp


def _warn(warn):
    if warn is not None:
        return warn
    from ...core.mlr import mlr
    return mlr.warn


def _not_defined(s, name) -> bool:
    """fieldIsNotDefined: missing or empty (False for anything that is not a struct)."""
    return s is None or not isinstance(s, (MatStruct, dict)) or name not in s or is_empty(s[name])


def _scalar(x) -> float:
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return float(np.asarray(x, dtype=float).ravel()[0])


def _true(s, name) -> bool:
    """``isfield(s,name) && s.name`` (an empty value is false)."""
    if s is None or not isinstance(s, (MatStruct, dict)) or name not in s or is_empty(s[name]):
        return False
    v = s[name]
    if isinstance(v, str):
        return True
    return bool(np.all(np.asarray(v, dtype=float) != 0))


def _cell_get(c, i):
    """``c{i+1}`` of a MATLAB cell (object array, list or tuple), None beyond its end."""
    items = as_cell_items(c) if c is not None and not isinstance(c, str) else []
    return items[i] if 0 <= i < len(items) else None


def _vectors(c) -> list:
    """A cell of numeric vectors (stimvol, stimDurations) as a list of 1-D float arrays."""
    if c is None:
        return []
    if isinstance(c, np.ndarray) and c.dtype != object:
        return [np.asarray(c, dtype=float).ravel()]
    return [np.asarray(x if x is not None else [], dtype=float).ravel(order="F")
            for x in as_cell_items(c)]


def _names(c) -> list:
    if c is None:
        return []
    if isinstance(c, str):
        return [c]
    return [str(x) for x in as_cell_items(c)]


def _mat2str(x) -> str:
    from ...combine.mexpr import mat2str
    return mat2str(x)


# ----------------------------------------------------------------------------- stimCell2Mat.m
def stim_cell2mat(stim_onsets, stim_durations=None, run_transitions=None, *, warn=None,
                  fix_rounding_clamp=True, fix_run_spill=True):
    """``[stimMatrix, runTransitions] = stimCell2Mat(stimOnsets, stimDurations, runTransitions)``:
    stimulus onsets (a cell of vectors, one per event type, in samples) into a samples x types
    matrix of 0s and 1s, each event lasting its duration (in samples) when ``stim_durations`` is
    given. ``run_transitions`` (n x 2, 1-based first and last sample of each run; default
    ``[1 max(onset)]``): an onset outside every run is dropped, a non-integer onset is floored
    (with a warning: "rounding onsets to nearest full volume").

    Fixed on purpose (both data errors; docs/differences.md):

    * MATLAB applies the durations to the concatenated onsets before splitting them by run
      (stimCell2Mat.m:17-31, then 45-50), so an event near the end of a run spills into the
      next run's first samples (``stim_cell2mat([[10, 167]], [[3, 3]], [[1, 168], [169, 336]])``
      stimulates sample 169, the second run's first frame, which the event never reached: the
      runs were acquired separately). The port clips each event to its own run -- the run of
      its (floored) onset -- so a spilled sample is dropped; ``fix_run_spill=False``
      reproduces MATLAB.
    * MATLAB clamps the floored onsets to ``runTransitions(iRun,:)`` although they are
      run-relative (stimCell2Mat.m:58-59), which puts every onset of a later run at the run's
      absolute first sample, past the end of the run's matrix, and errors when that matrix is
      copied in; the port clamps to the run, ``[1, runLength]`` (identical for the first run).
      ``fix_rounding_clamp=False`` reproduces MATLAB (and its error).

    Returns ``(stimMatrix, runTransitions)``, the matrix as floats."""
    onsets = _vectors(stim_onsets)
    origins = [o.copy() for o in onsets]        # the onset of the event each sample belongs to
    if stim_durations is not None and not is_empty(stim_durations):
        durations = _vectors(stim_durations)
        if len(durations) != len(onsets):
            raise ValueError(f"(stimCell2Mat) stimulus onsets and durations are not compatible "
                             f"({len(onsets)} vs {len(durations)} event types)")
        for k in range(len(onsets)):
            if durations[k].size != onsets[k].size:
                raise ValueError(f"(stimCell2Mat) stimulus onsets and durations are not "
                                 f"compatible ({onsets[k].size} vs {durations[k].size} event "
                                 f"types)")
            if onsets[k].size:
                dur = durations[k]
                max_duration = int(np.max(dur))
                if max_duration != np.max(dur):
                    raise ValueError("(stimCell2Mat) Size inputs must be integers (stimulus "
                                     "durations in samples)")
                # stimPresent = (cumsum(ones(maxDuration,stimNum),1)./repmat(dur,..))<=1
                with np.errstate(divide="ignore", invalid="ignore"):
                    present = (np.arange(1, max(max_duration, 0) + 1, dtype=float)[:, None]
                               / dur[None, :]) <= 1
                start = np.repeat(onsets[k][None, :], max(max_duration, 0), axis=0)
                ons = start + np.cumsum(present, axis=0) - 1
                onsets[k] = ons.ravel(order="F")[present.ravel(order="F")]
                origins[k] = start.ravel(order="F")[present.ravel(order="F")]
    if run_transitions is None or is_empty(run_transitions):
        rt = np.array([[1.0, 1.0]])
        for o in onsets:
            if o.size:
                rt[0, 1] = max(rt[0, 1], o[-1])
    else:
        rt = np.atleast_2d(np.asarray(run_transitions, dtype=float)).copy()

    n_types = len(onsets)
    stim_matrix = np.zeros((int(rt[-1, 1] - rt[0, 0] + 1), n_types))
    for i_run in range(rt.shape[0]):
        first, last = rt[i_run, 0], rt[i_run, 1]
        run_len = int(last - first + 1)
        this = np.zeros((run_len, n_types))
        for k, o in enumerate(onsets):
            sel = (o >= first) & (o <= last)
            if fix_run_spill:
                # each sample stays in its event's run: the run of the event's floored onset
                own = np.floor(origins[k])
                sel &= (own >= first) & (own <= last)
            ons = o[sel] - first + 1
            roundons = np.floor(ons)
            if not np.all(ons == roundons):
                if fix_rounding_clamp:
                    roundons = np.clip(roundons, 1, run_len)
                else:                  # MATLAB: clamped to the run's absolute first/last sample
                    roundons = np.where(roundons < first, first, roundons)
                    roundons = np.where(roundons > last, last, roundons)
                inter = roundons - ons
                _warn(warn)("rounding onsets to nearest full volume (interpolating min=%.2f, "
                            "max=%.2f mean=%.2f volumes)" % (np.min(inter), np.max(inter),
                                                             np.mean(inter)))
                ons = roundons
            idx = ons.astype(np.int64) - 1
            if idx.size:
                need = int(idx.max()) + 1
                if need > this.shape[0]:       # MATLAB grows the matrix on assignment
                    this = np.vstack([this, np.zeros((need - this.shape[0], n_types))])
                this[idx, k] = 1.0
        if this.shape[0] != run_len:
            raise ValueError(f"(stimCell2Mat) Unable to perform assignment because the size of "
                             f"the left side is {run_len}-by-{n_types} and the size of the right "
                             f"side is {this.shape[0]}-by-{n_types}.")
        stim_matrix[int(first) - 1:int(last), :] = this
    return stim_matrix, rt


# ------------------------------------------------------------------------- makeDesignMatrix.m
# the HRF models whose parameters report maxModelHrf (hrfDoubleGamma.m:127): MATLAB saturates the
# design (nonLinearityCorrection) only for these -- for the others it ignores the switch
_MODELS_WITH_MAX_HRF = ("hrfDoubleGamma",)


def make_design_matrix(d, params=None, verbose=1, scan_num=None, *, warn=None,
                       fix_rounding_clamp=True, fix_run_spill=True, fix_detrend=True,
                       filter_type=None):
    """``d = makeDesignMatrix(d, params, verbose, scanNum)``: the stimulus convolution matrix.

    ``d`` needs ``hrf`` (design samples x components), ``tr``, ``stimvol``, ``stimDurations``,
    ``stimNames``, ``designSupersampling``, ``dim`` and (for a concatenation) ``concatInfo``;
    ``params.scanParams{scanNum}`` may hold ``estimationSupersampling`` (default 1),
    ``acquisitionDelay`` (default tr/2), ``stimToEVmatrix`` with ``stimNames`` (matched to
    ``d.stimNames`` by name; default the identity), ``highpassDesign`` and
    ``projectOutGlobalComponent`` (concatenations). Returns a new ``d`` (the caller's is not
    changed) with ``EVmatrix`` (the stimulus matrix times stimToEVmatrix, design samples x EVs),
    ``scm`` (frames x EVs*components, columns EV-major), ``nhdr`` (number of EVs), ``hdrlen``
    (the model's length), ``nHrfComponents`` and ``runTransitions`` (in design samples); ``scm``
    is None when the EV matrix does not fit the event types. ``fix_rounding_clamp`` and
    ``fix_run_spill`` go to :func:`stim_cell2mat` (each event stays in its own run: fixed).

    ``fix_detrend`` (the default; docs/differences.md "The model detrended like the data"): the
    columns of a concatenation also get the detrends concatTSeries applied to the data, in the
    data's order -- with ``highpassDesign`` (the design gets the runs' temporal filtering), each
    run's linear trend (eventRelatedDetrend, the slope only) before the filter when the
    concatenation detrended (analysis/eventrelated.py ``concat_detrended``: 'Detrend and
    highpass', 'Detrend only'; ``filter_type``: the concatenation's filterType when concatInfo
    holds none -- an older concatTSeries' -- from its .mat params, eventrelated.py
    ``scan_filter_type``); with ``projectOutGlobalComponent``, projectOutMeanVector's own
    detrend before the projection (what the projection's target-ROI voxels went through: one
    design serves every voxel) -- and then their mean is removed again (the data's is, by
    getGlmStatistics' percent-signal conversion). ``fix_detrend=False``: MATLAB's makeDesignMatrix
    (mean removal, filter, projection: makeDesignMatrix.m:107-121).

    With ``verbose`` it warns when the HRF does not start from zero (any first sample above
    0.05, unless the model is the identity: deconvolution). The saturation (nonLinearityCorrection
    with an HRF model that reports maxModelHrf -- hrfDoubleGamma: glmAnalysis passes
    ``params.hrfParams`` as the model returned them, maxModelHrf included, so the driver passes
    feval_hrf's params) is not ported yet and raises NotImplementedError -- also when
    ``params.hrfModel`` names such a model but ``params.hrfParams`` (the dialogs', which do not
    compute the model) lacks maxModelHrf, where MATLAB would saturate after updating them. For
    the other models MATLAB ignores nonLinearityCorrection, and so does the port."""
    warn_fn = warn
    if params is None or (not isinstance(params, (MatStruct, dict)) and is_empty(params)):
        params = MatStruct()
    if _not_defined(params, "scanParams"):
        params = (params.copy(deep=False) if isinstance(params, MatStruct)
                  else MatStruct(dict(params)))
        params.scanParams = [MatStruct()]
        scan_num = 1
    if scan_num is None:
        raise ValueError("(makeDesignMatrix) scanNum is needed when params.scanParams is given")
    if verbose is None or is_empty(verbose):
        verbose = 1
    sp = _cell_get(params["scanParams"], int(scan_num) - 1)
    if sp is None:
        sp = MatStruct()
    out = d.copy(deep=False)
    hrf = np.asarray(d.hrf, dtype=float)
    if hrf.ndim == 1:
        hrf = hrf.reshape(-1, 1)

    # check if the hrf starts from zero (except if it is the identity matrix, the deconvolution
    # case); the || short-circuits, so the inverse is computed only for a square model
    if verbose and np.any(hrf[0, :] > .05):
        square = hrf.shape[0] == hrf.shape[1]
        if not square or np.any(minv(hrf) - hrf > 1e-6):
            _warn(warn_fn)(f"(makeDesignMatrix) HRF does not start from zero (hrf(0) = "
                           f"{_mat2str(hrf[0:1, :])})")

    hrf_params = params["hrfParams"] if "hrfParams" in params else None
    reports_max = (isinstance(hrf_params, (MatStruct, dict)) and "maxModelHrf" in hrf_params) \
        or ("hrfModel" in params and isinstance(params["hrfModel"], str)
            and params["hrfModel"] in _MODELS_WITH_MAX_HRF)
    if _true(params, "nonLinearityCorrection") and reports_max:
        raise NotImplementedError("(makeDesignMatrix) nonLinearityCorrection (the saturation "
                                  "correction) not ported yet")
    saturation_threshold = np.full(hrf.shape[1], np.inf)

    estimation_ss = _scalar(sp["estimationSupersampling"]) \
        if not _not_defined(sp, "estimationSupersampling") else 1.0
    tr = _scalar(d.tr)
    acquisition_delay = _scalar(sp["acquisitionDelay"]) \
        if not _not_defined(sp, "acquisitionDelay") else tr / 2

    stimvol = _vectors(d.stimvol)
    n_events = len(stimvol)
    if "stimToEVmatrix" in sp and not is_empty(sp["stimToEVmatrix"]):
        # match stimNames in params to stimNames in structure d
        matrix = np.atleast_2d(np.asarray(sp["stimToEVmatrix"], dtype=float))
        is_in, which = ismember_names(_names(d.get("stimNames")), _names(sp.get("stimNames")))
        rows = n_events
        if is_in.size > n_events and np.any(is_in[n_events:]):
            # MATLAB grows stimToEVmatrix when a logical index longer than it assigns past its end
            rows = int(np.flatnonzero(is_in)[-1]) + 1
        stim_to_ev = np.zeros((rows, matrix.shape[1]))
        sel = np.flatnonzero(is_in)
        stim_to_ev[sel, :] = matrix[which[sel], :]
        if stim_to_ev.shape[0] != n_events:
            _warn(warn_fn)("(makeDesignMatrix) EV combination matrix is incompatible with number "
                           "of event types")
            out.scm = None
            return out
    else:
        stim_to_ev = np.eye(n_events)

    # if we have only a single run then we set the runTransitions for that single run
    concat = d.get("concatInfo") if "concatInfo" in d else None
    if is_empty(concat):
        run_transition = np.array([[1.0, _scalar(np.asarray(d.dim, dtype=float).ravel()[3])]])
    else:
        run_transition = np.atleast_2d(np.asarray(concat.runTransition, dtype=float)).copy()

    design_ss = _scalar(d.designSupersampling)
    number_samples = np.diff(run_transition, axis=1).ravel() + 1
    rounded_ss = float(mround(design_ss))
    run_transition[:, 0] = (run_transition[:, 0] - 1) * rounded_ss + 1
    run_transition[:, 1] = run_transition[:, 1] * rounded_ss

    # apply duration and convert to matrix form
    stim_durations = d.get("stimDurations") if "stimDurations" in d else None
    stim_matrix, _ = stim_cell2mat(stimvol, stim_durations, run_transition, warn=warn_fn,
                                   fix_rounding_clamp=fix_rounding_clamp,
                                   fix_run_spill=fix_run_spill)
    # if design sampling is larger than estimation sampling, correct the amplitude of the hrf
    stim_matrix = stim_matrix * estimation_ss / design_ss

    # apply EV combination matrix
    out.EVmatrix = stim_matrix @ stim_to_ev
    has_concat_field = "concatInfo" in d
    hipass = concat.get("hipassfilter") if has_concat_field and isinstance(concat, MatStruct) \
        else None
    projection = concat.get("projection") if has_concat_field and isinstance(concat, MatStruct) \
        else None
    from ..eventrelated import concat_detrended, detrend_columns
    run_detrend = bool(fix_detrend) and has_concat_field and _true(sp, "highpassDesign") \
        and concat_detrended(concat, filter_type)
    ds_factor = design_ss / estimation_ss
    ds_sample = np.floor(mrem(acquisition_delay, tr / estimation_ss) * design_ss
                         / estimation_ss / tr) + 1
    first_acq = int(np.floor(acquisition_delay / tr * estimation_ss)) + 1
    if estimation_ss != int(estimation_ss):
        # m(first:estimationSupersampling:end,:) with a non-integer step: MATLAB's subscript error
        raise ValueError(f"(makeDesignMatrix) Subscript indices must be real positive integers "
                         f"(estimationSupersampling {estimation_ss:g})")
    step = int(estimation_ss)
    all_scm = []
    for i_run in range(run_transition.shape[0]):
        cols = []
        this_ev = out.EVmatrix[int(run_transition[i_run, 0]) - 1:int(run_transition[i_run, 1]), :]
        for i_ev in range(this_ev.shape[1]):
            # convn(thisEVmatrix(:,iEV), d.hrf): full convolution with each component
            m = np.stack([np.convolve(this_ev[:, i_ev], hrf[:, k]) for k in range(hrf.shape[1])],
                         axis=1) if this_ev.shape[0] and hrf.shape[0] else \
                np.zeros((max(this_ev.shape[0] + hrf.shape[0] - 1, 0), hrf.shape[1]))
            # apply saturation (Inf: none -- the correction is not ported)
            m = np.minimum(m, saturation_threshold[None, :])
            # downsample to estimation sampling rate, with constant integral
            m = mr_downsample(m, ds_factor, ds_sample)
            # remove extra samples
            m = m[:int(estimation_ss * number_samples[i_run]), :]
            # only keep acquisition samples
            m = m[first_acq - 1::step, :]
            # remove mean (mean over the first non-singleton dimension, as MATLAB's mean)
            if m.shape[0] == 1 and m.shape[1] > 1:
                m = m - np.mean(m)
            elif m.shape[0]:
                m = m - np.mean(m, axis=0, keepdims=True)
            # apply the same filter as original data
            if has_concat_field:
                detrended = False
                if run_detrend:                     # concatTSeries' detrend, before its filter
                    m = detrend_columns(m)
                    detrended = True
                filt = _cell_get(hipass, i_run)
                if filt is not None and not is_empty(filt) and _true(sp, "highpassDesign"):
                    f = np.asarray(filt, dtype=float).ravel(order="F")
                    m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
                proj = _cell_get(projection, i_run)
                if proj is not None and not is_empty(proj) and _true(sp, "projectOutGlobalComponent"):
                    if fix_detrend:                 # projectOutMeanVector detrends what it projects
                        m = detrend_columns(m)
                        detrended = True
                    smv = np.asarray(proj.sourceMeanVector, dtype=float).reshape(1, -1)
                    weight = smv @ m
                    m = m - smv.T @ weight
                if detrended and m.shape[0]:        # (the slope removal moved the mean)
                    m = m - np.mean(m, axis=0, keepdims=True)
            cols.append(m)
        all_scm.append(np.hstack(cols) if cols else np.zeros((0, 0)))
    out.nhdr = float(stim_to_ev.shape[1])
    out.scm = np.vstack(all_scm) if all_scm else np.zeros((0, 0))
    out.hdrlen = float(hrf.shape[0])
    out.nHrfComponents = float(hrf.shape[1])
    out.runTransitions = run_transition
    return out


# ------------------------------------------------------------------------- testDesignMatrix.m
def test_design_matrix(design_matrix, n_hdr, n_hrf_components, ev_names, *, disp=None):
    """``nullComponents = testDesignMatrix(designMatrix, nHdr, nHrfComponents, EVnames)``: the
    columns of the design that are all zero (1-based, as a (1, n) row; None -- MATLAB's [] --
    when there are none), listed per EV ("EV 'name': Components [k ...]")."""
    x = np.asarray(design_matrix, dtype=float) if design_matrix is not None else np.zeros((0, 0))
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.size == 0:
        return None
    null = np.all(x == 0, axis=0)
    if not np.any(null):
        return None
    null_components = np.flatnonzero(null) + 1
    say = _disp(disp)
    say("(testDesignMatrix) The following EV components cannot be estimated because the "
        "corresponding column in the design is null")
    names = _names(ev_names)
    n_hdr, n_comp = int(_scalar(n_hdr)), int(_scalar(n_hrf_components))
    for i_ev in range(1, n_hdr + 1):
        comps = np.arange((i_ev - 1) * n_comp + 1, i_ev * n_comp + 1)
        which = np.flatnonzero(np.isin(comps, null_components)) + 1
        if which.size:
            name = names[i_ev - 1] if i_ev - 1 < len(names) else ""
            say("EV '%s': Components %s" % (name, _mat2str(row(which))))
    return row(null_components)


# ------------------------------------------------------------------------ makeContrastNames.m
def make_contrast_names(contrasts, ev_names, t_test_side="Both") -> list:
    """``contrastNames = makeContrastNames(contrasts, EVnames, tTestSide)``: a name for each row of
    ``contrasts``: the EV's name for a one-EV contrast of weight 1 (``'2*name'`` for another
    weight, num2str's text); ``'A VS B'`` for a difference of two EVs ('Right': ``'A > B'`` or
    ``'A < B'`` by the sign of the weights, 'Left' the other way); ``'Average(A, B, ...)'`` when
    the non-zero weights are all equal; mat2str of the row otherwise."""
    c = np.atleast_2d(np.asarray(contrasts, dtype=float)) if contrasts is not None \
        and not is_empty(contrasts) else np.zeros((0, 0))
    names = _names(ev_names)
    side = "Both" if t_test_side is None or is_empty(t_test_side) else str(t_test_side)
    out = []
    for i in range(c.shape[0]):
        r = c[i]
        nz = np.flatnonzero(r)
        if nz.size == 1:                        # the contrast is one EV
            k = int(nz[0])
            if np.sum(r) == 1:
                out.append(names[k])
            else:
                out.append(num2str(r[k]) + "*" + names[k])
        elif nz.size == 2 and np.sum(r) == 0:   # a comparison of 2 EVs
            ev1, ev2 = int(nz[0]), int(nz[-1])
            if side == "Both":
                connector = " VS "
            elif side == "Right":
                connector = " > " if r[ev1] > r[ev2] else " < "
            elif side == "Left":
                connector = " < " if r[ev1] > r[ev2] else " > "
            else:
                raise ValueError(f"(makeContrastNames) unknown tTestSide '{side}'")
            out.append(names[ev1] + connector + names[ev2])
        elif np.all(np.diff(r[nz]) == 0):       # a mean of several EVs
            name = "Average("
            for k in nz:
                name += names[int(k)] + ", "
            # MATLAB: name(end-1) = ')'; name(end) = [] (an all-zero row gives 'Averag)')
            name = name[:-2] + ")" if len(name) >= 2 else name
            out.append(name)
        else:
            out.append(_mat2str(c[i:i + 1, :]))
    return out


# ------------------------------------------------------------------ computeNormalEquations.m
def compute_normal_equations(design_matrix, *, warn=None):
    """``[invCovEVs, pinv_X] = computeNormalEquations(designMatrix)``: with X'X of full rank
    (MATLAB's rank), ``inv(X'X)`` and ``(X'X)\\X'`` (mldivide: Cholesky for this symmetric
    positive definite matrix); otherwise -- with a warning that the design covariance matrix is
    rank deficient -- the pseudo-inverses ``pinv(X)`` and ``pinv(X'X)`` (MATLAB's tolerance).
    X'X is made exactly symmetric, as MATLAB's ``A'*A`` (syrk) gives it."""
    x = np.asarray(design_matrix, dtype=float)
    cov = x.T @ x
    upper = np.triu(cov)
    cov = upper + np.triu(cov, 1).T
    rank = mrank(cov)
    if rank == cov.shape[0]:
        inv_cov = minv(cov)
        pinv_x = mldivide(cov, x.T)
    else:
        _warn(warn)(f"(computeNormalEquations) Design covariance matrix ({cov.shape[0]}x"
                    f"{cov.shape[1]}) is rank {rank}. Using pseudo-inverse to invert.")
        pinv_x = mpinv(x)
        inv_cov = mpinv(x.T @ x)
    return inv_cov, pinv_x


# ---------------------------------------------------------------------- convertOldGlmParams.m
def convert_old_glm_params(params):
    """``params = convertOldGlmParams(params)``: re-organizes the params of older GLM analyses for
    the current code (glmAnalysisGUI, glmPlot): testParams merged in, contrast -> contrasts,
    f_tests -> fTests / restrictions, hrfDiffGamma -> hrfDoubleGamma, inplaceConcat or
    applyFiltering -> hrfDeconvolution, hrfParams.incDeriv -> includeDerivative, scan params'
    trSupersampling -> designSupersampling, supersamplingMode / stimDurationMode, correctionType
    -> covCorrectionMethod, n_rand -> nResamples, the old output switches, maskContrastOverlay
    -> alphaContrastOverlay. Returns a new struct (the caller's is not changed); scan params that
    change are copied first."""
    if params is None or (not isinstance(params, (MatStruct, dict)) and is_empty(params)):
        return params
    p = params.copy(deep=False) if isinstance(params, MatStruct) else MatStruct(dict(params))

    if "testParams" in p:
        tp = p.testParams
        if isinstance(tp, (MatStruct, dict)):
            for k, v in (tp.items() if isinstance(tp, MatStruct) else dict(tp).items()):
                p[k] = v                                          # copyFields(testParams, params)
        p.rmfield("testParams")

    if "contrast" in p:
        if "contrasts" not in p:
            p.contrasts = p.contrast
        p.rmfield("contrast")

    if "f_tests" in p:
        ft = p.f_tests
        if isinstance(ft, str):
            from ...core.mlrutil import str2num
            p.fTests = str2num(ft)                                # eval(params.f_tests)
        else:
            p.fTests = ft
        p.numberFtests = float(np.atleast_2d(np.asarray(p.fTests, dtype=float)).shape[0]) \
            if not is_empty(p.fTests) else 0.0
        p.rmfield("f_tests")
    if "params" in p:
        if "fTests" in p:
            ft = np.atleast_2d(np.asarray(p.fTests, dtype=float)) if not is_empty(p.fTests) \
                else np.zeros((0, 0))
            restrictions = list(as_cell_items(p.restrictions)) if "restrictions" in p and \
                not is_empty(p.restrictions) else []
            for i in range(ft.shape[0]):
                mat = np.diag(ft[i])
                if i < len(restrictions):
                    restrictions[i] = mat
                else:
                    restrictions.append(mat)
            from ...mlab import cell_row
            p.restrictions = cell_row(restrictions)
            p.rmfield("fTests")

    if "hrfModel" in p and str(p.hrfModel) == "hrfDiffGamma":
        p.hrfModel = "hrfDoubleGamma"
    if "inplaceConcat" in p or "applyFiltering" in p:
        p.hrfModel = "hrfDeconvolution"

    if "hrfParams" in p and isinstance(p.hrfParams, (MatStruct, dict)):
        if "incDeriv" in p.hrfParams:
            hp = p.hrfParams.copy(deep=False) if isinstance(p.hrfParams, MatStruct) \
                else MatStruct(dict(p.hrfParams))
            hp.includeDerivative = hp.incDeriv
            hp.rmfield("incDeriv")
            p.hrfParams = hp

    # scan-specific parameters
    if "scanParams" in p and p.scanParams is not None:
        items = list(as_cell_items(p.scanParams))
        changed = False
        for i, sp in enumerate(items):
            if sp is None or is_empty(sp) or not isinstance(sp, (MatStruct, dict)):
                continue
            sp = sp.copy(deep=False) if isinstance(sp, MatStruct) else MatStruct(dict(sp))
            if "trSupersampling" in sp:
                sp.designSupersampling = sp.trSupersampling
                sp.rmfield("trSupersampling")
            if "supersamplingMode" not in sp:
                sp.supersamplingMode = "Automatic"
            if "forceStimOnSampleOnset" in sp and _true(sp, "forceStimOnSampleOnset"):
                sp.supersamplingMode = "Set value"
                sp.rmfield("forceStimOnSampleOnset")
            if "stimDuration" in sp and "stimDurationMode" not in sp:
                if isinstance(sp.stimDuration, str) and sp.stimDuration == "fromFile":
                    sp.stimDurationMode = "From file"
                    sp.stimDuration = None
                else:
                    sp.stimDurationMode = "Set value"
            items[i] = sp
            changed = True
        if changed:
            sp_cell = p.scanParams
            if isinstance(sp_cell, np.ndarray) and sp_cell.dtype == object:
                new = np.empty(sp_cell.shape, dtype=object)
                flat = new.reshape(-1, order="F")
                for i, v in enumerate(items):
                    flat[i] = v
                p.scanParams = flat.reshape(sp_cell.shape, order="F")
            elif isinstance(sp_cell, tuple):
                p.scanParams = tuple(items)
            elif isinstance(sp_cell, list):
                p.scanParams = items
            else:                                   # a single struct (a 1x1 cell's content)
                p.scanParams = items[0] if items else sp_cell

    if "correctionType" in p:
        p.covCorrectionMethod = p.correctionType
        p.rmfield("correctionType")
    if "n_rand" in p:
        p.nResamples = p.n_rand
        p.rmfield("n_rand")
    if "outputZStatistic" in p:
        p.rmfield("outputZStatistic")
    if "outputPValue" in p:
        p.rmfield("outputPValue")
    if "parametricTestOutput" in p:
        if str(p.parametricTestOutput) == "T/F value":
            p.outputParametricStatistic = 1.0
        else:
            p.testOutput = p.parametricTestOutput
        p.rmfield("parametricTestOutput")
    if "randomizationTestOutput" in p:
        p.rmfield("randomizationTestOutput")
    if "bootstrapTestOutput" in p:
        p.rmfield("bootstrapTestOutput")
    if "maskContrastOverlay" in p:
        p.alphaContrastOverlay = "FDR" if _true(p, "maskContrastOverlay") else "None"
        p.rmfield("maskContrastOverlay")
    return p
