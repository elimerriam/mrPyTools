"""The model detrended like the data (docs/differences.md "The model detrended like the data";
the user's decision of 2026-12-06: fixed by default, ``matlab=True`` reproduces MATLAB).

concatTSeries removes each run's linear trend from the data before its high-pass filter
('Detrend and highpass', its default, and 'Detrend only': eventRelatedDetrend, the slope only),
and projectOutMeanVector detrends the series it projects; MATLAB's makescm, makeglm and
makeDesignMatrix rebuild the model with the filter and the projection but without the detrend.
Here:

* the rule that says when a concatenation detrended (analysis/eventrelated.py
  ``concat_detrended``), for every filterType and for an old concatInfo without one -- whose
  filterType the params of the concatenation's .mat file give (0 / 1 / 2: ``concat_filter_type``,
  ``scan_filter_type``), read by every driver's prepare stage and GLM_v2's noise model;
* literal transcriptions of makescm.m and makeglm.m (and tests/test_glmv2_design.py's of
  makeDesignMatrix.m) are the port's designs with ``fix_detrend=False`` -- for 'Detrend and
  highpass', 'Detrend only', a high-pass filter without a detrend and no filtering, with and
  without a projected mean vector -- and the fixed designs are the same code with the data's
  detrends inserted where concatTSeries applied them;
* noise-free synthetic concatenations, processed by a literal transcription of concatTSeries'
  steps and built so that the percent-signal conversion divides every run by the same mean
  (its baseline set per run) and the responses fit in the model (no hdrlen truncation): with
  the fix eventRelated's, eventRelatedGlm's and GLM_v2's estimates are the truth to rounding;
  MATLAB's model is biased wherever the data were detrended -- by the size documented; a voxel
  outside the projection's target ROI (data not projected) is estimated without bias too;
* end to end on a synthetic session (tests/_session_factory.py, analysis/concat.py): the three
  drivers by default and with ``matlab=True``, their records, old-style concatenations,
  eventRelatedPlot's error bars following the analysis (and of an ROI that is not loaded;
  GLM_v2's Recompute of an erAnal: tests/test_glmv2_analysis.py), and the event-related dialogs'
  titles (MATLAB's);
* tools/model_detrend_simulation.py, whose numbers docs/differences.md gives, on a few designs.

Nothing here touches the example data.
"""

import os

import numpy as np
import pytest

from mrpytools.analysis.eventrelated import (STATISTICS_FIELD, concat_detrended, detrend_columns,
                                             get_r2, make_scm, stimconv)
from mrpytools.analysis.glm import hrf_diff_gamma, make_glm
from mrpytools.analysis.glmv2 import get_glm_statistics, hrf_deconvolution, hrf_double_gamma, \
    make_design_matrix
from mrpytools.analysis.signalproc import hipass_filter
from mrpytools.io.matfile import MatStruct
from mrpytools.mlab import cell_row

TR, CUTOFF, B = 1.5, 0.01, 1000.0
RUNS = (84, 96, 90)                 # frames per run (of different lengths)
HDRLEN = 10                         # frames of the deconvolution's responses
#: the true responses (percent of the baseline, times B/100: raw units) of two conditions,
#: zero after HDRLEN frames
TRUE_H = np.array([[0.0, 2.0, 6.0, 9.0, 8.0, 5.0, 2.0, 0.0, -1.0, -0.5],
                   [0.0, 1.0, 3.0, 5.0, 6.0, 4.0, 1.5, 0.5, -0.5, 0.0]])

#: name: (concatInfo.filterType -- None: not written --, a hipassfilter in concatInfo, the data
#: detrended by concatTSeries, the data high-pass filtered)
CASES = {
    "Detrend and highpass": ("Detrend and highpass", True, True, True),
    "Detrend only": ("Detrend only", False, True, False),
    # made by hand: concatTSeries offers no high-pass filter without its detrend (an unknown
    # filterType filters nothing), but makescm applies any hipassfilter concatInfo holds
    "Highpass only": ("Highpass only", True, False, True),
    "None": ("None", False, False, False),
    "old, filtered": (None, True, True, True),         # an older concatTSeries' concatInfo
    "old, unfiltered": (None, False, False, False),
}


# ===================================================================== literal transcriptions
def _detrend_lit(x):
    """eventRelatedDetrend.m (demean 0) on the columns: A = [(0:1/(n-1):1)' ones(n,1)],
    regcoef = ((A'*A)^-1)*A'*data, retval = data-A(:,1)*regcoef(1,:)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    a = np.column_stack([np.arange(n) * (1 / (n - 1)), np.ones(n)])
    reg = np.linalg.inv(a.T @ a) @ a.T @ x
    return x - np.outer(a[:, 0], reg[0])


def _filter_lit(m, f):
    """``real(ifft(fft(m) .* repmat(hipassfilter{runnum}', 1, size(m,2))))``"""
    return np.real(np.fft.ifft(np.fft.fft(m, axis=0) * np.ravel(f)[:, None], axis=0))


def _project_lit(m, u):
    """``projectionWeight = sourceMeanVector*m; m = m - sourceMeanVector'*projectionWeight``"""
    u = np.ravel(u).reshape(1, -1)
    return m - u.T @ (u @ m)


def _cell(c, i):
    return None if c is None else np.ravel(c, order="F")[i]


def _rt(runs):
    ends = np.cumsum(runs)
    return np.column_stack([ends - np.asarray(runs) + 1, ends]).astype(float)


def _model_filtering_lit(m, ci, r, fixed):
    """makescm.m:94-108 for run r -- the filter, the projection, the mean removal -- and, when
    ``fixed``, the data's detrends where concatTSeries applied them (eventRelatedHighpass's or
    detrendTSeries' before the filter, projectOutMeanVector's before the projection)."""
    if fixed and concat_detrended(ci):
        m = _detrend_lit(m)
    if "hipassfilter" in ci and _cell(ci.hipassfilter, r) is not None:
        m = _filter_lit(m, _cell(ci.hipassfilter, r))
    if "projection" in ci and _cell(ci.projection, r) is not None:
        if fixed:
            m = _detrend_lit(m)
        m = _project_lit(m, _cell(ci.projection, r).sourceMeanVector)
    return m - m.mean(axis=0)


def _makescm_lit(stimvol, hdrlen, ci, fixed=False):
    """makescm.m with applyFiltering (``fixed``: the port's fix, as described above)."""
    rt = np.asarray(ci.runTransition, dtype=float)
    allscm = np.zeros((int(rt[-1, 1]), len(stimvol) * hdrlen))
    for r in range(rt.shape[0]):
        first, last = int(rt[r, 0]), int(rt[r, 1])
        for s, vols in enumerate(stimvol):
            stimarray = np.zeros(last - first + 1)
            v = np.asarray(vols, dtype=float)
            stimarray[(v[(v >= first) & (v <= last)] - first).astype(int)] = 1
            m = np.zeros((stimarray.size, hdrlen))                  # stimconv
            for i in range(hdrlen):
                m[i:, i] = stimarray[:stimarray.size - i]
            allscm[first - 1:last, s * hdrlen:(s + 1) * hdrlen] = \
                _model_filtering_lit(m, ci, r, fixed)
    return allscm


def _makeglm_lit(stimvol, hrf, ci, fixed=False):
    """makeglm.m (supersampling 1): ``hipassfilter = d.concatInfo.hipassfilter`` (an error when
    concatInfo has none), the HRF convolved, its mean removed, downsampled (cumsum/diff), the
    filter; ``fixed``: the run's detrend before the filter and the mean removed after it."""
    hrf = hrf - hrf[0:1, :]
    rt = np.asarray(ci.runTransition, dtype=float)
    hipass = ci["hipassfilter"]                                     # (KeyError: MATLAB's error)
    cols_all = []
    for r in range(rt.shape[0]):
        first, last = rt[r]
        cols = []
        for vols in stimvol:
            stimarray = np.zeros(int(last - first + 1))
            v = np.asarray(vols, dtype=float)
            stimarray[(v[(v >= first) & (v <= last)] - first).astype(int)] = 1
            m = np.stack([np.convolve(stimarray, hrf[:, k])[:stimarray.size]
                          for k in range(hrf.shape[1])], axis=1)
            m = m - m.mean(axis=0)
            m = np.diff(np.vstack([np.zeros((1, m.shape[1])), np.cumsum(m, axis=0)]), axis=0)
            if fixed and concat_detrended(ci):
                m = _detrend_lit(m)
            if hipass is not None:
                m = _filter_lit(m, _cell(hipass, r))
            if fixed and concat_detrended(ci):
                m = m - m.mean(axis=0)
            cols.append(m)
        cols_all.append(np.hstack(cols))
    return np.vstack(cols_all)


def _concat_process(raw_runs, ci, case, percent=True):
    """concatTSeries.m:317-361 on each run (frames x voxels), literally: eventRelatedHighpass
    (eventRelatedDetrend, then the filter) for 'Detrend and highpass', detrendTSeries for
    'Detrend only' (the case table says what each case's data went through), then
    projectOutMeanVector's arithmetic (projectOutMeanVector.m:164-180: eventRelatedDetrend, then
    the unit vector's component removed), then the percent signal (divided by the run's mean)."""
    _, _, detrended, filtered = CASES[case]
    out = []
    for r, y in enumerate(raw_runs):
        y = np.asarray(y, dtype=float)
        if detrended:
            y = _detrend_lit(y)
        if filtered:
            y = _filter_lit(y, _cell(ci.hipassfilter, r))
        if "projection" in ci:
            y = _detrend_lit(y)
            y = _project_lit(y, _cell(ci.projection, r).sourceMeanVector)
        if percent:
            y = y / y.mean(axis=0)
        out.append(y)
    return out


# ============================================================================== construction
def _concat_info(case, runs=RUNS, projection=False, seed=0):
    ft, has_filter, _, _ = CASES[case]
    ci = MatStruct(runTransition=_rt(runs))
    if ft is not None:
        ci.filterType = ft
    if has_filter:
        ci.hipassfilter = cell_row([hipass_filter(n, TR, CUTOFF).reshape(1, -1) for n in runs])
    if projection:
        rng = np.random.default_rng(seed + 100)
        units = []
        for n in runs:          # projectOutMeanVector's unit vector: detrended, demeaned
            u = _detrend_lit(np.cumsum(rng.standard_normal(n))[:, None])[:, 0]
            u = u - u.mean()
            units.append(MatStruct(sourceName="source", sourceMeanVector=(u / np.linalg.norm(u))
                                   .reshape(1, -1)))
        ci.projection = cell_row(units)
    return ci


def _events(seed, runs=RUNS, per_run=(3, 4), tail=30):
    """Two conditions' events (1-based frames of the concatenation), early in each run with a
    blank tail of ``tail`` frames -- where MATLAB's model is biased most."""
    rng = np.random.default_rng(seed)
    rt = _rt(runs)
    out = [[], []]
    for r, n in enumerate(runs):
        frames = rng.choice(np.arange(1, n - tail), sum(per_run), replace=False) + rt[r, 0] - 1
        out[0] += list(frames[:per_run[0]])
        out[1] += list(frames[per_run[0]:])
    return [np.sort(np.asarray(o, dtype=float)) for o in out]


def _runs_of(x, runs=RUNS):
    edges = np.cumsum((0,) + tuple(runs))
    return [x[edges[r]:edges[r + 1]] for r in range(len(runs))]


def _synthetic_data(signal, ci, case, drift_seed=1):
    """Noise-free data whose processed runs are exactly (100/B) times the mean-removed processed
    signal: a baseline per run and voxel chosen so that concatTSeries' percent signal divides
    every run by B (the processed signal's run mean, mean(L_r s_r), taken out of B: the
    baseline passes the linear steps unchanged), a linear drift (removed exactly by the detrend)
    where the case detrends. ``signal``: frames x voxels. Returns (nvox, 1, 1, frames)."""
    rng = np.random.default_rng(drift_seed)
    sig_runs = _runs_of(signal)
    processed = _concat_process(sig_runs, ci, case, percent=False)
    raw = []
    for s, p in zip(sig_runs, processed):
        base = B - p.mean(axis=0)
        drift = np.outer(np.arange(s.shape[0]), rng.uniform(-0.05, 0.05, s.shape[1])) \
            if CASES[case][2] else 0.0
        raw.append(base + drift + s)
    data = np.vstack(_concat_process(raw, ci, case))
    return data.T.reshape(signal.shape[1], 1, 1, -1)


def _d(ci, stimvol, data=None):
    n = int(ci.runTransition[-1, 1])
    d = MatStruct(stimvol=stimvol, concatInfo=ci, tr=TR, dim=np.array([[2.0, 1, 1, n]]),
                  volumes=np.arange(1, n + 1, dtype=float).reshape(1, -1))
    if data is not None:
        d.data = data
        d.dim = np.array([list(data.shape)], dtype=float)
    return d


def _detrends(case, projection):
    """Whether the data went through a detrend -- concatTSeries' or projectOutMeanVector's."""
    return CASES[case][2] or projection


# ================================================================================= the rule
def test_when_a_concatenation_detrended():
    """concatTSeries' filterType as concatTSeries reads it (case-insensitive; an unknown text
    filters nothing); an old concatInfo without filterType (or with an empty or numeric one) by
    its hipassfilter, which only eventRelatedHighpass writes, after its detrend; not a
    concatenation: False. GLM_v2's noise model reads concatInfo by the same rule."""
    from mrpytools.analysis.glmv2 import preprocessing_noise_model
    f = [np.ones((1, 4))]
    for ft, want in (("Detrend and highpass", True), ("Detrend only", True),
                     ("DETREND AND HIGHPASS", True), ("detrend only", True), ("None", False),
                     ("Highpass only", False), ("Detrend", False)):
        assert concat_detrended(MatStruct(filterType=ft, hipassfilter=cell_row(f))) is want, ft
        assert concat_detrended(MatStruct(filterType=ft)) is want, ft
    rt = np.array([[1.0, 4]])
    assert concat_detrended(MatStruct(runTransition=rt, hipassfilter=cell_row(f))) is True
    assert concat_detrended(MatStruct(runTransition=rt)) is False
    assert concat_detrended(MatStruct(hipassfilter=cell_row([None]))) is False
    for ft in (1.0, ""):
        assert concat_detrended(MatStruct(filterType=ft, hipassfilter=cell_row(f))) is True
        assert concat_detrended(MatStruct(filterType=ft)) is False
    for ci in (None, MatStruct(), np.zeros((0, 0))):
        assert concat_detrended(ci) is False
    # the noise model of the effective degrees of freedom: the same reading
    for ci in (MatStruct(runTransition=rt, hipassfilter=cell_row(f)),
               MatStruct(runTransition=rt, filterType=1.0, hipassfilter=cell_row(f)),
               MatStruct(runTransition=rt, filterType="", hipassfilter=cell_row(f)),
               MatStruct(runTransition=rt), MatStruct(runTransition=rt, filterType="Detrend only"),
               MatStruct(runTransition=rt, filterType="None")):
        model = preprocessing_noise_model(ci, percent_signal=False, warn=lambda m: None)
        assert model.filter_type.lower().startswith("detrend") is concat_detrended(ci)


def test_detrend_columns_is_event_related_detrend():
    x = np.random.default_rng(3).standard_normal((37, 4)) + np.arange(37)[:, None] * 0.3
    np.testing.assert_allclose(detrend_columns(x), _detrend_lit(x), rtol=0, atol=1e-12)
    assert np.array_equal(detrend_columns(x[:1]), x[:1])        # (no trend in one frame)


def test_an_old_concatinfo_takes_its_filter_type_from_the_params():
    """An older concatTSeries' concatInfo holds no filterType -- its params, saved beside it in
    the .mat file, do: 0, 1, 2 (no filtering, 'Detrend and highpass', 'Detrend only') or a
    text. concat_filter_type reads concatInfo's text first, the params' otherwise; the rule
    and the noise model follow what it gives (an old 'Detrend only' concatenation has no
    hipassfilter, so without its params it reads as not detrended)."""
    from mrpytools.analysis.eventrelated import FILTER_TYPE_CODES, concat_filter_type
    from mrpytools.analysis.glmv2 import preprocessing_noise_model
    from mrpytools.analysis.signalproc import event_related_detrend
    rt = np.array([[1.0, 6], [7, 12]])
    old = MatStruct(runTransition=rt)                       # 'Detrend only' or 'None': no filter
    assert FILTER_TYPE_CODES == {0: "None", 1: "Detrend and highpass", 2: "Detrend only"}
    for code, name in ((0, "None"), (1, "Detrend and highpass"), (2, "Detrend only"),
                       (2.0, "Detrend only"), (np.array([[2.0]]), "Detrend only"),
                       (True, "Detrend and highpass"), ("Detrend only", "Detrend only"),
                       ("DETREND ONLY", "DETREND ONLY"), (3, None), (1.5, None), ("", None),
                       (np.zeros((0, 0)), None), (np.array([1.0, 2.0]), None)):
        assert concat_filter_type(old, MatStruct(filterType=code)) == name, code
        want = name is not None and name.lower() in ("detrend and highpass", "detrend only")
        assert concat_detrended(old, code) is want, code
    assert concat_filter_type(old) is None and concat_filter_type(old, MatStruct()) is None
    assert concat_filter_type(old, MatStruct(percentSignal=1.0)) is None
    # concatInfo's own text wins over the params (concatTSeries wrote both alike since 2013)
    new = MatStruct(runTransition=rt, filterType="None")
    assert concat_filter_type(new, MatStruct(filterType=2.0)) == "None"
    assert concat_detrended(new, 2.0) is False
    for ci in (None, MatStruct(), np.zeros((0, 0))):
        assert concat_filter_type(ci, MatStruct(filterType=2.0)) is None
        assert concat_detrended(ci, 2.0) is False
    # without its params an old 'Detrend only' concatenation reads as not detrended
    assert concat_detrended(old) is False
    # the noise model: the same reading
    quiet = {"percent_signal": False, "warn": lambda m: None}
    assert preprocessing_noise_model(old, **quiet).filter_type == "None"
    model = preprocessing_noise_model(old, filter_type=2.0, **quiet)
    assert model.filter_type == "Detrend only"
    np.testing.assert_allclose(model.operators[0], event_related_detrend(np.eye(6)), atol=1e-14)
    assert preprocessing_noise_model(old, filter_type=0, **quiet).filter_type == "None"
    assert preprocessing_noise_model(new, filter_type=2.0, **quiet).filter_type == "None"
    # the designs follow filter_type: an old 'Detrend only' concatenation's model is detrended
    stimvol = _events(9)
    ci = _concat_info("Detrend only")
    ci.rmfield("filterType")
    want = make_scm(_d(_concat_info("Detrend only"), stimvol), HDRLEN, True).scm
    assert np.array_equal(make_scm(_d(ci, stimvol), HDRLEN, True, filter_type=2.0).scm, want)
    assert not np.allclose(make_scm(_d(ci, stimvol), HDRLEN, True).scm, want)
    hrf = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0.0))
    g_new, g_old = _d(_concat_info("Detrend only"), stimvol), _d(ci, stimvol)
    g_new.supersampling = g_old.supersampling = 1.0
    assert np.array_equal(make_glm(g_old, hrf, filter_type=2.0).scm, make_glm(g_new, hrf).scm)
    _, dg = hrf_double_gamma(None, TR, TR / 2, True)
    sp = MatStruct(scanParams=[MatStruct(acquisitionDelay=TR / 2, highpassDesign=1.0)])
    designs = []
    for c, ft in ((_concat_info("Detrend only"), None), (ci, 2.0), (ci, None)):
        g = MatStruct(hrf=dg, tr=TR, stimvol=stimvol, stimNames=["a", "b"],
                      stimDurations=[np.ones(s.size) for s in stimvol], designSupersampling=1.0,
                      dim=np.array([[2.0, 1, 1, c.runTransition[-1, 1]]]), concatInfo=c)
        designs.append(make_design_matrix(g, sp, 0, 1, filter_type=ft).scm)
    assert np.array_equal(designs[0], designs[1]) and not np.allclose(designs[0], designs[2])


# ===================================================== MATLAB's designs and the fixed ones
@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_makescm_against_its_literal_transcription(case, projection):
    ci = _concat_info(case, projection=projection)
    stimvol = _events(5)
    matlab = make_scm(_d(ci, stimvol), HDRLEN, True, fix_detrend=False).scm
    np.testing.assert_allclose(matlab, _makescm_lit(stimvol, HDRLEN, ci), rtol=0, atol=1e-13)
    fixed = make_scm(_d(ci, stimvol), HDRLEN, True).scm
    np.testing.assert_allclose(fixed, _makescm_lit(stimvol, HDRLEN, ci, fixed=True), rtol=0,
                               atol=1e-13)
    assert bool(np.abs(fixed - matlab).max() > 1e-3) is _detrends(case, projection)
    # without applyFiltering nothing of concatInfo is applied, either way
    plain = make_scm(_d(ci, stimvol), HDRLEN, False).scm
    assert np.array_equal(plain, make_scm(_d(ci, stimvol), HDRLEN, False, fix_detrend=False).scm)


@pytest.mark.parametrize("case", list(CASES))
def test_makeglm_against_its_literal_transcription(case):
    """makeglm.m applies no projection; concatInfo without hipassfilter makes MATLAB's makeglm
    fail (makeglm.m:34): the port filters nothing (its crash fix), both ways."""
    ci = _concat_info(case)
    stimvol = _events(6)
    hrf = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=1.0))
    d = _d(ci, stimvol)
    d.supersampling = 1.0
    matlab = make_glm(d.copy(deep=False), hrf, fix_detrend=False).scm
    fixed = make_glm(d.copy(deep=False), hrf).scm
    if CASES[case][1]:
        np.testing.assert_allclose(matlab, _makeglm_lit(stimvol, hrf, ci), rtol=0, atol=1e-13)
        np.testing.assert_allclose(fixed, _makeglm_lit(stimvol, hrf, ci, fixed=True), rtol=0,
                                   atol=1e-13)
    else:
        with pytest.raises(KeyError):
            _makeglm_lit(stimvol, hrf, ci)
        unfiltered = ci.copy(deep=False)
        unfiltered.hipassfilter = None
        np.testing.assert_allclose(matlab, _makeglm_lit(stimvol, hrf, unfiltered), rtol=0,
                                   atol=1e-13)
        np.testing.assert_allclose(fixed, _makeglm_lit(stimvol, hrf, unfiltered, fixed=True),
                                   rtol=0, atol=1e-13)
    assert bool(np.abs(fixed - matlab).max() > 1e-3) is CASES[case][2]
    assert np.allclose(fixed.mean(axis=0), 0, atol=1e-14)       # each column mean-free


def _design_literal_fixed(hrf, d, sp, ci):
    """makeDesignMatrix.m (tests/test_glmv2_design.py's literal transcription) with the fix: the
    unfiltered mean-free columns (highpassDesign and projectOutGlobalComponent off), then per
    run the detrend before the filter when the concatenation detrended (with highpassDesign),
    the filter, projectOutMeanVector's detrend before the projection, the mean removed."""
    from test_glmv2_design import _make_design_matrix_literal
    base = {"acquisitionDelay": sp.acquisitionDelay}
    raw, _ = _make_design_matrix_literal(hrf, TR, d.stimvol, d.stimDurations, 1.0,
                                         int(ci.runTransition[-1, 1]), base, d.stimNames,
                                         {"runTransition": ci.runTransition,
                                          "hipassfilter": None, "projection": None})
    rt = np.asarray(ci.runTransition, dtype=int)
    out = []
    for r in range(rt.shape[0]):
        m = raw[rt[r, 0] - 1:rt[r, 1]]
        changed = False
        if sp.highpassDesign and concat_detrended(ci):
            m, changed = _detrend_lit(m), True
        if sp.highpassDesign and "hipassfilter" in ci:
            m = _filter_lit(m, _cell(ci.hipassfilter, r))
        if sp.projectOutGlobalComponent and "projection" in ci:
            m, changed = _detrend_lit(m), True
            m = _project_lit(m, _cell(ci.projection, r).sourceMeanVector)
        out.append(m - m.mean(axis=0) if changed else m)
    return np.vstack(out)


@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_make_design_matrix_against_its_literal_transcription(case, projection):
    from test_glmv2_design import _make_design_matrix_literal
    ci = _concat_info(case, projection=projection)
    stimvol = _events(7)
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), TR, TR / 2, True)
    d = MatStruct(hrf=hrf, tr=TR, stimvol=stimvol, stimNames=["a", "b"],
                  stimDurations=[np.ones(s.size) for s in stimvol], designSupersampling=1.0,
                  dim=np.array([[2.0, 1, 1, ci.runTransition[-1, 1]]]), concatInfo=ci)
    for hp, po in ((1, 1), (1, 0), (0, 1), (0, 0)):
        sp = MatStruct(acquisitionDelay=TR / 2, highpassDesign=float(hp),
                       projectOutGlobalComponent=float(po))
        params = MatStruct(scanParams=[sp])
        matlab = make_design_matrix(d, params, 0, 1, fix_detrend=False).scm
        want, _ = _make_design_matrix_literal(
            hrf, TR, d.stimvol, d.stimDurations, 1.0, int(ci.runTransition[-1, 1]),
            {"acquisitionDelay": TR / 2, "highpassDesign": hp, "projectOutGlobalComponent": po},
            d.stimNames, {"runTransition": ci.runTransition,
                          "hipassfilter": list(np.ravel(ci.hipassfilter)) if "hipassfilter" in ci
                          else None,
                          "projection": [np.ravel(p.sourceMeanVector) for p in
                                         np.ravel(ci.projection)] if projection else None})
        np.testing.assert_allclose(matlab, want, rtol=0, atol=1e-13)
        fixed = make_design_matrix(d, params, 0, 1).scm
        np.testing.assert_allclose(fixed, _design_literal_fixed(hrf, d, sp, ci), rtol=0,
                                   atol=1e-13)
        differs = (hp and CASES[case][2]) or (po and projection)
        assert bool(np.abs(fixed - matlab).max() > 1e-4) is bool(differs), (hp, po)


def test_not_a_concatenation_is_unchanged():
    """A scan that is not a concatenation: no concatInfo, no detrend (its data are not detrended
    either: getr2 and getGlmStatistics only remove the mean) -- the designs are MATLAB's."""
    stimvol = _events(8, runs=(100,))
    d = MatStruct(stimvol=stimvol, tr=TR, dim=np.array([[2.0, 1, 1, 100]]), supersampling=1.0)
    for ci in (None, np.zeros((0, 0))):
        dd = d.copy(deep=False)
        if ci is not None:
            dd.concatInfo = ci
        assert np.array_equal(make_scm(dd.copy(deep=False), HDRLEN, True).scm,
                              make_scm(dd.copy(deep=False), HDRLEN, True, fix_detrend=False).scm)
        hrf = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0.0))
        assert np.array_equal(make_glm(dd.copy(deep=False), hrf).scm,
                              make_glm(dd.copy(deep=False), hrf, fix_detrend=False).scm)
    _, hrf = hrf_double_gamma(None, TR, TR / 2, True)
    g = MatStruct(hrf=hrf, tr=TR, stimvol=stimvol, stimNames=["a", "b"],
                  stimDurations=[np.ones(s.size) for s in stimvol], designSupersampling=1.0,
                  dim=np.array([[2.0, 1, 1, 100]]))
    sp = MatStruct(scanParams=[MatStruct(highpassDesign=1.0, projectOutGlobalComponent=1.0)])
    assert np.array_equal(make_design_matrix(g, sp, 0, 1).scm,
                          make_design_matrix(g, sp, 0, 1, fix_detrend=False).scm)


# ====================================================== noise-free estimates against the truth
def _deconvolution_signal(stimvol, amps=(1.0, 0.5)):
    """The responses TRUE_H (zero after HDRLEN frames: nothing truncated) to the events of each
    run, in two voxels (amplitudes ``amps``): frames x 2."""
    rt = _rt(RUNS)
    s = np.zeros(int(rt[-1, 1]))
    for r in range(rt.shape[0]):
        first, last = int(rt[r, 0]), int(rt[r, 1])
        for c, vols in enumerate(stimvol):
            arr = np.zeros(last - first + 1)
            v = vols[(vols >= first) & (vols <= last)]
            arr[(v - first).astype(int)] = 1
            s[first - 1:last] += stimconv(arr, HDRLEN) @ TRUE_H[c]
    return np.outer(s, amps)


@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_event_related_estimates_are_the_truth(case, projection):
    """makescm + getr2 on a noise-free concatenation: with the fix ehdr = 100/B times the
    responses (each voxel's amplitude) to 1e-9; MATLAB's model is biased wherever a detrend
    reached the data, exact where none did."""
    ci = _concat_info(case, projection=projection, seed=11)
    stimvol = _events(11)
    data = _synthetic_data(_deconvolution_signal(stimvol), ci, case)
    truth = 100 / B * np.stack([TRUE_H, 0.5 * TRUE_H])
    fixed = get_r2(make_scm(_d(ci, stimvol, data), HDRLEN, True), verbose=False)
    np.testing.assert_allclose(fixed.ehdr[:, 0, 0], truth, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fixed.r2, 1.0, rtol=0, atol=1e-12)
    matlab = get_r2(make_scm(_d(ci, stimvol, data), HDRLEN, True, fix_detrend=False),
                    verbose=False)
    err = np.abs(matlab.ehdr[:, 0, 0] - truth).max() / np.abs(truth).max()
    assert bool(err > 1e-3) is _detrends(case, projection), err


@pytest.mark.parametrize("case", list(CASES))
def test_voxels_outside_the_projection_target_are_estimated_without_bias(case):
    """projectOutMeanVector detrends and projects only its target ROI's voxels; one design --
    with the projection, and with the fix its detrend -- serves every voxel. For a voxel outside
    the target (its data filtered by concatTSeries alone) the estimates are still the truth: the
    projection's detrend and the projection remove from each column one direction (the run's
    ramp; the unit mean vector, detrended and demeaned), the final columns are orthogonal to
    both, and the data's component along them goes into the residual -- r2 below 1, the
    docs/differences.md paragraph "Voxels outside the projection's target ROI". MATLAB's model
    (projection without its detrend) is exact for them only where nothing detrended the data."""
    ci = _concat_info(case, projection=True, seed=14)
    outside = ci.copy(deep=False)
    outside.rmfield("projection")                       # the voxel's data: no projection
    stimvol = _events(14)
    data = _synthetic_data(_deconvolution_signal(stimvol), outside, case)
    truth = 100 / B * np.stack([TRUE_H, 0.5 * TRUE_H])
    fixed = get_r2(make_scm(_d(ci, stimvol, data), HDRLEN, True), verbose=False)
    np.testing.assert_allclose(fixed.ehdr[:, 0, 0], truth, rtol=0, atol=1e-9)
    assert np.all(np.asarray(fixed.r2) < 1 - 1e-6)    # (the ramp's and u's share: unexplained)
    matlab = get_r2(make_scm(_d(ci, stimvol, data), HDRLEN, True, fix_detrend=False),
                    verbose=False)
    err = np.abs(matlab.ehdr[:, 0, 0] - truth).max() / np.abs(truth).max()
    assert bool(err > 1e-3) is CASES[case][2], err


@pytest.mark.parametrize("case", list(CASES))
def test_glm_estimates_are_the_truth(case):
    """makeglm + getr2 on a noise-free concatenation of canonical responses (the data built with
    the model's own unfiltered columns, makeglm's without concatInfo): with the fix the betas are
    100/B times the true ones; MATLAB's are biased where the data were detrended."""
    ci = _concat_info(case, seed=12)
    stimvol = _events(12)
    hrf = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0.0))
    rt = _rt(RUNS)
    cols = []
    for r in range(rt.shape[0]):           # each run's unfiltered columns (no concatInfo)
        first, last = rt[r]
        run_sv = [v[(v >= first) & (v <= last)] - first + 1 for v in stimvol]
        dr = MatStruct(stimvol=run_sv, dim=np.array([[1.0, 1, 1, last - first + 1]]),
                       supersampling=1.0)
        cols.append(make_glm(dr, hrf, fix_detrend=False).scm)
    betas = np.array([[8.0, 4.0], [3.0, 6.0]])                   # voxels x conditions
    data = _synthetic_data(np.vstack(cols) @ betas.T, ci, case)
    d = _d(ci, stimvol, data)
    d.supersampling = 1.0
    fixed = get_r2(make_glm(d.copy(deep=False), hrf), verbose=False)
    np.testing.assert_allclose(fixed.ehdr[:, 0, 0, :, 0], 100 / B * betas, rtol=0, atol=1e-9)
    matlab = get_r2(make_glm(d.copy(deep=False), hrf, fix_detrend=False), verbose=False)
    err = np.abs(matlab.ehdr[:, 0, 0, :, 0] - 100 / B * betas).max() / (100 / B * betas).max()
    assert bool(err > 1e-3) is CASES[case][2], err


@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_glm_v2_estimates_are_the_truth(case, projection):
    """makeDesignMatrix (hrfDeconvolution, highpassDesign, projectOutGlobalComponent) +
    getGlmStatistics: with the fix the estimates are the truth; MATLAB's design is biased
    wherever a detrend reached the data."""
    ci = _concat_info(case, projection=projection, seed=13)
    stimvol = _events(13)
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=HDRLEN * TR), TR, None, True)
    n = int(ci.runTransition[-1, 1])
    d = MatStruct(hrf=hrf, tr=TR, stimvol=stimvol, stimNames=["a", "b"],
                  stimDurations=[np.ones(s.size) for s in stimvol], designSupersampling=1.0,
                  dim=np.array([[2.0, 1, 1, n]]), concatInfo=ci,
                  volumes=np.arange(1, n + 1, dtype=float).reshape(1, -1),
                  emptyEVcomponents=None)
    off = MatStruct(scanParams=[MatStruct(acquisitionDelay=TR / 2, highpassDesign=0.0,
                                          projectOutGlobalComponent=0.0)])
    raw = make_design_matrix(d, off, 0, 1).scm               # the unfiltered mean-free columns
    truth = np.stack([TRUE_H, 0.5 * TRUE_H])                  # voxels x EVs x lags
    data = _synthetic_data(raw @ truth.reshape(2, -1).T, ci, case)
    on = MatStruct(scanParams=[MatStruct(acquisitionDelay=TR / 2, highpassDesign=1.0,
                                         projectOutGlobalComponent=1.0)])
    out = {}
    for fix in (True, False):
        dd = make_design_matrix(d, on, 0, 1, fix_detrend=fix)
        dd.data = data
        dd.dim = np.array([list(data.shape)], dtype=float)
        out[fix], _ = get_glm_statistics(dd, MatStruct(), 0, "double", 1, warn=lambda m: None,
                                         rdf_mode="matlab")
    np.testing.assert_allclose(out[True].ehdr[:, 0, 0], 100 / B * truth, rtol=0, atol=1e-9)
    err = np.abs(out[False].ehdr[:, 0, 0] - 100 / B * truth).max() / (100 / B * truth).max()
    assert bool(err > 1e-3) is _detrends(case, projection), err


# ================================================================= end to end, on a session
E2E_FILTERS = ("Detrend and highpass", "Detrend only", "None")    # concatTSeries' choices
E2E_RUNS, JUNK = (96, 96, 96), 1
E2E_BETAS = np.array([8.0, 4.0])              # the canonical responses' amplitudes (raw units)


def _e2e_events():
    """Each run's events (run-relative 1-based frames after the junk frame), early in the run."""
    return [[np.sort(v) - _rt(E2E_RUNS)[r, 0] + 1
             for v in (lambda ev: [e[(e >= _rt(E2E_RUNS)[r, 0]) & (e <= _rt(E2E_RUNS)[r, 1])]
                                   for e in ev])(_events(21, E2E_RUNS))]
            for r in range(len(E2E_RUNS))]


def _e2e_signals(events, hrf):
    """Per run: the deconvolution signal (TRUE_H to each condition) and the canonical one
    (makeglm's own columns of the run, no concatInfo, times E2E_BETAS), frames x 2."""
    out = []
    for r, n in enumerate(E2E_RUNS):
        dec = np.zeros(n)
        for c, v in enumerate(events[r]):
            arr = np.zeros(n)
            arr[(v - 1).astype(int)] = 1
            dec += stimconv(arr, HDRLEN) @ TRUE_H[c]
        dr = MatStruct(stimvol=events[r], dim=np.array([[1.0, 1, 1, n]]), supersampling=1.0)
        can = make_glm(dr, hrf, fix_detrend=False).scm @ E2E_BETAS
        out.append(np.column_stack([dec, can]))
    return out


@pytest.fixture
def e2e(tmp_path, monkeypatch):
    """Three runs of 3 x 2 x 1 voxels: voxel (k, 0) holds the deconvolution signal, (k, 1) the
    canonical one, each with a baseline per run such that concatenating with E2E_FILTERS[k]
    divides every run by B (and, for a detrending filter, a linear drift); stimvol stimfiles;
    then the three concatenations (Concatenation scans 1-3), one per filterType."""
    from _session_factory import make_session
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.core.mlr import close_session, mlr
    from mrpytools.core.view import view_set
    from mrpytools.io import matfile
    hrf = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0.0))
    events = _e2e_events()
    signals = _e2e_signals(events, hrf)
    rng = np.random.default_rng(22)
    datas = []
    for r, n in enumerate(E2E_RUNS):
        data = np.zeros((3, 2, 1, n + JUNK))
        for k, case in enumerate(E2E_FILTERS):
            ci = MatStruct(runTransition=np.array([[1.0, n]]))
            if case == "Detrend and highpass":
                ci.hipassfilter = cell_row([hipass_filter(n, TR, CUTOFF).reshape(1, -1)])
            processed = _concat_process([signals[r]], ci, case, percent=False)[0]
            for y in range(2):
                drift = rng.uniform(-0.05, 0.05) * np.arange(n) if CASES[case][2] else 0.0
                data[k, y, 0, JUNK:] = B - processed[:, y].mean() + drift + signals[r][:, y]
                data[k, y, 0, :JUNK] = B + 300.0
        datas.append(data.astype(np.float32))
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=JUNK, tr=TR, monkeypatch=monkeypatch)
    etc = os.path.join(root, "Etc")
    os.makedirs(etc)
    for r in range(len(E2E_RUNS)):
        cells = np.empty((1, 2), dtype=object)
        names = np.empty((1, 2), dtype=object)
        for c in range(2):
            cells[0, c] = (events[r][c] + JUNK).reshape(1, -1)      # (the file counts the junk)
            names[0, c] = "AB"[c]
        matfile.savemat(os.path.join(etc, f"stim{r + 1}.mat"), {"stimvol": cells,
                                                                "stimNames": names})
        view_set(v, "curScan", r + 1)
        view_set(v, "stimfilename", f"stim{r + 1}.mat")
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    for case in E2E_FILTERS:
        p = concat_tseries(v, just_get_params=True, default_params=True)
        p.filterType = case
        concat_tseries(v, p)
    view_set(v, "curGroup", 2)
    yield v, hrf
    close_session()


def _e2e_er_params(v, scan):
    from mrpytools.analysis.eventrelated import default_eventrelated_params
    return default_eventrelated_params(v, "Concatenation", scan_list=[scan], hdrlen=HDRLEN * TR,
                                       save_name=f"er{scan}")


def test_end_to_end_event_related(e2e):
    """eventRelated on each concatenation: by default the voxel's estimates are the truth (to the
    float32 the concatenation is stored in), the analysis records 'corrected'; matlab=True
    stores MATLAB's makescm design (the literal transcription, on the scan's concatInfo) and
    records 'matlab' -- its estimates biased where concatTSeries detrended."""
    from mrpytools.analysis.eventrelated import event_related
    from mrpytools.core.view import view_get
    v, _ = e2e
    truth = 100 / B * TRUE_H
    for scan, case in enumerate(E2E_FILTERS, start=1):
        ci = view_get(v, "concatInfo", scan, 2)
        assert str(ci.filterType) == case and concat_detrended(ci) is CASES[case][2]
        d = event_related(v, _e2e_er_params(v, scan), save=False, verbose=False)
        a = view_get(v, "analysis")
        assert a.params[STATISTICS_FIELD] == "corrected"
        got = np.asarray(d.ehdr, dtype=float)[scan - 1, 0, 0]
        np.testing.assert_allclose(got, truth, rtol=0, atol=1e-4 * np.abs(truth).max())
        dm = event_related(v, _e2e_er_params(v, scan), save=False, verbose=False, matlab=True)
        assert view_get(v, "analysis").params[STATISTICS_FIELD] == "matlab"
        np.testing.assert_allclose(np.asarray(dm.scm), _makescm_lit(dm.stimvol, HDRLEN, ci),
                                   rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.asarray(d.scm),
                                   _makescm_lit(dm.stimvol, HDRLEN, ci, fixed=True), rtol=0,
                                   atol=1e-13)
        err = np.abs(np.asarray(dm.ehdr, dtype=float)[scan - 1, 0, 0] - truth).max()
        assert bool(err > 1e-3 * np.abs(truth).max()) is CASES[case][2], (case, err)


def test_end_to_end_event_related_glm(e2e):
    """eventRelatedGlm on each concatenation: by default the canonical voxel's betas are the
    truth; matlab=True stores MATLAB's makeglm design ('Detrend only' and 'None' hold no
    hipassfilter, where MATLAB's makeglm fails: unfiltered, the port's crash fix) and its
    betas are biased where concatTSeries detrended."""
    from mrpytools.analysis.glm import event_related_glm
    from mrpytools.core.view import view_get
    v, hrf = e2e
    truth = 100 / B * E2E_BETAS
    for scan, case in enumerate(E2E_FILTERS, start=1):
        p = event_related_glm(v, just_get_params=True, default_params=True, scan_list=[scan])
        d = event_related_glm(v, p.copy(deep=False), save=False, verbose=False)
        assert view_get(v, "analysis").params[STATISTICS_FIELD] == "corrected"
        got = np.asarray(d.ehdr, dtype=float)[scan - 1, 1, 0, :, 0]
        np.testing.assert_allclose(got, truth, rtol=1e-4)
        dm = event_related_glm(v, p.copy(deep=False), save=False, verbose=False, matlab=True)
        assert view_get(v, "analysis").params[STATISTICS_FIELD] == "matlab"
        ci = view_get(v, "concatInfo", scan, 2)
        lit_ci = ci if "hipassfilter" in ci else MatStruct(ci, hipassfilter=None)
        np.testing.assert_allclose(np.asarray(dm.scm), _makeglm_lit(
            [np.ravel(s) for s in np.ravel(dm.stimvol)], hrf, lit_ci), rtol=0, atol=1e-13)
        err = np.abs(np.asarray(dm.ehdr, dtype=float)[scan - 1, 1, 0, :, 0] - truth).max()
        assert bool(err > 1e-3 * truth.max()) is CASES[case][2], (case, err)


def test_end_to_end_glm_v2(e2e):
    """GLM_v2's deconvolution (hrfDeconvolution, highpassDesign on) on each concatenation: by
    default the estimates are the truth; matlab=True's design is MATLAB's (biased where the
    concatenation detrended); the record says which."""
    from mrpytools.analysis.glmv2 import analysis as GA
    from mrpytools.analysis.glmv2.dialogs import glm_analysis_gui
    from mrpytools.core.view import view_get
    v, _ = e2e
    truth = 100 / B * TRUE_H
    for scan, case in enumerate(E2E_FILTERS, start=1):
        p = glm_analysis_gui(v, default_params=True, group_name="Concatenation", scan_list=[scan])
        p.hrfModel = "hrfDeconvolution"
        p.hrfParams = MatStruct(hdrlenS=HDRLEN * TR, description="Deconvolution")
        p.contrasts, p.numberContrasts = np.zeros((0, 0)), 0.0
        p.componentsToTest = np.ones((1, HDRLEN))
        out = {}
        for matlab in (False, True):
            GA.glm_analysis(v, p.copy(deep=False), save=False, matlab=matlab)
            a = view_get(v, "analysis")
            assert GA.is_matlab_statistics(a.params) is matlab
            d = a.d[0, scan - 1]
            out[matlab] = np.asarray(d.ehdr, dtype=float)[scan - 1, 0, 0]
        np.testing.assert_allclose(out[False], truth, rtol=0, atol=1e-4 * np.abs(truth).max())
        err = np.abs(out[True] - truth).max()
        assert bool(err > 1e-3 * np.abs(truth).max()) is CASES[case][2], (case, err)


def _make_old_style(v, scan, code):
    """Rewrite Concatenation scan ``scan``'s .mat file (in tmp) as an older concatTSeries left
    it: concatInfo without filterType, params.filterType the old numeric ``code`` -- or, with
    ``code`` None, no params at all."""
    from mrpytools.core.view import view_get
    from mrpytools.io import matfile
    path = os.path.splitext(view_get(v, "tseriesPathStr", scan, 2))[0] + ".mat"
    mat = matfile.loadmat(path)
    ci = mat["concatInfo"].copy(deep=False)
    ci.rmfield("filterType")
    mat["concatInfo"] = ci
    if code is None:
        del mat["params"]
    else:
        p = mat["params"].copy(deep=False)
        p.filterType = float(code)
        mat["params"] = p
    matfile.savemat(path, mat)


def _glm_v2_deconvolution_params(v, scan):
    from mrpytools.analysis.glmv2.dialogs import glm_analysis_gui
    p = glm_analysis_gui(v, default_params=True, group_name="Concatenation", scan_list=[scan])
    p.hrfModel = "hrfDeconvolution"
    p.hrfParams = MatStruct(hdrlenS=HDRLEN * TR, description="Deconvolution")
    p.contrasts, p.numberContrasts = np.zeros((0, 0)), 0.0
    p.componentsToTest = np.ones((1, HDRLEN))
    return p


def test_end_to_end_old_concatenations_read_the_filter_type_of_their_params(e2e):
    """Concatenations as an older concatTSeries saved them -- concatInfo without filterType,
    params.filterType 1, 2 or 0 in the .mat file --: each prepare stage reads the params, so
    eventRelated, eventRelatedGlm and GLM_v2 (its design and its noise model) treat them as the
    new-style concatenations above: the estimates are the truth. Without the params, the old
    'Detrend only' concatenation (no hipassfilter) reads as not detrended: its model stays
    MATLAB's, biased."""
    from mrpytools.analysis.eventrelated import event_related, scan_filter_type
    from mrpytools.analysis.glm import event_related_glm
    from mrpytools.analysis.glmv2 import analysis as GA
    from mrpytools.core.view import view_get
    v, _ = e2e
    truth = 100 / B * TRUE_H
    codes = {"Detrend and highpass": 1, "Detrend only": 2, "None": 0}
    for scan, case in enumerate(E2E_FILTERS, start=1):
        _make_old_style(v, scan, codes[case])
        ci = view_get(v, "concatInfo", scan, 2)
        assert "filterType" not in ci and scan_filter_type(v, scan, 2) == case
        d = event_related(v, _e2e_er_params(v, scan), save=False, verbose=False)
        np.testing.assert_allclose(np.asarray(d.ehdr, dtype=float)[scan - 1, 0, 0], truth,
                                   rtol=0, atol=1e-4 * np.abs(truth).max())
        p = event_related_glm(v, just_get_params=True, default_params=True, scan_list=[scan])
        g = event_related_glm(v, p, save=False, verbose=False)
        np.testing.assert_allclose(np.asarray(g.ehdr, dtype=float)[scan - 1, 1, 0, :, 0],
                                   100 / B * E2E_BETAS, rtol=1e-4)
        GA.glm_analysis(v, _glm_v2_deconvolution_params(v, scan), save=False)
        dv = view_get(v, "analysis").d[0, scan - 1]
        np.testing.assert_allclose(np.asarray(dv.ehdr, dtype=float)[scan - 1, 0, 0], truth,
                                   rtol=0, atol=1e-4 * np.abs(truth).max())
        assert str(dv.noiseModel.filterType) == case
    # the old 'Detrend only' concatenation without its params: the hipassfilter rule
    _make_old_style(v, 2, None)
    assert scan_filter_type(v, 2, 2) is None
    d = event_related(v, _e2e_er_params(v, 2), save=False, verbose=False)
    err = np.abs(np.asarray(d.ehdr, dtype=float)[1, 0, 0] - truth).max()
    assert err > 1e-3 * np.abs(truth).max()


def test_event_related_error_bars_follow_the_analysis(e2e):
    """eventRelatedPlot's 'Compute error bars' (getr2timecourse of the ROI's mean series with the
    analysis' own d.scm): on the default analysis of the 'Detrend and highpass' concatenation
    they are the truth with (nearly) no error -- the data fit the detrended model --, on the
    matlab=True analysis MATLAB's biased responses with a residual error; drawn into the ROI
    panel with error_bars=True."""
    from mrpytools.analysis.eventrelated import event_related
    from mrpytools.core.validate import isroi
    from mrpytools.core.view import view_get, view_set
    from mrpytools.plot.interrogators import event_related_error_bars, event_related_plot
    v, _ = e2e
    scan = 1
    view_set(v, "curScan", scan)
    roi = isroi(MatStruct(name="vox", voxelSize=np.asarray(view_get(v, "scanVoxelSize"),
                                                           float).reshape(1, 3),
                          xform=np.asarray(view_get(v, "scanXform"), float),
                          coords=np.array([[1.0], [1.0], [1.0], [1.0]]), color="red",
                          sformCode=1.0))[1]
    view_set(v, "newROI", roi)
    truth = 100 / B * TRUE_H
    bars = {}
    for matlab in (False, True):
        event_related(v, _e2e_er_params(v, scan), save=False, verbose=False, matlab=matlab)
        er = event_related_error_bars(v, scan, "vox", cutoffr2=0.0)
        assert er.n == 1 and er.roiName == "vox" and er.ehdr.shape == truth.shape
        bars[matlab] = er
        d = view_get(v, "analysis").d[0, scan - 1]
        # the analysis' own design: getr2 of the voxel's series with d.scm
        np.testing.assert_allclose(er.ehdr, np.asarray(d.ehdr, dtype=float)[0, 0, 0],
                                   rtol=0, atol=1e-6)
        spec = event_related_plot(v, 1, scan, 1, 1, 1, [view_get(v, "roi", 1)],
                                  error_bars=True)
        panel = [p for p in spec.panels if (p.row, p.col) == (1, 1)][0]
        assert len(panel.traces) == 4 and all(t.err is not None for t in panel.traces[2:])
    np.testing.assert_allclose(bars[False].ehdr, truth, rtol=0, atol=1e-4 * np.abs(truth).max())
    assert bars[False].ehdrste.max() < 1e-3 * np.abs(truth).max()
    assert np.abs(bars[True].ehdr - truth).max() > 1e-3 * np.abs(truth).max()
    assert bars[True].ehdrste.max() > 10 * bars[False].ehdrste.max()


def test_event_related_error_bars_of_an_roi_not_loaded(e2e, monkeypatch):
    """The error bars of an ROI that is not loaded -- by name, by struct or by a number past the
    view's ROIs -- are a message and None (the name's case raised TypeError, indexing the name
    as a struct)."""
    from mrpytools.analysis.eventrelated import event_related
    from mrpytools.core.mlr import mlr
    from mrpytools.plot.interrogators import event_related_error_bars
    v, _ = e2e
    event_related(v, _e2e_er_params(v, 1), save=False, verbose=False)
    said = []
    monkeypatch.setattr(mlr, "disp", said.append)
    for roi, label in (("nope", "nope"), (MatStruct(name="gone"), "gone"), (3, "3"), (0, "0")):
        assert event_related_error_bars(v, 1, roi, cutoffr2=0.0) is None
        assert said[-1] == f"(eventRelatedPlot) ROI {label} is not loaded in the view"


def test_the_event_related_dialogs_have_matlabs_titles(e2e, monkeypatch):
    """MATLAB parity of the dialogs' titles: eventRelatedGUI's 'Event Related Parameters', the
    scan list selectInList(view,'scans')'s 'Choose Scans', the per-scan dialog without a title
    (getEventRelatedVarname.m:118) mrParamsDialog's 'Set parameters'; eventRelatedGlmGUI's 'GLM
    parameters', 'hrfModel:hrfDiffGamma', the same scan list and per-scan dialog."""
    from mrpytools.analysis.eventrelated import event_related_gui
    from mrpytools.analysis.glm import event_related_glm_gui
    from mrpytools.core.mlr import mlr
    v, _ = e2e
    titles = []

    def dialog(title, info, defaults=None, **kwargs):
        titles.append(title)
        return dict(defaults)

    def ask(title, info, default=None):
        titles.append(title)
        return [1]
    monkeypatch.setattr(mlr, "params_dialog", dialog)
    monkeypatch.setattr(mlr, "ask", ask)
    p = event_related_gui(v, "Concatenation")
    assert p is not None and titles == ["Event Related Parameters", "Choose Scans",
                                        "Set parameters"]
    titles.clear()
    p = event_related_glm_gui(v, "Concatenation")
    assert p is not None and titles == ["GLM parameters", "hrfModel:hrfDiffGamma",
                                        "Choose Scans", "Set parameters"]


# ============================================================== the documented size of the bias
def _simulation_tool():
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools",
                        "model_detrend_simulation.py")
    spec = importlib.util.spec_from_file_location("model_detrend_simulation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_simulation_behind_the_documented_bias():
    """tools/model_detrend_simulation.py (docs/differences.md's numbers come from its 200 designs
    a layout) on 12 designs: the port's estimates are the truth on every design (the tool stops
    otherwise); MATLAB's response peaks are biased low -- a few percent with 'Detrend and
    highpass' (-7 % on average when the events stop two thirds into each run), some 20 % with
    'Detrend only' there, the error rising over the response's frames (tilted) --, little when
    the events run to the end; with a projection pRF's rule is biased too, the port not."""
    sim = _simulation_tool()
    res = sim.simulate(12, seed=1, models=("eventRelated",))
    for key, r in res.items():
        assert r["port"] < 1e-10 and r["matlab"].size >= 30, key
    early = res[("eventRelated", "Detrend and highpass", "early")]
    assert -0.12 < early["matlab"].mean() < -0.03 and early["tilt"].mean() > 0.05
    assert res[("eventRelated", "Detrend only", "early")]["matlab"].mean() < -0.12
    assert abs(res[("eventRelated", "Detrend and highpass", "spread")]["matlab"].mean()) < 0.01
    proj = sim.simulate(6, seed=1, models=("eventRelated",), filters=("None",),
                        layouts=("tail",), projection=True)[("eventRelated", "None", "tail")]
    assert proj["port"] < 1e-10 and np.abs(proj["prf"]).max() > 1e-3
    np.testing.assert_allclose(proj["prf"], proj["matlab"], rtol=1e-6, atol=1e-9)
    assert "the port's largest error" in sim.report({("eventRelated", "None", "tail"): proj})
