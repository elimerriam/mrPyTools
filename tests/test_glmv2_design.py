"""GLM_v2's design matrix (analysis/glmv2/design.py): stimCell2Mat, makeDesignMatrix,
testDesignMatrix, makeContrastNames, computeNormalEquations and convertOldGlmParams -- literal
transcriptions of the MATLAB code compared with the port, known answers, MATLAB's quirks, and
the 7T event-related session (read-only)."""

import math

import numpy as np
import pytest

from mrpytools.analysis.glmv2 import (compute_normal_equations, convert_old_glm_params,
                                      hrf_deconvolution, hrf_double_gamma, make_contrast_names,
                                      make_design_matrix, mr_downsample, mrem, stim_cell2mat,
                                      test_design_matrix as design_null_columns)
from mrpytools.io.matfile import MatStruct


# ----------------------------------------------------------------------- MATLAB transcriptions
def _stim_cell2mat_literal(stim_onsets, stim_durations, run_transitions):
    """stimCell2Mat.m line by line (integer onsets)."""
    onsets = [np.array(o, dtype=float).ravel() for o in stim_onsets]
    if stim_durations is not None:
        durations = [np.array(x, dtype=float).ravel() for x in stim_durations]
        for i in range(len(onsets)):
            if onsets[i].size:
                max_duration = int(durations[i].max())
                stim_num = durations[i].size
                present = np.zeros((max_duration, stim_num), dtype=bool)
                ons = np.zeros((max_duration, stim_num))
                for j in range(stim_num):
                    count = 0
                    for k in range(max_duration):
                        with np.errstate(divide="ignore"):      # (a duration of 0: Inf)
                            present[k, j] = np.float64(k + 1) / durations[i][j] <= 1
                        count += present[k, j]
                        ons[k, j] = onsets[i][j] + count - 1
                onsets[i] = np.array([ons[k, j] for j in range(stim_num)
                                      for k in range(max_duration) if present[k, j]])
    rt = np.array(run_transitions, dtype=float)
    stim_matrix = np.zeros((int(rt[-1, 1] - rt[0, 0] + 1), len(onsets)))
    for r in range(rt.shape[0]):
        this = np.zeros((int(rt[r, 1] - rt[r, 0] + 1), len(onsets)))
        for i, o in enumerate(onsets):
            for v in o:
                if rt[r, 0] <= v <= rt[r, 1]:
                    this[int(v - rt[r, 0]), i] = 1
        stim_matrix[int(rt[r, 0]) - 1:int(rt[r, 1]), :] = this
    return stim_matrix


def _downsample_literal(s, factor, sample_number):
    a = np.vstack([np.zeros((math.floor(factor / 2) + 1, s.shape[1])), np.cumsum(s, axis=0)])
    if sample_number < 1 or sample_number > factor:
        sample_number = math.floor(factor / 2) + 1
    return np.diff(a[int(sample_number) - 1::int(factor), :], axis=0)


def _make_design_matrix_literal(hrf, tr, stimvol, durations, design_ss, n_frames, sp,
                                stim_names=None, concat=None):
    """makeDesignMatrix.m line by line (no saturation)."""
    est_ss = sp.get("estimationSupersampling", 1.0)
    acq = sp.get("acquisitionDelay", tr / 2)
    if sp.get("stimToEVmatrix") is not None:
        names = list(sp["stimNames"])
        mat = np.asarray(sp["stimToEVmatrix"], dtype=float)
        e = np.zeros((len(stimvol), mat.shape[1]))
        for i, n in enumerate(stim_names):
            if n in names:
                e[i] = mat[names.index(n)]
    else:
        e = np.eye(len(stimvol))
    rt = np.array([[1, n_frames]], dtype=float) if concat is None else \
        np.array(concat["runTransition"], dtype=float)
    number_samples = rt[:, 1] - rt[:, 0] + 1
    rt[:, 0] = (rt[:, 0] - 1) * round(design_ss) + 1
    rt[:, 1] = rt[:, 1] * round(design_ss)
    stim_matrix = _stim_cell2mat_literal(stimvol, durations, rt) * est_ss / design_ss
    ev = stim_matrix @ e
    allscm = []
    for r in range(rt.shape[0]):
        scm = []
        this = ev[int(rt[r, 0]) - 1:int(rt[r, 1]), :]
        for j in range(this.shape[1]):
            m = np.stack([np.convolve(this[:, j], hrf[:, k]) for k in range(hrf.shape[1])], 1)
            m = _downsample_literal(m, design_ss / est_ss,
                                    math.floor(mrem(acq, tr / est_ss) * design_ss / est_ss / tr) + 1)
            m = m[:int(est_ss * number_samples[r]), :]
            m = m[math.floor(acq / tr * est_ss)::int(est_ss), :]
            m = m - m.mean(axis=0)
            if concat is not None:
                if concat.get("hipassfilter") is not None and sp.get("highpassDesign"):
                    f = np.asarray(concat["hipassfilter"][r], dtype=float).ravel()
                    m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
                if concat.get("projection") is not None and sp.get("projectOutGlobalComponent"):
                    v = np.asarray(concat["projection"][r], dtype=float).reshape(1, -1)
                    m = m - v.T @ (v @ m)
            scm.append(m)
        allscm.append(np.hstack(scm))
    return np.vstack(allscm), ev


def _d(hrf, stimvol, tr=1.5, n_frames=60, durations=None, design_ss=1.0, names=None,
       concat=None):
    d = MatStruct(hrf=hrf, tr=tr, stimvol=[np.asarray(s, dtype=float) for s in stimvol],
                  stimNames=names or [str(i + 1) for i in range(len(stimvol))],
                  stimDurations=durations if durations is not None
                  else [np.ones(len(s)) for s in stimvol],
                  designSupersampling=float(design_ss), dim=np.array([[3, 2, 1, n_frames]], float))
    if concat is not None:
        d.concatInfo = concat
    return d


# ------------------------------------------------------------------------------ stimCell2Mat
def _clipped_literal(onsets, durations, rt):
    """stimCell2Mat.m with each event cut at the end of its own run (the fix)."""
    clipped_on, clipped_dur = [], []
    for o, dur in zip(onsets, durations):
        o = np.asarray(o, dtype=float)
        dur = np.asarray(dur, dtype=float).copy()
        for j, v in enumerate(o):
            last = next(r[1] for r in rt if r[0] <= v <= r[1])
            dur[j] = min(dur[j], last - v + 1)
        clipped_on.append(o)
        clipped_dur.append(dur)
    return _stim_cell2mat_literal(clipped_on, clipped_dur, rt)


def test_stim_cell2mat_matches_the_matlab_code():
    rng = np.random.default_rng(3)
    spilled = 0
    for trial in range(20):
        n_types = rng.integers(1, 5)
        onsets = [np.sort(rng.choice(np.arange(1, 121), rng.integers(0, 12), replace=False))
                  for _ in range(n_types)]
        durations = [rng.integers(0, 6, o.size).astype(float) for o in onsets]
        rt = np.array([[1, 40], [41, 85], [86, 120]], dtype=float)
        got, rt_out = stim_cell2mat(onsets, durations, rt, fix_run_spill=False)
        want = _stim_cell2mat_literal(onsets, durations, rt)
        assert np.array_equal(got, want)
        assert np.array_equal(rt_out, rt)
        fixed, _ = stim_cell2mat(onsets, durations, rt)
        assert np.array_equal(fixed, _clipped_literal(onsets, durations, rt))
        spilled += int(np.sum(want != fixed))
    assert spilled > 0                          # (some events reached the next run)


def test_stim_cell2mat_events_stay_in_their_run(headless_ui):
    """D3: MATLAB applies the durations before splitting by run, so an event near a run's end
    spills into the next run's first samples (onset 167 lasting 3 frames reaches sample 169,
    the second run's first); fixed by default, MATLAB with fix_run_spill=False."""
    rt = [[1, 168], [169, 336]]
    mat, _ = stim_cell2mat([[10, 167]], [[3, 3]], rt, fix_run_spill=False)
    fixed, _ = stim_cell2mat([[10, 167]], [[3, 3]], rt)
    assert np.flatnonzero(mat[:, 0]).tolist() == [9, 10, 11, 166, 167, 168]
    assert np.flatnonzero(fixed[:, 0]).tolist() == [9, 10, 11, 166, 167]
    # the last run: MATLAB drops the samples past the scan, as the fix does for every run
    a, _ = stim_cell2mat([[335]], [[4]], rt, fix_run_spill=False)
    b, _ = stim_cell2mat([[335]], [[4]], rt)
    assert np.array_equal(a, b) and np.flatnonzero(a[:, 0]).tolist() == [334, 335]
    # non-integer onsets: the event's run is that of its floored onset
    warned = []
    m, _ = stim_cell2mat([[167.5]], [[3]], rt, warn=warned.append)
    m0, _ = stim_cell2mat([[167.5]], [[3]], rt, warn=warned.append, fix_run_spill=False)
    assert np.flatnonzero(m[:, 0]).tolist() == [166]
    assert np.flatnonzero(m0[:, 0]).tolist() == [166, 168]       # 169.5 floored into run 2
    # makeDesignMatrix passes the switch on: the second run's design differs at its start
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=4.5), 1.5, None, True)
    concat = MatStruct(runTransition=np.array([[1.0, 40], [41, 80]]))
    d = _d(hrf, [[10, 39]], n_frames=80, durations=[np.array([3.0, 3.0])], concat=concat)
    got = make_design_matrix(d, MatStruct(scanParams=[MatStruct()]), 0, 1)
    got0 = make_design_matrix(d, MatStruct(scanParams=[MatStruct()]), 0, 1,
                              fix_run_spill=False)
    assert np.flatnonzero(got.EVmatrix[:, 0]).tolist() == [9, 10, 11, 38, 39]
    assert np.flatnonzero(got0.EVmatrix[:, 0]).tolist() == [9, 10, 11, 38, 39, 40]
    assert np.allclose(got.scm[:40], got0.scm[:40]) and not np.allclose(got.scm[40:],
                                                                        got0.scm[40:])


def test_stim_cell2mat_durations_and_runs():
    m, rt = stim_cell2mat([[2, 8], [5]], [[3, 1], [2]], [[1, 6], [7, 10]])
    want = np.zeros((10, 2))
    want[[1, 2, 3], 0] = 1      # onset 2 lasting 3
    want[7, 0] = 1              # onset 8 lasting 1
    want[[4, 5], 1] = 1         # onset 5 lasting 2, cut at the end of run 1 (sample 7 is run 2)
    want[6, 1] = 0
    assert np.array_equal(m, want)
    # no durations: onsets as they are; default run [1 max(onset)]
    m, rt = stim_cell2mat([[3, 4], [1]])
    assert np.array_equal(rt, [[1, 4]]) and m.shape == (4, 2)
    with pytest.raises(ValueError, match="not compatible"):
        stim_cell2mat([[1, 2]], [[1]], [[1, 5]])


def test_stim_cell2mat_non_integer_onsets(headless_ui):
    warnings = []
    m, _ = stim_cell2mat([[2.5, 9.7]], None, [[1, 5], [6, 10]], warn=warnings.append)
    assert np.flatnonzero(m[:, 0]).tolist() == [1, 8]          # floored, in their own run
    assert len(warnings) == 2 and warnings[0].startswith("rounding onsets to nearest full volume")
    # MATLAB clamps the run-relative onsets of run 2 to its absolute first sample (6): past the
    # end of the run's matrix, and the copy into the whole matrix errors
    with pytest.raises(ValueError, match="Unable to perform assignment"):
        stim_cell2mat([[2.5, 9.7]], None, [[1, 5], [6, 10]], warn=warnings.append,
                      fix_rounding_clamp=False)
    m1, _ = stim_cell2mat([[2.5]], None, [[1, 5]], warn=warnings.append,
                          fix_rounding_clamp=False)                      # run 1: the same
    assert np.flatnonzero(m1[:, 0]).tolist() == [1]


# -------------------------------------------------------------------------- makeDesignMatrix
def _check(hrf, stimvol, sp, **kw):
    d = _d(hrf, stimvol, **kw)
    params = MatStruct(scanParams=[sp])
    got = make_design_matrix(d, params, 0, 1)
    want, ev = _make_design_matrix_literal(hrf, d.tr, d.stimvol, d.stimDurations,
                                           d.designSupersampling, int(d.dim[0, 3]), sp,
                                           d.stimNames, kw.get("concat"))
    assert got.scm.shape == want.shape
    assert np.allclose(got.scm, want, rtol=1e-13, atol=1e-15), np.abs(got.scm - want).max()
    assert np.array_equal(got.EVmatrix, ev)
    return got


def test_design_single_run_canonical():
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    got = _check(hrf, [[3, 20, 41], [10, 33]], MatStruct(acquisitionDelay=0.75))
    assert (got.nhdr, got.hdrlen, got.nHrfComponents) == (2.0, float(hrf.shape[0]), 1.0)
    assert np.array_equal(got.runTransitions, [[1, 60]])
    assert np.allclose(got.scm.mean(axis=0), 0, atol=1e-15)
    # known answer: each column is the stimulus train convolved with the model, truncated to the
    # run, minus its mean (the cumsum/diff of mrDownsample only rounds)
    stim = np.zeros(60)
    stim[[2, 19, 40]] = 1
    col = np.convolve(stim, hrf[:, 0])[:60]
    assert np.allclose(got.scm[:, 0], col - col.mean(), atol=1e-15)


def test_design_deconvolution_is_shifted_stimuli():
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=6.0), 1.5, None, True)      # 4 lags
    got = _check(hrf, [[5, 30]], MatStruct())
    stim = np.zeros(60)
    stim[[4, 29]] = 1
    for lag in range(4):
        col = np.concatenate([np.zeros(lag), stim[:60 - lag]])
        assert np.allclose(got.scm[:, lag], col - col.mean(), atol=1e-15)


def test_design_supersampled_sums_design_samples():
    """designSupersampling 2: onsets and durations in half frames; each frame of the design is
    the sum of its two design samples (mrDownsample at the acquisition delay)."""
    _, hrf = hrf_double_gamma(None, 0.75, 0.75, True)
    sp = MatStruct(acquisitionDelay=0.75, estimationSupersampling=1.0)
    got = _check(hrf, [[5, 40, 77]], sp, design_ss=2, durations=[np.array([2.0, 3, 1])])
    stim = np.zeros(120)
    stim[[4, 5, 39, 40, 41, 76]] = 0.5                      # *estimationSS/designSS
    full = np.convolve(stim, hrf[:, 0])
    frames = full[0:120:2] + full[1:120:2]
    assert np.allclose(got.scm[:, 0], frames - frames.mean(), atol=1e-14)
    assert np.array_equal(got.runTransitions, [[1, 120]])


@pytest.mark.parametrize("acq,est", [(0.75, 1.0), (0.0, 1.0), (1.2, 1.0), (0.75, 2.0),
                                     (0.3, 2.0), (1.4, 2.0)])
def test_design_acquisition_delay_and_estimation_supersampling(acq, est):
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=6.0), 1.5 / est, None, True)
    sp = MatStruct(acquisitionDelay=acq, estimationSupersampling=est)
    _check(hrf, [[3, 17, 50], [9, 41]], sp, design_ss=est,
           durations=[np.ones(3), np.ones(2)])
    _, hrf2 = hrf_double_gamma(None, 1.5 / 2, acq, True)
    _check(hrf2, [[3, 17, 50]], MatStruct(acquisitionDelay=acq), design_ss=2)


def test_design_concatenation_filter_and_projection():
    """makeDesignMatrix.m's filter and projection (``fix_detrend=False``: MATLAB's design). This
    concatInfo has no filterType but a hipassfilter (an older concatTSeries': detrended), so the
    port's default design also gets the detrends (tests/test_model_detrend.py) and differs
    wherever the filter or the projection is applied."""
    rng = np.random.default_rng(7)
    rt = np.array([[1, 40], [41, 80], [81, 120]], dtype=float)
    filters = [np.abs(rng.standard_normal(40)) for _ in range(3)]
    proj = [rng.standard_normal(40) / 7 for _ in range(3)]
    concat = MatStruct(runTransition=rt, hipassfilter=filters,
                       projection=[MatStruct(sourceMeanVector=p.reshape(1, -1)) for p in proj])
    concat_lit = {"runTransition": rt, "hipassfilter": filters, "projection": proj}
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), 1.5, 0.75, True)
    sv = [[3, 25, 44, 70, 101], [12, 60, 95]]
    for hp, po in [(1, 1), (1, 0), (0, 1), (0, 0)]:
        sp = MatStruct(acquisitionDelay=0.75, highpassDesign=float(hp),
                       projectOutGlobalComponent=float(po))
        d = _d(hrf, sv, n_frames=120, concat=concat)
        got = make_design_matrix(d, MatStruct(scanParams=[sp]), 0, 1, fix_detrend=False)
        want, _ = _make_design_matrix_literal(
            hrf, 1.5, d.stimvol, d.stimDurations, 1.0, 120,
            {"acquisitionDelay": 0.75, "highpassDesign": hp, "projectOutGlobalComponent": po},
            d.stimNames, {"runTransition": rt, "hipassfilter": filters if hp else None,
                          "projection": proj if po else None})
        assert np.allclose(got.scm, want, rtol=1e-13, atol=1e-14)
        assert np.array_equal(got.runTransitions, rt)
        fixed = make_design_matrix(d, MatStruct(scanParams=[sp]), 0, 1)
        assert np.array_equal(fixed.scm, got.scm) is (not hp and not po)
    assert concat_lit                                   # (the filters were applied run by run)


def test_design_stim_to_ev_matrix_by_name():
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    sp = MatStruct(stimToEVmatrix=np.array([[1.0, 0], [1, 0], [0, 1]]),
                   stimNames=["b", "a", "c"], acquisitionDelay=0.75)
    got = _check(hrf, [[3, 30], [12], [20, 40]], sp, names=["a", "b", "c"])
    assert got.nhdr == 2.0 and got.EVmatrix.shape == (60, 2)
    assert np.array_equal(np.flatnonzero(got.EVmatrix[:, 0]), [2, 11, 29])
    # an event type the matrix does not name contributes to no EV
    sp2 = MatStruct(stimToEVmatrix=np.array([[1.0]]), stimNames=["a"], acquisitionDelay=0.75)
    got2 = _check(hrf, [[3], [12]], sp2, names=["a", "zz"])
    assert np.array_equal(np.flatnonzero(got2.EVmatrix[:, 0]), [2])


def test_design_does_not_change_its_input():
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    d = _d(hrf, [[3, 20]])
    keys = list(d.keys())
    out = make_design_matrix(d, None, 0)
    assert list(d.keys()) == keys and "scm" in out and out is not d


def test_design_hrf_start_warning():
    warnings = []
    hrf = np.array([[0.2], [0.5], [0.3]])
    make_design_matrix(_d(hrf, [[3]]), None, 1, warn=warnings.append)
    assert warnings == ["(makeDesignMatrix) HRF does not start from zero (hrf(0) = 0.2)"]
    warnings.clear()
    make_design_matrix(_d(np.eye(4), [[3]]), None, 1, warn=warnings.append)   # deconvolution
    make_design_matrix(_d(hrf, [[3]]), None, 0, warn=warnings.append)         # not verbose
    assert warnings == []
    make_design_matrix(_d(np.array([[0.2, 0.4], [0.5, 0.1]]), [[3]]), None, 1,
                       warn=warnings.append)
    assert warnings == ["(makeDesignMatrix) HRF does not start from zero (hrf(0) = [0.2 0.4])"]


def test_design_saturation_not_ported():
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    p, _ = hrf_double_gamma(None, 1.5, 0.75, True)
    params = MatStruct(nonLinearityCorrection=1.0, saturationThreshold=2.0, hrfParams=p,
                       scanParams=[MatStruct()])
    with pytest.raises(NotImplementedError, match="nonLinearityCorrection.*not ported yet"):
        make_design_matrix(_d(hrf, [[3]]), params, 0, 1)
    # without maxModelHrf (boxcar, deconvolution models) MATLAB applies no saturation either
    params.hrfParams = MatStruct(description="Boxcar")
    make_design_matrix(_d(hrf, [[3]]), params, 0, 1)
    params.hrfModel = "hrfBoxcar"
    make_design_matrix(_d(hrf, [[3]]), params, 0, 1)
    # finding 12: the dialogs' hrfDoubleGamma params (nargout=1: no maxModelHrf) -- MATLAB
    # updates them with the model's before the design (glmAnalysis.m:325) and saturates
    dialog_params, _ = hrf_double_gamma(None, 1.5, 0.75, True, nargout=1)
    assert "maxModelHrf" not in dialog_params
    params.hrfModel = "hrfDoubleGamma"
    params.hrfParams = dialog_params
    with pytest.raises(NotImplementedError, match="nonLinearityCorrection"):
        make_design_matrix(_d(hrf, [[3]]), params, 0, 1)
    params.nonLinearityCorrection = 0.0
    make_design_matrix(_d(hrf, [[3]]), params, 0, 1)


def test_design_incompatible_ev_matrix(headless_ui):
    warnings = []
    _, hrf = hrf_double_gamma(None, 1.5, 0.75, True)
    d = _d(hrf, [[3]], names=["a", "b"])                 # a name past the event types
    sp = MatStruct(stimToEVmatrix=np.array([[1.0], [1.0]]), stimNames=["a", "b"])
    out = make_design_matrix(d, MatStruct(scanParams=[sp]), 0, 1, warn=warnings.append)
    assert out.scm is None
    assert warnings == ["(makeDesignMatrix) EV combination matrix is incompatible with number "
                        "of event types"]


# -------------------------------------------------------------------------- testDesignMatrix
def test_null_design_columns():
    x = np.ones((10, 6))
    x[:, [1, 4, 5]] = 0
    messages = []
    null = design_null_columns(x, 3, 2, ["A", "B", "C"], disp=messages.append)
    assert np.array_equal(null, [[2, 5, 6]])
    assert messages == ["(testDesignMatrix) The following EV components cannot be estimated "
                        "because the corresponding column in the design is null",
                        "EV 'A': Components 2", "EV 'C': Components [1 2]"]
    assert design_null_columns(np.ones((4, 2)), 2, 1, ["a", "b"], disp=messages.append) is None
    assert design_null_columns(None, 2, 1, ["a", "b"]) is None


# ------------------------------------------------------------------------ makeContrastNames
def test_contrast_names():
    ev = ["face", "house", "car"]
    c = np.array([[1, 0, 0], [0, 2, 0], [1, -1, 0], [-1, 0, 1], [1, 1, 1], [0, 1, 1],
                  [1, 2, 0], [0.5, 0, 0], [0, 0, 0]], dtype=float)
    assert make_contrast_names(c, ev) == [
        "face", "2*house", "face VS house", "face VS car", "Average(face, house, car)",
        "Average(house, car)", "[1 2 0]", "0.5*face", "Averag)"]   # (MATLAB's empty row)
    right = make_contrast_names(c[2:4], ev, "Right")
    left = make_contrast_names(c[2:4], ev, "Left")
    assert right == ["face > house", "face < car"] and left == ["face < house", "face > car"]
    assert make_contrast_names(np.zeros((0, 3)), ev) == []


# ------------------------------------------------------------------- computeNormalEquations
def test_normal_equations_full_rank():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((50, 4))
    inv_cov, pinv_x = compute_normal_equations(x)
    assert np.allclose(inv_cov, np.linalg.inv(x.T @ x), rtol=1e-12)
    assert np.allclose(pinv_x, np.linalg.pinv(x), rtol=1e-10, atol=1e-13)
    assert np.allclose(pinv_x @ x, np.eye(4), atol=1e-12)


def test_normal_equations_rank_deficient():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((30, 3))
    x = np.hstack([x, x[:, :1] + x[:, 1:2]])             # rank 3 of 4
    warnings = []
    inv_cov, pinv_x = compute_normal_equations(x, warn=warnings.append)
    assert warnings == ["(computeNormalEquations) Design covariance matrix (4x4) is rank 3. "
                        "Using pseudo-inverse to invert."]
    assert np.allclose(pinv_x, np.linalg.pinv(x), atol=1e-10)
    assert np.allclose(inv_cov, np.linalg.pinv(x.T @ x), atol=1e-8)


# ---------------------------------------------------------------------- convertOldGlmParams
def test_convert_old_glm_params():
    old = MatStruct(testParams=MatStruct(contrast=np.array([[1.0, -1]]), n_rand=100),
                    f_tests="[1 0; 0 1]", params=1.0, hrfModel="hrfDiffGamma",
                    hrfParams=MatStruct(incDeriv=1.0, x=6.0), correctionType="preWhitening",
                    parametricTestOutput="Z value", maskContrastOverlay=1.0,
                    outputZStatistic=1, randomizationTestOutput="x",
                    scanParams=np.array([[MatStruct(trSupersampling=2.0, stimDuration="fromFile"),
                                          None]], dtype=object))
    new = convert_old_glm_params(old)
    assert "testParams" not in new and "contrast" not in new
    assert np.array_equal(new.contrasts, [[1, -1]]) and new.nResamples == 100
    assert "f_tests" not in new and "fTests" not in new and new.numberFtests == 2.0
    r = list(new.restrictions.ravel())
    assert np.array_equal(r[0], np.diag([1.0, 0])) and np.array_equal(r[1], np.diag([0.0, 1]))
    assert new.hrfModel == "hrfDoubleGamma"
    assert new.hrfParams.includeDerivative == 1.0 and "incDeriv" not in new.hrfParams
    assert new.covCorrectionMethod == "preWhitening" and "correctionType" not in new
    assert new.testOutput == "Z value" and "parametricTestOutput" not in new
    assert new.alphaContrastOverlay == "FDR"
    assert "outputZStatistic" not in new and "randomizationTestOutput" not in new
    sp = new.scanParams[0, 0]
    assert sp.designSupersampling == 2.0 and "trSupersampling" not in sp
    assert sp.supersamplingMode == "Automatic" and sp.stimDurationMode == "From file"
    assert sp.stimDuration is None and new.scanParams[0, 1] is None
    # the caller's struct is untouched
    assert "testParams" in old and old.hrfParams.incDeriv == 1.0
    assert "designSupersampling" not in old.scanParams[0, 0]
    # erAnal params become a deconvolution
    assert convert_old_glm_params(MatStruct(applyFiltering=1.0)).hrfModel == "hrfDeconvolution"
    assert convert_old_glm_params(MatStruct(maskContrastOverlay=0.0)).alphaContrastOverlay \
        == "None"
    p = convert_old_glm_params(MatStruct(parametricTestOutput="T/F value"))
    assert p.outputParametricStatistic == 1.0


# ---------------------------------------------------------------- the 7T session (read-only)
VARNAME = "location_x_orientation"


@pytest.fixture
def concat_d(er_session_dir):
    """loadScan(view, 1, Concatenation, 0) and getStimvol with GLM_v2's scan parameters for an
    mgl stimfile ('Set value' supersampling with design and estimation supersampling 1,
    'Event-related' durations of one frame -- get_stimvol's GLM_v2 branches are tested in
    tests/test_stimvol.py)."""
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.analysis.stimvol import get_stimvol
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    open_session(er_session_dir)
    try:
        mlr.disp = lambda m: None
        v = new_view()
        g = view_get(v, "groupNum", "Concatenation")
        d = load_scan(v, 1, g, 0)
        d = get_stimvol(d, MatStruct(varname=VARNAME, taskNum=1.0, segmentNum=1.0,
                                     supersamplingMode="Set value", designSupersampling=1.0,
                                     estimationSupersampling=1.0,
                                     stimDurationMode="Event-related",
                                     stimDuration=float(d.tr)))
        yield d
    finally:
        close_session()


@pytest.mark.session
def test_design_on_the_7t_concatenation(concat_d):
    d = concat_d
    assert len(d.stimvol) == 4 and d.designSupersampling == 1.0
    assert all(np.all(dur == 1) for dur in d.stimDurations)
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), d.tr, d.tr / 2, True)
    d.hrf = hrf
    sp = MatStruct(acquisitionDelay=d.tr / 2, highpassDesign=1.0, estimationSupersampling=1.0,
                   projectOutGlobalComponent=1.0)
    got = make_design_matrix(d, MatStruct(scanParams=[sp]), 1, 1, fix_detrend=False)   # MATLAB's
    ci = d.concatInfo
    filters = list(np.asarray(ci.hipassfilter).ravel(order="F"))
    want, ev = _make_design_matrix_literal(
        hrf, float(d.tr), d.stimvol, d.stimDurations, 1.0, int(d.dim[0, 3]),
        {"acquisitionDelay": d.tr / 2, "highpassDesign": 1, "estimationSupersampling": 1.0},
        [str(n) for n in np.ravel(d.stimNames)],
        {"runTransition": np.asarray(ci.runTransition), "hipassfilter": filters,
         "projection": None})
    assert got.scm.shape == (1680, 8)
    assert np.allclose(got.scm, want, rtol=1e-13, atol=1e-15)
    assert np.array_equal(got.runTransitions, np.asarray(ci.runTransition))
    assert design_null_columns(got.scm, got.nhdr, got.nHrfComponents, list(range(4))) is None
    # the port's default design: detrended like the data where concatTSeries detrended
    # (tests/test_model_detrend.py), so it differs from MATLAB's exactly then
    from mrpytools.analysis.eventrelated import concat_detrended
    fixed = make_design_matrix(d, MatStruct(scanParams=[sp]), 1, 1)
    assert bool(np.abs(fixed.scm - got.scm).max() > 1e-6) is concat_detrended(ci)
    # each run's columns are filtered by the run's hipass filter, whose gain is 0 at the lowest
    # frequencies: no power left there
    for scm in (got.scm, fixed.scm):
        for r in range(10):
            block = scm[168 * r:168 * (r + 1), 0]
            spectrum = np.abs(np.fft.fft(block))
            assert spectrum[1] < 1e-12 and spectrum[2] < 1e-12


def test_downsample_helper_is_the_port():
    s = np.random.default_rng(0).standard_normal((40, 2))
    assert np.array_equal(mr_downsample(s, 4, 3), _downsample_literal(s, 4, 3))
