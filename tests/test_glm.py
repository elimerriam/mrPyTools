"""The canonical-HRF GLM (analysis/glm.py).

The HRF, the design matrix and the contrast algebra are checked against closed forms here; the
whole-analysis comparison against MATLAB lives in test_glm_reference.py, which needs a glmAnal
written by MATLAB (see validation/glm_check.m).
"""

import os

import numpy as np
import pytest

from mrpytools.analysis.glm import (event_related_glm, event_related_glm_gui, gampdf,
                                    get_glm_contrast, hrf_diff_gamma, make_glm, null_space)
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct

from test_eventrelated import HDRLEN, JUNK, NT, NX, NY, NZ, STIMVOL, syn_view  # noqa: F401

TR = 1.5
HRF_PARAMS = MatStruct(description="hrfDiffGamma", x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0)


# ------------------------------------------------------------------------------- gampdf
@pytest.mark.parametrize("x,a", [(1.0, 6.0), (5.0, 6.0), (16.0, 16.0), (0.5, 2.0), (30.0, 6.0)])
def test_gampdf_matches_the_closed_form(x, a):
    """Computed in log space, so it agrees with the naive formula to within its rounding."""
    import math
    want = x ** (a - 1) * math.exp(-x) / math.gamma(a)
    got = float(gampdf(np.array([x]), a, 1.0)[0])
    assert abs(got - want) <= 1e-12 * max(abs(want), 1e-300)


def test_gampdf_is_zero_below_and_at_the_origin_for_shape_above_one():
    assert float(gampdf(np.array([0.0]), 6.0)[0]) == 0.0
    assert float(gampdf(np.array([-1.0]), 6.0)[0]) == 0.0
    assert float(gampdf(np.array([0.0]), 1.0)[0]) == 1.0      # exponential: density 1 at 0


# -------------------------------------------------------------------------- hrfDiffGamma
def test_hrf_is_zero_mean_unit_norm_and_peaks_where_it_should():
    h = hrf_diff_gamma(TR, HRF_PARAMS)
    assert h.shape == (32, 1)                      # tr/2:tr:max(t) over a 20 s + boxcar support
    assert abs(float(h.mean())) < 1e-15
    assert abs(float(np.linalg.norm(h)) - 1.0) < 1e-12
    peak_t = TR * int(np.argmax(h)) + TR / 2
    assert 4.0 < peak_t < 7.0, f"canonical HRF should peak around 5-6 s, got {peak_t}"
    assert float(h.min()) < 0.0                    # the undershoot from the second gamma


def test_hrf_derivative_is_orthogonal_and_normalised():
    p = MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=1)
    h = hrf_diff_gamma(TR, p)
    assert h.shape == (32, 2)
    assert abs(float(h[:, 0] @ h[:, 1])) < 1e-12
    assert abs(float(np.linalg.norm(h[:, 1])) - 1.0) < 1e-12


def test_hrf_shape_parameters_move_the_peak():
    early = hrf_diff_gamma(TR, MatStruct(x=3.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0))
    late = hrf_diff_gamma(TR, MatStruct(x=9.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0))
    assert int(np.argmax(early)) < int(np.argmax(late))


# --------------------------------------------------------------------------------- null
def test_null_space_matches_matlab_null():
    a = np.zeros((4, 4))
    a[0] = [1.0, 0.0, -1.0, 0.0]
    n = null_space(a)
    assert n.shape == (4, 3)
    assert np.abs(a @ n).max() < 1e-12
    assert np.abs(n.T @ n - np.eye(3)).max() < 1e-12
    assert null_space(np.eye(4)).size == 0


# ------------------------------------------------------------------------------- makeglm
def _tiny_d(stimvol=None, nvol=40, concat=None):
    d = MatStruct(dim=np.array([[2.0, 2.0, 1.0, float(nvol)]]), supersampling=1,
                  stimvol=stimvol or [np.array([3.0, 21.0]), np.array([11.0, 31.0])])
    if concat is not None:
        d.concatInfo = concat
    return d


def test_make_glm_builds_one_demeaned_column_per_condition():
    h = hrf_diff_gamma(TR, HRF_PARAMS)
    d = make_glm(_tiny_d(), h)
    assert d.scm.shape == (40, 2) and d.nhdr == 2.0 and d.hdrlen == 1.0
    assert np.abs(d.scm.mean(axis=0)).max() < 1e-12
    assert np.asarray(d.simulatedhrf).shape == (32, 1)


def test_make_glm_columns_are_the_hrf_at_each_onset():
    """Column c is the condition's impulse train convolved with the (zero-shifted) HRF."""
    h = hrf_diff_gamma(TR, HRF_PARAMS)
    stim = [np.array([5.0])]
    d = make_glm(_tiny_d(stimvol=stim), h)
    h0 = (h - h[0:1, :])[:, 0]
    expected = np.convolve(np.eye(1, 40, 4).ravel(), h0)[:40]
    expected = expected - expected.mean()
    assert np.abs(np.asarray(d.scm)[:, 0] - expected).max() < 1e-12


def test_make_glm_with_the_derivative_gives_two_columns_per_condition():
    h = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=1))
    d = make_glm(_tiny_d(), h)
    assert d.scm.shape == (40, 4) and d.nhdr == 2.0 and d.hdrlen == 2.0


def test_make_glm_keeps_responses_inside_their_run():
    """With a concatInfo the convolution restarts at each run boundary."""
    concat = MatStruct(runTransition=np.array([[1.0, 20.0], [21.0, 40.0]]),
                       hipassfilter=np.empty((1, 2), dtype=object))
    h = hrf_diff_gamma(TR, HRF_PARAMS)
    d = make_glm(_tiny_d(stimvol=[np.array([19.0])], concat=concat), h)
    scm = np.asarray(d.scm)
    assert np.abs(scm[20:, 0] - scm[20:, 0].mean()).max() < 1e-12   # run 2 has no events


# ------------------------------------------------------------------------- getGlmContrast
def test_identity_contrast_reproduces_the_plain_fit():
    """With a full-rank contrast there is nothing to project out, so getGlmContrast == getr2."""
    from mrpytools.analysis.eventrelated import get_r2
    rng = np.random.default_rng(1)
    h = hrf_diff_gamma(TR, HRF_PARAMS)
    d = make_glm(_tiny_d(), h)
    d.data = 1000.0 + rng.normal(0, 10, size=(2, 2, 1, 40))
    plain = get_r2(MatStruct(**{k: d[k] for k in d.fieldnames}), verbose=False)
    contrast = get_glm_contrast(MatStruct(**{k: d[k] for k in d.fieldnames}), np.eye(2))
    assert np.abs(np.asarray(plain.r2) - np.asarray(contrast.r2)).max() < 1e-12
    assert np.abs(np.asarray(plain.ehdr) - np.asarray(contrast.ehdr)).max() < 1e-10


def test_contrast_estimates_the_difference_and_projects_out_the_rest():
    """A [1 -1] contrast on a two-condition design gives the difference of the two betas."""
    rng = np.random.default_rng(2)
    h = hrf_diff_gamma(TR, HRF_PARAMS)
    d = make_glm(_tiny_d(), h)
    scm = np.asarray(d.scm)
    betas = np.array([3.0, -1.0])
    signal = scm @ betas
    base = 1000.0
    data = base * (1.0 + (signal - signal.mean()) / 100.0) + rng.normal(0, 0.01, size=40)
    d.data = np.tile(data, (2, 2, 1, 1))
    out = get_glm_contrast(d, np.array([[1.0, -1.0]]))
    assert out.nhdr == 1.0 and np.asarray(out.ehdr).shape == (2, 2, 1, 1, 1)
    # the contrast column is scm*[1,-1]' residualised against the rest, so its beta is the
    # projection of the data onto that direction; check it against an explicit computation
    c = np.array([[1.0, -1.0]])
    cmat = np.zeros((2, 2))
    cmat[0] = c
    nullmat = null_space(cmat)
    scm2 = scm @ c.T
    scm1 = scm @ nullmat
    scm2 = scm2 - scm1 @ (np.linalg.pinv(scm1) @ scm2)
    pct = 100.0 * (data - data.mean()) / data.mean()
    resid1 = pct - scm1 @ (np.linalg.pinv(scm1) @ pct)
    want = float(np.ravel(np.linalg.pinv(scm2) @ resid1)[0])
    assert abs(float(np.asarray(out.ehdr)[0, 0, 0, 0, 0]) - want) < 1e-8


# ------------------------------------------------------------------------- the driver
def _glm_params(v, contrast="None", save_name="glmAnal"):
    """The params eventRelatedGlmGUI would build, without its stimfile-backed scan dialog
    (the synthetic session has no stimfiles; the tests pass stimvol in directly)."""
    from mrpytools.core.view import to_cell
    sp = MatStruct(scan="1: scan1", description="GLM of Raw: 1", hdrlen=25.0, preprocess="",
                   scanNum=1.0, stimvolVarInfo=MatStruct(taskNum=1.0, segmentNum=1.0, varname="x"))
    return MatStruct(groupName="Raw", saveName=save_name, hrfModel="hrfDiffGamma",
                     trSupersampling=1.0, contrast=contrast, hrfParams=HRF_PARAMS.copy(),
                     scanNum=np.array([[1.0]]), scanParams=to_cell([sp]))


def test_glm_installs_an_analysis_and_an_r2_overlay(syn_view):  # noqa: F811
    d = event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=False,
                          verbose=False)
    a = view_get(syn_view, "analysis")
    assert a.type == "glmAnal" and a.function == "eventRelatedGlm"
    assert a.guiFunction == "eventRelatedGlmGUI"
    assert view_get(syn_view, "overlayNames") == ["r2"]
    from mrpytools.plugins.registry import analysis_type_of, check_analysis_struct
    assert analysis_type_of(a).name == "eventRelatedGlm" and check_analysis_struct(a) == []
    assert view_get(syn_view, "overlay").interrogator == "glmContrastPlot"
    assert np.asarray(d.ehdr).shape == (NX, NY, NZ, 2, 1)     # one beta per condition
    assert int(d.nhdr) == 2 and int(d.hdrlen) == 1
    assert np.asarray(d.scm).shape == (NT - JUNK, 2)
    assert np.asarray(d.actualhrf).shape[1] == 1


def test_glm_with_contrasts_adds_a_beta_overlay_each(syn_view):  # noqa: F811
    event_related_glm(syn_view, _glm_params(syn_view, contrast="All"), stimvol=STIMVOL,
                      save=False, verbose=False)
    a = view_get(syn_view, "analysis")
    assert a.type == "glmcAnal"
    assert view_get(syn_view, "overlayNames") == ["r2c", "1", "2"]
    from mrpytools.plugins.registry import analysis_type_of, check_analysis_struct
    assert analysis_type_of(a).name == "eventRelatedGlm" and check_analysis_struct(a) == []


def test_glm_recovers_a_canonical_response(syn_view):  # noqa: F811
    """The synthetic data responds to condition 1 only, so beta 1 should dominate."""
    d = event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=False,
                          verbose=False)
    b = np.asarray(d.ehdr).reshape(-1, 2, 1).mean(axis=0)
    assert b[0, 0] > 0 and abs(b[1, 0]) < abs(b[0, 0]) / 2


def test_glm_saves_a_loadable_analysis(syn_view, tmp_path):  # noqa: F811
    event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=True, verbose=False)
    path = os.path.join(str(tmp_path), "Raw", "glmAnal", "glmAnal.mat")
    assert os.path.isfile(path)
    saved = matfile.loadmat(path)["glmAnal"]
    assert str(saved.get("type")) == "glmAnal"
    sd = saved.get("d").flat[0]
    # MATLAB arrays have no trailing singleton dimension, so (nx,ny,nz,nhdr,1) is saved as 4-D
    assert np.asarray(sd.get("ehdr")).shape == (NX, NY, NZ, 2)
    assert np.asarray(sd.get("hrf")).shape[1] == 1


# ------------------------------------------------- behaviours fixed after the MATLAB review
def test_num2str_row_pads_like_matlab():
    """num2str([1 0 -1]) is '1  0 -1': int2str's fields are the largest magnitude's digits plus
    two, with no column for a minus sign (MATLAB R2025b: num2str([-24 -121 -77]) is
    '-24 -121  -77', validation/glmv2plots_check.m).

    These strings become contrast overlay names, so the spacing has to match."""
    from mrpytools.analysis.glm import num2str_row
    assert num2str_row([1, 0, -1]) == "1  0 -1"
    assert num2str_row([1, -1, 1, -1]) == "1 -1  1 -1"
    assert num2str_row([1]) == "1"
    assert num2str_row([]) == ""


def test_downsample_keeps_matlabs_cumsum_round_trip():
    """MATLAB runs cumsum/diff even for factor 1, so the port must not shortcut it."""
    from mrpytools.analysis.glm import _downsample
    s = np.array([[1e16], [1.0], [-1e16], [2.0]])
    out = _downsample(s, 1)
    assert out.shape == s.shape
    assert not np.array_equal(out, s), "the cumsum/diff round trip should not be bit-exact here"
    assert np.allclose(out.sum(), s.sum())
    assert np.array_equal(_downsample(np.arange(6.0).reshape(6, 1), 2),
                          np.array([[1.0], [5.0], [9.0]]))


def test_beta_overlays_do_not_inherit_the_r2_colormap_type(syn_view):  # noqa: F811
    """MATLAB sets r2.colormapType after copying r2 into the amps, so they do not get it."""
    event_related_glm(syn_view, _glm_params(syn_view, contrast="All"), stimvol=STIMVOL,
                      save=False, verbose=False)
    assert view_get(syn_view, "overlay", 1).colormapType == "setRangeToMax"
    for i in (2, 3):
        o = view_get(syn_view, "overlay", i)
        assert o.get("colormapType") in (None, "normal"), \
            f"beta overlay {i} should not be setRangeToMax"


def test_the_returned_d_does_not_mutate_the_installed_analysis(syn_view):  # noqa: F811
    """Attaching r2 to the returned struct must not reach back into the saved analysis."""
    d = event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=False,
                          verbose=False)
    installed = view_get(syn_view, "analysis").d.ravel(order="F")[0]
    assert "r2" in d and "r2" not in installed


# ------------------------------------------------------------------ glmContrastPlot
def test_glm_contrast_plot_lays_out_matlabs_panels(syn_view):  # noqa: F811
    """subplot(3,2,1) betas as bars, subplot(3,2,3) the response; no ROI, no deconvolution.

    Without a segmentBegin in the scan params there is nothing to deconvolve, so MATLAB plots
    the scaled HRF -- which is also the only branch a session without stimfiles can reach,
    since the other one re-derives the stimvols from them."""
    from mrpytools.plot.interrogators import glm_contrast_plot
    event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    spec = glm_contrast_plot(syn_view, 1, 1, 2, 1, 1)
    assert spec.name == "glmContrastPlot" and (spec.nrows, spec.ncols) == (3, 2)
    by_pos = {(p.row, p.col): p for p in spec.panels}
    assert set(by_pos) == {(0, 0), (1, 0)}
    bars = by_pos[(0, 0)]
    assert bars.ylabel == "beta" and bars.xlabel == "contrast"   # one hrf component
    assert len(bars.traces) == 1 and bars.traces[0].style == "bars"
    assert np.size(bars.traces[0].y) == 2 and bars.xlim == (0.5, 2.5)
    assert bars.traces[0].err is not None
    hdr = by_pos[(1, 0)]
    assert hdr.title.startswith("Scaled HRF: (2,1,1): r2=")
    assert hdr.ylabel == "% Signal change" and len(hdr.traces) == 2
    # one curve per condition, as long as the stored hrf (gethdr scales the betas by it)
    from mrpytools.plot.interrogators import _cells
    hrflen = np.asarray(_cells(view_get(syn_view, "analysis").get("d"))[0].hrf).shape[0]
    assert hrflen > 1 and all(np.size(t.y) == hrflen for t in hdr.traces)


def test_glm_contrast_plot_adds_the_deconvolution_panel(syn_view):  # noqa: F811
    """With an erAnal of the same conditions loaded, MATLAB adds subplot(3,2,5)."""
    from mrpytools.analysis.eventrelated import event_related
    from mrpytools.plot.interrogators import glm_contrast_plot
    from test_eventrelated import _driver_params
    event_related(syn_view, _driver_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    spec = glm_contrast_plot(syn_view, 1, 1, 2, 1, 1)
    by_pos = {(p.row, p.col): p for p in spec.panels}
    assert (2, 0) in by_pos and by_pos[(2, 0)].title == "Deconvolution"
    assert len(by_pos[(2, 0)].traces) == 2
    # the glm response is chopped to the deconvolution's length
    assert np.size(by_pos[(1, 0)].traces[0].y) <= np.size(by_pos[(2, 0)].traces[0].y)


def test_glm_contrast_plot_bars_group_by_hrf_component_with_a_derivative():
    """With two hrf components MATLAB's bar(econt') makes one group per component."""
    from mrpytools.plot.interrogators import _plot_econtrast
    traces, xlabel, xlim = _plot_econtrast(np.arange(6.0).reshape(3, 2))
    assert xlabel == "hrf component" and len(traces) == 3    # one trace per condition
    assert xlim == (0.5, 3.5)
    traces, xlabel, xlim = _plot_econtrast(np.arange(3.0).reshape(3, 1))
    assert xlabel == "contrast" and len(traces) == 1 and np.size(traces[0].y) == 3


@pytest.fixture
def er_view_glm(er_session_dir):
    """A view on the event-related session, on the Concatenation group."""
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    open_session(er_session_dir)
    v = new_view()
    view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
    yield v
    close_session()


def _fake_glm_analysis(v, segment_range=True):
    """A glmAnal over the real session's dimensions with made-up betas.

    Running the real driver takes a minute; what these tests exercise is glmContrastPlot's
    reconstruction logic, which only needs a design matrix built from the real stimfiles."""
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.analysis.glm import hrf_diff_gamma, make_glm
    from mrpytools.analysis.stimvol import get_stimvol
    from mrpytools.core.mlrutil import hot
    from mrpytools.core.view import to_cell
    var = MatStruct(taskNum=1.0, segmentNum=1.0, varname="location_x_orientation")
    base = get_stimvol(load_scan(v, 1, None, 0), var)
    base.supersampling = 1
    d = make_glm(base, hrf_diff_gamma(float(base.tr), HRF_PARAMS))
    dims = [int(x) for x in np.ravel(view_get(v, "dims", 1))[:3]]
    n_hdr, hdrlen = int(d.nhdr), int(d.hdrlen)
    rng = np.random.default_rng(0)
    keep = MatStruct(scm=np.asarray(d.scm), nhdr=float(n_hdr), hdrlen=float(hdrlen),
                     tr=float(base.tr), stimNames=base.stimNames, stimvol=base.stimvol,
                     simulatedhrf=np.asarray(d.simulatedhrf),
                     ehdr=rng.normal(0, 1, size=(*dims, n_hdr, hdrlen)).astype(np.float32),
                     ehdrste=np.abs(rng.normal(0, .1, size=(*dims, n_hdr, hdrlen))).astype(np.float32))
    sv = MatStruct(taskNum=1.0, varname="location_x_orientation")
    if segment_range:
        sv.segmentBegin, sv.segmentEnd = 1.0, 1.0
    else:
        sv.segmentNum = 1.0
    sp = MatStruct(scan="1", description="glm", hdrlen=25.0, preprocess="", scanNum=1.0,
                   stimvolVarInfo=sv)
    overlay = MatStruct(name="r2", groupName="Concatenation", function="eventRelatedGlm",
                        reconcileFunction="defaultReconcileParams",
                        mergeFunction="defaultMergeParams", interrogator="glmContrastPlot",
                        colormap=hot(312)[-256:, :], range=np.array([[0.0, 1.0]]),
                        clip=np.array([[0.0, 1.0]]), alpha=1.0,
                        data=to_cell([rng.random(dims).astype(np.float32)]),
                        params=to_cell([sp]))
    a = MatStruct(name="glmAnal", type="glmAnal", groupName="Concatenation",
                  function="eventRelatedGlm", reconcileFunction="defaultReconcileParams",
                  mergeFunction="defaultMergeParams", guiFunction="eventRelatedGlmGUI",
                  params=MatStruct(groupName="Concatenation", saveName="glmAnal",
                                   scanNum=np.array([[1.0]]), scanParams=to_cell([sp])),
                  d=to_cell([keep]))
    view_set(v, "newAnalysis", a)
    view_set(v, "newOverlay", overlay)
    return a


@pytest.mark.session
def test_glm_contrast_plot_deconvolves_the_modelled_timecourse(er_view_glm, monkeypatch):
    """With segmentBegin set, MATLAB rebuilds a deconvolution design from the real stimfiles
    and projects the GLM's fitted time course onto it."""
    from mrpytools.plot.interrogators import glm_contrast_plot
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    _fake_glm_analysis(er_view_glm, segment_range=True)
    spec = glm_contrast_plot(er_view_glm, 1, 1, 60, 60, 26)
    hdr = {(p.row, p.col): p for p in spec.panels}[(1, 0)]
    assert hdr.title.startswith("GLM modeled response: (60,60,26): r2=")
    # makescm defaults to hdrlen = 25 *volumes* when d.hdrlen is unset, tr = 1.5
    assert len(hdr.traces) == 4 and np.size(hdr.traces[0].y) == 25
    assert hdr.xlim == (0.0, 25 * 1.5 - 0.75)
    bars = {(p.row, p.col): p for p in spec.panels}[(0, 0)]
    assert bars.xlabel == "contrast" and np.size(bars.traces[0].y) == 4


@pytest.mark.session
def test_glm_contrast_plot_without_a_segment_range_uses_the_scaled_hrf(er_view_glm, monkeypatch):
    from mrpytools.plot.interrogators import glm_contrast_plot
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    _fake_glm_analysis(er_view_glm, segment_range=False)
    spec = glm_contrast_plot(er_view_glm, 1, 1, 60, 60, 26)
    hdr = {(p.row, p.col): p for p in spec.panels}[(1, 0)]
    assert hdr.title.startswith("Scaled HRF: (60,60,26): r2=")


@pytest.mark.session
def test_glm_contrast_plot_roi_panels(er_view_glm, er_session_dir, monkeypatch):
    """Clicking inside an ROI adds the mean beta bars and the mean response."""
    from mrpytools.plot.interrogators import glm_contrast_plot
    from mrpytools.roi.ops import load_roi
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    _fake_glm_analysis(er_view_glm, segment_range=False)
    load_roi(er_view_glm, [os.path.join(er_session_dir, "ROIs", "lV1_oriActivation.mat")])
    view_set(er_view_glm, "overlayMin", 0.0)
    roi = [view_get(er_view_glm, "roi", 1)]
    spec = glm_contrast_plot(er_view_glm, 1, 1, 60, 60, 26, roi=roi)
    by_pos = {(p.row, p.col): p for p in spec.panels}
    assert (0, 1) in by_pos and (1, 1) in by_pos
    assert by_pos[(1, 1)].title.startswith("lV1_oriActivation (n=")
    assert by_pos[(0, 1)].ylabel == "beta"
    assert all(t.err is not None for t in by_pos[(1, 1)].traces)   # ste across voxels


def test_glm_contrast_plot_roi_standard_error_uses_the_voxels_over_the_cutoff(syn_view,  # noqa: F811
                                                                              monkeypatch):
    """The ROI error bars are std / sqrt(n) with n the voxels that pass the r2 cutoff.

    glmContrastPlot.m divides by sqrt of every voxel in the ROI instead, which makes the bars
    too small by sqrt(roin/nTotal); fixed on purpose (docs/differences.md)."""
    from mrpytools.plot import interrogators as itg
    event_related_glm(syn_view, _glm_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    analysis = view_get(syn_view, "analysis")
    d = itg._cells(analysis.get("d"))[0]
    r2 = np.asarray(itg._overlay_data(analysis, 1), dtype=float)
    # an ROI covering the whole synthetic scan, with a cutoff that keeps about half of it
    xs, ys, zs = np.meshgrid(np.arange(1, NX + 1), np.arange(1, NY + 1), np.arange(1, NZ + 1),
                             indexing="ij")
    coords = np.vstack([xs.ravel(), ys.ravel(), zs.ravel(), np.ones(xs.size)])
    n_total = coords.shape[1]
    cutoff = float(np.median(r2))
    view_set(syn_view, "overlayMin", cutoff)
    monkeypatch.setattr(itg, "_roi_num_by_name", lambda v, name: 1)
    monkeypatch.setattr(itg, "get_roi_coordinates_for", lambda v, num, scan: coords)

    spec = itg.glm_contrast_plot(syn_view, 1, 1, 2, 1, 1, roi=[MatStruct(name="synROI")])

    passing = [tuple(int(c) - 1 for c in coords[:3, i]) for i in range(n_total)
               if r2[tuple(int(c) - 1 for c in coords[:3, i])] >= cutoff]
    n = len(passing)
    assert 1 < n < n_total, "the cutoff should exclude part of the ROI"
    by_pos = {(p.row, p.col): p for p in spec.panels}
    assert by_pos[(1, 1)].title == "synROI (n=%i/%i)" % (n, n_total)
    conts = np.array([np.asarray(d.ehdr)[i].astype(float) for i in passing])   # n x nhdr x 1
    expected = conts.std(axis=0, ddof=1) / np.sqrt(n)
    bars_err = np.asarray(by_pos[(0, 1)].traces[0].err, dtype=float)
    np.testing.assert_allclose(bars_err, expected[:, 0], rtol=1e-12)
    assert not np.allclose(bars_err, expected[:, 0] * np.sqrt(n / n_total)), \
        "MATLAB's denominator (every ROI voxel) would give the same bars -- the test is too weak"
    hdr_err = np.concatenate([np.ravel(t.err) for t in by_pos[(1, 1)].traces])
    # the response panel averages gethdr's curves, beta * hrf' (gethdr.m), per voxel
    hrf = np.asarray(d.hrf, dtype=float)                                       # hrflen x 1
    curves = np.einsum("nhc,lc->nhl", conts, hrf)                              # n x nhdr x hrflen
    curves_ste = curves.std(axis=0, ddof=1) / np.sqrt(n)
    np.testing.assert_allclose(hdr_err, curves_ste.ravel(), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.concatenate([t.y for t in by_pos[(1, 1)].traces]),
                               curves.mean(axis=0).ravel(), rtol=1e-12, atol=1e-15)


def test_gethdr_scales_glm_betas_by_the_hrf():
    """gethdr.m: with d.hrf, hdr = ehdr*hrf' and hdrste = sqrt(ehdrste.^2*(hrf.^2)'); the time
    axis follows the HRF's length. Without d.hrf (a deconvolution) the estimates pass through."""
    from mrpytools.analysis.eventrelated import gethdr
    hrf = np.array([[0.0], [1.0], [0.5]])
    d = MatStruct(tr=2.0, hdrlen=1.0, hrf=hrf,
                  ehdr=np.array([2.0, 3.0]).reshape(1, 1, 1, 2, 1),
                  ehdrste=np.array([0.5, 1.0]).reshape(1, 1, 1, 2, 1))
    hdr, time, ste = gethdr(d, 1, 1, 1)
    np.testing.assert_allclose(hdr, [[0, 2, 1], [0, 3, 1.5]])
    np.testing.assert_allclose(time, [1, 3, 5])
    np.testing.assert_allclose(ste, [[0, 0.5, 0.25], [0, 1, 0.5]])
    # as loaded from a MATLAB file: the trailing singleton component dimension is gone
    d.ehdr, d.ehdrste = d.ehdr.reshape(1, 1, 1, 2), d.ehdrste.reshape(1, 1, 1, 2)
    np.testing.assert_allclose(gethdr(d, [1, 1, 1])[0], [[0, 2, 1], [0, 3, 1.5]])
    # two components (hrf with its derivative): the components are summed through the hrf
    d2 = MatStruct(tr=1.0, hrf=np.array([[1.0, 0.0], [0.0, 1.0]]),
                   ehdr=np.array([[1.0, 2.0]]).reshape(1, 1, 1, 1, 2),
                   ehdrste=np.array([[3.0, 4.0]]).reshape(1, 1, 1, 1, 2))
    hdr2, _, ste2 = gethdr(d2, 1, 1, 1)
    np.testing.assert_allclose(hdr2, [[1.0, 2.0]])
    np.testing.assert_allclose(ste2, [[3.0, 4.0]])
    # a deconvolution has no hrf: nhdr x hdrlen straight out of ehdr
    d3 = MatStruct(tr=1.5, ehdr=np.arange(6.0).reshape(1, 1, 1, 2, 3))
    hdr3, time3, ste3 = gethdr(d3, 1, 1, 1)
    np.testing.assert_array_equal(hdr3, np.arange(6.0).reshape(2, 3))
    np.testing.assert_allclose(time3, [0.75, 2.25, 3.75])
    assert ste3 is None


def test_hrf_samples_the_gamma_densities_on_matlabs_colon(monkeypatch):
    """hrfDiffGamma.m:40, ``t = 0:dt:tmax``: MATLAB's colon (mlab.mcolon), not numpy's arange,
    which the port used until 2026-12-16 -- 195 of the 2001 samples of 0:0.01:20 differ (by up to
    3.6e-15), 457 of 0:0.01:48's 4801 (tmax = max(3*y, 20) = 48 for y = 16)."""
    from mrpytools.analysis import glm as G
    from mrpytools.mlab import mcolon
    seen = []
    real = G.gampdf
    monkeypatch.setattr(G, "gampdf", lambda t, a, b=1.0: seen.append(np.array(t)) or real(t, a, b))
    G.hrf_diff_gamma(1.5, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0))
    want = mcolon(0, 0.01, 48).ravel()
    np.testing.assert_array_equal(seen[0], want)
    np.testing.assert_array_equal(seen[1], want)
    assert int(np.sum(np.arange(0.0, 48.005, 0.01) != want)) == 457
    seen.clear()
    G.hrf_diff_gamma(1.5, MatStruct(x=6.0, y=6.0, z=6.0, stimDur=0.01, incDeriv=0, tmax=20.0))
    np.testing.assert_array_equal(seen[0], mcolon(0, 0.01, 20).ravel())
    assert int(np.sum(np.arange(0.0, 20.005, 0.01) != seen[0])) == 195
