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
    """num2str([1 0 -1]) is '1   0  -1': fields are padded to the widest plus two spaces.

    These strings become contrast overlay names, so the spacing has to match."""
    from mrpytools.analysis.glm import num2str_row
    assert num2str_row([1, 0, -1]) == "1   0  -1"
    assert num2str_row([1, -1, 1, -1]) == "1  -1   1  -1"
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
