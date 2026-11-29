"""GLM_v2's HRF models (analysis/glmv2/hrf.py): hrfDoubleGamma (getModelHrf, dispModelHRF),
hrfBoxcar, hrfDeconvolution and feval -- known answers, literal transcriptions of the MATLAB code
compared with the port, MATLAB's quirks, and the dialogs through the headless UI."""

import math

import numpy as np
import pytest

from mrpytools.analysis.glmv2 import (HRF_MODELS, feval_hrf, get_model_hrf, hrf_boxcar,
                                      hrf_deconvolution, hrf_double_gamma, model_hrf_figure,
                                      mr_downsample, mrem)
from mrpytools.core.mlr import mlr
from mrpytools.io import matfile
from mrpytools.io.matfile import MatOpaque, MatStruct


# ----------------------------------------------------------------------- MATLAB transcriptions
def _gampdf(t, a):
    """gampdf(t, a, 1) written out: t^(a-1) exp(-t) / Gamma(a), 0 at t = 0 for a > 1."""
    return np.array([0.0 if x <= 0 else math.exp((a - 1) * math.log(x) - x - math.lgamma(a))
                     for x in t])


def _mrdownsample_literal(s, factor, sample_number=None):
    """mrDownsample.m line by line."""
    s = np.array(s, dtype=float)
    transpose_vector = s.shape[0] == 1
    if transpose_vector:
        s = s.T
    if sample_number is None or sample_number < 1 or sample_number > factor:
        sample_number = math.floor(factor / 2) + 1
    a = np.vstack([np.zeros((math.floor(factor / 2) + 1, s.shape[1])), np.cumsum(s, axis=0)])
    rows = list(range(int(sample_number), a.shape[0] + 1, int(factor)))   # sampleNumber:factor:end
    ds = np.diff(a[[r - 1 for r in rows], :], axis=0)
    return ds.T if transpose_vector else ds


def _get_model_hrf_literal(x, y, z, include_derivative, sample_duration, sample_delay,
                           tmax=None, shift=0.0):
    """getModelHrf (hrfDoubleGamma.m:75-136) line by line, loops where MATLAB vectorizes."""
    if tmax is None:
        tmax = max(y * 3, 20)
    dt = 0.05
    n = int(round(tmax / dt)) + 1                     # 0:dt:tmax for these round values
    t = np.array([k * dt for k in range(n)])
    model = _gampdf(t, x) - _gampdf(t, y) / z
    if shift < 0:
        model = np.concatenate([np.zeros(math.ceil(-shift / dt)), model])
    elif shift > 0:
        model = model[math.ceil(shift / dt) - 1:]
    model = model[None, :]
    if include_derivative:
        h = model[0]
        deriv = np.append(np.diff(h), 0)
        deriv = deriv - h * (sum(deriv * h) / sum(h * h))
        deriv = deriv - sum(deriv) / deriv.size
        deriv = deriv / math.sqrt(sum(deriv * deriv)) * math.sqrt(sum(h * h))
        model = np.vstack([h, deriv])
    model = model / model.sum()
    ds_factor = round(sample_duration / dt)
    ds_delay = math.floor(math.fmod(sample_delay, sample_duration) / dt) + 1
    hrf = _mrdownsample_literal(model.T, ds_factor, ds_delay)
    tt = t[ds_delay - 1::ds_factor]
    return hrf, tt, sample_duration / dt * model.max(axis=1)


# -------------------------------------------------------------------------------- mrDownsample
@pytest.mark.parametrize("factor,sample", [(1, None), (1, 1), (2, 1), (2, 2), (3, None),
                                           (20, 11), (30, 16), (30, 31), (30, 0), (7, 7)])
def test_mr_downsample_matches_the_matlab_code(factor, sample):
    rng = np.random.default_rng(factor)
    s = rng.standard_normal((97, 3))
    got = mr_downsample(s, factor, sample)
    want = _mrdownsample_literal(s, factor, sample)
    assert got.shape == want.shape
    assert np.array_equal(got, want)


def test_mr_downsample_keeps_the_integral_and_rows():
    s = np.arange(1.0, 13.0)[None, :]                   # a row vector stays a row
    cs = np.concatenate([[0.0], np.cumsum(s)])          # cs[k] = s(1) + ... + s(k)
    # output j sums the samples (sn + (j-1)*F - P, sn + j*F - P], P = floor(F/2) + 1 zeros padded
    ds = mr_downsample(s, 3, 1)
    assert ds.shape == (1, 4)
    assert np.allclose(ds, [[cs[2], cs[5] - cs[2], cs[8] - cs[5], cs[11] - cs[8]]])
    ds2 = mr_downsample(s, 3, 3)
    assert np.allclose(ds2, [[cs[4] - cs[1], cs[7] - cs[4], cs[10] - cs[7]]])
    ds3 = mr_downsample(s, 3, None)                     # the default: sn = P, frames 1-3, 4-6 ...
    assert np.allclose(ds3, [[cs[3], cs[6] - cs[3], cs[9] - cs[6], cs[12] - cs[9]]])
    assert np.isclose(ds3.sum(), s.sum())
    with pytest.raises(ValueError):
        mr_downsample(np.ones((5, 1)), 1.5, 1)          # MATLAB: non-integer subscripts


def test_mrem_is_matlab_rem():
    assert mrem(0.75, 1.5) == 0.75
    assert mrem(2.25, 1.5) == 0.75
    assert mrem(0.3, 0.1) == 0.0                        # within roundoff of an integer quotient
    assert math.fmod(0.3, 0.1) != 0.0
    assert mrem(-0.5, 1.5) == -0.5                      # the sign of x
    assert math.isnan(mrem(1.0, 0.0))
    assert mrem(3.0, 2.0) == 1.0


# ------------------------------------------------------------------------------ hrfDoubleGamma
def test_double_gamma_defaults_and_fields():
    params, hrf = hrf_double_gamma(None, 1.5, None, True)
    assert params.fieldnames == ["description", "x", "y", "z", "includeDerivative", "displayHRF",
                                 "paramInfo", "maxModelHrf"]
    assert params.description == "Double Gamma Function"
    assert (params.x, params.y, params.z, params.includeDerivative) == (6.0, 16.0, 6.0, 0.0)
    assert params.displayHRF == 0.0
    assert [e[0] for e in params.paramInfo] == ["description", "x", "y", "z",
                                                "includeDerivative", "displayHRF"]
    assert hrf.shape == (32, 1)                          # 0:0.05:48 downsampled by 30


@pytest.mark.parametrize("sd,delay,deriv", [(1.5, None, 0), (1.5, 0.75, 1), (1.0, 0.25, 0),
                                            (0.5, 0.75, 1), (2.0, 1.95, 0), (1.5, 3.1, 1)])
def test_double_gamma_matches_the_matlab_code(sd, delay, deriv):
    params, hrf = hrf_double_gamma(MatStruct(includeDerivative=deriv), sd, delay, True)
    want, _, want_max = _get_model_hrf_literal(6, 16, 6, deriv, sd,
                                               sd / 2 if delay is None else delay)
    assert hrf.shape == want.shape
    assert np.allclose(hrf, want, rtol=1e-12, atol=1e-15)
    assert np.allclose(np.ravel(params.maxModelHrf), want_max, rtol=1e-12)


def test_double_gamma_is_a_sampled_integral():
    """Each sample of the model is the integral of the normalized continuous model over one frame
    (the frame centred where MATLAB says it samples): the samples add up to ~1, the peak is near
    the gamma mode (5 s) and the undershoot is negative."""
    _, hrf, t = get_model_hrf(MatStruct(x=6, y=16, z=6, includeDerivative=0), 1e-3, 1.5, 0.75)
    h = hrf[:, 0]
    assert abs(h.sum() - 1) < 1e-8
    assert 4.0 <= t[0, np.argmax(h)] <= 6.0
    assert h.min() < 0 and t[0, np.argmin(h)] > 10
    assert t.shape == (1, h.size) and t[0, 0] == pytest.approx(0.75)


def test_double_gamma_derivative_component():
    """includeDerivative: a second column, (orthogonalised before downsampling) nearly
    orthogonal to the model, summing to ~0, both normalized together."""
    _, hrf, _ = get_model_hrf(MatStruct(x=6, y=16, z=6, includeDerivative=1), 1e-3, 1.0, 0.5)
    assert hrf.shape[1] == 2
    a, b = hrf[:, 0], hrf[:, 1]
    assert abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)) < 0.05
    assert abs(b.sum()) < 1e-3
    # (the last sample of the 0:0.05:48 model falls outside the last frame: ~1e-5 of the sum)
    assert abs(hrf.sum() - 1) < 1e-4


def test_tmax_and_shift_work_directly_but_the_model_drops_them():
    p = MatStruct(x=6, y=16, z=6, includeDerivative=0, tmax=30.0, shift=1.0)
    _, h1, _ = get_model_hrf(p, 1e-3, 1.5, 0.75)
    want, _, _ = _get_model_hrf_literal(6, 16, 6, 0, 1.5, 0.75, tmax=30.0, shift=1.0)
    assert np.allclose(h1, want, rtol=1e-12, atol=1e-15)
    p2 = MatStruct(x=6, y=16, z=6, includeDerivative=0, shift=-1.0)
    want2, _, _ = _get_model_hrf_literal(6, 16, 6, 0, 1.5, 0.75, shift=-1.0)
    assert np.allclose(get_model_hrf(p2, 1e-3, 1.5, 0.75)[1], want2, rtol=1e-12, atol=1e-15)
    # MATLAB quirk: hrfDoubleGamma rebuilds params from its dialog before getModelHrf, so tmax and
    # shift never reach it
    params, h2 = hrf_double_gamma(p, 1.5, 0.75, True)
    assert "tmax" not in params and "shift" not in params
    _, h3 = hrf_double_gamma(None, 1.5, 0.75, True)
    assert np.array_equal(h2, h3)


def test_double_gamma_keeps_given_values_and_resets_empty_ones():
    params, _ = hrf_double_gamma(MatStruct(description="", x=5.0, y=15.0, z=4.0,
                                           maxModelHrf=99.0, other=1), 1.5, None, True)
    assert params.description == "Double Gamma Function"          # '' is "not defined"
    assert (params.x, params.y, params.z) == (5.0, 15.0, 4.0)
    assert "other" not in params                                   # mrParamsDefault drops it
    assert params.maxModelHrf != 99.0


def test_nargout_one_returns_before_the_model():
    params, hrf = hrf_double_gamma(None, 1.5, None, True, nargout=1)
    assert hrf is None and "maxModelHrf" not in params
    params, hrf = feval_hrf("hrfDoubleGamma", None, 1.5, None, True, nargout=1)
    assert hrf is None


def test_negative_shape_gives_nan_as_matlab():
    _, hrf, _ = get_model_hrf(MatStruct(x=-1, y=16, z=6, includeDerivative=0), 1e-3, 1.5, 0.75)
    assert np.all(np.isnan(hrf))


# ---------------------------------------------------------------------------- dialogs (headless)
def test_dialog_titles_and_defaults(headless_ui):
    p, h = hrf_double_gamma(None, 1.5, 0.75, False)
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "Set model HRF parameters"
    assert np.allclose(h, hrf_double_gamma(None, 1.5, 0.75, True)[1])
    hrf_boxcar(None, 1.5, None, False)
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "Set Boxcar parameters"
    hrf_deconvolution(None, 1.5, None, False)
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "Set Deconvolution parameters"
    n = len(headless_ui.calls_to("params_dialog"))
    hrf_double_gamma(None, 1.5, None, True)               # defaultParams: no dialog
    assert len(headless_ui.calls_to("params_dialog")) == n


@pytest.mark.parametrize("model", ["hrfDoubleGamma", "hrfBoxcar", "hrfDeconvolution"])
def test_cancel_gives_none(model, monkeypatch):
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert feval_hrf(model, None, 1.5, None, False) == (None, None)


def test_dialog_values_are_used(monkeypatch):
    def dialog(title, info, defaults=None, **kw):
        vals = {e[0]: e[1] for e in info}
        vals.update(x=7, includeDerivative=1, displayHRF=0)
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    p, h = hrf_double_gamma(None, 1.5, None, False)
    assert p.x == 7.0 and p.includeDerivative == 1.0 and h.shape[1] == 2
    want, _, _ = _get_model_hrf_literal(7, 16, 6, 1, 1.5, 0.75)
    assert np.allclose(h, want, rtol=1e-12, atol=1e-15)


def test_display_hrf_button_plots_and_closes(monkeypatch, headless_ui):
    pressed = {}

    def dialog(title, info, defaults=None, **kw):
        row = next(e for e in info if e[0] == "displayHRF")
        assert "type=pushbutton" in row and "passParams=1" in row
        fn = row[row.index("callback") + 1]
        arg = row[row.index("callbackArg") + 1]
        vals = {e[0]: e[1] for e in info}
        pressed["handle"] = fn(arg, vals)                 # the user presses Display HRF
        assert not pressed["handle"].closed
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    p, h = hrf_double_gamma(None, 1.5, 0.75, False)
    handle = pressed["handle"]
    assert handle.name == "hrfDoubleGamma"
    assert handle.closed                                  # closed when the dialog ends
    spec = handle.spec
    panel = spec.panels[0]
    assert panel.xlabel == "Time (sec)" and panel.ylabel == "Response magnitude"
    assert panel.title.startswith("Model HRF (under the assumption that points are sampled\n")
    assert len(panel.traces) == 1 and panel.traces[0].width == 2.0
    assert np.allclose(panel.traces[0].y, h[:, 0])


def test_default_params_leave_the_dialogs_figure_alone(monkeypatch):
    """Finding 8: glmAnalysis' compute stage (a worker thread) calls the model with
    defaultParams: the figure an open dialog's Display HRF button made is neither forgotten nor
    closed by it (MATLAB resets and closes its global there too -- one thread, invisible)."""
    import mrpytools.analysis.glmv2.hrf as hrf_module

    class Fig:
        closed = False

        def close(self):
            self.closed = True

    fig = Fig()
    monkeypatch.setattr(hrf_module, "_MODEL_HRF_FIG", fig)
    p, h = hrf_double_gamma(None, 1.5, 0.75, True)
    assert h.shape[1] == 1 and hrf_module._MODEL_HRF_FIG is fig and not fig.closed
    hrf_double_gamma(None, 1.5, 0.75, True, nargout=1)
    assert hrf_module._MODEL_HRF_FIG is fig and not fig.closed

def test_model_hrf_figure_two_components():
    spec = model_hrf_figure(MatStruct(x=6, y=16, z=6, includeDerivative=1), 1e-3, 1.5, 0.75)
    traces = spec.panels[0].traces
    assert spec.name == "hrfDoubleGamma" and len(traces) == 2
    assert traces[0].symbol == "o" and traces[0].style == "linepoints"
    assert traces[0].color != traces[1].color
    assert np.allclose(traces[0].x, 0.75 + 1.5 * np.arange(traces[0].x.size))


def test_params_are_saveable(tmp_path):
    p, _ = hrf_double_gamma(None, 1.5, 0.75, True)
    row = p.paramInfo[-1]
    assert isinstance(row[row.index("callback") + 1], MatOpaque)    # a function handle
    path = tmp_path / "hrf.mat"
    matfile.savemat(str(path), {"hrfParams": p})
    back = matfile.loadmat(str(path))["hrfParams"]
    assert back.x == 6.0 and back.description == "Double Gamma Function"


# --------------------------------------------------------------------------- hrfBoxcar / Deconv
def test_boxcar_known_answers():
    p, h = hrf_boxcar(None, 1.5, None, True)
    assert p.fieldnames == ["description", "delayS", "durationS", "paramInfo"]
    assert (p.description, p.delayS, p.durationS) == ("Boxcar", 0.0, 1.5)
    assert np.array_equal(h, np.ones((1, 1)))
    _, h = hrf_boxcar(MatStruct(delayS=3.0, durationS=4.5), 1.5, None, True)
    assert np.array_equal(h.ravel(), [0, 0, 1, 1, 1])
    # MATLAB's round: halves away from zero (Python's round would give 0 zeros and 2 ones here)
    _, h = hrf_boxcar(MatStruct(delayS=0.25, durationS=0.5), 0.5, None, True)
    assert np.array_equal(h.ravel(), [0, 1])
    _, h = hrf_boxcar(MatStruct(delayS=0.0, durationS=0.2), 1.0, None, True)
    assert h.shape == (0, 1)                               # round(0.2) = 0 samples


def test_deconvolution_known_answers():
    p, h = hrf_deconvolution(None, 1.5, 0.75, True)
    assert p.fieldnames == ["description", "hdrlenS", "paramInfo"]
    assert (p.description, p.hdrlenS) == ("Deconvolution", 25.0)
    assert np.array_equal(h, np.eye(17))                   # round(25/1.5) = round(16.67)
    _, h = hrf_deconvolution(MatStruct(hdrlenS=3.75), 1.5, None, True)
    assert np.array_equal(h, np.eye(3))                    # round(2.5) = 3 (MATLAB)


# ----------------------------------------------------------------------------------------- feval
def test_feval_hrf_table_and_errors():
    assert set(HRF_MODELS) == {"hrfDoubleGamma", "hrfBoxcar", "hrfDeconvolution"}
    for name, fn in HRF_MODELS.items():
        p1, h1 = feval_hrf(name, None, 1.5, 0.75, True)
        p2, h2 = fn(None, 1.5, 0.75, True)
        assert np.array_equal(h1, h2)
    with pytest.raises(NotImplementedError, match=r"^\(hrfFslFlobs\) not ported yet: it needs FSL$"):
        feval_hrf("hrfFslFlobs", None, 1.5)
    with pytest.raises(ValueError, match="hrfDiffGamma"):
        feval_hrf("hrfDiffGamma", None, 1.5, None, True)


def test_sample_delay_none_or_empty_means_half_the_sample():
    _, h1 = hrf_double_gamma(None, 1.5, None, True)
    _, h2 = hrf_double_gamma(None, 1.5, np.zeros((0, 0)), True)
    _, h3 = hrf_double_gamma(None, 1.5, 0.75, True)
    assert np.array_equal(h1, h3) and np.array_equal(h2, h3)
    _, h4 = hrf_double_gamma(None, 1.5, 0.0, True)
    assert not np.array_equal(h3, h4)
