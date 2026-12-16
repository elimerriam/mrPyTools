"""Tests of analysis/prf/fit.py (pRFv2's pRFFit.m): parseArgs, setFitParams, the prefit,
getModelResidual, the fits, the other call forms, the interrogator; parameter recovery on a
synthetic retinotopy experiment for every rfType and algorithm; worker calls (v None, and in a
spawned process) equal to the calls with a view on the user's retinotopy session (read only).
MATLAB's numbers: tests/test_prf_fit_reference.py."""

import multiprocessing as mp

import numpy as np
import pytest

from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import models as M
from mrpytools.io.matfile import MatStruct, loadmat
from mrpytools.mlab import mcolon

PRF_FIT_PARAMS = dict(rfType="gaussian", betaEachScan=0, algorithm="nelder-mead",
                      defaultConstraints=1, prefitOnly=0, quickPrefit=0, verbose=0,
                      yFlipStimulus=0, xFlipStimulus=0, timeShiftStimulus=0, timelag=1.0,
                      tau=0.6, exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0,
                      tau2=1.2, exponent2=6.0, saveStimImage=0, recomputeStimImage=0,
                      applyFiltering=1, stimImageDiffTolerance=5)


def ftp(**kw):
    d = dict(PRF_FIT_PARAMS)
    d.update(kw)
    return d


def quiet(_):
    pass


# ----------------------------------------------------------------------------------------------
# a synthetic retinotopy experiment: bars sweeping in four directions with blanks
# ----------------------------------------------------------------------------------------------
def bar_stim(n_runs=1, dtype=np.float64):
    xs = mcolon(-10, 20 / 32, 10).ravel()
    ys = mcolon(-6.5, 13 / 20, 6.5).ravel()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    frames = []
    for c in np.linspace(9, -9, 14):                  # leftwards
        frames.append(np.abs(X - c) <= 1.25)
    frames += [np.zeros_like(X, bool)] * 3
    for c in np.linspace(-6, 6, 11):                  # upwards
        frames.append(np.abs(Y - c) <= 1.0)
    frames += [np.zeros_like(X, bool)] * 3
    for c in np.linspace(-9, 9, 14):                  # rightwards
        frames.append(np.abs(X - c) <= 1.25)
    for c in np.linspace(6, -6, 11):                  # downwards
        frames.append(np.abs(Y - c) <= 1.0)
    frames += [np.zeros_like(X, bool)] * 4
    im = np.stack(frames, axis=2).astype(dtype)
    n = im.shape[2]
    t = (np.arange(n) * 1.5 + 1 / 60).reshape(1, -1)
    stim = []
    for r in range(n_runs):
        stim.append(MatStruct(x=X, y=Y, t=t, im=np.asfortranarray(np.roll(im, 5 * r, axis=2))))
    return stim


def single_concat_info(n):
    return MatStruct(isConcat=False, n=1.0, whichScan=np.ones((1, n)),
                     whichVolume=np.arange(1, n + 1.0).reshape(1, -1),
                     runTransition=np.array([[1.0, float(n)]]), junkFrames=0.0,
                     totalJunkedFrames=0.0)


def concat_info(stim):
    lens = [s.im.shape[2] for s in stim]
    ends = np.cumsum(lens)
    rt = np.column_stack([ends - np.array(lens) + 1, ends]).astype(float)
    filters = np.empty((1, len(stim)), dtype=object)
    for k, n in enumerate(lens):
        filters[0, k] = np.ones((1, n))
    return MatStruct(n=float(len(stim)), runTransition=rt, filterType="Detrend and highpass",
                     hipassfilter=filters, junkFrames=np.zeros((1, len(stim))),
                     totalJunkedFrames=np.zeros((1, len(stim))),
                     whichScan=np.concatenate([np.full(n, k + 1.0) for k, n in enumerate(lens)])[None],
                     whichVolume=np.concatenate([np.arange(1, n + 1.0) for n in lens])[None])


def first_call(stim, ci, **kw):
    return F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci,
                    fitTypeParams=ftp(**kw), returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                    disp=quiet, warn=quiet)


def model_series(fit0, params, literal_power=None, **kw):
    """The model time course the port fits (getModelResidual, justGetModel) for ``params``
    (``literal_power``: pRF_DoG_CSS's power; None: the module switch)."""
    fp = MatStruct()
    for k, v in ftp(**kw).items():
        fp[k] = v
    fp.stim = fit0.stim
    fp.concatInfo = fit0.concatInfo.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet)
    ctx = F._Ctx(False, quiet, quiet, None)
    ctx.literal_power = literal_power
    _r, m, _rf, _ = F.get_model_residual(np.asarray(params, float), None, fp, True, ctx=ctx)
    return m


def voxel_fit(fit0, ts, optim_info=None, **kw):
    return F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, concatInfo=fit0.concatInfo,
                    prefit=fit0.prefit, fitTypeParams=ftp(**kw), tSeries=ts, framePeriod=1.5,
                    junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=quiet, warn=quiet,
                    optim_info=optim_info)


# ----------------------------------------------------------------------------------------------
# parseArgs, setFitParams, the prefit grid
# ----------------------------------------------------------------------------------------------
def test_prefit_grid():
    g = F.prefit_grid(False)
    assert g.n == 7623 and g.x.shape == (7623, 1)
    xs = mcolon(-0.4, 0.025, 0.4).ravel()
    np.testing.assert_array_equal(g.x[:33, 0], xs)                 # x fastest (ndgrid's (:))
    np.testing.assert_array_equal(g.y[::33, 0][:33], xs)
    np.testing.assert_array_equal(np.unique(g.rfHalfWidth), [0.0125, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75])
    q = F.prefit_grid(True)
    assert q.n == 196
    np.testing.assert_array_equal(q.x[:7, 0], mcolon(-0.375, 0.125, 0.375).ravel())


def test_set_fit_params_defaults_and_rounding():
    stim = bar_stim()
    fp = MatStruct(stim=stim, algorithm="levenberg-marquardt", optimDisplay="off", verbose=1,
                   timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3,
                   timelag2=2.0, tau2=1.2, exponent2=6.0)
    said = []
    F.set_fit_params(fp, disp=said.append)
    assert fp.rfType == "gaussian"
    np.testing.assert_array_equal(fp.stimExtents, [[-10, -6.5, 10, 6.5]])
    assert fp.stimWidth == 20 and fp.stimHeight == 13
    np.testing.assert_array_equal(fp.minParams, [[-10, -6.5, 0]])
    assert fp.nParams == 3 and fp.optimParams == {"MaxIter": np.inf, "Display": "off"}
    assert fp.nFrames == stim[0].im.shape[2] and fp.xFlip == 0 and fp.timeShiftStimulus == 0
    assert said[0].startswith("(pRFFit) Parameter x [min:-10.000000 max:10.000000] (1:RF x")
    # constraints rounded to 0.1 (stimExtents +-14.318 -> +-14.3)
    stim[0]["x"] = stim[0].x * 1.4318
    fp2 = MatStruct(stim=stim, algorithm="nelder-mead", optimDisplay="off", verbose=1,
                    timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3,
                    timelag2=2.0, tau2=1.2, exponent2=6.0)
    said.clear()
    F.set_fit_params(fp2, disp=said.append)
    np.testing.assert_array_equal(fp2.minParams, [[-14.3, -6.5, 0]])
    assert "Fit constraints ignored for algorithm: nelder-mead" in said[0]
    assert "levenberg-marquardtnelder-mead-bnd" in said[0]          # cell2mat's join
    # no algorithm: MATLAB stops (matlab=True); the port sets the default first
    fp3 = MatStruct(stim=stim, optimDisplay="off", verbose=0, timelag=1.0, tau=0.6, exponent=6.0,
                    diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2, exponent2=6.0)
    F.set_fit_params(fp3.copy(deep=False), disp=quiet)
    with pytest.raises(KeyError):
        F.set_fit_params(fp3.copy(deep=False), matlab=True, disp=quiet)


def test_constraint_dialog(headless_ui, monkeypatch):
    stim = bar_stim()
    base = dict(stim=stim, algorithm="nelder-mead-bnd", optimDisplay="off", verbose=0,
                defaultConstraints=0, timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0,
                amplitudeRatio=0.3, timelag2=2.0, tau2=1.2, exponent2=6.0)
    fp = MatStruct(**base)
    F.set_fit_params(fp, disp=quiet)
    call = [c for c in headless_ui.calls if c.name == "params_dialog"][-1]
    assert call.args[0] == "Set parameter constraints"
    np.testing.assert_array_equal(fp.minParams, [[-10, -6.5, 0]])  # headless: the defaults
    # the answer goes into the constraints
    answer = {"minx": -1.0, "maxx": 1.0, "miny": -2.0, "maxy": 2.0, "minrfWidth": 0.5,
              "maxrfWidth": 9.0}
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda title, info, defaults=None, **k: {
                            row[0]: answer.get(row[0], row[1]) for row in info})
    fp = MatStruct(**base)
    F.set_fit_params(fp, disp=quiet)
    np.testing.assert_array_equal(fp.minParams, [[-1, -2, 0.5]])
    np.testing.assert_array_equal(fp.maxParams, [[1, 2, 9]])
    # divNorm sets no paramMin/paramMax: MATLAB stops, the port shows no limits
    fp = MatStruct(**dict(base, rfType="divNorm"))
    F.set_fit_params(fp, disp=quiet)
    with pytest.raises(KeyError):
        F.set_fit_params(MatStruct(**dict(base, rfType="divNorm")), matlab=True, disp=quiet)


def test_prepare_fit_constraints(headless_ui, monkeypatch, tmp_path):
    """The driver's prepare stage (GUI thread): setFitParams' setParams, the constraint dialog
    and the printed constraints, once; its paramsInfo goes to every later call, which then
    neither asks nor prints. Cancel keeps the defaults (MATLAB's 'Using default constraints').
    Without a view a call that would need the dialog raises."""
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    params = ftp(algorithm="nelder-mead-bnd", defaultConstraints=0, quickPrefit=1)
    v = a_view(tmp_path, monkeypatch)
    dialogs = lambda: [c for c in headless_ui.calls if c.name == "params_dialog"]  # noqa: E731
    answer = {"minx": -1.0, "maxx": 1.0, "minrfWidth": 0.5, "maxrfWidth": 9.0}
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda title, info, defaults=None, **k: headless_ui.calls.append(
                            type("C", (), {"name": "params_dialog", "args": (title,)})()) or {
                            row[0]: answer.get(row[0], row[1]) for row in info})
    said = []
    info = F.prepare_fit_constraints(v, 1, params, stim, disp=said.append)
    assert len(dialogs()) == 1
    assert list(info.keys()) == ["minParams", "maxParams", "initParams", "paramNames",
                                 "paramDescriptions"]
    np.testing.assert_array_equal(info.minParams, [[-1, -6.5, 0.5]])
    np.testing.assert_array_equal(info.maxParams, [[1, 6.5, 9]])
    np.testing.assert_array_equal(info.initParams, [[0, 0, 4]])
    assert said == ["(pRFFit) Parameter x [min:-1.000000 max:1.000000] (1:RF x position)",
                    "(pRFFit) Parameter y [min:-6.500000 max:6.500000] (2:RF y position)",
                    "(pRFFit) Parameter rfWidth [min:0.500000 max:9.000000] (3:RF width (std of "
                    "gaussian))"]
    # the later calls, without a view, with the paramsInfo: no dialog, no constraint lines
    said.clear()
    fit0 = F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci, fitTypeParams=params,
                    returnPrefit=True, framePeriod=1.5, junkFrames=0.0, paramsInfo=info,
                    disp=said.append, warn=quiet)
    np.testing.assert_array_equal(fit0.paramsInfo.minParams, info.minParams)
    ts = 100 + model_series(fit0, [0.6, -1.625, 1.0], quickPrefit=1)
    fit = F.pRFFit(None, 1, 10, 20, 3, stim=stim, concatInfo=fit0.concatInfo, prefit=fit0.prefit,
                   fitTypeParams=params, tSeries=ts, framePeriod=1.5, junkFrames=0.0,
                   paramsInfo=info, disp=said.append, warn=quiet)
    assert len(dialogs()) == 1 and not [s for s in said if "Parameter" in s]
    assert -1 <= fit.x <= 1 and fit.r2 > 0.99
    # a call without a view that would need the dialog: RuntimeError, nothing asked
    with pytest.raises(RuntimeError, match="prepare_fit_constraints"):
        F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci, fitTypeParams=params,
                 returnPrefit=True, framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet)
    with pytest.raises(RuntimeError):
        F.prepare_fit_constraints(None, 1, params, stim, disp=quiet)
    assert len(dialogs()) == 1
    # Cancel: the default constraints, as MATLAB
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    said.clear()
    info = F.prepare_fit_constraints(v, 1, params, M.prepare_stim(stim), disp=said.append)
    assert said[0] == "(pRFFit) Using default constraints"
    np.testing.assert_array_equal(info.minParams, [[-10, -6.5, 0]])
    # default constraints or an unconstrained algorithm: no dialog; MATLAB's message
    said.clear()
    info = F.prepare_fit_constraints(v, 1, ftp(algorithm="nelder-mead", verbose=1), stim,
                                     disp=said.append)
    assert said[0].startswith("(pRFFit) !!! Fit constraints ignored for algorithm: nelder-mead")
    np.testing.assert_array_equal(info.maxParams, [[10, 6.5, np.inf]])
    assert F.prepare_fit_constraints(v, 1, params, [], disp=quiet) is None


def test_concat_info_is_own():
    """The driver's first call passes the concatInfo pRFFit would have made itself
    (concatInfoIsOwn): its isConcat is kept (a plain scan: false), as in MATLAB's first call,
    which makes its own; without the keyword a concatInfo passed in is marked a concatenation
    (MATLAB's voxels' calls)."""
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    kw = dict(stim=stim, fitTypeParams=ftp(quickPrefit=1), returnPrefit=True, framePeriod=1.5,
              junkFrames=0.0, disp=quiet, warn=quiet)
    own = F.pRFFit(None, 1, None, None, None, concatInfo=ci, concatInfoIsOwn=True, **kw)
    assert own.concatInfo.isConcat is False and ci.isConcat is False
    passed = F.pRFFit(None, 1, None, None, None, concatInfo=own.concatInfo, **kw)
    assert passed.concatInfo.isConcat is True and own.concatInfo.isConcat is False
    # a concatenation's own concatInfo (made with isConcat true) stays true
    cc = concat_info(bar_stim(n_runs=2))
    cc.isConcat = True
    out = F.pRFFit(None, 1, None, None, None, concatInfo=cc, concatInfoIsOwn=True,
                   **dict(kw, stim=bar_stim(n_runs=2)))
    assert out.concatInfo.isConcat is True
    # no isConcat field: MATLAB's marking
    del cc.isConcat
    out = F.pRFFit(None, 1, None, None, None, concatInfo=cc, concatInfoIsOwn=True,
                   **dict(kw, stim=bar_stim(n_runs=2)))
    assert out.concatInfo.isConcat is True


@pytest.mark.parametrize("algorithm", ["nelder-mead-bnd", "levenberg-marquardt"])
def test_stim_operator_as_stim(algorithm, tmp_path):
    """pRFFit given a StimOperator (prepare_stim, or from_arrays of memory-mapped files as the
    driver's workers get it) fits exactly as given the stim cell: for 'levenberg-marquardt' a
    double operator (fit_in_double), for the others a single one."""
    stim32 = bar_stim(dtype=np.float32)
    ci = single_concat_info(stim32[0].im.shape[2])
    params = ftp(algorithm=algorithm, quickPrefit=1)
    fit0 = first_call(stim32, ci, algorithm=algorithm, quickPrefit=1)
    ts = 1000 + 10 * model_series(fit0, [2.3, -1.4, 1.3], quickPrefit=1)
    double = F.fit_in_double(params)
    assert double == (algorithm == "levenberg-marquardt")
    op = M.prepare_stim(stim32, double=double)
    maps = {}
    for k, a in op.arrays().items():
        np.save(str(tmp_path / f"{k}.npy"), a)
        maps[k] = np.load(str(tmp_path / f"{k}.npy"), mmap_mode="r")
    mapped = M.StimOperator.from_arrays(maps)
    fits = []
    for stim in (fit0.stim, op, mapped):
        fits.append(F.pRFFit(None, 1, 10, 20, 3, stim=stim, concatInfo=fit0.concatInfo,
                             prefit=fit0.prefit, fitTypeParams=params, tSeries=ts,
                             framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                             disp=quiet, warn=quiet))
    for f in fits[1:]:
        np.testing.assert_array_equal(f.params, fits[0].params)
        assert f.r2 == fits[0].r2
    # an operator of the other precision gives the same numbers too (converted for the call)
    other = F.pRFFit(None, 1, 10, 20, 3, stim=M.prepare_stim(stim32, double=not double),
                     concatInfo=fit0.concatInfo, prefit=fit0.prefit, fitTypeParams=params,
                     tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                     disp=quiet, warn=quiet)
    np.testing.assert_array_equal(other.params, fits[0].params)
    # the first call (the prefit: single) with an operator equals the one with the cell
    pre = F.pRFFit(None, 1, None, None, None, stim=mapped, concatInfo=ci, fitTypeParams=params,
                   returnPrefit=True, framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet)
    np.testing.assert_array_equal(pre.prefit.modelResponse, fit0.prefit.modelResponse)
    # a fitParams holding an operator (setFitParams, getModelResidual called directly)
    fp = MatStruct(**params)
    fp.stim = op
    fp.concatInfo = fit0.concatInfo.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet)
    m = F.get_model_residual(np.array([2.3, -1.4, 1.3]), None, fp, True)[1]
    np.testing.assert_array_equal(m, model_series(fit0, [2.3, -1.4, 1.3], algorithm=algorithm,
                                                  quickPrefit=1))


def test_empty_hrf_fields_and_empty_algorithm():
    """pRFGUI's defaults (amplitudeRatio / timelag2 / tau2 / exponent2 [] while diffOfGamma is
    off) fit as in MATLAB; matlab=True with an empty 'algorithm' does not stop (MATLAB stops only
    when the field is missing)."""
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    empty = dict(amplitudeRatio=None, timelag2=None, tau2=None, exponent2=None)
    for rf_type in ("gaussian", "gaussian-hdr", "gaussian-css"):
        fit0 = first_call(stim, ci, quickPrefit=1, rfType=rf_type, **empty)
        truth = RECOVERY[rf_type]
        ts = 1000 + 10 * model_series(fit0, truth, rfType=rf_type)
        fit = voxel_fit(fit0, ts, quickPrefit=1, rfType=rf_type, **empty)
        assert fit.r2 > 0.999 and fit.canonical.get("amplitudeRatio", None) is None
    fp = MatStruct(stim=stim, algorithm="", optimDisplay="off", verbose=1, timelag=1.0, tau=0.6,
                   exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2,
                   exponent2=6.0)
    said = []
    F.set_fit_params(fp, matlab=True, disp=said.append)
    assert said[0].startswith("(pRFFit) !!! Fit constraints ignored for algorithm:  (if")
    assert said[1] == "(pRFFit) No algorithm provided. Using Default: Nelder-Mead-Bnd"
    assert fp.algorithm == "nelder-mead-bnd"
    # a missing field with initParams given (the voxels' calls): MATLAB reads it only in the
    # block initParams skips -- no error either
    fp2 = MatStruct(stim=stim, optimDisplay="off", verbose=0, initParams=np.array([[0, 0, 4.0]]))
    F.set_fit_params(fp2, matlab=True, disp=quiet)
    assert fp2.algorithm == "nelder-mead-bnd"


def test_interrogator_prefit_key_includes_canonical_params():
    base = MatStruct(**ftp())
    base.initParams = np.array([[0, 0, 4.0]])
    a = base.copy(deep=False)
    a.canonicalFunction = "rmHrfTwoGammas"
    a.canonicalParams = np.array([[5.4, 5.2, 10.8, 7.35, 0.35]])
    b = a.copy(deep=False)
    b.canonicalParams = np.array([[5.0, 5.2, 10.8, 7.35, 0.35]])
    keys = {F._interrogator_prefit_key(None, 1, s) for s in (base, a, b)}
    assert len(keys) == 3


def test_scan_length_warning_and_beta_each_scan_resampled():
    """A stimulus longer than the run: pRFFit's mrWarnDlg text is the same for every voxel of
    the scan (a driver relays it once per scan: SCAN_LENGTH_WARNING), and the model is resampled
    to the run. betaEachScan with applyFiltering off on such a resampled model fits (MATLAB's
    scaleAndOffset gets a row there and stops)."""
    stim = bar_stim()
    n_stim = stim[0].im.shape[2]
    n_run = n_stim - 6
    # (stimulus times from 0: a run time before the first stimulus time would resample to NaN,
    # as MATLAB's timeseries resample does not extrapolate)
    stim[0]["t"] = (np.arange(n_stim) * 1.5).reshape(1, -1)
    ci = single_concat_info(n_run)
    warned = []
    fit0 = F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci,
                    fitTypeParams=ftp(quickPrefit=1), returnPrefit=True, framePeriod=1.5,
                    junkFrames=0.0, disp=quiet, warn=warned.append)
    want = "(pRFFit) Data length of %i for scan 1 (concatNum:1) does not match stimfile length " \
           "%i" % (n_run, n_stim)
    assert warned == [want] and want.startswith(F.SCAN_LENGTH_WARNING)
    assert fit0.prefit.modelResponse.shape == (196, n_run)
    for kw in ({}, {"betaEachScan": 1, "applyFiltering": 0}):
        for vox, truth in ((7, [2.3, -1.4, 1.3]), (8, [-3.0, 2.0, 2.0])):
            ts = 100 + model_series(fit0, truth, quickPrefit=1, **kw)
            warned.clear()
            fit = F.pRFFit(None, 1, vox, 20, 3, stim=stim, concatInfo=fit0.concatInfo,
                           prefit=fit0.prefit, fitTypeParams=ftp(quickPrefit=1, **kw), tSeries=ts,
                           framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                           disp=quiet, warn=warned.append)
            assert warned == [want]
            if kw:
                # (the model only mean-removed while the series is detrended: not an exact fit)
                assert np.isfinite(fit.r2) and fit.r2 > 0.9, fit.r2
                np.testing.assert_allclose(np.ravel(fit.params)[:2], truth[:2], atol=0.5)
            else:
                assert fit.r2 > 0.999, (kw, fit.r2)


def test_parse_args_forms():
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    said = []
    fit = F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci, getModelResponse=1,
                   fitTypeParams=ftp(), framePeriod=1.5, junkFrames=0.0, disp=said.append,
                   returnPrefit=True)
    assert "(pRFFit) Must pass in params when using getModelResponse" in said
    assert "prefit" in fit
    # fewer than five arguments: MATLAB's help, nothing returned
    assert F.pRFFit(None, 1, disp=quiet) is None
    # justGetStimImage returns the stim cell
    out = F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci, justGetStimImage=1,
                   fitTypeParams=ftp(), framePeriod=1.5, junkFrames=0.0, disp=quiet)
    assert out == stim
    # the dispstr (MATLAB's two sprintfs)
    lines = []
    fit0 = first_call(stim, ci, quickPrefit=1)
    ts = 100 + model_series(fit0, [2.5, -1.625, 1.0])
    F.pRFFit(None, 1, 10, 20, 3, stim=stim, concatInfo=fit0.concatInfo, prefit=fit0.prefit,
             fitTypeParams=ftp(quickPrefit=1, verbose=1), tSeries=ts, framePeriod=1.5,
             junkFrames=0.0, paramsInfo=fit0.paramsInfo, dispIndex=7, dispN=250,
             disp=lines.append)
    assert lines[-1].startswith("Voxel   7/250: [10 20  3] r2=1.00 polarAngle=")


def test_concat_info_quirks():
    """A concatInfo passed in is marked isConcat (MATLAB's pRFFit does so for pRF.m's own single
    scan concatInfo too) -- on a copy: the caller's struct is not changed. Junk frames given are
    dropped from the series and added to totalJunkedFrames once, and the model drops them too:
    the stimulus covers every volume of the stimfile, the junk ones included (mrTools'
    convention: here n stimulus frames, a scan of n - 2 frames after its 2 junk frames) -- by
    default for every model (models.Model.junk); matlab=True keeps pRF_gaussian.m's rule, which
    drops none: its model, longer than the run, is resampled from t = 0, before the stimulus'
    first time (NaN there), and the fit fails (r2 NaN)."""
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit_all = first_call(stim, single_concat_info(n), quickPrefit=1)   # (every volume's model)
    ci = single_concat_info(n - 2)
    fits = {}
    for matlab in (False, True):
        fit0 = F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci,
                        fitTypeParams=ftp(quickPrefit=1), returnPrefit=True, framePeriod=1.5,
                        junkFrames=2.0, disp=quiet, warn=quiet, matlab=matlab)
        assert fit0.concatInfo.isConcat is True and ci.isConcat is False
        assert float(np.ravel(fit0.concatInfo.totalJunkedFrames)[0]) == 2.0
        assert float(np.ravel(ci.totalJunkedFrames)[0]) == 0.0
        # (percentTSeries runs before the junk frames are dropped, as in MATLAB)
        ts = 100 + model_series(fit_all, [2.5, -1.625, 1.0])
        said = []
        stim2 = [s.copy(deep=False) for s in stim]
        fits[matlab] = F.pRFFit(None, 1, 10, 20, 3, stim=stim2, concatInfo=ci,
                                prefit=fit0.prefit, fitTypeParams=ftp(quickPrefit=1), tSeries=ts,
                                framePeriod=1.5, junkFrames=2.0, paramsInfo=fit0.paramsInfo,
                                disp=said.append, warn=quiet, matlab=matlab)
        assert "(pRFFit) Dropping 2 junk frames" in said
    # (the series' linear detrend over all n volumes, junk ones included, against the model's
    # mean removal: not an exact fit)
    assert fits[False].r2 > 0.998
    np.testing.assert_allclose(np.ravel(fits[False].params), [2.5, -1.625, 1.0], atol=0.02)
    assert np.isnan(fits[True].r2)


def test_nan_tseries_and_unknown_algorithm():
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    fit0 = first_call(stim, ci, quickPrefit=1)
    ts = 100 + model_series(fit0, [2.5, -1.625, 1.0])
    bad = ts.copy()
    bad[4] = np.nan
    said = []
    assert F.pRFFit(None, 1, 10, 20, 3, stim=stim, concatInfo=ci, prefit=fit0.prefit,
                    fitTypeParams=ftp(quickPrefit=1, verbose=1), tSeries=bad, framePeriod=1.5,
                    junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=said.append) is None
    assert "Nan found in tSeries for voxel [10 20 3]" in said[-1]
    # an unknown algorithm: MATLAB's message, the fit struct as far as it got (no r2)
    said.clear()
    out = voxel_fit(fit0, ts, quickPrefit=1, algorithm="simplex")
    assert "r2" not in out and "prefit" in out


# ----------------------------------------------------------------------------------------------
# the prefit
# ----------------------------------------------------------------------------------------------
def test_prefit_picks_the_true_grid_point():
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    fit0 = first_call(stim, ci, quickPrefit=1)
    pre = fit0.prefit
    assert pre.modelResponse.shape == (196, stim[0].im.shape[2])
    np.testing.assert_allclose(pre.x[:7, 0], mcolon(-0.375, 0.125, 0.375).ravel() * 20)
    k = 3 + 7 * 2 + 49 * 1                          # x = 0*20 ... the grid point (0, -3.25, 1)
    truth = [pre.x[k, 0], pre.y[k, 0], pre.rfHalfWidth[k, 0]]
    ts = 100 + model_series(fit0, truth)
    # the voxel's normalised series as pRFFit makes it (percentTSeries for a single scan)
    from mrpytools.analysis.signalproc import percent_tseries
    pts = percent_tseries(ts, detrend="Linear", spatial_normalization="Divide by mean",
                          subtract_mean="Yes", temporal_normalization="No")
    maxr, best, r = F.best_prefit(pre.modelResponse, pts)
    assert best == k + 1 and maxr == pytest.approx(1.0, abs=1e-12)
    fit = voxel_fit(fit0, ts, quickPrefit=1, prefitOnly=1)
    np.testing.assert_array_equal(fit.params, [truth])
    assert fit.bestFitVoxel == k + 1 and fit.r2 == pytest.approx(1.0)
    assert fit.modelResponse is pre.modelResponse   # MATLAB returns the whole prefit matrix


def test_prefit_rows_normalised_as_matlab():
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    fit0 = first_call(stim, ci, quickPrefit=1)
    pre = fit0.prefit
    for k in (0, 50, 195):
        m = model_series(fit0, [pre.x[k, 0], pre.y[k, 0], pre.rfHalfWidth[k, 0]], quickPrefit=1)
        want = (m - m.mean()) / np.sqrt(np.sum(m ** 2))
        np.testing.assert_allclose(pre.modelResponse[k], want, rtol=1e-12, atol=1e-15)


# ----------------------------------------------------------------------------------------------
# prefitOnly's r2 and r (2026-12-08, found by tutorial 7: fixed by default, matlab=True MATLAB's)
# ----------------------------------------------------------------------------------------------
PREFIT_ONLY_ALGORITHMS = ("nelder-mead", "nelder-mead-bnd", "levenberg-marquardt")
#: a pRF off the quick prefit's grid (x, y, rfHalfWidth in deg)
OFF_GRID = [1.3, -2.1, 1.7]


def _corr(a, b) -> float:
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def _prefit_only(fit0, ts, matlab=False, prefit=None, **kw):
    """A voxel's prefit-only call (quick prefit) as pRF.m makes it."""
    return F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, concatInfo=fit0.concatInfo,
                    prefit=fit0.prefit if prefit is None else prefit,
                    fitTypeParams=ftp(prefitOnly=1, quickPrefit=1, **kw), tSeries=ts,
                    framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=quiet,
                    warn=quiet, matlab=matlab)


def _run_parts(fit0, x):
    """``x`` (frames) cut into the concatenation's runs."""
    rt = np.asarray(fit0.concatInfo.runTransition, int).reshape(-1, 2)
    return [np.ravel(x)[a - 1:b] for a, b in rt]


@pytest.mark.parametrize("algorithm", PREFIT_ONLY_ALGORITHMS)
def test_prefit_only_r2_single_scan(algorithm):
    """A prefit-only fit of a single scan reports by default what the nonlinear fit reports at
    the prefit's point: r2 the correlation of the model there with the series pRFFit made
    (percentTSeries: mean 0), squared -- for 'levenberg-marquardt' 1 - SSres/SStot after the
    scale and offset, the same number -- and r its per-run correlation (1 x 1). matlab=True:
    MATLAB's maxr^2 and maxr (pRFFit.m lines 192-208), which for a single scan -- its series of
    mean 0 -- is that correlation, to rounding. The point, bestFitVoxel and the parameters are the
    same either way."""
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit0 = first_call(stim, single_concat_info(n), quickPrefit=1, algorithm=algorithm)
    m = model_series(fit0, OFF_GRID, quickPrefit=1)
    ts = 100 + m / np.std(m) + np.random.default_rng(3).normal(0, 0.5, n)
    pts = F.percent_tseries_linear(ts)
    maxr, best, _r = F.best_prefit(fit0.prefit.modelResponse, pts)
    fit = _prefit_only(fit0, ts, algorithm=algorithm)
    mat = _prefit_only(fit0, ts, matlab=True, algorithm=algorithm)
    assert fit.bestFitVoxel == mat.bestFitVoxel == best
    np.testing.assert_array_equal(fit.params, mat.params)
    assert (fit.x, fit.y, fit.std, fit.polarAngle) == (mat.x, mat.y, mat.std, mat.polarAngle)
    corr = _corr(model_series(fit0, np.ravel(fit.params), quickPrefit=1), pts)
    assert 0.5 < corr < 0.95                       # (a response, the grid point not the truth)
    assert fit.r2 == pytest.approx(corr ** 2, rel=1e-9)
    assert np.shape(fit.r) == (1, 1) and fit.r[0, 0] == pytest.approx(corr, rel=1e-9)
    assert mat.r2 == maxr ** 2 and mat.r == maxr
    assert fit.r2 == pytest.approx(mat.r2, rel=1e-9)


@pytest.mark.parametrize("algorithm", PREFIT_ONLY_ALGORITHMS)
def test_prefit_only_r2_concatenation(algorithm):
    """A concatenation filtered with 'Detrend and highpass' carries concatInfo.hipassfilter, so
    pRFFit leaves its series as concatTSeries made it (no percentTSeries: pRFFit.m line 69) --
    the percent signal, divided by its mean and not centred: values around 1 --, and MATLAB's
    prefit r (matlab=True: maxr, line 194) divides the centred series by the norm of the
    uncentred one (line 192): maxr^2 is the correlation squared times
    sum((t-mean(t)).^2)/sum(t.^2), here (1 % signal) about 1e-4 of it. By default the fit's r2 at
    the prefit's point (the correlation squared) and each run's correlation; the point and the
    parameters are MATLAB's."""
    stim = bar_stim(n_runs=2)
    fit0 = first_call(stim, concat_info(stim), quickPrefit=1, algorithm=algorithm)
    m = model_series(fit0, OFF_GRID, quickPrefit=1)
    ts = 1 + 0.01 * m / np.std(m) + np.random.default_rng(4).normal(0, 0.005, m.size)
    maxr, best, _r = F.best_prefit(fit0.prefit.modelResponse, ts)
    fit = _prefit_only(fit0, ts, algorithm=algorithm)
    mat = _prefit_only(fit0, ts, matlab=True, algorithm=algorithm)
    assert fit.bestFitVoxel == mat.bestFitVoxel == best
    np.testing.assert_array_equal(fit.params, mat.params)
    mp = model_series(fit0, np.ravel(fit.params), quickPrefit=1)
    corr = _corr(mp, ts)
    assert 0.5 < corr < 0.95
    assert fit.r2 == pytest.approx(corr ** 2, rel=1e-9)
    want_r = [_corr(a, b) for a, b in zip(_run_parts(fit0, mp), _run_parts(fit0, ts))]
    assert np.shape(fit.r) == (1, 2)
    np.testing.assert_allclose(np.ravel(fit.r), want_r, rtol=1e-9)
    # MATLAB's: the same correlation times the series' centred over its uncentred sum of squares
    factor = np.sum((ts - ts.mean()) ** 2) / np.sum(ts ** 2)
    assert mat.r2 == maxr ** 2 and mat.r == maxr
    assert mat.r2 == pytest.approx(fit.r2 * factor, rel=1e-9)
    assert 5e3 < fit.r2 / mat.r2 < 2e4


@pytest.mark.parametrize("algorithm", PREFIT_ONLY_ALGORITHMS)
def test_prefit_only_negative_best_correlation(algorithm):
    """A voxel that correlates negatively with every grid point (here a prefit of one grid point
    and a series of its model upside down): MATLAB's maxr^2 squares the negative correlation --
    r2 near 1 for a voxel the model cannot fit with a positive amplitude --; the fit's r2 at the
    point, where scaleAndOffset clips the amplitude at 0 (a constant model), is 0 -- by default
    for every algorithm (fit._constant_scaled: the correlation of a constant is 0/0 up to
    rounding, NaN or ~1e-17 depending on the computer), as a fit ending there reports it; r,
    each run's correlation before the scaling, stays negative."""
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit0 = first_call(stim, single_concat_info(n), quickPrefit=1, algorithm=algorithm)
    pre = fit0.prefit
    k = 3 + 7 * 2 + 49                              # the grid point (0, -3.25, 1)
    one = MatStruct(quickPrefit=pre.quickPrefit, n=1.0, x=pre.x[k:k + 1], y=pre.y[k:k + 1],
                    rfHalfWidth=pre.rfHalfWidth[k:k + 1],
                    modelResponse=pre.modelResponse[k:k + 1])
    m = model_series(fit0, [pre.x[k, 0], pre.y[k, 0], pre.rfHalfWidth[k, 0]], quickPrefit=1)
    ts = 100 - m / np.std(m) + np.random.default_rng(5).normal(0, 0.1, n)
    fit = _prefit_only(fit0, ts, prefit=one, algorithm=algorithm)
    mat = _prefit_only(fit0, ts, matlab=True, prefit=one, algorithm=algorithm)
    assert mat.r < -0.9 and mat.r2 == mat.r ** 2
    assert fit.r2 == 0.0
    assert fit.r[0, 0] == pytest.approx(_corr(m, F.percent_tseries_linear(ts)), rel=1e-9)
    assert fit.r[0, 0] < -0.9


def test_constant_scaled_model_r2_is_zero_on_every_computer(monkeypatch):
    """fit._constant_scaled: a scaled model constant up to rounding (its slope clipped at 0, or
    pinv dropping the model's column: an RF the stimulus does not reach) -- with betaEachScan
    every run's part. Its correlation with the series is 0/0 up to rounding: a rounding value
    here (numpy 2.2), NaN on the user's Mac (numpy 2.5: the constant's mean comes out exact --
    tutorial 7's tests failed there: a voxel without a response NaN, shown through r2's
    threshold). With corr giving NaN for a constant, as there, the fit's r2 and a prefit-only
    fit's are still 0 by default; ``matlab=True`` keeps the computation's NaN."""
    ci = MatStruct(runTransition=np.array([[1.0, 4.0], [5.0, 7.0]]))
    fp = MatStruct(betaEachScan=False, concatInfo=ci)
    c = np.full(7, 1.0 + 2 ** -40)
    assert F._constant_scaled(c, fp)
    assert F._constant_scaled(c + np.spacing(c) * np.array([0, 1, 0, 2, 0, 1, 0]), fp)
    assert not F._constant_scaled(c + 1e-12 * np.arange(7), fp)
    assert not F._constant_scaled(np.r_[c[:6], np.nan], fp)
    assert not F._constant_scaled(np.zeros(0), fp)
    runs = np.r_[np.full(4, 0.5), np.full(3, -2.0)]
    assert not F._constant_scaled(runs, fp)
    fp.betaEachScan = True
    assert F._constant_scaled(runs, fp)
    assert not F._constant_scaled(np.r_[runs[:4], -2.0, -2.0, -1.0], fp)
    real_corr = M.corr

    def exact_mean_corr(a, b):                  # (the Mac's arithmetic: NaN for a constant)
        a = np.asarray(a, dtype=float)
        return float("nan") if np.ptp(a) == 0 else real_corr(a, b)
    monkeypatch.setattr(M, "corr", exact_mean_corr)
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit0 = first_call(stim, single_concat_info(n), quickPrefit=1, algorithm="nelder-mead")
    pre = fit0.prefit
    k = 3 + 7 * 2 + 49                              # the grid point (0, -3.25, 1)
    one = MatStruct(quickPrefit=pre.quickPrefit, n=1.0, x=pre.x[k:k + 1], y=pre.y[k:k + 1],
                    rfHalfWidth=pre.rfHalfWidth[k:k + 1],
                    modelResponse=pre.modelResponse[k:k + 1])
    m = model_series(fit0, [pre.x[k, 0], pre.y[k, 0], pre.rfHalfWidth[k, 0]], quickPrefit=1)
    ts = 100 - m / np.std(m) + np.random.default_rng(5).normal(0, 0.1, n)
    assert _prefit_only(fit0, ts, prefit=one, algorithm="nelder-mead").r2 == 0.0
    # a nelder-mead fit from that start: every model near it correlates negatively (its slope
    # clipped: constant), so the fit ends where the scaled model is constant
    kw = dict(stim=fit0.stim, concatInfo=fit0.concatInfo, prefit=one, tSeries=ts,
              framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=quiet,
              warn=quiet)
    fit = F.pRFFit(None, 1, 10, 20, 3, fitTypeParams=ftp(quickPrefit=1, algorithm="nelder-mead"),
                   **kw)
    mat = F.pRFFit(None, 1, 10, 20, 3, fitTypeParams=ftp(quickPrefit=1, algorithm="nelder-mead"),
                   matlab=True, **kw)
    assert fit.r2 == 0.0 and np.isnan(mat.r2)


def test_prefit_only_draws_nothing_and_says_the_r2(monkeypatch):
    """The prefit-only r2's evaluation of getModelResidual draws no fit figure, also where one
    would be drawn (a view, dispFit: the interrogator) -- MATLAB's prefit-only call returns
    before any getModelResidual --, and leaves the call's drawing as it was; the verbose line
    shows the r2 reported."""
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit0 = first_call(stim, single_concat_info(n), quickPrefit=1)
    drawn = []
    monkeypatch.setattr(F, "disp_model_fit", lambda *a, **k: drawn.append(1))
    m = model_series(fit0, OFF_GRID, quickPrefit=1)
    ts = 100 + m / np.std(m) + np.random.default_rng(6).normal(0, 0.5, n)
    fp = MatStruct()
    for k, v in ftp(quickPrefit=1, prefitOnly=1).items():
        fp[k] = v
    fp.stim = fit0.stim
    fp.concatInfo = fit0.concatInfo.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    F.set_fit_params(fp, disp=quiet)
    fp.dispFit = 1
    fp.initParams = np.array([OFF_GRID])
    ctx = F._Ctx(False, quiet, quiet, None)
    ctx.has_view = True
    pts = F.percent_tseries_linear(ts)
    r2, r = F._prefit_only_r2(fp, pts, ctx)
    assert not drawn and ctx.draw is True
    F.get_model_residual(fp.initParams, pts, fp, ctx=ctx)
    assert drawn                                    # (the spy works: a fit's evaluation draws)
    corr = _corr(model_series(fit0, OFF_GRID, quickPrefit=1), pts)
    assert r2 == pytest.approx(corr ** 2, rel=1e-9) and r[0, 0] == pytest.approx(corr, rel=1e-9)
    said = []
    fit = F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, concatInfo=fit0.concatInfo,
                   prefit=fit0.prefit, fitTypeParams=ftp(prefitOnly=1, quickPrefit=1, verbose=1),
                   tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                   disp=said.append, warn=quiet, dispIndex=1.0, dispN=1.0)
    assert said[-1].startswith("Voxel 1/1 (prefit only): [10 20  3] r2=%0.2f " % fit.r2)
    assert fit.r2 > 0.3


def test_percent_tseries_linear_equals_signalproc():
    from mrpytools.analysis.signalproc import percent_tseries
    rng = np.random.default_rng(5)
    ts = 1000 + 5 * rng.standard_normal(168) + np.linspace(0, 20, 168)
    np.testing.assert_allclose(F.percent_tseries_linear(ts), percent_tseries(
        ts, detrend="Linear", spatial_normalization="Divide by mean", subtract_mean="Yes",
        temporal_normalization="No"), rtol=1e-12, atol=1e-12)
    said = []
    F.percent_tseries_linear(-ts, warn=said.append)
    assert said and "negative value" in said[0]


def test_best_prefit_nan_and_ties():
    M_ = np.array([[np.nan, np.nan], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    maxr, best, r = F.best_prefit(M_, [3.0, -1.0])
    assert best == 2                                # the first of equal values, NaN left out
    maxr, best, r = F.best_prefit(np.full((3, 2), np.nan), [1.0, 2.0])
    assert np.isnan(maxr) and best == 1


# ----------------------------------------------------------------------------------------------
# parameter recovery
# ----------------------------------------------------------------------------------------------
RECOVERY = {
    "gaussian": [2.3, -1.4, 1.3],
    "gaussian-hdr": [2.3, -1.4, 1.3, 1.6, 0.9],
    "gaussian-css": [2.3, -1.4, 1.3, 0.6],
    "gaussian-diffs": [2.3, -1.4, 1.3, 2.5, 1.0, 0.3],
    "gaussian-divs": [2.3, -1.4, 1.3, 2.5, 0.5],
    # pRF_DoG_CSS (what 'gaussian-DoG-CSS' runs): no surround here -- nelder-mead's unbounded
    # simplex recovers a surround too slowly (test_dog_css_surround_and_diff_of_gamma_fit)
    "gaussian-DoG-CSS": [2.3, -1.4, 1.3, 3.0, 1.0, 0.0, 0.7],
    "divNorm": [2.3, -1.4, 1.3, 4.0, 1.0, 0.5, 10.0, 100.0],
}


@pytest.mark.parametrize("rf_type", list(RECOVERY))
def test_recovery_noise_free(rf_type):
    """A time series made from known parameters (the model the port fits) is fitted back by
    nelder-mead to r2 = 1; the centre and width -- and the exponent, the HRF's lag and width --
    are recovered (the gains of the surround models trade off against each other)."""
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    fit0 = first_call(stim, ci, quickPrefit=1, rfType=rf_type)
    truth = RECOVERY[rf_type]
    ts = 1000 + 10 * model_series(fit0, truth, rfType=rf_type)
    info = {}
    fit = voxel_fit(fit0, ts, info, quickPrefit=1, rfType=rf_type)
    assert fit.r2 > 0.9999, (rf_type, fit.r2, fit.params)
    got = np.ravel(fit.params)
    tol = {"gaussian": 2e-3, "gaussian-css": 2e-2, "gaussian-hdr": 2e-2}.get(rf_type, 0.15)
    np.testing.assert_allclose(got[:3], truth[:3], atol=tol, err_msg=rf_type)
    if rf_type in ("gaussian-hdr", "gaussian-css"):
        np.testing.assert_allclose(got[3:], truth[3:], atol=0.05, err_msg=rf_type)
    if rf_type == "gaussian-DoG-CSS":
        assert len(got) == 7 and abs(got[6] - truth[6]) < 0.05, got     # (the exponent)
    assert fit.polarAngle == pytest.approx(np.arctan2(got[1], got[0]))
    assert fit.eccentricity == pytest.approx(np.hypot(got[0], got[1]))
    assert fit.std == got[2] and fit.rfType == rf_type


@pytest.mark.parametrize("algorithm", ["nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"])
def test_recovery_algorithms_with_noise(algorithm):
    stim = bar_stim(n_runs=2)
    ci = concat_info(stim)
    fit0 = first_call(stim, ci)
    truth = [-3.1, 2.2, 1.8]
    clean = model_series(fit0, truth)
    rng = np.random.default_rng(7)
    for noise, tol in ((0.0, 2e-3), (0.15 * clean.std(), 0.25)):
        ts = 3 * clean + noise * rng.standard_normal(clean.size)
        info = {}
        fit = voxel_fit(fit0, ts, info, algorithm=algorithm)
        np.testing.assert_allclose(np.ravel(fit.params), truth, atol=tol, err_msg=(algorithm, noise))
        if noise == 0:
            assert fit.r2 > 0.99999
        assert fit.r.shape == (1, 2)
        assert info["exitflag"] in (1, 2, 3)
        if algorithm == "levenberg-marquardt":
            assert info["output"]["algorithm"] == "trust-region-reflective"


def _lm_jacobians(fit0, ts, at, single, step=None):
    """The 'levenberg-marquardt' residual's Jacobian at ``at``: forward differences with
    lsqnonlin's step (sqrt(eps)*max(|x|,1)) on the model computed with single or double
    stimulus products -- or, with ``step``, central differences in double (the reference)."""
    from mrpytools.analysis.prf import optim as O
    fp = MatStruct()
    for k, v in ftp(algorithm="levenberg-marquardt").items():
        fp[k] = v
    fp.stim = fit0.stim
    fp.concatInfo = fit0.concatInfo.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    for k, v in fit0.paramsInfo.items():
        fp[k] = v
    F.set_fit_params(fp, disp=quiet)
    ctx = F._Ctx(False, quiet, quiet, None)
    ctx.double = not single
    t = F.percent_tseries_linear(ts)
    fun = lambda p: F.get_model_residual(np.ravel(p), t, fp, ctx=ctx)[0]  # noqa: E731
    x = np.asarray(at, dtype=float)
    if step is None:
        n = x.size
        return O._fd_jacobian(fun, x, fun(x), np.full(n, -np.inf), np.full(n, np.inf),
                              np.ones(n), (), x.shape)
    J = np.empty((t.size, x.size))
    for j in range(x.size):
        h = step * max(1.0, abs(x[j]))
        e = np.zeros(x.size)
        e[j] = h
        J[:, j] = (fun(x + e) - fun(x - e)) / (2 * h)
    return J


def test_lm_single_precision_jacobian_is_noise():
    """The finding behind the 'levenberg-marquardt' fix: with a single stimulus (MATLAB's) the
    forward-difference Jacobian of the residual is rounding noise -- every column off by more
    than half its size --; computed in double (the port's default for lsqnonlin) it is the
    derivative to 1e-5. MATLAB_LM_SINGLE (or matlab=True) keeps single: the same fit."""
    stim32 = bar_stim(dtype=np.float32)
    ci = single_concat_info(stim32[0].im.shape[2])
    fit0 = first_call(stim32, ci, algorithm="levenberg-marquardt")
    ts = 1000 + 10 * model_series(fit0, [2.3, -1.4, 1.3])
    at = [2.0, -1.0, 1.6]
    ref = _lm_jacobians(fit0, ts, at, single=False, step=1e-5)
    err = lambda J: np.linalg.norm(J - ref, axis=0) / np.linalg.norm(ref, axis=0)  # noqa: E731
    e_single = err(_lm_jacobians(fit0, ts, at, single=True))
    e_double = err(_lm_jacobians(fit0, ts, at, single=False))
    assert np.all(e_single > 0.5), e_single
    assert np.all(e_double < 1e-5), e_double
    a = voxel_fit(fit0, ts, algorithm="levenberg-marquardt")
    b = F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, concatInfo=fit0.concatInfo,
                 prefit=fit0.prefit, fitTypeParams=ftp(algorithm="levenberg-marquardt"),
                 tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                 disp=quiet, warn=quiet, matlab=True)
    np.testing.assert_allclose(np.ravel(a.params), [2.3, -1.4, 1.3], atol=1e-3)
    assert a.r2 >= b.r2 - 1e-9
    old = F.MATLAB_LM_SINGLE
    try:
        F.MATLAB_LM_SINGLE = True
        assert not F.fit_in_double(ftp(algorithm="levenberg-marquardt"))
        c = voxel_fit(fit0, ts, algorithm="levenberg-marquardt")
    finally:
        F.MATLAB_LM_SINGLE = old
    np.testing.assert_array_equal(c.params, b.params)
    assert c.r2 == b.r2
    assert F.fit_in_double(ftp(algorithm="levenberg-marquardt"))
    assert not F.fit_in_double(ftp(algorithm="levenberg-marquardt"), matlab=True)
    assert not F.fit_in_double(ftp(algorithm="nelder-mead-bnd"))


# ----------------------------------------------------------------------------------------------
# getModelResponse, the hdr model on a concatenation, the figure, the interrogator
# ----------------------------------------------------------------------------------------------
def test_get_model_response_form():
    stim = bar_stim(n_runs=2)
    ci = concat_info(stim)
    fit0 = first_call(stim, ci, quickPrefit=1)
    m = model_series(fit0, [1.0, 2.0, 1.5])
    out = F.pRFFit(None, 1, 10, 20, 3, stim=stim, getModelResponse=1, params=[1.0, 2.0, 1.5],
                   concatInfo=fit0.concatInfo, fitTypeParams=ftp(), paramsInfo=fit0.paramsInfo,
                   tSeries=3 * m + 1, framePeriod=1.5, junkFrames=0.0, disp=quiet)
    # MATLAB's order: [residual fit.modelResponse fit.rfModel] = ..., then fit.p, fit.canonical,
    # fit.tSeries
    assert list(out.keys()) == ["modelResponse", "rfModel", "p", "canonical", "tSeries"]
    np.testing.assert_allclose(out.modelResponse.ravel(), 3 * m + 1, rtol=1e-12)
    assert out.rfModel.shape == stim[0].x.shape
    assert out.canonical.time.shape[0] == 1 and out.p.std == 1.5
    # pRF.m passes rawParams(:,1), a column: the same as the row
    col = F.pRFFit(None, 1, 10, 20, 3, stim=stim, getModelResponse=1,
                   params=np.array([[1.0], [2.0], [1.5]]), concatInfo=fit0.concatInfo,
                   fitTypeParams=ftp(), paramsInfo=fit0.paramsInfo, tSeries=3 * m + 1,
                   framePeriod=1.5, junkFrames=0.0, disp=quiet)
    np.testing.assert_array_equal(col.modelResponse, out.modelResponse)
    assert (col.p.x, col.p.y, col.p.std) == (1.0, 2.0, 1.5)


def test_hdr_model_on_a_concatenation():
    """MATLAB stops (index error in getModelResidual's resample): matlab=True raises; the port
    gives each run of a concatenation its own frames."""
    stim = bar_stim(n_runs=2)
    ci = concat_info(stim)
    fit0 = first_call(stim, ci, quickPrefit=1, rfType="gaussian-hdr")
    assert fit0.prefit.modelResponse.shape[1] == ci.runTransition[-1, 1]
    with pytest.raises(IndexError):
        F.pRFFit(None, 1, None, None, None, stim=stim, concatInfo=ci,
                 fitTypeParams=ftp(quickPrefit=1, rfType="gaussian-hdr"), returnPrefit=True,
                 framePeriod=1.5, junkFrames=0.0, disp=quiet, matlab=True)


def a_view(tmp_path, monkeypatch):
    """A view on a tiny synthetic session (tests/_session_factory.py, in tmp_path): pRFFit
    calls with a view may ask and draw; the calls here pass everything, so its data are not
    read."""
    from _session_factory import make_session
    data = 100 + np.random.default_rng(3).standard_normal((3, 3, 2, 12))
    return make_session(str(tmp_path / "s"), [data], junk=0, monkeypatch=monkeypatch)


def test_disp_model_fit_figure(headless_ui, tmp_path, monkeypatch):
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    fit0 = first_call(stim, ci, quickPrefit=1)
    ts = 100 + model_series(fit0, [2.5, -1.625, 1.0])
    args = dict(stim=stim, concatInfo=fit0.concatInfo, prefit=fit0.prefit,
                fitTypeParams=ftp(quickPrefit=1), tSeries=ts, framePeriod=1.5, junkFrames=0.0,
                paramsInfo=fit0.paramsInfo, dispFit=1, disp=quiet, warn=quiet)
    # without a view (a worker, a compute stage): never drawn
    F.pRFFit(None, 1, 10, 20, 3, **args)
    assert not [c for c in headless_ui.calls if c.name in ("show_figure", "figure_update")]
    v = a_view(tmp_path, monkeypatch)
    drawn = []
    real = F.disp_model_fit
    monkeypatch.setattr(F, "disp_model_fit", lambda *a, **k: drawn.append((a, k)) or real(*a, **k))
    fit = F.pRFFit(v, 1, 10, 20, 3, **args)
    shown = [c for c in headless_ui.calls if c.name in ("show_figure", "figure_update")]
    assert len(shown) == 1                       # headless: only the last evaluation is drawn
    spec = headless_ui.figures[-1].spec
    assert spec.name == "pRFFit_getModelResidual" and (spec.nrows, spec.ncols) == (4, 4)
    p1, p2, p3 = spec.panels
    assert (p1.row, p1.col, p1.rowspan, p1.colspan) == (0, 0, 4, 3)
    assert (p2.row, p2.col, p2.rowspan) == (1, 3, 3)
    # (mlrnum2str gives at least one decimal: MATLAB's getSigFigs starts at 1)
    assert p1.title.startswith("x: ") and "\n(timelag: 1.0 tau: 0.6 exponent: 6.0)" in p1.title
    # the RF right side up with the stimulus' y as labels (2026-12-09): unflipped, ydir 'normal'
    rf = M.gaussian_rf(stim[0].x, stim[0].y, fit.x, fit.y, fit.std)
    np.testing.assert_array_equal(p2.image.data, rf.T)
    assert p2.ydir == "normal"
    assert p2.image.xdata == (-10.0, 10.0) and p2.image.ydata == (-6.5, 6.5)
    assert p1.xlabel == "Time (sec)" and p1.ylabel == "BOLD (% sig change)"
    # matlab (the call's: ctx.matlab; or the keyword) -- MATLAB's imagesc of flipud(rfModel')
    # in axis ij, the rest of the figure the same
    a, k = drawn[-1]
    ctx = k["ctx"]
    assert ctx.matlab is False
    for spec_m in (real(*a, **dict(k, show=False, matlab=True)),
                   real(*a, **dict(k, show=False, ctx=_matlab_ctx(ctx)))):
        q1, q2, q3 = spec_m.panels
        np.testing.assert_array_equal(q2.image.data, np.flipud(rf.T))
        assert q2.ydir == "reverse" and (q2.image.xdata, q2.image.ydata) == \
            (p2.image.xdata, p2.image.ydata)
        assert (q2.hlines, q2.vlines) == (p2.hlines, p2.vlines) and q1.title == p1.title
        np.testing.assert_array_equal(q3.traces[0].y, p3.traces[0].y)


def _matlab_ctx(ctx):
    """A copy of a pRFFit call's context with MATLAB's rules (``matlab=True``)."""
    import copy
    out = copy.copy(ctx)
    out.matlab = True
    return out


def test_disp_model_fit_rf_right_side_up():
    """dispModelFit's RF panel (2026-12-09): an RF in the upper visual field (y 3 degrees) is
    drawn in the upper half of the panel and at the y axis' positive value (its own y: the RF
    unflipped, ydir 'normal'); ``matlab=True`` draws MATLAB's flipud(rfModel') in imagesc's axis
    ij -- in the upper half too, but at the axis' negative value."""
    from test_prf_gui_logic import _where_drawn
    stim = bar_stim()
    fit0 = first_call(stim, single_concat_info(stim[0].im.shape[2]), quickPrefit=1)
    fp = MatStruct()
    for k, v in ftp().items():
        fp[k] = v
    fp.stim = fit0.stim
    fp.concatInfo = fit0.concatInfo.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet)
    P = np.array([2.5, 3.0, 1.0])
    for matlab in (False, True):
        ctx = F._Ctx(matlab, quiet, quiet, None)
        _r, m, rf, _ = F.get_model_residual(P, None, fp, True, ctx=ctx)
        y_peak = float(np.asarray(fp.stimY).ravel()[np.argmax(rf)])
        assert 2.9 < y_peak < 3.4
        p2 = F.disp_model_fit(P, fp, m, m, rf, ctx=ctx, show=False).panels[1]
        top, y = _where_drawn(p2)
        assert top < 0.5 and p2.ydir == ("reverse" if matlab else "normal")
        assert y == pytest.approx(-y_peak if matlab else y_peak, abs=1e-9)


def test_interrogator(headless_ui, monkeypatch, prf_session_dir):
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view, view_set
    open_session(prf_session_dir)
    v = new_view()
    view_set(v, "curGroup", 1)
    stim = saved_stim(scan1_stimfile(prf_session_dir))
    from mrpytools.analysis.prf import stimulus as S_
    monkeypatch.setattr(S_, "get_stim", lambda v_, scan, fp, **k: [s.copy(deep=False) for s in stim])
    F.clear_interrogator_state()
    asked = []

    def ask(v_, **k):
        asked.append(1)
        assert k == {"matlab": False}            # (the dialog's Display stimulus: the port's)
        return ftp(quickPrefit=1)

    monkeypatch.setattr(F, "_ask_fit_type_params", ask)
    computed = []
    real = F.prefit_model_responses
    monkeypatch.setattr(F, "prefit_model_responses",
                        lambda *a, **k: computed.append(1) or real(*a, **k))
    said = []
    fit = F.pRFFit(v, 1, 1, 68, 19, 16, [], disp=said.append)
    assert asked == [1] and computed == [1] and fit.r2 > 0.3
    spec = headless_ui.figures[-1].spec
    assert spec.name == "pRFFit_getModelResidual"
    # the next click: the parameters asked before, the prefit kept (same scan and settings)
    fit2 = F.pRFFit(v, 1, 1, 60, 26, 15, [], disp=said.append)
    assert asked == [1] and computed == [1] and fit2 is not None
    assert any("Using already set parameters" in s for s in said)
    # shift asks again; another rfType computes its own prefit
    monkeypatch.setattr(F, "_ask_fit_type_params", lambda v_, **k: asked.append(2) or
                        ftp(quickPrefit=1, rfType="gaussian-css"))
    F.pRFFit(v, 1, 1, 68, 19, 16, [], shift_down=True, disp=quiet)
    assert asked == [1, 2] and computed == [1, 1]
    # cancelled: nothing
    F.clear_interrogator_state()
    monkeypatch.setattr(F, "_ask_fit_type_params", lambda v_, **k: None)
    assert F.prf_fit_interrogator(v, 1, 1, 68, 19, 16, []) is None
    # matlab=True reaches the dialog (its Display stimulus button: MATLAB's flip in y)
    got = []
    monkeypatch.setattr(F, "_ask_fit_type_params", lambda v_, **k: got.append(k) or None)
    assert F.pRFFit(v, 1, 1, 68, 19, 16, [], matlab=True, disp=quiet) is None
    assert got == [{"matlab": True}]


# ----------------------------------------------------------------------------------------------
# which model: 'gaussian-DoG-CSS' runs pRF_DoG_CSS.m (the user's decision of 2026-12-02)
# ----------------------------------------------------------------------------------------------
DOG = "gaussian-DoG-CSS"
DOG_NAMES = ["x", "y", "rfWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
             "exponent"]
DIVNORM_NAMES = ["x", "y", "centerWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
                 "actConst", "divConst"]


def _first_dog(warns, **kw):
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    args = dict(stim=stim, concatInfo=ci, returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                disp=quiet, warn=warns.append)
    args.update(kw)
    fit_kw = args.pop("fit", {})
    return F.pRFFit(None, 1, None, None, None, fitTypeParams=ftp(quickPrefit=1, rfType=DOG,
                                                                 **fit_kw), **args)


def test_dog_css_dispatch_default_and_matlab():
    """'gaussian-DoG-CSS' fits pRF_DoG_CSS.m by default -- its seven parameters, its constraints
    and initParams, its prefit -- and says so once (models.DOG_CSS_WARNING); matlab=True and
    models.DOG_CSS_MODEL = 'pRF_divNorm' fit MATLAB's divNorm (eight parameters), silently."""
    warns = []
    fit0 = _first_dog(warns)
    assert list(fit0.paramsInfo.paramNames) == DOG_NAMES and fit0.nParams == 7
    np.testing.assert_array_equal(fit0.paramsInfo.initParams, [[0, 0, 4, 4, 1, 0, 1]])
    np.testing.assert_array_equal(fit0.paramsInfo.minParams, [[-10, -6.5, 0, 0, 0, -np.inf, -5]])
    np.testing.assert_array_equal(fit0.paramsInfo.maxParams, [[10, 6.5, np.inf, np.inf, np.inf, 0,
                                                               5]])
    assert warns == [M.DOG_CSS_WARNING % "(pRFFit)"]
    assert "MATLAB's pRFv2 fits the divNorm model" in warns[0]
    warns = []
    fit_m = _first_dog(warns, matlab=True)
    assert list(fit_m.paramsInfo.paramNames) == DIVNORM_NAMES and warns == []
    old = M.DOG_CSS_MODEL
    try:
        M.DOG_CSS_MODEL = "pRF_divNorm"
        warns = []
        fit_d = _first_dog(warns)
        assert list(fit_d.paramsInfo.paramNames) == DIVNORM_NAMES and warns == []
        np.testing.assert_array_equal(fit_d.prefit.modelResponse, fit_m.prefit.modelResponse)
    finally:
        M.DOG_CSS_MODEL = old
    # the prefit of pRF_DoG_CSS (initParams(4:end) = [4 1 0 1]: no surround, exponent 1) is the
    # gaussian's, bit for bit
    g = first_call(bar_stim(), single_concat_info(60), quickPrefit=1)
    np.testing.assert_array_equal(fit0.prefit.modelResponse, g.prefit.modelResponse)
    assert not np.array_equal(fit_m.prefit.modelResponse, g.prefit.modelResponse, equal_nan=True)


def test_dog_css_warning_once_per_run():
    """The warning comes with a run's first call (no parameters given); the voxels' calls (which
    get its paramsInfo), getModelResponse and calls naming their model say nothing."""
    warns = []
    fit0 = _first_dog(warns)
    assert len(warns) == 1
    truth = RECOVERY[DOG]
    ts = 1000 + 10 * model_series(fit0, truth, rfType=DOG)
    for _ in range(3):
        fit = F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, concatInfo=fit0.concatInfo,
                       prefit=fit0.prefit, fitTypeParams=ftp(quickPrefit=1, rfType=DOG),
                       tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                       disp=quiet, warn=warns.append)
        assert np.ravel(fit.params).size == 7
    F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, getModelResponse=1, params=truth,
             concatInfo=fit0.concatInfo, fitTypeParams=ftp(rfType=DOG), tSeries=ts,
             framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=warns.append)
    _first_dog(warns, model="pRF_DoG_CSS")
    assert len(warns) == 1


def test_model_keyword_and_parameters_given():
    """``model`` names the model (one the rfType can run); parameters given name theirs: a voxel
    call given divNorm's paramsInfo under 'gaussian-DoG-CSS' -- an analysis MATLAB made -- fits
    divNorm; getModelResponse without paramsInfo goes by the count of the params (an old
    analysis without d.paramsInfo); a model that disagrees with the parameters is refused."""
    warns = []
    fit_dn = _first_dog(warns, model="pRF_divNorm")
    assert list(fit_dn.paramsInfo.paramNames) == DIVNORM_NAMES and warns == []
    with pytest.raises(ValueError, match="cannot run the model pRF_css"):
        _first_dog(warns, model="pRF_css")
    with pytest.raises(ValueError, match="cannot run the model pRF_divNorm"):
        F.pRFFit(None, 1, None, None, None, stim=bar_stim(), concatInfo=single_concat_info(60),
                 returnPrefit=True, fitTypeParams=ftp(quickPrefit=1), framePeriod=1.5,
                 junkFrames=0.0, disp=quiet, model="pRF_divNorm")
    with pytest.raises(ValueError, match="are pRF_divNorm's"):
        _first_dog(warns, model="pRF_DoG_CSS", paramsInfo=fit_dn.paramsInfo)
    # divNorm's paramsInfo under the port's default: divNorm fitted, no warning
    truth = RECOVERY["divNorm"]
    ts = 1000 + 10 * model_series(fit_dn, truth, rfType="divNorm")
    fit = F.pRFFit(None, 1, 10, 20, 3, stim=fit_dn.stim, concatInfo=fit_dn.concatInfo,
                   prefit=fit_dn.prefit, fitTypeParams=ftp(quickPrefit=1, rfType=DOG),
                   tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit_dn.paramsInfo,
                   disp=quiet, warn=warns.append)
    assert np.ravel(fit.params).size == 8 and "divConst" in fit and warns == []
    assert fit.r2 > 0.999
    # getModelResponse: 8 parameters are divNorm's, 7 pRF_DoG_CSS's
    for params, field in ((truth, "divConst"), (RECOVERY[DOG], "std2")):
        out = F.pRFFit(None, 1, 10, 20, 3, stim=fit_dn.stim, getModelResponse=1, params=params,
                       concatInfo=fit_dn.concatInfo, fitTypeParams=ftp(rfType=DOG), tSeries=ts,
                       framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=warns.append)
        assert field in out.p
    # set_fit_params / get_fit_params take the model too
    fp = MatStruct(**ftp(rfType=DOG))
    fp.stim = bar_stim()
    fp.optimDisplay = "off"
    F.set_fit_params(fp, disp=quiet, model="pRF_divNorm")
    assert list(fp.paramNames) == DIVNORM_NAMES
    assert "divConst" in F.get_fit_params(truth, fp)                  # (its paramNames tell)
    assert "std2" in F.get_fit_params(RECOVERY[DOG], fp, model="pRF_DoG_CSS")


def test_dog_css_constraint_dialog(headless_ui, monkeypatch):
    """The constraint dialog (defaultConstraints off) shows pRF_DoG_CSS.m's own limits (its
    file sets paramMin / paramMax: [-inf -inf 0 0 -inf -inf -inf] .. inf) and its constraints;
    with matlab=True the model is divNorm, which sets none: MATLAB stops."""
    base = dict(stim=bar_stim(), algorithm="nelder-mead-bnd", optimDisplay="off", verbose=0,
                defaultConstraints=0, rfType=DOG, timelag=1.0, tau=0.6, exponent=6.0,
                diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2, exponent2=6.0)
    seen = {}

    def dialog(title, info, defaults=None, **k):
        seen["title"], seen["info"] = title, info
        return {row[0]: row[1] for row in info}

    monkeypatch.setattr(headless_ui, "params_dialog", dialog)
    said = []
    fp = MatStruct(**base)
    F.set_fit_params(fp, disp=said.append)
    rows = {row[0]: row for row in seen["info"]}
    assert seen["title"] == "Set parameter constraints" and len(rows) == 14
    assert rows["minrfWidth"][4] == "minmax=[0.000000 Inf]"
    assert rows["minsurroundAmplitude"][1] == -np.inf
    assert rows["minsurroundAmplitude"][4] == "minmax=[-Inf Inf]"
    assert rows["maxsurroundAmplitude"][1] == 0.0 and rows["maxexponent"][1] == 5.0
    assert rows["minexponent"][2] == ("Minimum for parameter exponent (Exponent static "
                                      "nonlinearity)")
    assert said[-1] == ("(pRFFit) Parameter exponent [min:-5.000000 max:5.000000] (7:Exponent "
                        "static nonlinearity)")
    # MATLAB's model (matlab=True) is divNorm, whose file sets no limits: MATLAB stops; the
    # port's divNorm (DOG_CSS_MODEL) shows none
    with pytest.raises(KeyError):
        F.set_fit_params(MatStruct(**base), matlab=True, disp=quiet)
    old = M.DOG_CSS_MODEL
    try:
        M.DOG_CSS_MODEL = "pRF_divNorm"
        F.set_fit_params(MatStruct(**base), disp=quiet)
    finally:
        M.DOG_CSS_MODEL = old
    rows = {row[0]: row for row in seen["info"]}
    assert len(rows) == 16 and rows["mindivConst"][4] == "minmax=[-Inf Inf]"


def test_interrogator_dog_css_warning_and_prefit(headless_ui, tmp_path, monkeypatch):
    """The pRFFit interrogator with 'gaussian-DoG-CSS': the warning once per parameters asked (the
    next click keeps them and says nothing; shift asks again: said again); its prefit is kept
    per model (a click naming divNorm -- pRFPlot's for a MATLAB-made analysis -- computes its
    own)."""
    from _session_factory import make_session
    from mrpytools.analysis.prf import stimulus as S_
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit0 = first_call(stim, single_concat_info(n), quickPrefit=1)
    data = np.zeros((2, 2, 1, n))
    data[0, 0, 0] = 1000 + 10 * model_series(fit0, [2.3, -1.4, 1.3])
    data[1, 0, 0] = 1000 + 10 * model_series(fit0, [-3.0, 2.0, 2.0])
    data[:, 1, 0] = data[:, 0, 0] + 1.0
    v = make_session(str(tmp_path / "s"), [data], junk=0, monkeypatch=monkeypatch)
    monkeypatch.setattr(S_, "get_stim",
                        lambda v_, scan, fp, **k: [s.copy(deep=False) for s in stim])
    F.clear_interrogator_state()
    monkeypatch.setattr(F, "_ask_fit_type_params", lambda v_, **k: ftp(quickPrefit=1, rfType=DOG))
    computed = []
    real = F.prefit_model_responses
    monkeypatch.setattr(F, "prefit_model_responses",
                        lambda *a, **k: computed.append(1) or real(*a, **k))
    warns = []
    fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], disp=quiet, warn=warns.append)
    assert np.ravel(fit.params).size == 7 and len(warns) == 1 and computed == [1]
    F.pRFFit(v, 1, 1, 2, 1, 1, [], disp=quiet, warn=warns.append)
    assert len(warns) == 1 and computed == [1]
    # shift: asked again -- said again (the prefit of the same settings is kept)
    F.pRFFit(v, 1, 1, 1, 1, 1, [], shift_down=True, disp=quiet, warn=warns.append)
    assert len(warns) == 2 and computed == [1]
    fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=ftp(quickPrefit=1, rfType=DOG),
                   model="pRF_divNorm", disp=quiet, warn=warns.append)
    assert np.ravel(fit.params).size == 8 and len(warns) == 2 and computed == [1, 1]
    keys = {F._interrogator_prefit_key(None, 1, MatStruct(**ftp(rfType=DOG), initParams=
                                                          np.zeros((1, 7))), m)
            for m in ("pRF_DoG_CSS", "pRF_divNorm")}
    assert len(keys) == 2


def test_interrogator_prefit_reuse_keeps_the_model(headless_ui, tmp_path, monkeypatch):
    """MATLAB_INTERROGATOR_PREFIT (MATLAB's reuse whenever quickPrefit matches) never reuses
    another model's prefit: a divNorm click after a pRF_DoG_CSS one -- of the same rfType --
    computes its own (MATLAB has one model per rfType); the same model's is reused across scans
    as MATLAB does. The key holds pRF_DoG_CSS's power too."""
    from _session_factory import make_session
    from mrpytools.analysis.prf import stimulus as S_
    stim = bar_stim()
    n = stim[0].im.shape[2]
    fit0 = first_call(stim, single_concat_info(n), quickPrefit=1)
    data = np.zeros((2, 1, 1, n))
    data[0, 0, 0] = 1000 + 10 * model_series(fit0, [2.3, -1.4, 1.3])
    data[1, 0, 0] = 1000 + 10 * model_series(fit0, [-3.0, 2.0, 2.0])
    v = make_session(str(tmp_path / "s"), [data, data], junk=0, monkeypatch=monkeypatch)
    monkeypatch.setattr(S_, "get_stim",
                        lambda v_, scan, fp, **k: [s.copy(deep=False) for s in stim])
    F.clear_interrogator_state()
    computed = []
    real = F.prefit_model_responses
    monkeypatch.setattr(F, "prefit_model_responses",
                        lambda *a, **k: computed.append(1) or real(*a, **k))
    monkeypatch.setattr(F, "MATLAB_INTERROGATOR_PREFIT", True)
    params = ftp(quickPrefit=1, rfType=DOG)
    F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=params, disp=quiet, warn=quiet)
    assert computed == [1]
    F.pRFFit(v, 1, 2, 1, 1, 1, [], fitTypeParams=params, disp=quiet, warn=quiet)
    assert computed == [1]                          # (another scan: MATLAB's reuse)
    fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=params, model="pRF_divNorm",
                   disp=quiet, warn=quiet)
    assert np.ravel(fit.params).size == 8 and computed == [1, 1]
    k = F._interrogator_prefit_key(None, 1, MatStruct(**params, initParams=np.zeros((1, 7))),
                                   "pRF_DoG_CSS", False)
    k2 = F._interrogator_prefit_key(None, 1, MatStruct(**params, initParams=np.zeros((1, 7))),
                                    "pRF_DoG_CSS", True)
    assert F._key_model(k) != F._key_model(k2)


# ----------------------------------------------------------------------------------------------
# pRF_DoG_CSS's power (the user's decision of 2026-12-02): sign-preserving by default, so that
# a negative drive -- a surround that outweighs the centre, a difference-of-gammas HRF's
# undershoot -- can be fitted; models.DOG_CSS_LITERAL_POWER / literal_power the file's formula
# ----------------------------------------------------------------------------------------------
DOG_SURROUND = [2.3, -1.4, 1.3, 3.0, 1.0, -0.05, 0.7]


def _dog_fit(diff_of_gamma, truth, algorithm, literal_power=None):
    """A pRF_DoG_CSS time series made from ``truth`` with the default (sign-preserving) power,
    fitted with ``algorithm`` -- and pRF_DoG_CSS's power ``literal_power`` (None: the module
    switch). Returns (first call, model, fit, optim_info)."""
    stim = bar_stim()
    ci = single_concat_info(stim[0].im.shape[2])
    fit0 = first_call(stim, ci, quickPrefit=1, rfType=DOG, diffOfGamma=diff_of_gamma,
                      algorithm=algorithm)
    model = model_series(fit0, truth, literal_power=False, rfType=DOG,
                         diffOfGamma=diff_of_gamma)
    ts = 1000 + 10 * model
    info = {}
    fit = F.pRFFit(None, 1, 10, 20, 3, stim=fit0.stim, concatInfo=fit0.concatInfo,
                   prefit=fit0.prefit, fitTypeParams=ftp(quickPrefit=1, rfType=DOG,
                                                         diffOfGamma=diff_of_gamma,
                                                         algorithm=algorithm),
                   tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                   disp=quiet, warn=quiet, optim_info=info, literal_power=literal_power)
    return fit0, model, fit, info


def _assert_dog_recovered(fit, truth, tol):
    got = np.ravel(fit.params)
    assert fit.r2 > 1 - 1e-8, (fit.r2, got)
    # x, y, centre and surround widths, exponent; the amplitudes only by their ratio (the
    # time series' scale is fitted: (B1*drive)^exp scales by B1^exp)
    np.testing.assert_allclose(got[[0, 1, 2, 3, 6]], np.asarray(truth)[[0, 1, 2, 3, 6]],
                               atol=tol, err_msg=str(got))
    assert abs(got[5] / got[4] - truth[5] / truth[4]) < tol, got


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_dog_css_surround_and_diff_of_gamma_fit():
    """The sign-preserving power fits what the file's could not (the reviewer's measurement of
    2026-12-02): 'levenberg-marquardt' recovers a true model with a negative surround
    (surroundAmplitude -0.05, exponent 0.7) -- with MATLAB's power that drive is negative, hence
    complex, in many frames, the model NaN --, also with a difference-of-gammas HRF, whose
    undershoot makes even a surround-free drive negative (diffOfGamma: every fit used to fail);
    nelder-mead fits a diffOfGamma model too."""
    for dog in (0, 1):
        _fit0, model, fit, info = _dog_fit(dog, DOG_SURROUND, "levenberg-marquardt")
        assert np.all(np.isfinite(model))
        _assert_dog_recovered(fit, DOG_SURROUND, 1e-3)
        assert info["exitflag"] in (1, 2, 3)
    truth = RECOVERY[DOG]
    _fit0, model, fit, _info = _dog_fit(1, truth, "nelder-mead")
    assert np.all(np.isfinite(model))
    assert fit.r2 > 0.9999, (fit.r2, fit.params)
    got = np.ravel(fit.params)
    np.testing.assert_allclose(got[[0, 1, 2, 6]], np.asarray(truth)[[0, 1, 2, 6]], atol=2e-2)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_dog_css_literal_power_gives_the_old_nan():
    """models.DOG_CSS_LITERAL_POWER (or pRFFit's literal_power): the file's power, NaN where
    MATLAB's is complex -- the old behaviour: a diffOfGamma model is NaN at every frame (its
    mean removed after the NaN frames) and its fits fail ('levenberg-marquardt' ends where it
    started, the prefit's point); a negative surround cannot be fitted ('levenberg-marquardt'
    ends with surroundAmplitude at its bound 0, worse than the default's fit). An explicit
    literal_power=False wins over the switch (the driver's workers get the job's choice)."""
    old = M.DOG_CSS_LITERAL_POWER
    try:
        for how in ("switch", "keyword"):
            M.DOG_CSS_LITERAL_POWER = how == "switch"
            literal = None if how == "switch" else True
            fit0 = first_call(bar_stim(), single_concat_info(60), quickPrefit=1, rfType=DOG,
                              diffOfGamma=1)
            m = model_series(fit0, RECOVERY[DOG], literal_power=literal, rfType=DOG,
                             diffOfGamma=1)
            assert np.all(np.isnan(m)), how
            for algorithm in ("nelder-mead", "levenberg-marquardt"):
                fit0, m_ts, fit, info = _dog_fit(1, RECOVERY[DOG], algorithm, literal)
                assert not fit.r2 > 0.999, (how, algorithm, fit.r2)
                if algorithm == "levenberg-marquardt":
                    # (every trial point's model NaN: its residual is the time series itself,
                    # never better -- the fit ends at its start, the prefit's point)
                    pre = fit0.prefit
                    _r, best, _ = F.best_prefit(pre.modelResponse,
                                                F.percent_tseries_linear(1000 + 10 * m_ts))
                    start = [float(np.ravel(pre.x)[best - 1]), float(np.ravel(pre.y)[best - 1]),
                             float(np.ravel(pre.rfHalfWidth)[best - 1]), 4, 1, 0, 1]
                    np.testing.assert_array_equal(np.ravel(fit.params), start)
            _fit0, _m, fit, _info = _dog_fit(0, DOG_SURROUND, "levenberg-marquardt", literal)
            assert abs(np.ravel(fit.params)[5]) < 1e-9 and fit.r2 < 0.999, (how, fit.r2,
                                                                          fit.params)
        M.DOG_CSS_LITERAL_POWER = True
        _fit0, _m, fit, _info = _dog_fit(0, DOG_SURROUND, "levenberg-marquardt", False)
    finally:
        M.DOG_CSS_LITERAL_POWER = old
    _assert_dog_recovered(fit, DOG_SURROUND, 1e-3)


# ----------------------------------------------------------------------------------------------
# the user's retinotopy session (read only): worker calls equal view calls
# ----------------------------------------------------------------------------------------------
def saved_stim(path):
    """pRFGetStimImageFromStimfile's stim for the stimfile ``path``, which holds pRFStimImage,
    flips off: the saved image, each frame fliplr'ed (MATLAB's default y flip) -- with the saved
    x / y, MATLAB's grid (the reader's with pixel_centres=False; by default it moves them to the
    pixel centres, stimulus.to_pixel_centres)."""
    m = loadmat(path)
    st = m["pRFStimImage"].copy(deep=False)
    st["im"] = np.asfortranarray(st.im[:, ::-1, :])
    return st


def scan1_stimfile(session):
    """The stimfile Raw scan 1 (the first wedge run) is linked to in the session's
    mrSession.mat: its path."""
    from _example_data import linked_stimfile
    return linked_stimfile(session, 1, "Raw")


def test_worker_calls_equal_view_calls(prf_session_dir):
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view, view_set
    from mrpytools.io.tseries import load_tseries
    open_session(prf_session_dir)
    v = new_view()
    view_set(v, "curGroup", 1)
    stim = [saved_stim(scan1_stimfile(prf_session_dir))]
    params = ftp(quickPrefit=1, algorithm="nelder-mead-bnd")
    # pRF.m's first call with the view; then the same with everything passed (v None)
    a0 = F.pRFFit(v, 1, None, None, None, stim=stim, fitTypeParams=params, returnPrefit=True,
                  disp=quiet)
    assert a0.concatInfo.isConcat is False and a0.concatInfo.runTransition.tolist() == [[1, 168]]
    b0 = F.pRFFit(None, 1, None, None, None, stim=stim, fitTypeParams=params, returnPrefit=True,
                  concatInfo=single_concat_info(168), framePeriod=1.5, junkFrames=0.0, disp=quiet)
    np.testing.assert_array_equal(a0.prefit.modelResponse, b0.prefit.modelResponse)
    raw = np.ravel(load_tseries(v, 1, 16, None, 68, 19))
    a = F.pRFFit(v, 1, 68, 19, 16, stim=stim, fitTypeParams=params, disp=quiet,
                 concatInfo=a0.concatInfo, prefit=a0.prefit, paramsInfo=a0.paramsInfo)
    b = F.pRFFit(None, 1, 68, 19, 16, stim=stim, concatInfo=a0.concatInfo, prefit=a0.prefit,
                 fitTypeParams=params, tSeries=raw, framePeriod=1.5, junkFrames=0.0,
                 paramsInfo=a0.paramsInfo, disp=quiet)
    np.testing.assert_array_equal(a.params, b.params)
    assert a.r2 == b.r2 and np.array_equal(a.r, b.r)
    # in a spawned worker process: the same numbers
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        c = pool.apply(_worker_fit, (stim, a0.concatInfo, a0.prefit, params, raw, a0.paramsInfo))
    np.testing.assert_array_equal(c[0], b.params)
    assert c[1] == b.r2 and c[2] == []


def _worker_fit(stim, ci, prefit, params, raw, info):
    import sys
    from mrpytools.analysis.prf.fit import pRFFit
    fit = pRFFit(None, 1, 68, 19, 16, stim=stim, concatInfo=ci, prefit=prefit,
                 fitTypeParams=params, tSeries=raw, framePeriod=1.5, junkFrames=0.0,
                 paramsInfo=info, disp=lambda s: None, warn=lambda s: None)
    # nothing of mlr or the view model was even imported in the worker
    touched = sorted(m for m in sys.modules if m.startswith("mrpytools.core")
                     and m != "mrpytools.core.memo")
    return fit.params, fit.r2, touched


def test_session_stim_matches_get_stim(prf_session_dir):
    """S's get_stim (analysis/prf/stimulus.py) gives the saved image as this test's loader does."""
    stimulus = pytest.importorskip("mrpytools.analysis.prf.stimulus")
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view, view_set
    open_session(prf_session_dir)
    v = new_view()
    view_set(v, "curGroup", 1)
    stimulus.clear_stim_cache()
    got = stimulus.get_stim(v, 1, MatStruct(**ftp()))
    want = saved_stim(scan1_stimfile(prf_session_dir))
    assert len(got) == 1
    np.testing.assert_array_equal(got[0]["im"], want.im)
    np.testing.assert_array_equal(np.ravel(got[0]["t"]), np.ravel(want.t))
    # (x / y at the drawn pixels' centres by default: across the drawing screen's degrees)
    myscreen = loadmat(scan1_stimfile(prf_session_dir), variable_names=["myscreen"])["myscreen"]
    centres = stimulus.to_pixel_centres(want, stimulus.device_size(myscreen, 192, 108))
    np.testing.assert_array_equal(got[0]["x"], centres.x)
    np.testing.assert_array_equal(got[0]["y"], centres.y)


def test_parula_falls_back_only_when_prfplot_cannot_be_imported(monkeypatch):
    """dispModelFit's RF panel colours (fit._parula): plot/prfplot.py's parula; 'gray' only where
    that module cannot be imported -- any other error making the colormap is raised, not hidden
    behind other colours (until 2026-12-15 every exception gave 'gray')."""
    import sys
    from mrpytools.plot import prfplot
    monkeypatch.setattr(F, "_PARULA", [])
    np.testing.assert_array_equal(F._parula(), prfplot.parula(256))
    monkeypatch.setattr(F, "_PARULA", [])

    def broken(_m):
        raise ValueError("a broken colormap")
    monkeypatch.setattr(prfplot, "parula", broken)
    with pytest.raises(ValueError, match="a broken colormap"):
        F._parula()
    monkeypatch.setitem(sys.modules, "mrpytools.plot.prfplot", None)     # (import fails)
    assert F._parula() == "gray" and F._PARULA == []
