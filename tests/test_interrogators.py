"""Tests for the interrogators (corAnalPlot, timecoursePlot), their signal processing and the
time-series/ROI loaders. Everything runs on a small synthetic session."""

import os

import numpy as np
import pytest

from mrpytools.analysis.signalproc import compute_coranal, percent_tseries, remove_baseline
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.roi_coords import get_roi_coordinates
from mrpytools.core.validate import isanalysis, isoverlay, isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, savemat
from mrpytools.io.tseries import load_roi_tseries, load_tseries
from mrpytools.plot.interrogators import (cor_anal_plot, find_interrogator, roi_hits,
                                          run_interrogator, time_course_plot)

NCYC, NFR, JUNK = 4, 16, 2
DIMS = (4, 5, 3)


def _cell(*items):
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


def _signal(amp, ph_cos):
    t = np.arange(NFR)
    return amp * np.cos(2 * np.pi * NCYC / NFR * t - ph_cos)


def _tseries_data():
    rng = np.random.default_rng(3)
    d = 100 + rng.standard_normal(DIMS + (NFR + JUNK,)) * 0.2
    d[1, 2, 1, JUNK:] += _signal(2.0, 0.7)           # voxel (2,3,2) 1-based
    d[2, 2, 1, JUNK:] += _signal(1.0, 0.2)           # voxel (3,3,2)
    return d.astype(np.float32)


@pytest.fixture
def sess(tmp_path, monkeypatch):
    root = str(tmp_path / "s")
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    pd = np.ones((8, 1)); pd[1:4, 0] = (2.0, 2.0, 3.0); pd[4, 0] = 1.5
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(), sform_code=1.0)
    data = _tseries_data()
    nifti.write_nifti(os.path.join(ts, "run01.nii"), data, h, "float32")
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    gp.update(description=["wedge"], junkFrames=[JUNK], nFrames=[NFR])
    mr_init(sp, gp, home_dir=root)
    open_session(root)
    v = new_view()
    ph = np.zeros(DIMS)
    ovs = MatStructArray([isoverlay(MatStruct(groupName="Raw", name=n, params=MatStruct(),
                                              range=np.array([[0.0, 1.0]]), data=_cell(ph),
                                              clip=np.array([[0.0, 1.0]]), alphaOverlay=None))[1]
                          for n in ("co", "amp", "ph")])
    params = MatStruct(ncycles=np.array([[float(NCYC)]]), detrend=_cell("Linear"),
                       spatialnorm=_cell("Divide by mean"), trigonometricFunction=_cell("Cosine"),
                       scanParams=_cell(MatStruct()))
    an = isanalysis(MatStruct(name="corAnal", groupName="Raw", type="corAnal", overlays=ovs,
                              curOverlay=3.0, params=params))[1]
    v.s.analyses = [an]
    v.s.curAnalysis = 1.0
    v.s.loadedAnalyses = [[an]]
    yield v, data
    mlr.reset()


# ---------------------------------------------------------------------------- signal processing
def test_remove_baseline_removes_constant_and_slow_ramp():
    n = 64
    ts = 50 + 0.5 * np.arange(n)
    out = remove_baseline(ts[:, None], 16)
    assert out.shape == (n, 1)
    # the middle (away from the padded ends) is flat after removing a linear baseline
    assert np.abs(out[24:40]).max() < 1e-9
    # vector in -> vector out
    assert remove_baseline(ts, 16).shape == (n,)


def test_remove_baseline_matches_direct_formula():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((40, 3))
    period = 8
    pad = np.vstack([np.tile(ts[:period].mean(0), (period, 1)), ts, np.tile(ts[-period:].mean(0), (period, 1))])
    k = np.ones(period) / period
    for _ in range(2):
        pad = np.stack([np.convolve(pad[:, j], k) for j in range(3)], axis=1)
    add = 2 * (period - 1)
    base = pad[add // 2: len(ts) + 2 * period + add // 2][period:period + 40]
    np.testing.assert_allclose(remove_baseline(ts, period), ts - base)


def test_percent_tseries_modes():
    rng = np.random.default_rng(1)
    ts = 100 + rng.standard_normal((20, 2))
    p = percent_tseries(ts, detrend="None")
    np.testing.assert_allclose(p, 100 * (ts / ts.mean(0) - (ts / ts.mean(0)).mean(0)))
    p = percent_tseries(ts, detrend="None", spatial_normalization="None", subtract_mean="No")
    np.testing.assert_array_equal(p, ts)
    p = percent_tseries(ts, detrend="Linear", spatial_normalization="None", subtract_mean="No")
    t = np.arange(1, 21)
    for j in range(2):                                     # residuals are orthogonal to 1 and t
        assert abs(p[:, j].sum()) < 1e-9 and abs((p[:, j] * t).sum()) < 1e-8
    p = percent_tseries(ts, detrend="Quadratic", spatial_normalization="None", subtract_mean="No")
    assert abs((p[:, 0] * t * t).sum()) < 1e-6
    with pytest.raises(ValueError):
        percent_tseries(ts, detrend="Bogus")


def test_compute_coranal_recovers_amplitude_and_phase():
    base = 100 + _signal(2.0, 0.7)
    co, amp, ph, pt = compute_coranal(base, NCYC, "None", "Divide by mean", "Cosine")
    assert amp == pytest.approx(2.0 / 100 * 100, rel=1e-9)        # percent units
    assert ph == pytest.approx(0.7)
    assert co == pytest.approx(1.0, abs=1e-6) and isinstance(co, np.float32)
    co, amp, ph, _ = compute_coranal(base, NCYC, "None", "Divide by mean", "Sine")
    assert ph == pytest.approx((-(np.pi / 2) - (-0.7)) % (2 * np.pi))
    # constant series: all-zero spectrum -> co stays 0 (no divide by zero)
    co, amp, ph, _ = compute_coranal(np.full(NFR, 5.0), NCYC, "None", "None", "Cosine")
    assert co == 0 and amp == 0
    # matrix input is processed column by column
    m = np.stack([base, 100 + _signal(1.0, 0.2)], axis=1)
    co2, amp2, ph2, pt2 = compute_coranal(m, NCYC, "None", "Divide by mean", "Cosine")
    assert amp2.shape == (2,) and amp2[1] == pytest.approx(1.0) and ph2[1] == pytest.approx(0.2)


# ---------------------------------------------------------------------------- loaders
def test_load_tseries_voxel_and_block(sess):
    v, data = sess
    one = load_tseries(v, 1, 2, None, 2, 3)
    np.testing.assert_allclose(np.ravel(one), data[1, 2, 1, :], rtol=1e-6)
    blk = load_tseries(v, 1, [1, 2], None, [1, 2], [1, 3])
    assert blk.shape == (2, 3, 2, NFR + JUNK)
    assert load_tseries(v).shape == DIMS + (NFR + JUNK,)
    with pytest.raises(ValueError):
        load_tseries(v, 1, 9, None, 1, 1)
    with pytest.raises(ValueError):
        load_tseries(v, 1, 1, 99)


def test_roi_coordinates_and_tseries(sess):
    v, data = sess
    roi = isroi(MatStruct(name="r", voxelSize=np.array([[2.0, 2.0, 3.0]]), xform=np.diag([2.0, 2.0, 3.0, 1.0]),
                          coords=np.array([[2.0, 3.0, 3.0, 9.0], [3.0, 3.0, 3.0, 9.0],
                                           [2.0, 2.0, 2.0, 9.0], [1.0, 1.0, 1.0, 1.0]]),
                          color="red", sformCode=0.0))[1]
    v.s.ROIs = MatStructArray([roi])
    v.s.curROI = 1.0
    coords, s2r = get_roi_coordinates(v, 1, 1)
    # voxel 4 is outside the 4x5x3 scan (x=9) and is dropped; sorted unique rows
    np.testing.assert_array_equal(coords, [[2, 3], [3, 3], [2, 2]])
    r = load_roi_tseries(v, 1, 1)
    assert r.n == 2 and r.tSeries.shape == (2, NFR + JUNK)
    np.testing.assert_allclose(r.tSeries[0], data[1, 2, 1, :], rtol=1e-6)
    np.testing.assert_allclose(r.tSeries[1], data[2, 2, 1, :], rtol=1e-6)
    assert r.framePeriod == pytest.approx(1.5) and r.nFrames == NFR
    assert "tSeries" not in load_roi_tseries(v, 1, 1, load_type="none")   # MATLAB sets no field


# ---------------------------------------------------------------------------- interrogators
def test_cor_anal_plot_voxel(sess):
    v, data = sess
    fig = cor_anal_plot(v, 3, 1, 2, 3, 2, [])
    assert fig.name == "corAnalPlot" and (fig.nrows, fig.ncols) == (2, 3) and len(fig.panels) == 3
    p1, p2, p3 = fig.panels
    ts = data[1, 2, 1, JUNK:JUNK + NFR].astype(float)
    co, amp, ph, pt = compute_coranal(ts, NCYC, "Linear", "Divide by mean", "Cosine")
    assert p1.title.startswith("Times series from voxel [2 3 2]  co=%f amp=%f ph(Cosine)=%f (%i deg)\n" % (
        co, amp, ph, round(180 * ph / np.pi)))
    assert p1.title.endswith("wedge") and p1.colspan == 3 and p1.xgrid
    np.testing.assert_allclose(p1.traces[0].y, pt)
    time = p1.traces[0].x
    assert time[0] == pytest.approx(0.75) and time[-1] == pytest.approx((NFR - .5) * 1.5)
    np.testing.assert_allclose(p1.traces[1].y, amp * np.cos(2 * np.pi * NCYC / NFR * np.arange(NFR) - ph))
    assert p1.xticks == [0, 6, 12, 18, 24] and p1.xlim == (0.0, 24.0)
    assert p1.ylabel.startswith("fMRI response (% change")
    assert p1.traces[0].err is None
    # single cycle + spectrum
    n = NFR // NCYC
    cyc = pt.reshape(NCYC, n)
    np.testing.assert_allclose(p2.traces[0].y, cyc.mean(0))
    np.testing.assert_allclose(p2.traces[0].err, cyc.std(0, ddof=1) / np.sqrt(NCYC))
    np.testing.assert_allclose(p2.traces[1].y, p1.traces[1].y[:n])
    absft = np.abs(np.fft.fft(pt))[:NFR // 2]
    np.testing.assert_allclose(p3.traces[0].y, absft)
    assert p3.traces[1].x[0] == NCYC and p3.traces[1].y[0] == pytest.approx(absft[NCYC])
    noise = np.arange(int(round(2 * len(absft) / 3)), len(absft) + 1)
    np.testing.assert_array_equal(p3.traces[2].x, noise - 1)
    snr = absft[NCYC] / absft[noise - 1].mean()
    assert p3.title == "Stimulus (red): %f Noise (Mean of green): %f CNR: %f" % (absft[NCYC], absft[noise - 1].mean(), snr)


def test_cor_anal_plot_roi_and_shift(sess):
    v, data = sess
    roi = isroi(MatStruct(name="r", voxelSize=np.array([[2.0, 2.0, 3.0]]), xform=np.diag([2.0, 2.0, 3.0, 1.0]),
                          coords=np.array([[2.0, 3.0], [3.0, 3.0], [2.0, 2.0], [1.0, 1.0]]),
                          color="red", sformCode=0.0))[1]
    v.s.ROIs = MatStructArray([roi])
    v.s.curROI = 1.0
    fig = cor_anal_plot(v, 3, 1, 2, 3, 2, [roi])
    p1 = fig.panels[0]
    assert p1.title.startswith("Times series from roi r (n=2) ")
    blk = np.stack([data[1, 2, 1], data[2, 2, 1]]).astype(float)         # (2, T)
    m = blk.mean(0)
    # the standard error across voxels of each voxel's own percent series (corAnalPlot.m uses
    # the raw intensities scaled by the ROI's grand mean instead -- fixed on purpose)
    _, _, _, pt_vox = compute_coranal(blk[:, JUNK:JUNK + NFR].T, NCYC, "Linear", "Divide by mean",
                                      "Cosine")
    ste = np.std(pt_vox, axis=1) / np.sqrt(2)
    np.testing.assert_allclose(p1.traces[0].err, ste)
    _, _, _, pt = compute_coranal(m[JUNK:JUNK + NFR], NCYC, "Linear", "Divide by mean", "Cosine")
    np.testing.assert_allclose(p1.traces[0].y, pt)
    # a voxel twice as bright with the same percent response adds nothing to the error bars,
    # whereas MATLAB's raw-intensity spread would make them as large as the baseline gap
    import mrpytools.plot.interrogators as itg
    two = np.stack([blk[0], 2 * blk[0]])
    real_load = itg.load_roi_tseries
    try:
        itg.load_roi_tseries = lambda *a, **k: MatStruct(name="r", n=2.0, tSeries=two)
        err = cor_anal_plot(v, 3, 1, 2, 3, 2, [roi]).panels[0].traces[0].err
    finally:
        itg.load_roi_tseries = real_load
    np.testing.assert_allclose(err, 0.0, atol=1e-9)
    assert np.median(np.std(100 * two / two.mean(0).mean(), axis=0) / np.sqrt(2)) > 10
    # shift held: ROI ignored, single voxel plotted
    fig = cor_anal_plot(v, 3, 1, 2, 3, 2, [roi], shift_down=True)
    assert fig.panels[0].title.startswith("Times series from voxel [2 3 2]")


def test_cor_anal_plot_returns_none_cases(sess):
    v, _ = sess
    an = v.s.analyses[0]
    an.params.ncycles = np.array([[0.0]])
    assert cor_anal_plot(v, 3, 1, 2, 3, 2, []) is None            # zero cycles: warning
    an.params.ncycles = np.array([[5.0]])                         # 16 frames / 5 cycles
    assert cor_anal_plot(v, 3, 1, 2, 3, 2, []) is None
    v.s.analyses[0].overlays = None
    with pytest.raises(RuntimeError, match="corAnal must be loaded"):
        cor_anal_plot(v, 3, 1, 2, 3, 2, [])


def test_time_course_plot(sess):
    v, data = sess
    fig = time_course_plot(v, 3, 1, 2, 3, 2)
    p1, p2 = fig.panels
    ts = data[1, 2, 1, JUNK:JUNK + NFR].astype(float)
    t = np.arange(1, NFR + 1)
    w = np.linalg.lstsq(np.stack([t, np.ones(NFR)], 1), ts, rcond=None)[0]
    assert p1.title == "Voxel: [2, 3, 2], mean=%0.2f, trend=%0.2f (%% sig change)" % (w[1], 100 * w[0] / w[1])
    np.testing.assert_allclose(p1.traces[0].y, ts)
    np.testing.assert_allclose(p1.traces[1].y, w[0] * t + w[1])
    assert p1.xlabel == "Volumes" and p1.vlines == []
    ft = np.fft.fft(ts); ft[0] = 0
    assert len(p2.traces[0].x) == NFR // 2 - 1
    np.testing.assert_allclose(p2.traces[0].y, np.abs(ft[1:NFR // 2]))
    assert p2.title == "Voxel: [2 3 2]"


def test_time_course_plot_concat_info_and_nans(sess, tmp_path):
    v, data = sess
    # concatInfo lives in <tseries>.mat; runTransition(2:end,1)-1 are the run borders
    mat = os.path.join(view_get(v, "tseriesDir", 1), "run01.mat")
    savemat(mat, {"concatInfo": MatStruct(runTransition=np.array([[1.0, 8.0], [9.0, 16.0]]))})
    fig = time_course_plot(v, 3, 1, 2, 3, 2)
    assert fig.panels[0].vlines == [(8.0, (1, 0, 0))]
    assert view_get(v, "concatInfo", 1).runTransition.shape == (2, 2)
    os.remove(mat)
    assert view_get(v, "concatInfo", 1) is None


def test_registry_and_run(sess, monkeypatch):
    v, data = sess
    assert find_interrogator("corAnalPlot") is cor_anal_plot and find_interrogator(" timecoursePlot ")
    assert find_interrogator("nope") is None
    view_set(v, "curGroup", 1)
    fig = run_interrogator(v, "timecoursePlot", [2, 3, 2])
    assert fig.name == "timecoursePlot"
    assert run_interrogator(v, "nope", [2, 3, 2]) is None
    v.s.showROIs = "hide"
    assert roi_hits(v, [1, 1, 1]) == []


def test_roi_hits_follow_show_rois(sess):
    from mrpytools.core.validate import isbase
    v, _ = sess
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    hdr = MatStruct(sform44=q, qform44=q.copy(), sform_code=1.0,
                    pixdim=np.array([[1.0], [2.0], [2.0], [3.0], [1], [0], [0], [0]]))
    base = isbase(MatStruct(data=np.zeros(DIMS), hdr=hdr, name="b", permutationMatrix=np.eye(3),
                            curCoords=np.array([[2.0, 3.0, 2.0]]), sliceOrientation=3.0,
                            curCorticalDepth=np.array([[0.5, 0.5]])))[1]
    v.s.baseVolumes = MatStructArray([base])
    v.s.curBase = 1.0
    mk = lambda name, c: isroi(MatStruct(name=name, voxelSize=np.array([[2.0, 2.0, 3.0]]), xform=q,
                                         coords=np.array(c, float), color="red", sformCode=0.0))[1]
    v.s.ROIs = MatStructArray([mk("roiA", [[2], [3], [2], [1]]), mk("roiB", [[1, 4], [1, 4], [1, 3], [1, 1]])])
    v.s.curROI = 2.0
    v.s.roiGroup = ["roiA"]
    hit = lambda mode: [r.name for r in roi_hits_for(v, mode, [2, 3, 2])]
    assert hit("hide") == []
    assert hit("selected") == []                         # curROI is roiB, which doesn't cover (2,3,2)
    assert hit("all") == ["roiA"] and hit("all perimeter") == ["roiA"]
    assert hit("group") == ["roiA"]
    v.s.curROI = 1.0
    assert hit("selected perimeter") == ["roiA"]
    fig = run_interrogator(v, "corAnalPlot", [2, 3, 2], base_coords=[2, 3, 2])  
    assert fig.panels[0].title.startswith("Times series from roi roiA (n=1)")
    fig = run_interrogator(v, "corAnalPlot", [2, 3, 2], base_coords=[2, 3, 2], shift_down=True)
    assert fig.panels[0].title.startswith("Times series from voxel")


def roi_hits_for(v, mode, base_coords):
    v.s.showROIs = mode
    return roi_hits(v, base_coords)


def test_gui_logic_interrogator_helpers(sess):
    from mrpytools.gui import logic as L
    assert L.interrogator_choices() == ["timecoursePlot", "makeFlat", "searchForVoxel",
                                        "corAnalPlot", "timeSeriesStatsPlot",
                                        "eventRelatedPlot", "glmContrastPlot",
                                        # concatTSeries' projectionAnal (an mrDispOverlay analysis)
                                        "projectOutMeanVectorPlot",
                                        # GLM_v2's interrogatorFunctions, in dir's order
                                        "computeImageSNR", "computeTemporalSNR", "dummy",
                                        "findMaxRoi", "getMaxRoiHrf",
                                        "getOverlayFromGlmAnalysis", "roiBaseOverlayPlot",
                                        "roiHistogram", "roisConfidenceInterval",
                                        # glmAnalysis' own
                                        "glmPlot"]
    assert L.check_interrogator(" timecoursePlot ", "corAnalPlot") == "timecoursePlot"
    assert L.check_interrogator("nonexistent", "corAnalPlot") == "corAnalPlot"   # reverts
    v, _ = sess
    # no base / nothing displayed: a click is outside the image -> no plot
    assert L.interrogate_click(v, 5, 5, "corAnalPlot") is None


def test_view_set_interrogator_hook(sess):
    v, _ = sess
    calls = []
    mlr.interrogator[view_get(v, "viewNum")] = {"interrogator": "corAnalPlot"}
    mlr.update_interrogator = lambda vn, name: calls.append((vn, name))
    view_set(v, "interrogator", "corAnalPlot")          # stores it on the overlay (no hook call: as MATLAB)
    assert calls == []
    view_set(v, "curOverlay", 2)                          # changing the overlay tells the interrogator
    view_set(v, "curOverlay", 3)
    assert calls and calls[-1][0] == view_get(v, "viewNum")


def test_view_set_interrogator_reaches_the_ui(sess, headless_ui):
    """Without an assigned hook the call goes to mlr.ui.update_interrogator (the window's)."""
    v, _ = sess
    vn = view_get(v, "viewNum")
    view_set(v, "curOverlay", 2)                          # not interrogating: nothing is called
    assert headless_ui.calls_to("update_interrogator") == []
    mlr.interrogator[vn] = {"interrogator": "corAnalPlot"}
    view_set(v, "curOverlay", 3)
    (call,) = headless_ui.calls_to("update_interrogator")
    assert call.args == (vn, view_get(v, "interrogator"))


def test_xticks_use_matlab_colon_endpoint(sess):
    # 2 cycles of a 0.3 s TR scan: ncycles*step must not overshoot the total by one ulp
    v, _ = sess
    v.s.analyses[0].params.ncycles = np.array([[2.0]])
    mlr.groups[0].scanParams[0].framePeriod = 0.3
    p1 = cor_anal_plot(v, 3, 1, 2, 3, 2, []).panels[0]
    assert p1.xticks[-1] == int(np.ceil(NFR * 0.3)) and p1.xlim[1] == np.ceil(NFR * 0.3)
