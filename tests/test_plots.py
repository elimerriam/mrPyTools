"""Tests for the Plots menu's plots (plot/plots.py): tseriesROI / meanTSeries
(analysis/signalproc.py), plotMeanTSeries, plotMeanFourierAmp with its dispFourierAmp,
dispmotioncorrect and viewGet 'transforms' / 'params', and their menu commands -- on synthetic
sessions (the arithmetic recomputed independently), on a motion-compensated synthetic session,
and read-only on the example sessions. The MATLAB comparison is tests/test_plots_reference.py."""

import math
import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis.signalproc import mean_tseries, percent_tseries, tseries_roi
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.validate import isanalysis, isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list
from mrpytools.plot import plots as P
from mrpytools.plot.figure import FigureSpec
from mrpytools.plugins import registry as R

T = 20                 # frames per scan in the files
JUNK = 2
DIMS = (4, 5, 3)
VOXELS = [(3, 3, 2), (2, 3, 2), (2, 3, 1), (1, 1, 2), (9, 9, 9)]     # 1-based; the last is outside


def _roi(name="r", voxels=VOXELS):
    c = np.array([[float(x) for x, _, _ in voxels], [float(y) for _, y, _ in voxels],
                  [float(z) for _, _, z in voxels], [1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.array([[2.0, 2.0, 3.0]]),
                           xform=np.diag([2.0, 2.0, 3.0, 1.0]), coords=c, color="red",
                           sformCode=0.0))[1]


@pytest.fixture
def two_scans(tmp_path, monkeypatch):
    """Two scans of 4x5x3 voxels (20 and 24 frames in the files, 18 used, 2 junk) and an ROI of
    four voxels inside the scans (one more outside), in base = scan coordinates."""
    rng = np.random.default_rng(0)
    d1 = (100 + rng.standard_normal(DIMS + (T,))).astype(np.float32)
    d2 = (200 + rng.standard_normal(DIMS + (T + 4,))).astype(np.float32)
    v = make_session(str(tmp_path / "s"), [d1, d2], junk=JUNK, monkeypatch=monkeypatch)
    v.s.ROIs = MatStructArray([_roi(), _roi("other", [(1, 1, 1)])])
    v.s.curROI = 1.0
    yield v, (d1, d2)
    mlr.reset()


def _session_with_frames(root, datas, nframes, monkeypatch, tr=1.5):
    """A session whose scans keep different numbers of frames (make_session gives all the
    first's)."""
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    for i, d in enumerate(datas, 1):
        pd = np.ones((8, 1))
        pd[1:4, 0] = (2.0, 2.0, 3.0)
        pd[4, 0] = tr
        q = np.diag([2.0, 2.0, 3.0, 1.0])
        h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                      sform_code=1.0)
        nifti.write_nifti(os.path.join(ts, f"run{i:02d}.nii"), np.asarray(d, np.float32), h,
                          "float32")
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    gp.update(description=[f"scan{i}" for i in range(1, len(datas) + 1)],
              junkFrames=[0] * len(datas), nFrames=list(nframes))
    mr_init(sp, gp, home_dir=root)
    open_session(root)
    return new_view()


def _expected_voxels(data, voxels, junk=JUNK, nframes=T - JUNK):
    """tseriesROI's voxel order: slice by slice, then by linear index x + (y-1)*nx; inside
    voxels only, each once."""
    inside = [(x, y, z) for x, y, z in voxels
              if 1 <= x <= DIMS[0] and 1 <= y <= DIMS[1] and 1 <= z <= DIMS[2]]
    inside = sorted(set(inside), key=lambda c: (c[2], (c[0] - 1) + (c[1] - 1) * DIMS[0]))
    cols = [data[x - 1, y - 1, z - 1, junk:junk + nframes].astype(float) for x, y, z in inside]
    return inside, np.stack(cols, axis=1)


# ----------------------------------------------------------------------------- tseriesROI
def test_tseries_roi_order_blocks_and_percent(two_scans):
    v, (d1, d2) = two_scans
    out = tseries_roi(v, None, [1], [1, 2], detrend="Linear")
    assert len(out) == 1 and len(out[0]) == 2
    for data, got in zip((d1, d2), out[0]):
        inside, raw = _expected_voxels(data, VOXELS)
        assert inside == [(2, 3, 1), (1, 1, 2), (2, 3, 2), (3, 3, 2)]
        # each slice converted on its own (percentTSeries is per voxel, so blocks do not matter)
        want = np.concatenate([percent_tseries(raw[:, :1], detrend="Linear"),
                               percent_tseries(raw[:, 1:], detrend="Linear")], axis=1)
        assert got.shape == (T - JUNK, 4)
        np.testing.assert_array_equal(got, want)
    # the defaults: every ROI and scan (also for empty lists); highpass detrending
    full = tseries_roi(v)
    assert len(full) == 2 and len(full[0]) == 2 and full[1][0].shape == (T - JUNK, 1)
    _, raw = _expected_voxels(d1, [(1, 1, 1)])
    np.testing.assert_allclose(full[1][0], percent_tseries(raw), rtol=0, atol=1e-12)
    assert len(tseries_roi(v, None, [], [])) == 2


def test_tseries_roi_empty_roi_and_other_group(two_scans):
    v, _ = two_scans
    v.s.ROIs = MatStructArray([_roi(), _roi("nowhere", [(9, 9, 9)])])
    out = tseries_roi(v, 1, [2], [1])
    assert out == [[None]]                         # no voxel inside the scan: MATLAB's []
    assert mean_tseries(v, 1, [2], [1]) == [[None]]


def test_roi_in_the_slices_but_off_the_field_of_view(two_scans, headless_ui):
    """tseriesROI.m:66-80: a voxel in one of the scan's slices but outside the image gives an
    nFrames x 0 block (not []): meanTSeries' nanmean makes it all NaN, plotMeanTSeries draws a
    titled, empty panel, plotMeanFourierAmp one whose title reads NaN (MATLAB's spelling)."""
    v, _ = two_scans
    v.s.ROIs = MatStructArray([_roi(), _roi("offplane", [(9, 9, 2)])])
    (got,), = tseries_roi(v, 1, [2], [1])
    assert got.shape == (T - JUNK, 0)
    (mean,), = mean_tseries(v, 1, [2], [1])
    assert mean.shape == (T - JUNK,) and np.all(np.isnan(mean))
    spec = P.plot_mean_tseries(v, None, [2], [1], show=False)
    (p,) = spec.panels
    assert p.title == "offplane Scan 1" and np.all(np.isnan(p.traces[0].y))
    spec = P.plot_mean_fourier_amp(v, None, [2], [1], show=False, detrend="Linear")
    (p,) = spec.panels
    assert p.title.endswith("and above) = NaN") and np.all(np.isnan(p.traces[0].y))
    assert p.ylim is None                                     # no finite maximum: no yaxis


def test_mean_tseries_is_the_nanmean_over_voxels(two_scans):
    v, (d1, _) = two_scans
    out = mean_tseries(v, None, [1], [1])
    _, raw = _expected_voxels(d1, VOXELS)
    want = np.concatenate([percent_tseries(raw[:, :1]), percent_tseries(raw[:, 1:])], axis=1)
    np.testing.assert_allclose(out[0][0], want.mean(axis=1), rtol=0, atol=1e-12)
    # a voxel with a NaN frame becomes all NaN (percentTSeries' mean) and is skipped
    from mrpytools.analysis import signalproc as SP
    real = SP.percent_tseries
    try:
        SP.percent_tseries = lambda ts, **k: np.where(np.arange(ts.shape[1]) == 0, np.nan, real(ts, **k))
        out = mean_tseries(v, None, [1], [1])
    finally:
        SP.percent_tseries = real
    assert np.all(np.isfinite(out[0][0]))


# ------------------------------------------------------------------------- plotMeanTSeries
def test_plot_mean_tseries_spec(two_scans, headless_ui):
    v, (d1, d2) = two_scans
    spec = P.plot_mean_tseries(v, None, [1, 2], [1, 2])
    assert headless_ui.figures[-1].spec is spec and headless_ui.calls_to("show_figure")
    assert spec.name == "Mean timeseries, group Raw" and (spec.nrows, spec.ncols) == (2, 2)
    assert [(p.row, p.col, p.title) for p in spec.panels] == [
        (0, 0, "r Scan 1"), (1, 0, "r Scan 2"), (0, 1, "other Scan 1"), (1, 1, "other Scan 2")]
    p = spec.panels[0]
    fp, n = 1.5, T - JUNK
    np.testing.assert_allclose(p.traces[0].x, np.linspace(fp, n * fp, n), rtol=0, atol=1e-12)
    assert p.traces[0].x[0] == fp and p.traces[0].x[-1] == n * fp
    assert p.xlim == (0.0, float(math.ceil(n * fp))) and p.xlabel == "Time (sec)"
    assert p.ylabel == "fMRI response" and p.traces[0].style == "linepoints"
    np.testing.assert_array_equal(p.traces[0].y, mean_tseries(v, None, [1], [1])[0][0])
    # an ROI without voxels in a scan gets no panel; show=False shows nothing
    v.s.ROIs = MatStructArray([_roi(), _roi("nowhere", [(9, 9, 9)])])
    n_shown = len(headless_ui.figures)
    spec = P.plot_mean_tseries(v, None, [1, 2], [1], show=False)
    assert [p.title for p in spec.panels] == ["r Scan 1"] and len(headless_ui.figures) == n_shown
    # 'Replace' (the default graphWindow preference): the graph window is reused
    P.plot_mean_tseries(v, None, [1], [1])
    first = headless_ui.figures[0]
    assert len(headless_ui.figures) == 2 and first.closed and not headless_ui.figures[-1].closed


# ---------------------------------------------------------------------- plotMeanFourierAmp
def _install_coranal(v, ncycles):
    an = isanalysis(MatStruct(name="corAnal", groupName="Raw", type="corAnal",
                              params=MatStruct(ncycles=np.array([ncycles], dtype=float))))[1]
    view_set(v, "newAnalysis", an)


def _fourier(ts, nframes, fp, nc):
    """dispFourierAmp's arithmetic, written out again."""
    ffts = np.abs(np.fft.fft(ts, axis=0))
    meanfft = ffts.mean(axis=1) / (nframes / 2)
    freqs = np.arange(nframes) / (nframes * fp)
    half = nframes // 2
    meanfft, freqs = meanfft[:half], freqs[:half]
    noise = np.arange(int(np.ceil(half * 2 / 3)), half + 1) - 1
    return meanfft, freqs, noise, (freqs[nc], meanfft[nc]) if nc > 0 else None


def test_plot_mean_fourier_amp_spec(two_scans, headless_ui):
    v, (d1, d2) = two_scans
    _install_coranal(v, [3, 0])                       # signal for scan 1 only
    spec = P.plot_mean_fourier_amp(v, None, [1], [1, 2], detrend="Linear")
    assert spec.name == "Mean Fourier amplitude, group Raw" and spec.font_size == 14
    assert (spec.nrows, spec.ncols) == (2, 1)
    n, fp = T - JUNK, 1.5
    tsr = tseries_roi(v, None, [1], [1, 2], detrend="Linear")[0]
    tops = []
    for j, (p, ts, nc) in enumerate(zip(spec.panels, tsr, (3, 0))):
        meanfft, freqs, noise, sig = _fourier(ts, n, fp, nc)
        assert (p.row, p.col) == (j, 0)
        np.testing.assert_allclose(p.traces[0].y, meanfft, rtol=0, atol=1e-12)
        np.testing.assert_allclose(p.traces[0].x, freqs, rtol=0, atol=0)
        np.testing.assert_array_equal(p.traces[1].x, freqs[noise])
        mean_noise = meanfft[noise].mean()
        head = "scan%d group: Raw scan: %d roi: r" % (j + 1, j + 1)
        if sig is not None:
            assert p.traces[2].style == "circles" and p.traces[2].x[0] == sig[0]
            assert p.title == head + (
                "\nSignal (%0.4f Hz) = %0.2f Noise (%0.4fHz and above) = %0.2f SNR=%0.3f"
                % (sig[0], sig[1], freqs[noise[0]], mean_noise, sig[1] / mean_noise))
        else:
            assert len(p.traces) == 2
            assert p.title == head + "\nNoise (%0.4fHz and above) = %0.2f" % (freqs[noise[0]],
                                                                              mean_noise)
        assert p.xlim == (0.0, freqs[-1]) and p.xlabel == "Frequency (Hz)"
        tops.append(meanfft.max())
    assert all(p.ylim == (0.0, max(tops)) for p in spec.panels)        # yaxis(0, maxy) on all
    # default ROI list: the current ROI; without one, an empty figure (as MATLAB)
    assert len(P.plot_mean_fourier_amp(v, None, None, [1], show=False).panels) == 1
    v.s.curROI = None
    assert P.plot_mean_fourier_amp(v, None, None, [1], show=False).panels == []


def test_fourier_frames_per_scan_or_first_scan(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    d1 = (100 + rng.standard_normal(DIMS + (16,))).astype(np.float32)
    d2 = (100 + rng.standard_normal(DIMS + (24,))).astype(np.float32)
    d3 = (100 + rng.standard_normal(DIMS + (10,))).astype(np.float32)
    v = _session_with_frames(str(tmp_path / "s"), [d1, d2, d3], [16, 24, 10], monkeypatch)
    try:
        v.s.ROIs = MatStructArray([_roi()])
        v.s.curROI = 1.0
        spec = P.plot_mean_fourier_amp(v, None, [1], [1, 2], show=False, detrend="Linear")
        assert [len(p.traces[0].x) for p in spec.panels] == [8, 12]
        assert spec.panels[1].traces[0].x[1] == pytest.approx(1 / (24 * 1.5))
        # MATLAB's way: the first scan's frame count and period for every scan
        spec = P.plot_mean_fourier_amp(v, None, [1], [1, 2], show=False, detrend="Linear",
                                       per_scan_frames=False)
        assert [len(p.traces[0].x) for p in spec.panels] == [8, 8]
        assert spec.panels[1].traces[0].x[1] == pytest.approx(1 / (16 * 1.5))
        ts2 = tseries_roi(v, None, [1], [2], detrend="Linear")[0][0]
        np.testing.assert_allclose(spec.panels[1].traces[0].y,
                                   (np.abs(np.fft.fft(ts2, axis=0)).mean(axis=1) / 8)[:8])
        # a shorter scan after a longer one: MATLAB takes its first floor(24/2) components,
        # divided by 24/2 and labelled with the first scan's frequencies -- an error only for a
        # scan with fewer than 12 frames (plotMeanFourierAmp.m:107-111)
        spec = P.plot_mean_fourier_amp(v, None, [1], [2, 1], show=False, detrend="Linear",
                                       per_scan_frames=False)
        ts1 = tseries_roi(v, None, [1], [1], detrend="Linear")[0][0]
        p = spec.panels[1]
        np.testing.assert_allclose(p.traces[0].y,
                                   (np.abs(np.fft.fft(ts1, axis=0)).mean(axis=1) / 12)[:12])
        np.testing.assert_allclose(p.traces[0].x, np.arange(12) / (24 * 1.5))
        with pytest.raises(ValueError, match="fewer than half"):     # MATLAB errors too
            P.plot_mean_fourier_amp(v, None, [1], [2, 3], show=False, per_scan_frames=False)
        assert len(P.plot_mean_fourier_amp(v, None, [1], [2, 3], show=False).panels) == 2
    finally:
        mlr.reset()


def test_fourier_titles_spell_nan_and_inf_as_matlab():
    """dispFourierAmp's title through MATLAB's sprintf: NaN and Inf (not nan, inf); the SNR is
    MATLAB's division, so 0/0 is NaN and x/0 Inf."""
    n, fp = 12, 2.0                   # frequencies k/24; noise: components 4-6 (from 0.125 Hz)
    ffts = np.zeros((n, 2))
    panel, top = P.disp_fourier_amp(ffts, n, fp, "Raw", 1, [1], "r", "d")
    assert panel.title.split("\n")[1] == \
        "Signal (0.0417 Hz) = 0.00 Noise (0.1250Hz and above) = 0.00 SNR=NaN"
    ffts[1] = 6.0                                             # 6 / (12/2) = 1 at 1/24 Hz
    panel, top = P.disp_fourier_amp(ffts, n, fp, "Raw", 1, [1], "r", "d")
    assert panel.title.endswith("= 1.00 Noise (0.1250Hz and above) = 0.00 SNR=Inf") and top == 1.0
    panel, top = P.disp_fourier_amp(np.full((n, 1), np.nan), n, fp, "Raw", 1, [0], "r", "d")
    assert panel.title == "d group: Raw scan: 1 roi: r\nNoise (0.1250Hz and above) = NaN"
    assert np.isnan(top) and len(panel.traces) == 2


# ------------------------------------------------------------------------------- the menus
def test_select_scans(two_scans, headless_ui, monkeypatch):
    v, _ = two_scans
    assert P.select_scans(v) == []                                 # headless: cancelled
    call = headless_ui.calls_to("select_from_list")[-1]
    assert call.args == ("Choose Scans", ["1:scan1 (run01.nii)", "2:scan2 (run02.nii)", "All"],
                         [1])
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda t, items, pre=None, **k: [2])
    assert P.select_scans(v) == [2]
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda t, items, pre=None, **k: [1, 3])
    assert P.select_scans(v) == [1, 2]                             # 'All'


def test_menu_commands(two_scans, headless_ui, monkeypatch):
    v, _ = two_scans
    spec = P.mean_tseries_command(v, "current", "current")
    assert [p.title for p in spec.panels] == ["r Scan 1"]
    spec = P.mean_tseries_command(v, "all", "all")
    assert len(spec.panels) == 4
    assert P.mean_tseries_command(v, "current", "select") is None       # cancelled
    # MATLAB's Fourier 'Select' callbacks would plot every scan here; a cancel plots nothing
    n = len(headless_ui.figures)
    assert P.mean_fourier_amp_command(v, "all", "select") is None
    assert len(headless_ui.figures) == n
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda t, items, pre=None, **k: [2])
    spec = P.mean_fourier_amp_command(v, "current", "select")
    assert [p.title.split("\n")[0] for p in spec.panels] == ["scan2 group: Raw scan: 2 roi: r"]
    # Current ROI with none selected: plotMeanTSeries' default is every ROI (MATLAB quirk kept)
    v.s.curROI = None
    assert len(P.mean_tseries_command(v, "current", "current").panels) == 2
    assert P.motion_correction_command(v) is None                    # no transforms
    assert "No associated motion correction transforms" in headless_ui.messages


def test_menu_registrations_run_the_commands(two_scans, headless_ui):
    v, _ = two_scans
    e = R.menu_entry("plotMeanTseriesAllCurrent")
    assert e.args == ("all", "current") and e.concurrent and e.title == "Mean time series"
    spec = e.call(v)
    assert isinstance(spec, FigureSpec) and len(spec.panels) == 2 and e.done_text(spec) is None
    e = R.menu_entry("plotMotionCorrectionMatrices")
    assert e.call(v) is None and e.done_text(None) == "No associated motion correction transforms"


def test_current_scan_items_in_a_group_without_scans(two_scans, headless_ui):
    """viewGet 'currentScan' is 0 in a group without scans: MATLAB's 'Current Scan' callbacks
    then error in tseriesROI (scan 0's dimensions); here they plot nothing. 'All Scans' shows
    an empty graph window, as MATLAB's selectGraphWin does."""
    v, _ = two_scans
    view_set(v, "newGroup", "Empty")
    view_set(v, "curGroup", 2)
    assert view_get(v, "currentScan") == 0 and view_get(v, "nScans") == 0
    n = len(headless_ui.figures)
    for rois in ("current", "all"):
        assert P.mean_tseries_command(v, rois, "current") is None
        assert P.mean_fourier_amp_command(v, rois, "current") is None
    assert len(headless_ui.figures) == n
    spec = P.mean_tseries_command(v, "all", "all")
    assert spec.panels == [] and spec.name == "Mean timeseries, group Empty"
    assert P.motion_correction_command(v) is None


# ------------------------------------------------------------------------ dispmotioncorrect
@pytest.fixture
def motion_session(tmp_path, monkeypatch):
    """A synthetic session after Analysis > Motion Compensation > Within Scans (scan 1)."""
    from mrpytools.analysis import motioncomp as mc
    from test_motioncomp import JUNK as MJ, OFFS1, OFFS2, _params, _scan
    v = make_session(str(tmp_path / "m"), [_scan(OFFS1), _scan(OFFS2)], junk=MJ,
                     monkeypatch=monkeypatch)
    p = _params(v, motionCompGroupName="MotionComp", targetScans=np.array([[1.0]]))
    mc.motion_comp_within_scan(v, p, progress=lambda t, f: None)
    yield v
    mlr.reset()


def test_viewget_transforms_and_params(motion_session):
    v = motion_session
    g = view_get(v, "groupNum", "MotionComp")
    t = view_get(v, "transforms", 1, g)
    assert isinstance(t, np.ndarray) and t.dtype == object and t.shape == (1, 6)
    assert all(np.asarray(m).shape == (4, 4) for m in as_list(t))
    params = view_get(v, "params", 1, g)
    assert isinstance(params, MatStruct)
    assert {"params", "transforms", "tseriesFileName", "evalstr"} <= set(params.keys())
    assert "motionCompWithinScan" in params.evalstr
    # a raw scan has no .mat beside it; a scan that does not exist neither
    assert view_get(v, "transforms", 1, 1) is None and view_get(v, "params", 1, 1) is None
    assert view_get(v, "transforms", 9, g) is None


def test_dispmotioncorrect_panels(motion_session, headless_ui):
    v = motion_session
    g = view_get(v, "groupNum", "MotionComp")
    spec = P.dispmotioncorrect(v, 1, g)
    assert headless_ui.figures[-1].spec is spec and spec.name == "dispmotioncorrect"
    mats = np.stack([np.asarray(m, float) for m in as_list(view_get(v, "transforms", 1, g))])
    p1, p2, p3 = spec.panels
    x = np.arange(1, 7, dtype=float)
    assert p1.title == " scan=1 Translation parameters" and p2.title == "Shear parameters"
    assert [t.label for t in p1.traces] == ["x", "y", "z"]
    assert [t.label for t in p2.traces] == ["xy", "xz", "yz"]
    for t, (i, j) in zip(p1.traces, ((0, 3), (1, 3), (2, 3))):
        np.testing.assert_array_equal(t.x, x)
        np.testing.assert_array_equal(t.y, mats[:, i, j])
    for t, (i, j) in zip(p2.traces, ((0, 1), (0, 2), (1, 2))):
        np.testing.assert_array_equal(t.y, mats[:, i, j])
    assert [t.color for t in p1.traces] == [(0, 0, 0), (1, 0, 0), (0, 1, 1)]
    assert p1.hlines == [(0.0, (0, 0, 0), ":")] and p2.hlines and not p3.hlines
    assert p1.xlim == p2.xlim == p3.xlim == (1.0, 6.0)
    tr = np.trace(mats[:, :3, :3], axis1=1, axis2=2)
    want = 2 * np.degrees(np.arccos(np.minimum(0.5 * np.sqrt(tr + 1), 1.0)))
    np.testing.assert_allclose(p3.traces[0].y, want, rtol=0, atol=1e-9)
    assert p3.ylabel == "Rotation (degrees)" and p3.traces[0].style == "circles"
    # the menu item: the current scan and group
    view_set(v, "curGroup", g)
    assert P.motion_correction_command(v).panels[0].traces[0].y.tolist() == mats[:, 0, 3].tolist()


def test_motion_angles_complex_like_matlab(monkeypatch, headless_ui, two_scans):
    v, _ = two_scans
    rot = np.eye(4)
    c, s = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    rot[:2, :2] = [[c, -s], [s, c]]
    zoom = np.eye(4) * 1.0000001                # trace(R) a hair above 3
    zoom[3, 3] = 1.0
    cell = np.empty((1, 3), dtype=object)
    for k, m in enumerate((np.eye(4), rot, zoom)):
        cell[0, k] = m
    import mrpytools.plot.plots as PP
    monkeypatch.setattr(PP, "view_get",
                        lambda vv, name, *a: cell if name == "transforms" else view_get(vv, name, *a))
    theta = P.motion_correction_angles(np.stack([np.eye(4), rot, zoom]))
    assert theta[0] == 0 and abs(theta[1].real - 3.0) < 1e-9 and theta[2].imag != 0
    # MATLAB's acos of a real x > 1 is +i*acosh(x) (numpy's complex arccos gives -i*acosh(x)):
    # MATLAB's documentation example acos([-2 0 2]) = [3.1416-1.3170i, 1.5708, 0+1.3170i]
    np.testing.assert_allclose(P._matlab_acos(np.array([-2.0, 0.0, 2.0])),
                               [np.pi - 1.3169578969248166j, np.pi / 2, 1.3169578969248166j])
    assert theta[2].real == 0 and theta[2].imag > 0
    assert theta[2].imag == pytest.approx(2 * np.degrees(np.arccosh(0.5 * np.sqrt(3 * 1.0000001
                                                                                   + 1))))
    spec = P.dispmotioncorrect(v, 1, 1, show=False)
    np.testing.assert_allclose(spec.panels[2].traces[0].y, [0.0, 3.0, 0.0], atol=1e-9)
    np.testing.assert_array_equal(spec.panels[2].traces[0].x, [1, 2, 3])
    # MATLAB plots the complex vector: imaginary parts against real parts
    spec = P.dispmotioncorrect(v, 1, 1, show=False, matlab_complex_angles=True)
    np.testing.assert_allclose(spec.panels[2].traces[0].x, theta.real)
    np.testing.assert_allclose(spec.panels[2].traces[0].y, theta.imag)
    assert spec.panels[2].traces[0].y[2] > 0


# ------------------------------------------------------------------------- example sessions
@pytest.fixture
def example(session_dir, monkeypatch):
    from mrpytools.core.lastview import mr_open_window
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    yield v
    mlr.reset()


@pytest.mark.session
def test_example_session_mean_tseries_and_fourier(example, headless_ui):
    """lV1 (restored from mrLastView) on the Averages scan, which carries a corAnal with
    ncycles: the mean time series and the Fourier amplitudes with the stimulus component."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    v = example
    assert view_get(v, "groupName") == "Averages" and view_get(v, "roiNames") == ["lV1"]
    ts = tseries_roi(v, None, [1], [1], detrend="Linear")[0][0]
    coords, _ = get_roi_coordinates(v, 1, 1)
    assert ts.shape == (int(view_get(v, "nFrames", 1)), coords.shape[1])   # the same voxels
    spec = P.mean_tseries_command(v, "current", "current")
    (p,) = spec.panels
    assert p.title == "lV1 Scan 1" and np.all(np.isfinite(p.traces[0].y))
    assert abs(np.mean(p.traces[0].y)) < 1e-9                      # percent, mean subtracted
    spec = P.mean_fourier_amp_command(v, "current", "current")
    (p,) = spec.panels
    nc = int(np.ravel(view_get(v, "analysisParams").ncycles)[0])
    assert p.traces[2].x[0] == p.traces[0].x[nc] and "Signal (" in p.title
    # the stimulus stands out of the noise in V1 (SNR about 2 over all of lV1's voxels)
    assert p.traces[2].y[0] > 1.5 * np.mean(p.traces[1].y)


@pytest.mark.session
def test_7t_motioncomp_transforms_read_only(er_session_dir):
    open_session(er_session_dir)
    try:
        v = new_view()
        g = view_get(v, "groupNum", "MotionComp")
        if g is None:
            pytest.skip("no MotionComp group")
        n = int(view_get(v, "nScans", g))
        t = view_get(v, "transforms", 1, g)
        mats = np.stack([np.asarray(m, float) for m in as_list(t)])
        assert mats.shape[1:] == (4, 4) and np.allclose(mats[:, 3], [0, 0, 0, 1])
        params = view_get(v, "params", 1, g)
        assert params.params.motionCompGroupName == "MotionComp" and n >= 1
        spec = P.dispmotioncorrect(v, 1, g, show=False)
        assert len(spec.panels[0].traces[0].y) == mats.shape[0]
        assert np.all(np.isreal(spec.panels[2].traces[0].y))
        assert np.max(spec.panels[2].traces[0].y) < 5                 # degrees: small head motion
    finally:
        mlr.reset()
