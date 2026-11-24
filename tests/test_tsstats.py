"""Tests for analysis/tsstats.py (Time Series Statistics) and its interrogator."""

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis.tsstats import OVERLAY_NAMES, compute_series_stats, time_series_stats
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.plot.interrogators import find_interrogator, time_series_stats_plot

DIMS = (4, 5, 3)
T = 12
JUNK = 2


@pytest.fixture
def sess(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    d = (100 + rng.standard_normal(DIMS + (T,)) * 4).astype(np.float32)
    d[0, 0, 0, 5] = np.nan
    d[1, 1, 1] = 0.0                                   # constant voxel: std 0
    v = make_session(str(tmp_path / "s"), [d], junk=JUNK, monkeypatch=monkeypatch)
    yield v, d
    mlr.reset()


def test_compute_series_stats_matches_numpy():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((9, 4))
    ts[3, 1] = np.nan
    m, med, sd, dmax, mmax = compute_series_stats(ts)
    for j in range(4):
        x = ts[:, j]
        assert m[j] == pytest.approx(np.nanmean(x)) and med[j] == pytest.approx(np.nanmedian(x))
        assert sd[j] == pytest.approx(np.nanstd(x, ddof=1))
        assert mmax[j] == pytest.approx(np.nanmax(np.abs(x - np.nanmedian(x))))
    assert dmax[0] == pytest.approx(np.abs(np.diff(ts[:, 0])).max())
    assert np.isfinite(dmax[1])                           # NaN frame differences are ignored


def test_time_series_stats_overlays(sess):
    v, d = sess
    params = time_series_stats(v, default_params=True)
    assert view_get(v, "analysisName") == "timeSeriesStats" and view_get(v, "overlayNames") == OVERLAY_NAMES
    a = view_get(v, "analysis")
    assert a.type == "timeSeriesStats" and a.guiFunction == "timeSeriesStatsGUI"
    from mrpytools.plugins.registry import analysis_type_of, check_analysis_struct
    assert analysis_type_of(a).name == "timeSeriesStats" and check_analysis_struct(a) == []
    ov = {n: np.asarray(view_get(v, "overlay", i).data[0, 0]) for i, n in enumerate(OVERLAY_NAMES, 1)}
    x = d[2, 3, 1, JUNK:].astype(float)
    assert ov["mean"][2, 3, 1] == pytest.approx(x.mean()) and ov["std"][2, 3, 1] == pytest.approx(x.std(ddof=1))
    assert ov["median"][2, 3, 1] == pytest.approx(np.median(x))
    assert ov["maxFrameDiff"][2, 3, 1] == pytest.approx(np.abs(np.diff(x)).max())
    assert ov["maxMedianDiff"][2, 3, 1] == pytest.approx(np.abs(x - np.median(x)).max())
    assert ov["meanDividedByStd"][2, 3, 1] == pytest.approx(x.mean() / x.std(ddof=1))
    y = d[0, 0, 0, JUNK:].astype(float)                    # a NaN frame is ignored
    assert ov["mean"][0, 0, 0] == pytest.approx(np.nanmean(y))
    assert ov["std"][1, 1, 1] == 0 and np.isinf(ov["meanDividedByStd"][1, 1, 1]) or np.isnan(ov["meanDividedByStd"][1, 1, 1])
    o1 = view_get(v, "overlay", 1)
    assert o1.interrogator == "timeSeriesStatsPlot" and o1.colormap.shape == (256, 3)
    assert o1.range[0, 0] == pytest.approx(np.nanmin(ov["mean"])) and o1.range[0, 1] == pytest.approx(np.nanmax(ov["mean"]))
    # the ranges ignore infinities (the constant voxel gives mean/std = NaN or inf)
    assert np.isfinite(view_get(v, "overlay", 6).range).all()
    assert list(np.ravel(params.scanList)) == [1]


def test_scan_selection_and_short_scans(sess, monkeypatch):
    v, _ = sess
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: None)
    assert time_series_stats(v) is None                   # cancelled
    seen = {}
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: seen.update(items=c["items"], pre=c["preselected"]) or [1])
    time_series_stats(v)
    assert seen["pre"] == [1] and "1:scan1" in seen["items"][0]
    assert view_get(v, "analysisName") == "timeSeriesStats"


def test_interrogator_plot(sess):
    v, d = sess
    time_series_stats(v, default_params=True)
    assert find_interrogator("timeSeriesStatsPlot") is time_series_stats_plot
    fig = time_series_stats_plot(v, 1, 1, 3, 4, 2, [])
    p1, p2 = fig.panels
    assert (fig.nrows, fig.ncols) == (2, 1) and len(fig.panels) == 2
    assert p1.title.startswith("Voxel: [3, 4, 2] mean=") and "median=" in p1.title and "\n" in p1.title
    assert p1.title.count("=") == 6
    np.testing.assert_allclose(p1.traces[0].y, d[2, 3, 1, JUNK:JUNK + (T - JUNK)])
    assert p2.title == "Voxel: [3 4 2]" and len(p2.traces[0].x) == (T - JUNK) // 2


def test_interrogator_roi_panel_drops_the_junk_frames(sess, monkeypatch):
    """timeSeriesStatsPlot.m computes the ROI's Mean/Median/STD -- and plots it and its FFT --
    over every frame, junk frames included, while the voxel panel and the overlays drop them.
    The port drops them for the ROI too (docs/differences.md, "Fixed on purpose")."""
    from mrpytools.core.validate import isroi
    from mrpytools.core.view import view_set
    from mrpytools.io.matfile import MatStruct
    from mrpytools.plot import interrogators as itg
    v, d = sess
    time_series_stats(v, default_params=True)
    view_set(v, "newROI", isroi(MatStruct(name="r", coords=np.ones((4, 1)), xform=np.eye(4),
                                          voxelSize=np.ones((1, 3)), color="red"))[1])
    ts = d.reshape(-1, T)[2:7].astype(float)            # 5 voxels without NaNs, every frame
    ts[:, :JUNK] += 1000.0                              # pre-steady-state frames, far brighter
    monkeypatch.setattr(itg, "load_roi_tseries",
                        lambda v, n, scan, group: MatStruct(name="r", n=5.0, tSeries=ts))
    fig = time_series_stats_plot(v, 1, 1, 3, 4, 2, [MatStruct(name="r")])
    by_pos = {(p.row, p.col): p for p in fig.panels}
    mean = ts[:, JUNK:].mean(axis=0)
    assert ("STD: %f mean/std: %f" % (np.std(mean, ddof=1), mean.mean() / np.std(mean, ddof=1))
            in by_pos[(0, 1)].title)
    np.testing.assert_allclose(by_pos[(0, 1)].traces[0].y, mean)
    assert len(by_pos[(1, 1)].traces[0].x) == (T - JUNK) // 2
