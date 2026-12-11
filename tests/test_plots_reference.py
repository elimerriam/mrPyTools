"""The Plots menu against MATLAB, using validation/reference_plots.mat.

Run ``plots_check`` in MATLAB first (validation/plots_check.m: mrTools' own meanTSeries,
tseriesROI, plotMeanTSeries, plotMeanFourierAmp, dispmotioncorrect and calcDist on the example
sessions, read-only); every test here skips while the reference file is absent (suite 'plots' of
tests/_reference.py).
"""

import glob
import os

import numpy as np
import pytest

import _example_data
from _reference import reference
from mrpytools.analysis.signalproc import mean_tseries, tseries_roi
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import as_list
from mrpytools.plot import calcdist as CD
from mrpytools.plot import plots as P

pytestmark = pytest.mark.matlab_reference("plots")

TOL = 1e-10            # relative to the largest value compared


@pytest.fixture(scope="module")
def ref():
    r = reference("plots")
    global TOL
    prec = r.prefs.defaultPrecision if "prefs" in r and "defaultPrecision" in r.prefs else "double"
    if str(prec) == "single":          # the user's MATLAB reads time series in single precision
        TOL = 1e-5
    return r


def _vec(x):
    return np.ravel(np.asarray(x, dtype=float))


def _cells(x):
    return as_list(x) if isinstance(x, np.ndarray) and x.dtype == object else [x]


def _text(x):
    """A title as MATLAB's get(h,'String') returns it, as one string: MATLAB R2025b gives a
    title made from a char with a newline back as a cell of its lines (or a char matrix)."""
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    if isinstance(x, str):
        return x.replace("\r", "")
    lines = [str(e) for e in np.ravel(np.asarray(x, dtype=object))]
    return "\n".join(line.rstrip() if isinstance(x, np.ndarray) and x.dtype != object else line
                     for line in lines).replace("\r", "")


def _close(got, want, what, tol=None):
    tol = TOL if tol is None else tol
    got, want = _vec(got), _vec(want)
    assert got.shape == want.shape, f"{what}: {got.shape} != {want.shape}"
    scale = max(1.0, float(np.nanmax(np.abs(want)))) if want.size else 1.0
    err = float(np.nanmax(np.abs(got - want))) if want.size else 0.0
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{what}: NaNs differ"
    assert err <= tol * scale, f"{what}: max difference {err:.3e}"
    return err


@pytest.fixture
def example(session_dir, monkeypatch):
    """The example session as plots_check has it: the ROI of mrLastView.mat (restored by
    mrOpenWindow)."""
    from mrpytools.core.lastview import mr_open_window
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    yield v
    mlr.reset()


def _series_view(v, s):
    """The group of the reference series, with its corAnal loaded (plots_check's loadAnalysis)."""
    from mrpytools.io.session import load_analysis_file
    g = view_get(v, "groupNum", str(s.group))
    view_set(v, "curGroup", g)
    view_set(v, "newAnalysis", load_analysis_file(os.path.join(view_get(v, "dataDir"), "corAnal",
                                                               "corAnal.mat")))
    return g, [int(x) for x in _vec(s.scans)]


@pytest.mark.session
def test_mean_tseries_and_tseries_roi_match_matlab(ref, example):
    v = example
    assert view_get(v, "roiName", 1) == str(ref.roiName)
    for s in _cells(ref.series):
        g, scans = _series_view(v, s)
        got = mean_tseries(v, g, [1], scans)[0]
        for i, want in enumerate(_cells(s.meanTSeries)):
            _close(got[i], want, f"meanTSeries {s.group} scan {scans[i]}")
        got = tseries_roi(v, g, [1], scans, detrend="Linear")[0]
        for i, want in enumerate(_cells(s.tseriesROI)):
            want = np.asarray(want, dtype=float)
            assert got[i].shape == want.shape, (s.group, scans[i])      # the same voxels ...
            _close(got[i], want, f"tseriesROI {s.group} scan {scans[i]}")   # ... in its order


@pytest.mark.session
def test_plotted_mean_tseries_match_matlab(ref, example):
    v = example
    for s in _cells(ref.series):
        g, scans = _series_view(v, s)
        spec = P.plot_mean_tseries(v, g, [1], scans, show=False)
        assert spec.name == str(s.tsFigureName)
        for i, p in enumerate(spec.panels):
            _close(p.traces[0].x, _cells(s.tsX)[i], f"time {s.group} {i}")
            _close(p.traces[0].y, _cells(s.tsY)[i], f"mean tseries {s.group} {i}")
            assert p.xlim == tuple(_vec(_cells(s.tsXLim)[i]))
            assert p.title == _text(_cells(s.tsTitle)[i])


@pytest.mark.session
def test_plotted_fourier_amplitudes_match_matlab(ref, example):
    v = example
    for s in _cells(ref.series):
        g, scans = _series_view(v, s)
        spec = P.plot_mean_fourier_amp(v, g, [1], scans, show=False, detrend="Linear")
        assert spec.name == str(s.fftFigureName)
        for i, p in enumerate(spec.panels):
            what = f"{s.group} scan {scans[i]}"
            _close(p.traces[0].x, _cells(s.fftX)[i], "frequencies " + what)
            _close(p.traces[0].y, _cells(s.fftY)[i], "mean amplitude " + what)
            _close(p.traces[1].x, _cells(s.noiseX)[i], "noise frequencies " + what)
            _close(p.traces[1].y, _cells(s.noiseY)[i], "noise " + what)
            signal = _vec(_cells(s.signalY)[i])
            if signal.size:
                _close(p.traces[2].y, signal, "signal " + what)
            else:
                assert len(p.traces) == 2, what
            _close(p.ylim, _cells(s.fftYLim)[i], "y limits " + what)
            _close(p.xlim, _cells(s.fftXLim)[i], "x limits " + what)
            assert p.title == _text(_cells(s.fftTitle)[i]), what


def _surfrelax():
    """The example subject's surfRelax folder (MRPY_TEST_SURFRELAX: tests/_example_data.py) if it
    holds the left white-matter surface (*_left_WM.off), else None."""
    p = _example_data.data_path("MRPY_TEST_SURFRELAX")
    return p if p is not None and glob.glob(os.path.join(glob.escape(p), "*_left_WM.off")) \
        else None


@pytest.mark.session
def test_calc_dist_matches_matlab(ref, example):
    c = ref.calcDist
    surf = _surfrelax()
    if surf is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    v = example
    names = view_get(v, "baseNames")
    view_set(v, "curBase", names.index(str(c.base)) + 1)
    view_set(v, "baseCoordMapPath", surf)
    depth = _vec(c.corticalDepth)
    view_set(v, "corticalMinDepth", float(depth.min()))
    view_set(v, "corticalMaxDepth", float(depth.max()))
    coords = np.asarray(c.coords, dtype=float)
    for method, pts, d_want, e_want in (
            ("segments", coords, c.segmentsDijkstra, c.segmentsEuclidean),
            ("pairs", coords[:2], c.pairsDijkstra, c.pairsEuclidean),
            ("roi", coords, c.roiDijkstra, c.roiEuclidean)):
        d, e = CD.calc_dist(v, method, pts)
        _close(d, d_want, f"{method} Dijkstra", tol=1e-12)
        _close(e, e_want, f"{method} euclidean", tol=1e-12)    # (a 1 mm base: 'roi' agrees too)


@pytest.mark.session
def test_motion_correction_matrices_match_matlab(ref, er_session_dir):
    m = ref.motion
    theta = P.motion_correction_angles(np.stack([np.eye(4), _rot3(), np.diag([1.0000001] * 3 + [1])]))
    want = np.asarray(m.syntheticTheta, dtype=float)
    _close(theta.real, want[0], "synthetic angles (real)", tol=1e-12)
    _close(theta.imag, want[1], "synthetic angles (imaginary)", tol=1e-6)
    if "transforms" not in m:
        pytest.skip("plots_check ran without the event-related session")
    open_session(er_session_dir)
    try:
        v = new_view()
        g = int(np.ravel(m.group)[0])
        mats = np.stack([np.asarray(t, float) for t in as_list(view_get(v, "transforms", 1, g))])
        np.testing.assert_array_equal(mats, np.asarray(m.transforms, dtype=float))
        spec = P.dispmotioncorrect(v, 1, g, show=False)
        for k, p in enumerate(_cells(m.panels)):
            mine = spec.panels[k]
            assert tuple(_vec(p.xlim)) == mine.xlim
            styles = [str(x) for x in _cells(p.lineStyles)]
            cols = np.atleast_2d(np.asarray(p.colors, dtype=float))
            for x, y, col, style in zip(_cells(p.x), _cells(p.y), cols, styles):
                if style == ":":                               # hline(0)
                    assert mine.hlines and np.all(_vec(y) == 0)
                    continue
                t = next(t for t in mine.traces if np.allclose(t.color, col))
                _close(t.x, x, f"panel {k + 1} x")
                _close(t.y, y, f"panel {k + 1} y")
            assert mine.title == _text(p.title)
    finally:
        mlr.reset()


def _rot3():
    th = 3 * np.pi / 180
    r = np.eye(4)
    r[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    return r
