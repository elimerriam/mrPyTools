"""Spike detection and Display EPI Images against MATLAB, using validation/reference_spikes.mat.

Run ``spikes_check`` in MATLAB first (validation/spikes_check.m: mrTools' own calcSpikeInfo --
copied at run time out of mlrSpikeDetector.m, which would save into the session --, the figure
mlrSpikeDetector draws for a stored spikeInfo, and mlrDisplayEPI's composed images for a volume
the script makes and for Raw scans of the 7T session; read-only). Every test here skips while the
reference file is absent (suite 'spikes' of tests/_reference.py).
"""

import numpy as np
import pytest

from _reference import reference
from mrpytools.analysis import spikes as A
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import as_list, is_empty
from mrpytools.plot import epi as E
from mrpytools.plot import spikes as S

pytestmark = pytest.mark.matlab_reference("spikes")

RTOL = 1e-9            # z values and max z (FFT, mean and std summed in another order)


@pytest.fixture(scope="module")
def ref():
    return reference("spikes")


@pytest.fixture(autouse=True)
def matlab_prefs(ref):
    """The preferences MATLAB ran with (ref.prefs): loadTSeries' defaultPrecision -- the files
    are then read in the same precision -- and interpMethod. (conftest gives each test fresh
    preferences, so this lasts one test.)"""
    from mrpytools.core import prefs
    p = ref.get("prefs")
    for name in ("defaultPrecision", "interpMethod"):
        if p is not None and name in p and not is_empty(p[name]):
            prefs.set_pref(name, str(p[name]))


def _single(ref) -> bool:
    prefs = ref.get("prefs")
    return prefs is not None and str(prefs.get("defaultPrecision", "double")) == "single"


def _cells(x):
    if x is None:
        return []
    return as_list(x) if isinstance(x, np.ndarray) and x.dtype == object else [x]


def _vec(x):
    return np.zeros(0) if x is None or is_empty(x) else np.ravel(np.asarray(x, dtype=float),
                                                                 order="F")


def _text(x) -> str:
    """A MATLAB title: a string, or a cell of lines."""
    return "\n".join(str(s) for s in _cells(x)) if not isinstance(x, str) else x


def _case(ref, name):
    for c in _cells(ref.spikes):
        if c.name == name:
            return c
    pytest.skip(f"no case {name!r} in reference_spikes.mat")


def _open(c, er_session_dir, session_dir):
    """A view on the case's session, its scan's junk frames and frames as the script set them
    (in memory)."""
    close_session()
    open_session(session_dir if c.name.startswith("averages") else er_session_dir)
    v = new_view()
    g = int(np.ravel(c.group)[0])
    if not is_empty(c.get("junk")):
        sp = mlr.groups[g - 1].scanParams[int(c.scan) - 1]
        sp.junkFrames = float(np.ravel(c.junk)[0])
        sp.nFrames = float(np.ravel(c.nFrames)[0])
    return v, g


def _components(info):
    """{(frame, slice, linear index): z} of every component of every spike."""
    out = {}
    t, s = A.spike_rows(info, "time"), A.spike_rows(info, "slice")
    for k in range(A.spike_count(info)):
        loc = A.spike_locations(info, k + 1)
        for lin, z in zip(_vec(loc.linear), _vec(loc.zValue)):
            out[(int(t[k]), int(s[k]), int(lin))] = float(z)
    return out


SPIKE_CASES = ["raw1", "raw1median", "raw2junk", "averages1"]


@pytest.mark.parametrize("name", SPIKE_CASES)
def test_calc_spike_info_matches_matlab(ref, name, er_session_dir, request):
    """Every field of calcSpikeInfo's spikeInfo: the same spikes and components, in the same
    order (a component may differ only where its z value is the criterion to within the
    comparison's tolerance -- 1e-8, or ten times the single-precision tolerance), z values,
    slice means (single) and max z."""
    c = _case(ref, name)
    session_dir = request.getfixturevalue("session_dir") if name.startswith("averages") else None
    v, g = _open(c, er_session_dir, session_dir)
    try:
        want = c.info
        crit = float(np.ravel(c.criterion)[0])
        got = A.calc_spike_info(v, int(c.scan), g, {"criterion": crit,
                                                     "useMedian": int(np.ravel(c.useMedian)[0])})
        np.testing.assert_array_equal(_vec(got.dim), _vec(want.dim))
        assert got.filename == want.filename and got.criterion == crit
        assert (got.scanNum, got.groupNum) == (float(c.scan), float(g))
        tol = 1e-5 if _single(ref) else RTOL
        band = max(1e-8, 10 * tol)                    # around the criterion
        mine, theirs = _components(got), _components(want)
        odd = set(mine) ^ set(theirs)
        border = [k for k in odd if abs((mine.get(k, theirs.get(k)) - crit) / crit) > band]
        assert not border, (f"{len(border)} components differ beyond the criterion's rounding, "
                            f"e.g. {sorted(border)[:5]}")
        common = sorted(set(mine) & set(theirs))
        z1, z2 = np.array([mine[k] for k in common]), np.array([theirs[k] for k in common])
        np.testing.assert_allclose(z1, z2, rtol=tol)
        if not odd:                                   # the same spikes: compare as stored
            for f in ("n", "slice", "time", "numspikes", "meanZvalue"):
                np.testing.assert_allclose(_vec(got[f]), _vec(want[f]), rtol=tol, err_msg=f)
        want_sm = np.asarray(want.sliceMeans, dtype=np.float32)
        assert got.sliceMeans.dtype == np.float32 and got.sliceMeans.shape == want_sm.shape
        np.testing.assert_allclose(got.sliceMeans, want_sm, rtol=3e-7 if not _single(ref) else 1e-5)
        mz, wz = np.asarray(got.maxZvalue), np.asarray(want.maxZvalue, dtype=float)
        assert np.array_equal(np.isnan(mz), np.isnan(wz))
        np.testing.assert_allclose(mz, wz, rtol=tol, atol=1e-12, equal_nan=True)
        print(f"{name}: {int(got.n)} spikes, {len(common)} components equal, {len(odd)} on the "
              f"criterion; max |z| difference {np.abs(z1 - z2).max() if z1.size else 0:.2e}")
    finally:
        close_session()


def _box_centres(trace):
    """The centres of the squares of a box trace (5 points each, NaN between)."""
    x, y = np.asarray(trace.x, float), np.asarray(trace.y, float)
    out = set()
    for i in range(0, x.size, 6):
        out.add((round(float(x[i]) + 0.5, 6), round(float(y[i]) + 0.5, 6)))
    return out


def _gray_levels(got, want, what):
    """imageg's 0-255 images: the same NaNs and levels, but for a rare pixel one level off
    where MATLAB's ``.^0.5`` and numpy's power round a value on a level boundary differently."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape, f"{what}: {got.shape} != {want.shape}"
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{what}: NaNs differ"
    diff = np.abs(np.nan_to_num(got) - np.nan_to_num(want))
    off = int(np.count_nonzero(diff))
    assert diff.max() <= 1 and off <= max(2, diff.size // 1000), \
        f"{what}: {off} pixels differ, by up to {diff.max()}"


def _matlab_centres(c):
    a = np.asarray(c, dtype=float).reshape(-1, 2) if c is not None and np.size(c) else \
        np.zeros((0, 2))
    return {(round(float(x), 6), round(float(y), 6)) for x, y in a}


@pytest.mark.parametrize("k", [0, 1])
def test_spike_figure_matches_matlab(ref, k, er_session_dir):
    """The figure mlrSpikeDetector draws for MATLAB's own spikeInfo (with matlab_frame and
    matlab_boxes, as MATLAB draws it): its name, the cursor and criterion, the image and FFT
    (imageg), the spike matrix with its boxes, the time series."""
    figs = _cells(ref.get("figures"))
    if k >= len(figs):
        pytest.skip("no such figure in reference_spikes.mat")
    f = figs[k]
    if f.get("error"):
        pytest.skip(f"MATLAB's figure failed in spikes_check: {f.error}")
    c = _case(ref, f.name)
    v, g = _open(c, er_session_dir, None)
    try:
        view_set(v, "spikeInfo", c.info, int(c.scan), g)
        fig = S.SpikeFigure(v, view_get(v, "spikeInfo", int(c.scan), g), matlab_frame=True,
                            matlab_boxes=True)
        spec = fig.spec()
        assert spec.name == f.figureName
        for name in ("currentSpike", "currentFrame", "currentSlice", "currentCriterion",
                     "currentSpikeNumber"):
            assert float(fig.info[name]) == float(np.ravel(f[name])[0]), name
        image, fft, ts, matrix = spec.panels
        _gray_levels(image.image.data, f.image.cdata, "image")
        assert image.title == _text(f.image.title)
        _gray_levels(fft.image.data, f.fft.cdata, "FFT")
        assert fft.title == _text(f.fft.title)
        # (the matrix is MATLAB's own maxZvalue: the figure is drawn for MATLAB's spikeInfo)
        np.testing.assert_array_equal(matrix.image.data, np.asarray(f.matrix.cdata, float))
        assert matrix.image.clim == tuple(_vec(f.matrix.clim)) and f.matrix.ydir == "normal"
        assert matrix.xlim == tuple(_vec(f.matrix.xlim))
        assert matrix.ylim == tuple(_vec(f.matrix.ylim))
        assert _box_centres(matrix.traces[0]) == _matlab_centres(f.matrix.greenBoxes)
        assert _box_centres(matrix.cursors[0]) == _matlab_centres(f.matrix.cursorBox)
        mine = _box_centres(fft.traces[0]) if fft.traces else set()
        assert mine == _matlab_centres(f.fft.greenBoxes)
        assert ts.title == _text(f.tseries.title)
        assert ts.xlim == tuple(_vec(f.tseries.xlim)) and ts.ylim == tuple(_vec(f.tseries.ylim))
        np.testing.assert_array_equal(ts.traces[-1].y, _vec(f.tseries.thickY))
        np.testing.assert_array_equal(ts.cursors[0].x, _vec(f.tseries.cursorX))
        assert len(ts.traces) + len(ts.cursors) == int(np.ravel(f.tseries.nLines)[0])
    finally:
        close_session()


def _compare_epi(d, case, single):
    params = dict(d.params)
    if case.get("params") is not None and not is_empty(case.params):
        for key in case.params.keys():
            params[key] = float(np.ravel(case.params[key])[0])
    img, title = d.compose(params)
    want = np.asarray(case.cdata, dtype=float)
    assert img.shape == want.shape, case.name
    # the same operations on the same values: equal but for rounding (a wrong clip value -- a
    # bin off -- would move every pixel)
    np.testing.assert_allclose(img, want, rtol=1e-12, atol=0.05 if single else 1e-9,
                               equal_nan=True, err_msg=case.name)
    assert title == _text(case.title), case.name


def test_display_epi_of_a_volume_matches_matlab(ref):
    """mlrDisplayEPI(data): the composed 0-255 images (hist clipping on integer values, scaling,
    montages of all slices and all frames, values beyond the volume clamped) and titles."""
    e = ref.get("epiVolume")
    if e is None or e.get("error"):
        pytest.skip(f"mlrDisplayEPI(volume) failed in spikes_check: {e.error if e else ''}")
    d = E.mlr_display_epi(np.asarray(e.volume, dtype=float), show=False)
    for case in _cells(e.cases):
        _compare_epi(d, case, False)


def test_display_epi_of_the_7t_session_matches_matlab(ref, er_session_dir):
    """mlrDisplayEPI(v) on the 7T session's Raw group: one slice, all slices, all scans, all
    frames."""
    e = ref.get("epiView")
    if e is None or e.get("error"):
        pytest.skip(f"mlrDisplayEPI(view) failed in spikes_check: {e.error if e else ''}")
    close_session()
    open_session(er_session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", int(np.ravel(ref.group)[0]))
        d = E.mlr_display_epi(v, show=False)
        for case in _cells(e.cases):
            _compare_epi(d, case, _single(ref))
    finally:
        close_session()
