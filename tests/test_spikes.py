"""Tests for Plots > Spike detection: analysis/spikes.py (calcSpikeInfo, the dialog, the three
stages), viewGet/viewSet 'spikeinfo' and plot/spikes.py (the figure, its handlers and its
controller dialog). calcSpikeInfo is checked against a loop-for-loop transcription of the MATLAB
code on whole synthetic series and on slices of the example 7T session; the MATLAB comparison
itself is tests/test_spikes_reference.py."""

import os
import queue
import threading
import time

import numpy as np
import pytest

from mrpytools.analysis import spikes as A
from mrpytools.core import jobs as J
from mrpytools.core.mlr import mlr, open_session, close_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.core.ui import HeadlessUI
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, is_empty, loadmat, matequal
from mrpytools.io.session import SessionChangedError
from mrpytools.plot import figure as F
from mrpytools.plot import spikes as S
from mrpytools.plugins import registry as R


# ==============================================================================================
# synthetic sessions
# ==============================================================================================
def _write_session(root, datas, junks, monkeypatch, pix=(2.0, 2.0, 3.0)):
    """A session with one scan per array in ``datas`` (x, y, z, t), scan i junking junks[i]."""
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    for i, d in enumerate(datas, 1):
        pd = np.ones((8, 1))
        pd[1:4, 0] = pix
        pd[4, 0] = 1.5
        q = np.diag([*pix, 1.0])
        h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                      sform_code=1.0)
        nifti.write_nifti(os.path.join(ts, f"run{i:02d}.nii"), np.asarray(d, np.float32), h,
                          "float32")
    with monkeypatch.context() as m:              # (mrInit's warnings about the synthetic files)
        m.setattr(mlr, "warn", lambda msg: None)
        sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
        gp.update(description=[f"scan{i}" for i in range(1, len(datas) + 1)],
                  junkFrames=list(junks), nFrames=[d.shape[3] - j for d, j in zip(datas, junks)])
        mr_init(sp, gp, home_dir=root)
    open_session(root)
    return new_view()


def _spiky_data():
    """Scan 1: 10 x 12 x 3 x 30 frames (2 junk: statistics from frame 5) with a bright pixel in
    slice 2 at (post-junk) frame 12 and slice 3 at frame 20, NaNs in one voxel, a constant
    slice 1 corner. Scan 2: 14 x 8 x 2 x 26 frames (6 junk: statistics from frame 1, and more
    rows than columns, so imageg transposes) with a spike in slice 1 at frame 7."""
    rng = np.random.default_rng(7)
    d1 = 100 + 2 * rng.standard_normal((10, 12, 3, 30))
    d1[4, 6, 1, 2 + 11] += 300.0
    d1[2, 3, 2, 2 + 19] += 250.0
    d1[0, 0, 0, :] = np.nan                  # a voxel without data
    d1[9, 11, 0, :] = 50.0                   # a constant voxel
    d2 = 80 + 2 * rng.standard_normal((14, 8, 2, 26))
    d2[9, 2, 0, 6 + 6] += 280.0
    # (as the files hold them: single precision)
    return d1.astype(np.float32).astype(float), d2.astype(np.float32).astype(float)


@pytest.fixture
def spiky(tmp_path, monkeypatch):
    d1, d2 = _spiky_data()
    v = _write_session(str(tmp_path / "s"), [d1, d2], [2, 6], monkeypatch)
    yield v, (d1, d2)
    mlr.reset()


# ==============================================================================================
# calcSpikeInfo transcribed from the MATLAB code (loops as written, on a whole 4-D series)
# ==============================================================================================
def _hazen_iqr(x, axis):
    """prctile's percentiles at 100*(0.5:n-0.5)/n, interpolated: numpy's 'hazen' method."""
    q = np.percentile(x, [25, 75], axis=axis, method="hazen")
    return q[1] - q[0]


def _matlab_calc_spike_info(data4, junk, nframes, criterion, use_median=False):
    data = np.array(data4[:, :, :, junk:junk + nframes], dtype=float)
    nx, ny, nz, nt = data.shape
    slice_means = np.zeros((nz, nt))
    for s in range(nz):
        m1 = np.full((ny, nt), np.nan)
        for y in range(ny):
            for t in range(nt):
                col = data[:, y, s, t]
                col = col[~np.isnan(col)]
                if col.size:
                    m1[y, t] = col.sum() / col.size
        m2 = np.full(nt, np.nan)
        for t in range(nt):
            col = m1[:, t][~np.isnan(m1[:, t])]
            if col.size:
                m2[t] = col.sum() / col.size
        slice_means[s] = 100 * m2 / (m2.sum() / nt)
    start = min(5, nt) if junk < 5 else 1
    data = data[:, :, :, start - 1:]
    for i in range(data.shape[3]):
        for j in range(nz):
            this = data[:, :, j, i].copy()
            ok = ~np.isnan(this)
            this[~ok] = this[ok].sum() / ok.sum() if ok.any() else np.nan
            data[:, :, j, i] = np.abs(np.fft.fftshift(np.fft.fft2(this)))
    n = data.shape[3]
    if use_median:
        centre = np.median(data, axis=3)
        spread = _hazen_iqr(data, 3)
    else:
        centre = data.sum(axis=3) / n
        spread = np.sqrt(((data - centre[..., None]) ** 2).sum(axis=3) / (n - 1))
    out = {"slice": [], "time": [], "numspikes": [], "x": [], "y": [], "linear": [], "z": [],
           "meanZ": []}
    for i in range(n):
        data[:, :, :, i] = data[:, :, :, i] - centre
        for s in range(nz):
            above = data[:, :, s, i] > criterion * spread[:, :, s]
            lin = np.flatnonzero(above.ravel(order="F"))          # find(): down the columns
            if lin.size:
                x, y = lin % nx, lin // nx
                z = np.array([data[a, b, s, i] / spread[a, b, s] for a, b in zip(x, y)])
                out["slice"].append(s + 1)
                out["time"].append(start + i)
                out["numspikes"].append(lin.size)
                out["x"].append(x + 1)
                out["y"].append(y + 1)
                out["linear"].append(lin + 1)
                out["z"].append(z)
                out["meanZ"].append(z.mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = data / spread[..., None]
    maxz = np.zeros((nz, nt))
    for s in range(nz):
        for i in range(n):
            r = ratio[:, :, s, i]
            r = r[~np.isnan(r)]
            maxz[s, start - 1 + i] = r.max() if r.size else np.nan
    out.update(sliceMeans=slice_means, maxZvalue=maxz, dim=(nx, ny, nz, nt), start=start)
    return out


def _vec(x):
    return np.zeros(0) if x is None else np.ravel(np.asarray(x, dtype=float), order="F")


def _check_against_matlab_loops(info, ref, *, rtol=1e-11):
    assert tuple(_vec(info.dim).astype(int)) == ref["dim"]
    assert info.n == len(ref["slice"])
    np.testing.assert_array_equal(_vec(info.slice), ref["slice"])
    np.testing.assert_array_equal(_vec(info.time), ref["time"])
    np.testing.assert_array_equal(_vec(info.numspikes), ref["numspikes"])
    for k in range(int(info.n)):
        loc = A.spike_locations(info, k + 1)
        for f, name in (("x", "x"), ("y", "y"), ("linear", "linear")):
            np.testing.assert_array_equal(_vec(loc[f]), ref[name][k])
        np.testing.assert_allclose(_vec(loc.zValue), ref["z"][k], rtol=rtol)
    np.testing.assert_allclose(_vec(info.meanZvalue), ref["meanZ"], rtol=rtol)
    assert info.sliceMeans.dtype == np.float32
    np.testing.assert_allclose(info.sliceMeans, ref["sliceMeans"].astype(np.float32), rtol=1e-6)
    assert np.array_equal(np.isnan(info.maxZvalue), np.isnan(ref["maxZvalue"]))
    np.testing.assert_allclose(info.maxZvalue, ref["maxZvalue"], rtol=rtol, equal_nan=True)


@pytest.mark.parametrize("use_median", [False, True])
def test_calc_spike_info_follows_the_matlab_loops(spiky, use_median):
    """Slice by slice, the same spikes (frame-major order, MATLAB's find order within a frame),
    z values, slice means and max z as the whole-series loops of calcSpikeInfo; frames 1-4
    skipped (2 junk frames), statistics from frame 1 with 6 junk frames."""
    v, (d1, d2) = spiky
    for scan, data, junk in ((1, d1, 2), (2, d2, 6)):
        info = A.calc_spike_info(v, scan, 1, {"criterion": 4.0, "useMedian": int(use_median)})
        ref = _matlab_calc_spike_info(data, junk, data.shape[3] - junk, 4.0, use_median)
        _check_against_matlab_loops(info, ref)
        assert ref["start"] == (5 if junk < 5 else 1)
        assert np.all(info.maxZvalue[:, :ref["start"] - 1] == 0)
    info = A.calc_spike_info(v, 1, 1, {"criterion": 4.0})
    found = {(int(s), int(t)) for s, t in zip(_vec(info.slice), _vec(info.time))}
    assert found >= {(2, 12), (3, 20)}                       # the planted spikes


def test_spike_info_is_shaped_as_matlab_stores_it(spiky):
    """The fields in MATLAB's order and with MATLAB's shapes as the MAT reader returns them: one
    spike -> scalars, x/y/linear columns, zValue a row, no spike -> [] and an empty cell."""
    v, _ = spiky
    info = A.calc_spike_info(v, 1, 1, {"criterion": 4.0, "useMedian": 0})
    assert list(info.keys()) == ["scanNum", "groupNum", "filename", "dim", "n", "slice", "time",
                                 "numspikes", "spikelocs", "criterion", "sliceMeans",
                                 "meanZvalue", "maxZvalue"]
    assert info.filename == "run01.nii" and info.scanNum == 1.0 and info.groupNum == 1.0
    assert info.dim.shape == (1, 4) and info.slice.shape == (1, int(info.n))
    assert info.spikelocs.shape == (1, int(info.n)) and info.spikelocs.dtype == object
    loc = A.spike_locations(info, 1)
    assert list(loc.keys()) == ["x", "y", "linear", "zValue"]
    if np.size(loc.x) > 1:
        assert loc.x.shape[1] == 1 and loc.zValue.shape[0] == 1
    none = A.calc_spike_info(v, 1, 1, {"criterion": 1e6})
    assert none.n == 0 and none.slice is None and none.time is None and none.meanZvalue is None
    assert none.spikelocs.shape == (0, 0)
    one = A.spike_info_from_slices(
        [A.SliceSpikes(np.ones(6), np.zeros(2), [(5, np.array([3]), np.array([2]),
                                                  np.array([15]), np.array([7.5]))], 5)],
        scan_num=1, group_num=1, filename="f", dims=(6, 4, 1), n_frames=6, criterion=4.0,
        messages=J.Messages())
    assert one.slice == 1.0 and one.time == 5.0 and one.numspikes == 1.0
    assert A.spike_locations(one, 1).x == 3.0 and A.spike_locations(one, 1).zValue == 7.5
    assert one.meanZvalue == 7.5


def test_messages_and_missing_scan(spiky, headless_ui):
    v, _ = spiky
    info = A.calc_spike_info(v, 1, 1, {"criterion": 4.0})
    line = "======================================================"
    assert headless_ui.messages[-3:] == [
        line, "(mlrSpikeDetector) Found %i spikes at z>4.00 in scan 1, group 1" % info.n, line]
    A.calc_spike_info(v, 1, 1, {"criterion": 1e6})
    assert headless_ui.messages[-1] == "(mlrSpikeDetector) No spikes in scan 1, group 1"
    job = A.SpikeJob(group_name="Raw", group_num=1, scans=[A.SpikeScan(3)], criterion=4.0)
    out = A.compute_spike_detector(job, lambda f=None, t=None: None, J.never_cancelled)
    assert out.infos == {3: None}
    assert job.messages.items == [("disp", "(mlrSpikeDetector) Could not find scan 3 in group 1")]


def test_statistics_helpers():
    rng = np.random.default_rng(3)
    x = rng.random((9, 4, 3))
    x[2, 1, 0] = np.nan
    x[:, 3, 2] = np.nan                       # a column without values
    q = A.prctile(x, [10, 25, 50, 75, 99], axis=0)
    for i in range(4):
        for j in range(3):
            col = x[:, i, j][~np.isnan(x[:, i, j])]
            want = np.percentile(col, [10, 25, 50, 75, 99], method="hazen") if col.size else \
                np.full(5, np.nan)
            np.testing.assert_allclose(q[:, i, j], want, rtol=1e-14, equal_nan=True)
    np.testing.assert_allclose(A.iqr(x[:, :3, :2], axis=0),
                               np.nanpercentile(x[:, :3, :2], 75, axis=0, method="hazen")
                               - np.nanpercentile(x[:, :3, :2], 25, axis=0, method="hazen"),
                               rtol=1e-13)
    assert A.prctile(np.array([1.0, 2.0]), 0) == 1.0 and A.prctile(np.array([1.0, 2.0]), 100) == 2.0
    m = A.nanmean(np.array([[1.0, np.nan], [3.0, np.nan]]), axis=0)
    assert m[0] == 2.0 and np.isnan(m[1])
    assert A.start_frame(0, 168) == 5 and A.start_frame(4, 3) == 3 and A.start_frame(5, 10) == 1


def test_spike_detector_dialog(spiky, headless_ui, monkeypatch):
    """criterion, useMedian and the scans to include (only the current scan at first; none:
    nothing to do); the include row reads numbers and ranges, and says what it ignored."""
    v, _ = spiky
    p = A.spike_detector_params(v, 1, 2)
    assert p == {"criterion": 4.0, "useMedian": 0, "include": [0, 1], "scanList": [2]}
    call = headless_ui.calls_to("params_dialog")[-1]
    assert call.args[0] == "mlrSpikeDetector params" and call.kwargs["modal"] is True
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda t, info, d=None, **k: dict(d, include="2 1 7", useMedian=1,
                                                          criterion=6.5))
    with pytest.warns(UserWarning, match=r"include: ignored '7' \(the scans are 1 to 2\)"):
        assert A.spike_detector_params(v, 1, 1) == {"criterion": 6.5, "useMedian": 1,
                                                    "include": [1, 1], "scanList": [1, 2]}
    for text, scans in (("1:2", [1, 2]), ("[1, 2]", [1, 2]), ("2 : 2", [2]), ("2;1", [1, 2])):
        monkeypatch.setattr(headless_ui, "params_dialog",
                            lambda *a, _t=text, **k: dict(criterion=4.0, include=_t))
        assert A.spike_detector_params(v, 1, 1)["scanList"] == scans, text
    # inf, nan and words crashed int(); now they are ignored with a warning
    for text in ("inf", "nan", "two", "0", "1.5", "3:1"):
        monkeypatch.setattr(headless_ui, "params_dialog",
                            lambda *a, _t=text, **k: dict(criterion=4.0, include=_t))
        with pytest.warns(UserWarning, match="include: ignored"):
            assert A.spike_detector_params(v, 1, 1) is None, text
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: dict(include=""))
    assert A.spike_detector_params(v, 1, 1) is None
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    assert A.spike_detector_params(v, 1, 1) is None


def test_parse_scan_list():
    """str2num's reading of the include row: numbers, a:b and a:d:b ranges (MATLAB's colon),
    brackets/commas/semicolons as separators; what names no scan is returned as typed."""
    assert A.parse_scan_list("1:3", 5) == ([1, 2, 3], [])
    assert A.parse_scan_list(" 1 : 2 : 5 ", 5) == ([1, 3, 5], [])
    assert A.parse_scan_list("[4, 2;2]", 5) == ([2, 4], [])
    assert A.parse_scan_list("inf nan Inf:3 x 0 6 2.5", 5) == ([], ["inf", "nan", "Inf:3", "x",
                                                                    "0", "6", "2.5"])
    assert A.parse_scan_list("4:7", 5) == ([4, 5], ["4:7"])        # partly out of range
    assert A.parse_scan_list("", 5) == ([], []) and A.parse_scan_list(None, 5) == ([], [])


# ==============================================================================================
# the three stages
# ==============================================================================================
class _Forbidden:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise AssertionError(f"compute used {self._name}.{attr}")

    def __call__(self, *a, **k):
        raise AssertionError(f"compute called {self._name}")


def test_compute_touches_neither_mlr_nor_the_view(spiky, monkeypatch):
    """compute in a worker thread with mlr, view_get, view_set and get_pref unusable gives the
    single-call result bit for bit."""
    v, _ = spiky
    params = {"criterion": 4.0, "useMedian": 0, "scanList": [1, 2]}
    job = A.prepare_spike_detector(v, params, group_num=1, scan_num=1, save=False)
    want = A.compute_spike_detector(job, lambda f=None, t=None: None, J.never_cancelled)
    job2 = A.prepare_spike_detector(v, params, group_num=1, scan_num=1, save=False)
    box = {}
    with pytest.MonkeyPatch.context() as mp:
        for name in ("mlr", "view_get", "view_set", "get_pref"):
            mp.setattr(A, name, _Forbidden(name))

        def work():
            try:
                box["out"] = A.compute_spike_detector(job2, lambda f=None, t=None: None,
                                                      J.never_cancelled)
            except BaseException as e:  # noqa: BLE001
                box["error"] = e
        t = threading.Thread(target=work)
        t.start()
        t.join(60)
    assert "error" not in box, box.get("error")
    for s in (1, 2):
        assert matequal(box["out"].infos[s], want.infos[s])


def test_cancel_after_the_first_slice_installs_nothing(spiky):
    v, _ = spiky
    job = A.prepare_spike_detector(v, {"criterion": 4.0, "scanList": [1]}, group_num=1)
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 1
    with pytest.raises(J.Cancelled):
        A.compute_spike_detector(job, lambda f=None, t=None: None, cancelled)
    assert len(calls) == 2 and view_get(v, "spikeInfo", 1, 1) is None


def test_install_stores_saves_and_shows(spiky, headless_ui):
    """mlrSpikeDetector without stored spike information: the dialog, calcSpikeInfo for the
    included scans, viewSet 'spikeInfo' for each, saveSession (mrSession.mat then holds them as
    MATLAB stores them), the figure of the scan asked for -- or of the first included scan."""
    v, (d1, _) = spiky
    params = {"criterion": 4.0, "useMedian": 0, "include": [0, 1], "scanList": [2]}
    out = S.mlr_spike_detector(v, 1, 1, params=params)
    assert out.scanNum == 2.0                   # scan 1 was not included: the first included
    assert view_get(v, "spikeInfo", 1, 1) is None and view_get(v, "spikeInfo", 2, 1).n == out.n
    saved = loadmat(os.path.join(mlr.home_dir, "mrSession.mat"))
    stored = saved["groups"][0].auxParams[1].spikeinfo
    assert matequal(stored, out)
    assert headless_ui.figures[-1].spec.name == "Spike Detector - Raw:2 scan2 (run02.nii)"
    dlg = headless_ui.calls_to("params_dialog")[-1]
    assert dlg.args[0] == "mlrSpikeDetector" and dlg.kwargs["modal"] is False
    # stored now: shown without asking or computing again
    n = len(headless_ui.calls_to("params_dialog"))
    again = S.mlr_spike_detector(v, 2, 1)
    assert matequal(again, out)
    assert [c.args[0] for c in headless_ui.calls_to("params_dialog")[n:]] == ["mlrSpikeDetector"]
    # dispfigs=0
    figures = len(headless_ui.figures)
    S.mlr_spike_detector(v, 2, 1, dispfigs=False)
    assert len(headless_ui.figures) == figures


def test_a_changed_session_file_stops_the_save(spiky, headless_ui):
    """saveSession's second-writer guard: another program changed mrSession.mat -- the headless
    answer is Cancel, and SessionChangedError propagates out of the install stage."""
    v, _ = spiky
    path = os.path.join(mlr.home_dir, "mrSession.mat")
    with open(path, "ab") as f:
        f.write(b"\0" * 16)                     # (a change: the bytes after the header differ)
    with pytest.raises(SessionChangedError):
        S.mlr_spike_detector(v, 1, 1, params={"criterion": 4.0, "include": [1, 0],
                                              "scanList": [1]})
    assert view_get(v, "spikeInfo", 1, 1) is not None       # (in memory, as the guard says)


class _Loop:
    def __init__(self):
        self.q = queue.Queue()

    def post(self, fn):
        self.q.put(fn)

    def run_until(self, done, timeout=30):
        deadline = time.monotonic() + timeout
        while not done():
            if time.monotonic() > deadline:
                raise TimeoutError("the job did not end")
            try:
                fn = self.q.get(timeout=0.05)
            except queue.Empty:
                continue
            fn()


def test_menu_item_computes_in_the_background(spiky, headless_ui):
    """Plots > Spike detection with the GUI's job runner (here the Qt-free JobRunner): the
    started job comes back at once, the progress bar is cancellable, and the figure opens when
    the result is installed; the item is registered as a background command that stays usable
    while another job runs (concurrent): a stored spikeInfo is shown, computing is refused with
    a warning before the dialog."""
    v, _ = spiky
    entry = R.menu_entry("plotSpikeDetection")
    assert entry.background and entry.concurrent and entry.run is not None
    loop, states = _Loop(), []
    runner = J.JobRunner(loop.post, on_state=lambda task, s, m: states.append(s), min_interval=0)
    job = entry.call(v, runner=runner)
    assert J.is_background_job(job) and entry.done_text(job) is None
    loop.run_until(lambda: not runner.busy)
    assert states == ["started", "finished"]
    assert headless_ui.calls_to("progress")[-1].args == ("Spike detection",)
    assert view_get(v, "spikeInfo", 1, 1) is not None
    assert headless_ui.figures[-1].spec.name.startswith("Spike Detector - Raw:1")
    # another job runs: scan 1's stored spikeInfo is shown; scan 2 would compute: refused
    busy = type("Busy", (), {"busy": True,
                             "job": type("J", (), {"task": type("T", (), {"title": "GLM analysis"})})})()
    n_dialogs = len(headless_ui.calls_to("params_dialog"))
    view_set(v, "curScan", 1)
    out = entry.call(v, runner=busy)
    assert out is not None and out.scanNum == 1.0
    assert headless_ui.figures[-1].spec.name.startswith("Spike Detector - Raw:1")
    view_set(v, "curScan", 2)
    n_dialogs = len(headless_ui.calls_to("params_dialog"))
    with pytest.warns(UserWarning, match="GLM analysis is still running"):
        assert entry.call(v, runner=busy) is None
    assert len(headless_ui.calls_to("params_dialog")) == n_dialogs      # no dialog for nothing
    with pytest.raises(J.JobBusy):
        S.mlr_spike_detector(v, 2, 1, runner=busy)


def test_figure_reads_scans_without_total_frames(spiky, headless_ui):
    """A scan whose scanParams lack totalFrames (viewGet gives []): the image is read with
    junkFrames + nFrames as the file's frame count, as the computation's prepare stage does
    (read_tseries was handed None and failed)."""
    v, (d1, _) = spiky
    view_set(v, "spikeInfo", A.calc_spike_info(v, 1, 1, {"criterion": 4.0}), 1, 1)
    sp = mlr.groups[0].scanParams[0]
    sp.totalFrames = None
    assert is_empty(view_get(v, "totalFrames", 1, 1))
    fig = S.SpikeFigure(v, view_get(v, "spikeInfo", 1, 1))
    t, s = int(fig.info.currentFrame), int(fig.info.currentSlice)
    np.testing.assert_array_equal(fig.read_image(), d1[:, :, s - 1, 2 + t - 1].astype(np.float32))
    assert len(fig.spec().panels) == 4


# ==============================================================================================
# viewGet / viewSet 'spikeinfo'
# ==============================================================================================
def test_viewget_spikeinfo_checks_the_tseries_file(spiky):
    v, _ = spiky
    assert view_get(v, "spikeInfo", 1, 1) is None
    info = MatStruct(filename="run01.nii", n=0.0)
    view_set(v, "spikeInfo", info, 1, 1)
    got = view_get(v, "spikeInfo", 1, 1)
    assert matequal(got, info) and got is not mlr.groups[0].auxParams[0].spikeinfo
    assert view_get(v, "spikeInfo", 2, 1) is None          # (the field exists, empty there)
    view_set(v, "spikeInfo", MatStruct(filename="other.nii"), 2, 1)
    assert view_get(v, "spikeInfo", 2, 1) is None          # computed for another file
    view_set(v, "spikeInfo", MatStruct(n=1.0), 2, 1)        # (no filename: not checked)
    assert view_get(v, "spikeInfo", 2, 1).n == 1.0
    assert view_get(v, "spikeInfo", 9, 1) is None and view_get(v, "spikeInfo", 0, 1) is None
    view_set(v, "curScan", 1)
    assert view_get(v, "spikeInfo").filename == "run01.nii"   # current scan and group


# ==============================================================================================
# the figure
# ==============================================================================================
@pytest.fixture
def shown(spiky, headless_ui):
    """Spike information for both scans (criterion 4, stored, not saved) and the figure of scan
    1 with its controller."""
    v, data = spiky
    for s in (1, 2):
        view_set(v, "spikeInfo", A.calc_spike_info(v, s, 1, {"criterion": 4.0}), s, 1)
    fig = S.show_spike_figure(v, view_get(v, "spikeInfo", 1, 1))
    return v, data, fig


def test_figure_layout_and_first_spike(shown, headless_ui):
    """initSpikeFigure: the cursor on the first spike, the four panels on the 4 x 5 grid, the
    spike matrix gray from 0 to 8 with slice 1 at the bottom and a colorbar under it, boxes
    around the spikes over the criterion and the magenta cursor, the slices' mean time courses
    with the current one thick, the image and its FFT through imageg."""
    v, (d1, _), fig = shown
    info = fig.info
    t1, s1 = A.spike_rows(info, "time")[0], A.spike_rows(info, "slice")[0]
    assert (info.currentSpike, info.currentFrame, info.currentSlice) == (1.0, t1, s1)
    assert info.currentCriterion == 4.0 and info.currentSpikeNumber == info.n
    spec = headless_ui.figures[-1].spec
    assert (spec.nrows, spec.ncols) == (4, 5) and spec.interactive
    image, fft, ts, matrix = spec.panels
    assert [(p.row, p.col, p.rowspan, p.colspan) for p in spec.panels] == \
        [(0, 3, 2, 2), (2, 3, 2, 2), (0, 0, 1, 3), (1, 0, 3, 3)]
    assert matrix.image.clim == (0.0, 8.0) and matrix.ydir == "normal"
    assert matrix.colorbar.location == "southoutside"
    assert matrix.colorbar.label == "Max FFT Z value in Slice/Frame"
    assert matrix.xlim == (0.5, 30 - 2 + 0.5) and matrix.ylim == (0.5, 3.5)
    np.testing.assert_array_equal(matrix.image.data, info.maxZvalue)
    (green,) = matrix.traces
    (cursor,) = matrix.cursors                              # moved in place by a window
    assert np.isnan(green.x).sum() == info.n - 1             # one square per spike
    assert cursor.color == (1.0, 0.0, 1.0) and cursor.width == 3.0
    np.testing.assert_allclose(np.nanmin(cursor.x), t1 - 0.5)
    assert ts.title.startswith("%i spikes found at z>4.0)\n" % info.n)
    sm = np.asarray(info.sliceMeans, float)
    ylim = (np.floor(sm.min()), np.ceil(sm.max()))
    assert ts.xlim == (0.0, 28.0) and not ts.vlines
    (line,) = ts.cursors                                    # plot([1 1], tSeriesYlim, 'k')
    assert line.x.tolist() == [1.0, 1.0] and tuple(line.y) == ylim and line.color == (0, 0, 0)
    assert ts.traces[-1].width == 2.0 and len(ts.traces) == 3
    assert ts.texts[0].text.startswith("Slices: 1 2 3")
    assert ts.ylim == ylim
    frame = d1[:, :, int(s1) - 1, 2 + int(t1) - 1]          # junk 2: file frame 2 + t
    want, transposed = S.imageg(frame)
    assert not transposed
    np.testing.assert_array_equal(image.image.data, want)
    assert image.title == "Slice %i, Frame %i\n(Normalized intensity values)" % (s1, t1)
    data = np.where(np.isnan(frame), np.nanmean(frame), frame)
    np.testing.assert_array_equal(fft.image.data,
                                  S.imageg(np.abs(np.fft.fftshift(np.fft.fft2(data))))[0])
    assert fft.title == "FFT\nComponents highlighted in green: z>4.00"
    loc = A.spike_locations(info, 1)
    centres = (np.ravel(loc.y) , np.ravel(loc.x))           # MATLAB: component (x, y) at (y, x)
    boxes = fft.traces[0]
    np.testing.assert_allclose(np.sort(boxes.x[0::6] + 0.5), np.sort(centres[0]))


def test_clicks_keys_and_the_cursor(shown, headless_ui):
    v, _, fig = shown
    h = headless_ui.figures[-1]
    old = h.spec
    assert h.click(0, 3.0, 1.0) is None                     # (not the matrix)
    new = h.click(3, 7.4, 2.6)                              # frame 7, slice 3
    assert (fig.info.currentFrame, fig.info.currentSlice) == (7.0, 3.0)
    assert new.panels[0].title.startswith("Slice 3, Frame 7")
    assert h.click(3, 40.0, 1.0) is None                    # outside the matrix
    h.key("left")
    h.key("up")                                             # (clamped at 3 slices)
    assert (fig.info.currentFrame, fig.info.currentSlice) == (6.0, 3.0)
    for _ in range(40):
        h.key("right")
    assert fig.info.currentFrame == 28.0
    assert h.key("q") is None
    # the spike under the cursor becomes the current one
    t, s = A.spike_rows(fig.info, "time"), A.spike_rows(fig.info, "slice")
    k = len(t)
    h.click(3, t[k - 1], s[k - 1])
    assert fig.info.currentSpike == float(k)
    # moving over the matrix moves the time-series cursor: only that panel is new, and only in
    # its cursor (a window moves the line instead of redrawing the 50-odd traces)
    before = h.spec
    moved = h.move(3, 11.2, 1.0)
    assert moved.panels[2].cursors[0].x.tolist() == [11.0, 11.0]
    assert all(moved.panels[i] is before.panels[i] for i in (0, 1, 3))
    assert moved.panels[2] is not before.panels[2]
    assert F.cursors_only(before.panels[2], moved.panels[2])
    assert moved.panels[2].traces is before.panels[2].traces
    assert h.move(3, 11.4, 1.0) is None                     # the same frame: nothing to redraw
    assert h.move(2, 15.0, -1e9) is None                    # below the time-series limits
    assert h.move(2, 15.0, np.mean(fig._ylim_now)).panels[2].cursors[0].x[0] == 15.0
    assert h.move(0, 5.0, 5.0) is None
    assert old is not h.spec
    # a key moves the magenta box of the matrix in place (its image and boxes stay)
    before = h.spec
    h.key("left")
    after = h.spec
    assert F.cursors_only(before.panels[3], after.panels[3])
    assert after.panels[3].image is before.panels[3].image
    assert after.panels[0] is not before.panels[0]          # a new frame: a new image


def test_criterion_and_the_controller(shown, headless_ui):
    """spikePlotCallback: a higher criterion keeps fewer boxes and rebuilds the dialog (its popup
    shows the new count); another scan stores this one's spikeInfo -- with the current
    criterion and cursor -- and shows the other's."""
    v, _, fig = shown
    labels = S.controller_labels(v, fig.info)
    assert labels[0].startswith("1: scan1 (%i spikes at z>4.00)" % fig.info.n)
    assert len(labels) == 2 and labels[1].startswith("2: scan2 (")
    rows = fig.controller_info()
    assert rows[2][1] == 4.0 and "minmax=[4.0 inf]" in rows[2]
    before = len(headless_ui.calls_to("params_dialog"))
    # a criterion between the spikes' largest z values: fewer boxes
    peaks = sorted(float(np.max(A.spike_locations(fig.info, k).zValue))
                   for k in range(1, int(fig.info.n) + 1))
    crit = (peaks[0] + peaks[-1]) / 2
    assert peaks[0] < crit < peaks[-1]
    fig.controller_callback({"scanNum": labels[0], "criterion": crit})
    assert fig.info.currentCriterion == crit
    assert fig.info.currentSpikeNumber == sum(p > crit for p in peaks) < fig.info.n
    assert len(headless_ui.calls_to("params_dialog")) == before + 1      # rebuilt
    assert S.controller_labels(v, fig.info)[0].endswith(
        "(%i spikes at z>%.2f)" % (fig.info.currentSpikeNumber, crit))
    assert headless_ui.figures[-1].spec.panels[2].title.startswith(
        "%i spikes found" % fig.info.currentSpikeNumber)
    # another scan
    fig.controller_callback({"scanNum": labels[1], "criterion": 4.0})
    stored = view_get(v, "spikeInfo", 1, 1)
    assert stored.currentCriterion == crit and "currentSpikeNumber" in stored
    assert fig.scan_num == 2 and headless_ui.figures[-1].spec.name.startswith(
        "Spike Detector - Raw:2 scan2")
    # back to scan 1: its stored criterion and cursor are used
    fig.controller_callback({"scanNum": S.controller_labels(v, fig.info)[1], "criterion": 4.0})
    assert fig.scan_num == 1 and fig.info.currentCriterion == crit


def test_ok_cancel_and_closing(shown, headless_ui):
    v, _, fig = shown
    h = headless_ui.figures[-1]
    fig.ok({})
    assert h.closed and view_get(v, "spikeInfo", 1, 1).currentCriterion == 4.0
    fig2 = S.show_spike_figure(v, view_get(v, "spikeInfo", 2, 1))
    fig2.controller_callback({"scanNum": S.controller_labels(v, fig2.info)[0], "criterion": 9.0})
    fig2.cancel()
    assert headless_ui.figures[-1].closed
    assert "currentCriterion" not in view_get(v, "spikeInfo", 2, 1)     # nothing stored
    # a stale dialog's callbacks are ignored
    fig3 = S.show_spike_figure(v, view_get(v, "spikeInfo", 2, 1))
    assert fig3._if_current(fig3._gen - 1, lambda: "ran") is None
    headless_ui.figures[-1].close()                       # the user closed the window
    assert fig3.handle is None and fig3.dialog is None


class _FakeDialog:
    def __init__(self, title, kw):
        self.title, self.kw, self.closed = title, kw, False

    def close(self):
        self.closed = True
        cb = self.kw.get("cancel_callback")
        if cb is not None:
            cb()                                    # (ParamsDialog's close: reject -> cancel)

    def set_values(self, values):
        self.values = dict(values)


class _DialogUI(HeadlessUI):
    """Modeless dialogs as objects, as QtUI returns them; ``replace`` closes the old one."""

    def params_dialog(self, title, params_info, defaults=None, **kw):
        super().params_dialog(title, params_info, defaults, **kw)
        if kw.get("callback") is None:
            return dict(defaults or {})
        d = _FakeDialog(title, kw)
        old = kw.get("replace")
        if old is not None:
            old.close()
        return d


def test_the_controller_replaces_its_dialog_in_place(spiky):
    """The rebuilt controller takes the old dialog's place (``replace``); closing the old one
    runs its cancel callback, which the figure ignores; closing the figure closes the dialog."""
    v, _ = spiky
    ui = _DialogUI()
    previous = mlr.install_ui(ui)
    try:
        view_set(v, "spikeInfo", A.calc_spike_info(v, 1, 1, {"criterion": 4.0}), 1, 1)
        fig = S.show_spike_figure(v, view_get(v, "spikeInfo", 1, 1))
        first = fig.dialog
        fig.controller_callback({"scanNum": S.controller_labels(v, fig.info)[0],
                                 "criterion": 5.0})
        assert first.closed and fig.dialog is not first and not ui.figures[-1].closed
        assert ui.calls_to("params_dialog")[-1].kwargs.get("replace") is True
        second = fig.dialog
        ui.figures[-1].close()
        assert second.closed and fig.dialog is None
    finally:
        mlr.install_ui(previous)


def test_recompute_closes_and_detects_again(shown, headless_ui):
    v, _, fig = shown
    h = headless_ui.figures[-1]
    # while the GUI's runner is busy with another analysis: a warning, the figure stays
    busy = type("Busy", (), {"busy": True, "job": None})()
    fig.runner = busy
    with pytest.warns(UserWarning, match="is running"):
        assert fig._recompute_button() is None
    assert not h.closed and headless_ui.warnings[-1].startswith("(mlrSpikeDetector)")
    fig.runner = None
    fig.controller_callback({"scanNum": S.controller_labels(v, fig.info)[0], "criterion": 6.0})
    out = fig._recompute_button()
    assert h.closed and fig.dialog is None
    assert out is not None and out.criterion == 4.0 and "currentCriterion" not in out
    assert headless_ui.calls_to("params_dialog")[-2].args[0] == "mlrSpikeDetector params"
    assert not headless_ui.figures[-1].closed


def test_junk_frames_and_transposed_boxes(spiky, headless_ui):
    """Scan 2 junks 6 frames and has more rows than columns: the image of frame t is file frame
    6 + t (MATLAB reads file frame t: matlab_frame=True), and the FFT's green boxes are
    transposed with the image (MATLAB's stay untransposed: matlab_boxes=True)."""
    v, (_, d2) = spiky
    info = A.calc_spike_info(v, 2, 1, {"criterion": 4.0})
    view_set(v, "spikeInfo", info, 2, 1)
    fig = S.SpikeFigure(v, view_get(v, "spikeInfo", 2, 1))
    t, s = int(fig.info.currentFrame), int(fig.info.currentSlice)
    np.testing.assert_array_equal(fig.read_image(), d2[:, :, s - 1, 6 + t - 1].astype(np.float32))
    image, fft = fig.spec().panels[:2]
    assert image.image.data.shape == (8, 14)                 # transposed by imageg
    loc = A.spike_locations(fig.info, int(fig.info.currentSpike))
    keep = np.ravel(loc.zValue) > 4.0
    xs = fft.traces[0].x[0::6] + 0.5
    np.testing.assert_allclose(np.sort(xs), np.sort(np.ravel(loc.x)[keep]))
    m = S.SpikeFigure(v, view_get(v, "spikeInfo", 2, 1), matlab_frame=True, matlab_boxes=True)
    np.testing.assert_array_equal(m.read_image(), d2[:, :, s - 1, t - 1].astype(np.float32))
    np.testing.assert_allclose(np.sort(m.spec().panels[1].traces[0].x[0::6] + 0.5),
                               np.sort(np.ravel(loc.y)[keep]))


def test_old_spikeinfo_without_z_values(spiky, headless_ui):
    """setCriterion on a spikeInfo from before mrTools stored z values: every spike boxed, and
    MATLAB's warning."""
    v, _ = spiky
    info = A.calc_spike_info(v, 1, 1, {"criterion": 4.0})
    locs = np.empty(info.spikelocs.shape, dtype=object)
    for k in range(info.spikelocs.size):
        old = info.spikelocs[0, k]
        locs[0, k] = MatStruct(x=old.x, y=old.y, linear=old.linear)
    info.spikelocs = locs
    with pytest.warns(UserWarning, match="no zValue information"):
        fig = S.SpikeFigure(v, info)
        fig.spec()
    assert fig.boxed_spikes() == list(range(1, int(info.n) + 1))
    assert any("no zValue information" in w for w in headless_ui.warnings)


def test_imageg():
    d = np.array([[0.0, 4.0, 16.0], [1.0, np.nan, 9.0]])
    img, transposed = S.imageg(d)
    assert not transposed
    np.testing.assert_array_equal(img, np.floor(255 * np.sqrt(d / 16.0)))
    img, transposed = S.imageg(d.T)
    assert transposed and img.shape == (2, 3)
    flat, _ = S.imageg(np.ones((2, 2)))
    assert np.all(np.isnan(flat))


# ==============================================================================================
# the example session (read-only)
# ==============================================================================================
def test_calc_spike_info_on_the_7t_session(er_session_dir):
    """Raw scan 1 of the 7T session (int16, 120 x 120 x 52 x 168, no junk frames): what the
    prepare stage reads, and the slice by slice arithmetic against the whole-series loops on
    three slices (spikes compared slice by slice: the whole-scan order interleaves slices)."""
    from mrpytools.io.tseries import read_tseries
    close_session()
    open_session(er_session_dir)
    try:
        v = new_view()
        job = A.prepare_spike_detector(v, {"criterion": 4.0, "scanList": [1]}, group_num=1)
        s = job.scans[0]
        assert (s.dims, s.junk, s.nframes, s.total_frames) == ((120, 120, 52), 0, 168, 168)
        assert s.filename == view_get(v, "tSeriesFile", 1, 1)
        for z in (1, 26, 52):
            data = read_tseries(s.path, z, None, nslices=52, nframes=168).reshape(
                120, 120, 1, 168, order="F")
            ref = _matlab_calc_spike_info(data, 0, 168, 4.0)
            got = A.slice_spikes(data[:, :, 0, :], A.start_frame(0, 168), 4.0)
            np.testing.assert_allclose(got.slice_means, ref["sliceMeans"][0], rtol=1e-12)
            np.testing.assert_allclose(got.max_z, ref["maxZvalue"][0, 4:], rtol=1e-10)
            assert [sp[0] for sp in got.spikes] == ref["time"]
            for sp, x, y, zz in zip(got.spikes, ref["x"], ref["y"], ref["z"]):
                np.testing.assert_array_equal(sp[1], x)
                np.testing.assert_array_equal(sp[2], y)
                np.testing.assert_allclose(sp[4], zz, rtol=1e-10)
    finally:
        close_session()
