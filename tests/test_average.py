"""Tests for analysis/average.py (Average Time Series)."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis.average import average_reconcile_params, average_tseries, num2str_row
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.tseries import load_tseries

DIMS = (4, 5, 3)
T = 9
JUNK = 1


def _datas():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(DIMS + (T,)).astype(np.float32)
    return [base * (k + 1) + 10 * k for k in range(3)]


@pytest.fixture
def sess3(tmp_path, monkeypatch):
    datas = _datas()
    v = make_session(str(tmp_path / "s"), datas, junk=JUNK, monkeypatch=monkeypatch)
    yield v, datas
    mlr.reset()


def _ave_data(v):
    g = view_get(v, "groupNum", "Averages")
    return load_tseries(v, 1, None, None, None, None, "double", g), g


def test_num2str_row():
    assert num2str_row([1, 2, 3]) == "1  2  3" and num2str_row([1, 10]) == "1  10" and num2str_row([]) == ""


def test_reconcile_defaults_and_matching(sess3):
    v, _ = sess3
    p = average_reconcile_params("Raw", None)
    np.testing.assert_array_equal(p.scanList, [[1, 2, 3]])
    assert p.aveGroupName == "Averages" and p.interpMethod == "nearest" and p.baseScan == 1
    assert p.description == "Average from Raw of scans: 1  2  3"
    assert list(np.ravel(p.tseriesfiles)) == ["run01.nii", "run02.nii", "run03.nii"]
    q = average_reconcile_params("Raw", None, scan_list=[2, 3])
    assert q.description == "Average from Raw of scans: 2  3"
    p.scanList = np.array([[1.0, 3.0]]); p.shiftList = np.array([[0.0, 2.0, 5.0]]); p.reverseList = np.array([[0.0, 1.0, 0.0]])
    p.description = "Average from Raw of scans: 1  2  3"
    p.tseriesfiles = np.array([["run01.nii", "run02.nii", "run03.nii"]], dtype=object)
    r = average_reconcile_params("Raw", p)
    np.testing.assert_array_equal(r.shiftList, [[0, 5]]); np.testing.assert_array_equal(r.reverseList, [[0, 0]])
    assert r.description == "Average from Raw of scans: 1  3"             # default description follows the list
    p.description = "mine"
    assert average_reconcile_params("Raw", p).description == "mine"


def test_average_all_scans(sess3):
    v, datas = sess3
    progress = []
    p = average_tseries(v, default_params=True, progress=lambda t, f: progress.append(f))
    assert progress[-1] == 1.0
    assert "Averages" in view_get(v, "groupNames")
    ave, g = _ave_data(v)
    expect = np.mean([d[..., JUNK:] for d in datas], axis=0)
    np.testing.assert_allclose(ave, expect, rtol=1e-5, atol=1e-5)
    assert view_get(v, "nScans", g) == 1 and view_get(v, "description", 1, g) == "Average from Raw of scans: 1  2  3"
    assert view_get(v, "junkFrames", 1, g) == 0 and view_get(v, "nFrames", 1, g) == T - JUNK
    assert view_get(v, "totalJunkedFrames", 1, g) == JUNK
    assert list(np.ravel(view_get(v, "originalFileName", 1, g))) == ["run01.nii", "run02.nii", "run03.nii"]
    # the .mat next to the tseries file records how it was made
    name = view_get(v, "tseriesFile", 1, g)
    side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g), os.path.splitext(name)[0] + ".mat"))
    assert "averageTSeries" in side["evalstr"] and side["tseriesFileName"] == name and side["params"].groupName == "Raw"


def test_shift_reverse_and_scan_list(sess3):
    v, datas = sess3
    p = average_reconcile_params("Raw", None, scan_list=[1, 3])
    p.shiftList = np.array([[2.0, 0.0]])
    p.reverseList = np.array([[0.0, 1.0]])
    p.aveGroupName = "AvgB"
    p.description = "shifted and reversed"
    average_tseries(v, p)
    g = view_get(v, "groupNum", "AvgB")
    ave = load_tseries(v, 1, None, None, None, None, "double", g)
    a = np.roll(datas[0][..., JUNK:], 2, axis=3)
    b = datas[2][..., JUNK:][..., ::-1]
    np.testing.assert_allclose(ave, (a + b) / 2, rtol=1e-5, atol=1e-5)
    assert view_get(v, "description", 1, g) == "shifted and reversed"


def test_scans_with_different_transforms_are_warped(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    base = rng.standard_normal((6, 7, 4, T)).astype(np.float32) + 5
    shifted = np.zeros_like(base)
    shifted[:-1] = base[1:]          # scan 2 voxel i holds what the base has at i + 1: its sform translation is +2 mm
    v = make_session(str(tmp_path / "s"), [base, shifted], junk=0,
                     translations=[(0, 0, 0), (2.0, 0, 0)], monkeypatch=monkeypatch)
    try:
        assert not np.array_equal(np.asarray(view_get(v, "scan2scan", 1, 1, 2, 1)), np.eye(4))
        average_tseries(v, default_params=True)
        g = view_get(v, "groupNum", "Averages")
        ave = load_tseries(v, 1, None, None, None, None, "double", g)
        np.testing.assert_allclose(ave[1:], base[1:], rtol=1e-4, atol=1e-4)      # warped scan 2 lines up with scan 1
        # outside scan 2's field of view (NaN after warping) only scan 1 has data, so the
        # average is scan 1's value -- averageTSeries.m divides by both scans and gives half
        np.testing.assert_allclose(ave[0], base[0], rtol=1e-4, atol=1e-4)
    finally:
        mlr.reset()


def test_nan_frames_are_left_out_of_the_average(tmp_path, monkeypatch):
    """averageTSeries.m divides its nansum by every scan; the port divides by the scans that
    have data at that voxel and frame, and gives NaN where none has (docs/differences.md)."""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((3, 3, 2, T)).astype(np.float32) + 5
    b = rng.standard_normal((3, 3, 2, T)).astype(np.float32) + 5
    a[0, 0, 0, :] = np.nan                              # missing from one scan
    a[1, 1, 1, 3] = b[1, 1, 1, 3] = np.nan              # missing from both, in one frame
    v = make_session(str(tmp_path / "s"), [a, b], junk=0, monkeypatch=monkeypatch)
    try:
        average_tseries(v, default_params=True)
        ave = load_tseries(v, 1, None, None, None, None, "double", view_get(v, "groupNum", "Averages"))
        np.testing.assert_allclose(ave[0, 0, 0], b[0, 0, 0], rtol=1e-6)
        assert np.isnan(ave[1, 1, 1, 3]) and np.isfinite(np.delete(ave[1, 1, 1], 3)).all()
        np.testing.assert_allclose(ave[2, 2, 1], (a[2, 2, 1].astype(float) + b[2, 2, 1]) / 2,
                                   rtol=1e-6)
    finally:
        mlr.reset()


def test_cancel_and_dialog(sess3, monkeypatch):
    v, _ = sess3
    seen = {}

    def dialog(title, info, defaults=None, **kw):
        seen["info"], seen["defaults"] = [e[0] for e in info], dict(defaults)
        return dict(defaults, scanList="1 2", shiftList="0 0", reverseList="0 0", description="from dialog",
                    aveGroupName="Avg2")
    monkeypatch.setattr(mlr, "params_dialog", dialog)
    p = average_tseries(v, just_get_params=True)
    assert seen["info"] == ["scanList", "shiftList", "reverseList", "baseScan", "aveGroupName", "interpMethod", "description"]
    np.testing.assert_array_equal(p.scanList, [[1, 2]]) and p.aveGroupName == "Avg2" and p.description == "from dialog"
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert average_tseries(v) is None
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d, shiftList="0"))      # length mismatch
    assert average_tseries(v) is None


# ---------------------------------------------------------------- a second writer of mrSession.mat
MATLAB_HEADER = "MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Wed Nov 25 10:41:17 2026"


def _matlab_saves(home):
    """Another program (MATLAB's mrLoadRet with the same session open) saves mrSession.mat."""
    path = os.path.join(home, "mrSession.mat")
    d = matfile.loadmat(path)
    d["session"].description = "saved by MATLAB"
    matfile.savemat(path, d, header_text=MATLAB_HEADER)


def _session_questions(ui):
    return [c for c in ui.calls_to("ask_question") if "mrSession.mat" in c.args[0]]


def _answer(monkeypatch, ui, answer):
    asked = ui.ask_question
    monkeypatch.setattr(ui, "ask_question", lambda q, c, d=None: (asked(q, c, d), answer)[1])


def test_a_changed_session_file_is_asked_about_before_averaging(sess3, headless_ui, monkeypatch):
    """Not in MATLAB (core/mlr.py check_session_file): the question comes before anything is
    computed or written. Cancel (the default) changes nothing; Overwrite asks once and the
    average is made and saved."""
    from mrpytools.core.mlr import OVERWRITE, SessionChangedError
    v, _ = sess3
    home = mlr.home_dir
    _matlab_saves(home)
    with pytest.raises(SessionChangedError, match="'Average time series' was not run"):
        average_tseries(v, default_params=True)
    (q,) = _session_questions(headless_ui)
    assert q.args[0].startswith("Before 'Average time series'")
    assert view_get(v, "groupNames") == ["Raw"] and not os.path.exists(os.path.join(home, "Averages"))
    assert mlr.unsaved_change is None
    _answer(monkeypatch, headless_ui, OVERWRITE)
    average_tseries(v, default_params=True)
    assert len(_session_questions(headless_ui)) == 2           # the command's own saves: none
    saved = matfile.loadmat(os.path.join(home, "mrSession.mat"))
    assert [g.name for g in matfile.as_list(saved["groups"])] == ["Raw", "Averages"]


def test_a_scan_whose_save_is_declined_keeps_its_sidecar(sess3, headless_ui, monkeypatch):
    """The other program saves while the average is computed: the new scan's save is declined,
    the scan stays in memory (a later save keeps it) -- with its params sidecar."""
    from mrpytools.analysis import average as avg
    from mrpytools.core.mlr import SessionChangedError
    v, _ = sess3
    home = mlr.home_dir
    view_set(v, "newGroup", "Averages")
    real = avg.check_session_file
    monkeypatch.setattr(avg, "check_session_file", lambda c: (real(c), _matlab_saves(home)))
    with pytest.raises(SessionChangedError):
        average_tseries(v, default_params=True)
    g = view_get(v, "groupNum", "Averages")
    assert view_get(v, "nScans", g) == 1 and mlr.unsaved_change is not None
    name = view_get(v, "tseriesFile", 1, g)
    side = matfile.loadmat(os.path.join(home, "Averages", "TSeries", os.path.splitext(name)[0] + ".mat"))
    assert side["tseriesFileName"] == name and "averageTSeries" in side["evalstr"]
