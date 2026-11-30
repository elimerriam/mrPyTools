"""Tests for analysis/concat.py (Concatenate Time Series) and io.tseries.append_tseries."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis.concat import concat_params_info, concat_tseries
from mrpytools.analysis.signalproc import apply_hipass, hipass_filter
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.io import matfile
from mrpytools.io.tseries import load_tseries

DIMS = (4, 5, 3)
T = 21
JUNK = 1


def _datas():
    rng = np.random.default_rng(2)
    return [(100 + k * 10 + rng.standard_normal(DIMS + (T,)) * 3).astype(np.float32) for k in range(3)]


@pytest.fixture
def sess3(tmp_path, monkeypatch):
    datas = _datas()
    v = make_session(str(tmp_path / "s"), datas, junk=JUNK, monkeypatch=monkeypatch)
    yield v, datas
    mlr.reset()


def _concat_data(v):
    g = view_get(v, "groupNum", "Concatenation")
    return load_tseries(v, 1, None, None, None, None, "double", g), g


def test_params_info_and_defaults(sess3):
    v, _ = sess3
    info, defaults, need = concat_params_info(v)
    assert [e[0] for e in info] == ["groupName", "newGroupName", "description", "filterType", "filterCutoff", "percentSignal",
                                    "projectOutMeanVector"]
    assert not need and defaults["filterType"] == "Detrend and highpass" and defaults["filterCutoff"] == 0.01
    assert defaults["projectOutMeanVector"] == 0 and info[-1][2] == "type=checkbox"
    assert info[-1][3].startswith("Project out a mean vector defined from one roi out of the data.")
    p = concat_tseries(v, just_get_params=True, default_params=True)
    np.testing.assert_array_equal(p.scanList, [[1, 2, 3]])
    assert p.description == "Concatenation of Raw: [1-3]" and p.warp == 0 and p.percentSignal == 1
    assert list(np.ravel(p.tseriesFile)) == ["run01.nii", "run02.nii", "run03.nii"]
    q = concat_tseries(v, just_get_params=True, default_params=True, scan_list=[1, 3])
    assert q.description == "Concatenation of Raw: [1,3]"


def test_concat_without_filter_or_percent(sess3):
    v, datas = sess3
    p = concat_tseries(v, just_get_params=True, default_params=True)
    p.filterType = "None"
    p.percentSignal = 0
    concat_tseries(v, p)
    cat, g = _concat_data(v)
    expect = np.concatenate([d[..., JUNK:] for d in datas], axis=3)
    np.testing.assert_allclose(cat, expect, rtol=1e-6)
    assert view_get(v, "nScans", g) == 1 and view_get(v, "nFrames", 1, g) == 3 * (T - JUNK)
    assert view_get(v, "totalFrames", 1, g) == 3 * (T - JUNK)
    assert list(np.ravel(view_get(v, "originalFileName", 1, g))) == ["run01", "run02", "run03"]    # (no extension, as MATLAB)
    ci = view_get(v, "concatInfo", 1, g)
    assert ci.n == 3 and ci.runTransition.tolist() == [[1, 20], [21, 40], [41, 60]]
    np.testing.assert_array_equal(ci.whichScan[0][:3], [1, 1, 1]); assert ci.whichVolume[0][20] == 1
    assert list(np.ravel(ci.filename)) == ["run01", "run02", "run03"] and ci.filterType == "None"
    assert list(np.ravel(ci.junkFrames)) == [1, 1, 1]
    tj = np.ravel(view_get(v, "totalJunkedFrames", 1, g))
    assert list(tj) == [1, 1, 1]                                   # junk of each scan (plus junk already discarded)


def test_concat_filters_and_percent_signal(sess3):
    v, datas = sess3
    p = concat_tseries(v, just_get_params=True, default_params=True)   # Detrend and highpass, percent signal
    p.filterCutoff = 0.05
    p.newGroupName = "Cat2"
    concat_tseries(v, p)
    g = view_get(v, "groupNum", "Cat2")
    cat = load_tseries(v, 1, None, None, None, None, "double", g)
    n = T - JUNK
    flt = hipass_filter(n, 1.5, 0.05)
    exp = []
    for d in datas:
        x = d[..., JUNK:].astype(float).reshape(-1, n, order="F")
        y = apply_hipass(x, flt).reshape(*DIMS, n, order="F")
        exp.append(y / y.mean(axis=3, keepdims=True))
    np.testing.assert_allclose(cat, np.concatenate(exp, axis=3), rtol=1e-4, atol=1e-5)
    ci = view_get(v, "concatInfo", 1, g)
    assert np.size(ci.hipassfilter) == 3 and np.ravel(ci.hipassfilter[0, 0]).shape == (n,)
    np.testing.assert_allclose(np.ravel(ci.hipassfilter[0, 1]), flt)
    assert ci.filterType == "Detrend and highpass"
    # detrend only
    p.filterType = "Detrend only"; p.percentSignal = 0; p.newGroupName = "Cat3"
    concat_tseries(v, p)
    g3 = view_get(v, "groupNum", "Cat3")
    cat3 = load_tseries(v, 1, None, None, None, None, "double", g3)
    from mrpytools.analysis.signalproc import event_related_detrend
    first = event_related_detrend(datas[0][..., JUNK:].astype(float).reshape(-1, n, order="F").T).T.reshape(*DIMS, n, order="F")
    np.testing.assert_allclose(cat3[..., :n], first, rtol=1e-5, atol=1e-4)


def test_cancel_and_scan_selection(sess3, monkeypatch):
    v, _ = sess3
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert concat_tseries(v) is None
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d, newGroupName="Pick"))
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: [1, 3])
    p = concat_tseries(v, just_get_params=True)
    np.testing.assert_array_equal(p.scanList, [[1, 3]]) and p.newGroupName == "Pick"
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: None)
    assert concat_tseries(v, just_get_params=True) is None


def test_concat_of_scans_with_different_sforms_asks_for_warp(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    a = (rng.standard_normal((6, 7, 4, T)) + 50).astype(np.float32)
    b = np.zeros_like(a)
    b[:-1] = a[1:]
    v = make_session(str(tmp_path / "s"), [a, b], junk=0, translations=[(0, 0, 0), (2.0, 0, 0)], monkeypatch=monkeypatch)
    try:
        info, defaults, need = concat_params_info(v)
        assert need and [e[0] for e in info][-3:] == ["warp", "warpInterpMethod", "projectOutMeanVector"]
        assert defaults["warp"] == 1
        monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d, filterType="None", percentSignal=0))
        monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: [1, 2])
        params = concat_tseries(v, just_get_params=True)
        monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d, filterType="None", percentSignal=0,
                                                                                 warpBaseScan="1:scan1 (run01.nii)", warpInterpMethod="linear"))
        params = concat_tseries(v, default_params=False)
        g = view_get(v, "groupNum", "Concatenation")
        cat = load_tseries(v, 1, None, None, None, None, "double", g)
        np.testing.assert_allclose(cat[1:, :, :, :T], a[1:], rtol=1e-5)
        np.testing.assert_allclose(cat[1:, :, :, T:], a[1:], rtol=1e-4, atol=1e-4)        # scan 2 warped onto scan 1
        assert np.all(np.isnan(cat[0, :, :, T:]))                                          # outside scan 2
    finally:
        mlr.reset()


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


def _tseries_files(home):
    d = os.path.join(home, "Concatenation", "TSeries")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def test_a_changed_session_file_is_asked_about_before_concatenating(sess3, headless_ui):
    from mrpytools.core.mlr import SessionChangedError
    v, _ = sess3
    home = mlr.home_dir
    _matlab_saves(home)
    p = concat_tseries(v, just_get_params=True, default_params=True)
    assert _session_questions(headless_ui) == []               # (just the params: nothing asked)
    with pytest.raises(SessionChangedError, match="'Concatenate time series' was not run"):
        concat_tseries(v, p)
    (q,) = _session_questions(headless_ui)
    assert q.args[0].startswith("Before 'Concatenate time series'")
    assert view_get(v, "groupNames") == ["Raw"] and _tseries_files(home) == []


@pytest.mark.parametrize("when", ["first run", "second run"])
def test_a_concatenation_whose_save_is_declined_is_taken_out(sess3, headless_ui, monkeypatch, when):
    """The other program saves while the scans are concatenated, so that a later save of the new
    scan (the first run's newScan, or a later run's updateScan) is declined: the unfinished scan
    -- without concatInfo, perhaps with only some runs, which a later save would keep and event-
    related or GLM analyses would take for one run -- is taken out of memory, its file deleted."""
    from mrpytools.analysis import concat as cc
    from mrpytools.core.mlr import SessionChangedError
    from mrpytools.core.view import view_set
    v, _ = sess3
    del mlr.warn                                    # (make_session silenced it for mrInit)
    home = mlr.home_dir
    view_set(v, "newGroup", "Concatenation")
    if when == "first run":
        real = cc.check_session_file
        monkeypatch.setattr(cc, "check_session_file", lambda c: (real(c), _matlab_saves(home)))
    else:
        real = cc.save_new_tseries
        monkeypatch.setattr(cc, "save_new_tseries",
                            lambda *a, **k: (real(*a, **k), _matlab_saves(home))[0])
    p = concat_tseries(v, just_get_params=True, default_params=True)
    with pytest.raises(SessionChangedError):
        concat_tseries(v, p)
    g = view_get(v, "groupNum", "Concatenation")
    assert view_get(v, "nScans", g) == 0
    assert _tseries_files(home) == []
    assert any("unfinished concatenation was taken out again" in w for w in headless_ui.warnings)
    assert len([v for v in mlr.views if v is not None]) == 1    # (the command's views are gone)
