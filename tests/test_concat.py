"""Tests for analysis/concat.py (Concatenate Time Series) and io.tseries.append_tseries."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis.concat import _scan_names, concat_params_info, concat_tseries
from mrpytools.analysis.signalproc import apply_hipass, hipass_filter
from mrpytools.core import paramsinfo as P
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.io import matfile
from mrpytools.io.matfile import as_list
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


class _Lists:
    """``mlr.ui.select_from_list`` answering in turn: numbers (OK), None (Cancel), ('none', how)
    -- nothing chosen, the dialog's end noted as ``how``; records (title, items, preselected)."""

    def __init__(self, monkeypatch, *answers):
        self.answers, self.seen = list(answers), []
        monkeypatch.setattr(mlr.ui, "select_from_list", self)

    def __call__(self, title, items, preselected=None, *, default=None):
        self.seen.append((title, list(items), list(preselected or [])))
        a = self.answers.pop(0)
        if isinstance(a, tuple):
            P.note_dialog_end(a[1])
            return None
        P.note_dialog_end(P.DIALOG_CANCEL if a is None else P.DIALOG_OK)
        return a


def test_cancel_and_scan_selection(sess3, monkeypatch):
    """concatTSeries.m:99: selectInList(view,'scans','Select Scans',1:viewGet(view,'nScans')) --
    the group's scans as selectInList lists them (sprintf('%i:%s (%s)')), 'All' last, every scan
    ticked (until 2026-12-16 a plain list: no 'All'); 'All' gives every scan; Cancel, OK with
    nothing chosen and the window's close button are all empty: cancelled."""
    v, _ = sess3
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert concat_tseries(v) is None
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d, newGroupName="Pick"))
    lists = _Lists(monkeypatch, [1, 3], [4], None, ("none", "ok"), ("none", "window"))
    p = concat_tseries(v, just_get_params=True)
    np.testing.assert_array_equal(p.scanList, [[1, 3]])
    assert p.newGroupName == "Pick"
    assert lists.seen[-1] == ("Select Scans", ["1:scan1 (run01.nii)", "2:scan2 (run02.nii)",
                                               "3:scan3 (run03.nii)", "All"], [1, 2, 3])
    np.testing.assert_array_equal(concat_tseries(v, just_get_params=True).scanList, [[1, 2, 3]])
    for _ in range(3):
        assert concat_tseries(v, just_get_params=True) is None


def test_scan_entries_are_selectinlists(sess3, monkeypatch):
    """Both of concatTSeries' scan lists -- selectInList's and the warp's base-scan popup
    (concatTSeries.m:113-115) -- write a scan as MATLAB's sprintf('%i:%s (%s)') does: a
    description that is MATLAB's [] gives sprintf no value, so the file name takes the first %s
    and the text stops at the second -- '2:run02.nii (' (until 2026-12-16 '2:None (run02.nii)');
    an empty text description prints nothing -- '3: (run03.nii)'."""
    v, _ = sess3
    mlr.groups[0].scanParams[1].description = None                 # MATLAB's []
    mlr.groups[0].scanParams[2].description = ""
    names = ["1:scan1 (run01.nii)", "2:run02.nii (", "3: (run03.nii)"]
    assert _scan_names(v, 1, 3) == names
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d))
    lists = _Lists(monkeypatch, [2])
    np.testing.assert_array_equal(concat_tseries(v, just_get_params=True).scanList, [[2]])
    assert lists.seen[-1][1] == names + ["All"]


def test_the_dialogs_have_no_title_of_their_own(tmp_path, monkeypatch):
    """concatTSeries.m:85 and :115 call mrParamsDialog without a title: both windows are
    mrParamsDialog's 'Set parameters' (mrParamsDialog.m:123) -- the parameters and, for scans
    to warp, the base scan's."""
    rng = np.random.default_rng(3)
    a = (rng.standard_normal((6, 7, 4, T)) + 50).astype(np.float32)
    v = make_session(str(tmp_path / "s"), [a, a], junk=0, translations=[(0, 0, 0), (2.0, 0, 0)],
                     monkeypatch=monkeypatch)
    try:
        titles = []

        def dialog(title, info, defaults=None, **kwargs):
            titles.append(title)
            return dict(defaults)
        monkeypatch.setattr(mlr, "params_dialog", dialog)
        monkeypatch.setattr(mlr.ui, "select_from_list", lambda t, i, pre=None, **k: [1, 2])
        params = concat_tseries(v, just_get_params=True)
        assert titles == ["Set parameters", "Set parameters"] and params.warpBaseScan == 1.0
    finally:
        mlr.reset()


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
        monkeypatch.setattr(mlr.ui, "select_from_list", lambda t, i, pre=None, **k: [1, 2])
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


def test_a_declined_save_with_the_projection_on_takes_the_scan_out(sess3, headless_ui,
                                                                    monkeypatch):
    """As above with projectOutMeanVector (the whole scan out of the whole scan): the save of the
    second run is declined after its projection; the scan is taken out, no projectionAnal. The
    group the command made goes out of memory too (the user's decision of 2026-11-30); its
    folder stays and mrSession.mat is not written: the file is the other program's now."""
    from mrpytools.analysis import concat as cc
    from mrpytools.core.mlr import SessionChangedError
    v, _ = sess3
    del mlr.warn
    home = mlr.home_dir
    real = cc.save_new_tseries
    monkeypatch.setattr(cc, "save_new_tseries",
                        lambda *a, **k: (real(*a, **k), _matlab_saves(home))[0])
    p = concat_tseries(v, just_get_params=True, default_params=True)
    p.projectOutMeanVector = 1
    with pytest.raises(SessionChangedError):
        concat_tseries(v, p)
    assert view_get(v, "groupNum", "Concatenation") is None and _tseries_files(home) == []
    assert os.path.isdir(os.path.join(home, "Concatenation", "TSeries"))
    assert not os.path.exists(os.path.join(home, "Concatenation", "projectionAnal"))
    (w,) = [w for w in headless_ui.warnings if "could not be saved" in w]
    assert "unfinished concatenation was taken out again" in w
    assert "and the group Concatenation it had made was taken out again" in w


def _scans_on_disk(home, group):
    from mrpytools.io.matfile import as_list, is_empty
    s = matfile.loadmat(os.path.join(home, "mrSession.mat"))
    g = [x for x in as_list(s["groups"]) if x.name == group][0]
    return 0 if is_empty(g.get("scanParams")) else len(as_list(g.scanParams))


@pytest.mark.parametrize("matlab", [False, True])
def test_a_concatenation_that_fails_half_way_is_taken_out(sess3, headless_ui, monkeypatch, matlab):
    """Not in MATLAB: any error once the first run is written and saved (here a MemoryError
    appending the second run, as a 1 GB 7T run can) takes the new scan out of the group in memory
    and out of mrSession.mat, and deletes the files this command wrote -- never one the TSeries
    folder held before (an earlier concatenation's, whose scan stays as it was). MATLAB, and
    matlab=True, leave a scan with one run and no concatInfo, saved in mrSession.mat, which
    event-related and GLM analyses would take for one run."""
    from mrpytools.analysis import concat as cc
    v, _ = sess3
    del mlr.warn
    home = mlr.home_dir
    p = concat_tseries(v, just_get_params=True, default_params=True)
    p.filterType = "None"
    concat_tseries(v, p)                                       # an earlier one: kept
    g = view_get(v, "groupNum", "Concatenation")
    before = _tseries_files(home)
    assert view_get(v, "nScans", g) == 1 and _scans_on_disk(home, "Concatenation") == 1
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise MemoryError("(test) no memory for run 2")
    monkeypatch.setattr(cc, "append_tseries", fail)
    with pytest.raises(MemoryError, match="no memory for run 2"):
        concat_tseries(v, p, matlab=matlab)
    assert len(calls) == 1
    if matlab:
        assert view_get(v, "nScans", g) == 2 and _scans_on_disk(home, "Concatenation") == 2
        assert view_get(v, "concatInfo", 2, g) is None and view_get(v, "nFrames", 2, g) == T - JUNK
        assert len(_tseries_files(home)) == len(before) + 2      # (the new .hdr/.img, no .mat)
        assert not any("stopped with an error" in w for w in headless_ui.warnings)
    else:
        assert view_get(v, "nScans", g) == 1 and _scans_on_disk(home, "Concatenation") == 1
        assert _tseries_files(home) == before
        assert view_get(v, "concatInfo", 1, g).n == 3             # the earlier one intact
        (w,) = [w for w in headless_ui.warnings if "stopped with an error" in w]
        assert "unfinished scan was taken out again" in w and "mrSession.mat saved without it" in w
    assert len([x for x in mlr.views if x is not None]) == 1


@pytest.mark.parametrize("group_there", [True, False])
def test_an_error_before_any_scan_is_added(sess3, headless_ui, monkeypatch, group_there):
    """An error in the first run, before its scan is added: no scan to take out. Into a group
    that was there (``group_there``): mrSession.mat not saved again, no warning. Into the group
    the command made (the user's decision of 2026-11-30; MATLAB keeps it): that group is taken
    out again -- of memory and of mrSession.mat, which newGroup had saved with it --, its
    folders, empty, removed, and a warning says so; matlab=True keeps it, as MATLAB."""
    from mrpytools.analysis import concat as cc
    from mrpytools.core.view import view_set
    v, _ = sess3
    del mlr.warn
    home = mlr.home_dir
    if group_there:
        view_set(v, "newGroup", "Concatenation")

    def unreadable(*a, **k):
        raise OSError("(test) unreadable")
    saves = []
    real_save = cc.save_session
    monkeypatch.setattr(cc, "load_tseries", unreadable)
    monkeypatch.setattr(cc, "save_session", lambda *a, **k: (saves.append(1), real_save())[1])
    p = concat_tseries(v, just_get_params=True, default_params=True)
    with pytest.raises(OSError, match="unreadable"):
        concat_tseries(v, p)
    assert _tseries_files(home) == []
    g = view_get(v, "groupNum", "Concatenation")
    on_disk = [x.name for x in as_list(matfile.loadmat(os.path.join(home, "mrSession.mat"))
                                         ["groups"])]
    if group_there:
        assert view_get(v, "nScans", g) == 0 and saves == []
        assert not any("stopped with an error" in w for w in headless_ui.warnings)
        assert "Concatenation" in on_disk and os.path.isdir(os.path.join(home, "Concatenation"))
    else:
        assert g is None and saves == [1] and "Concatenation" not in on_disk
        assert not os.path.exists(os.path.join(home, "Concatenation"))
        (w,) = [w for w in headless_ui.warnings if "stopped with an error" in w]
        assert w == ("(concatTSeries) Concatenate stopped with an error, so the group "
                     "Concatenation it had made was removed again; mrSession.mat saved without "
                     "it")
        assert view_get(v, "currentGroup") == 1                # (the caller's view: Raw)
        with pytest.raises(OSError, match="unreadable"):
            concat_tseries(v, p, matlab=True)
        g = view_get(v, "groupNum", "Concatenation")
        assert view_get(v, "nScans", g) == 0 and os.path.isdir(os.path.join(home, "Concatenation"))
    assert len([x for x in mlr.views if x is not None]) == 1


def _fail_first_run(cc, monkeypatch, before_raise=None):
    """The first run's time series cannot be read: an error before any scan is added."""
    def unreadable(*a, **k):
        if before_raise is not None:
            before_raise()
        raise OSError("(test) unreadable")
    monkeypatch.setattr(cc, "load_tseries", unreadable)


def test_the_rollback_never_removes_a_folder_it_did_not_make(sess3, headless_ui, monkeypatch):
    """The group the failed command made goes, but of the folders only those it made, empty: a
    group folder left on disk by an earlier group (Delete Group never removes folders) keeps its
    files; a group folder that was there without TSeries stays, the TSeries the command made
    goes; a file that appeared in the new TSeries folder keeps the folders (a warning says so)."""
    from mrpytools.analysis import concat as cc
    v, _ = sess3
    del mlr.warn
    home = mlr.home_dir
    p = concat_tseries(v, just_get_params=True, default_params=True)
    old = os.path.join(home, "Concatenation", "TSeries")
    os.makedirs(old)
    with open(os.path.join(old, "old.txt"), "w") as f:
        f.write("an earlier group's")
    _fail_first_run(cc, monkeypatch)
    with pytest.raises(OSError):
        concat_tseries(v, p)
    assert view_get(v, "groupNum", "Concatenation") is None and os.listdir(old) == ["old.txt"]
    assert headless_ui.warnings[-1] == (
        "(concatTSeries) Concatenate stopped with an error, so the group Concatenation it had "
        "made was removed again; mrSession.mat saved without it")
    p.newGroupName = "Cat2"
    os.makedirs(os.path.join(home, "Cat2"))
    with pytest.raises(OSError):
        concat_tseries(v, p)
    assert view_get(v, "groupNum", "Cat2") is None and os.listdir(os.path.join(home, "Cat2")) == []
    p.newGroupName = "Cat3"
    stray = os.path.join(home, "Cat3", "TSeries", "stray.txt")

    def write_stray():
        with open(stray, "w") as f:
            f.write("x")
    _fail_first_run(cc, monkeypatch, write_stray)
    with pytest.raises(OSError):
        concat_tseries(v, p)
    assert view_get(v, "groupNum", "Cat3") is None and os.path.isfile(stray)
    w = headless_ui.warnings[-1]
    assert "the group Cat3 it had made was removed again" in w and "was left" in w
    on_disk = [x.name for x in as_list(matfile.loadmat(os.path.join(home, "mrSession.mat"))
                                         ["groups"])]
    assert on_disk == ["Raw"]


def test_a_view_on_the_new_group_moves_when_the_group_goes(sess3, headless_ui, monkeypatch):
    """Another view switched to the new group while the command ran ends on a group that is
    there, with an entry of loaded analyses per group; the caller's view is left on its group."""
    from mrpytools.analysis import concat as cc
    from mrpytools.core.view import new_view, view_set
    v, _ = sess3
    del mlr.warn
    v2 = new_view()

    def switch():
        view_set(v2, "curGroup", view_get(v2, "groupNum", "Concatenation"))
    _fail_first_run(cc, monkeypatch, switch)
    p = concat_tseries(v, just_get_params=True, default_params=True)
    with pytest.raises(OSError):
        concat_tseries(v, p)
    assert view_get(v, "groupNames") == ["Raw"]
    assert view_get(v2, "currentGroup") == 1 and view_get(v, "currentGroup") == 1
    assert len(v2.s.loadedAnalyses) == 1


def test_a_declined_save_after_a_failure_says_what_the_file_lists(sess3, headless_ui,
                                                                  monkeypatch):
    """The rollback's save of mrSession.mat declined (another program changed it): the warning
    says the file still lists the group the command made, whose folders then stay."""
    from mrpytools.analysis import concat as cc
    from mrpytools.core.mlr import SessionChangedError
    v, _ = sess3
    del mlr.warn
    home = mlr.home_dir

    def declined(*a, **k):
        raise SessionChangedError("(test) changed")
    _fail_first_run(cc, monkeypatch)
    monkeypatch.setattr(cc, "save_session", declined)
    p = concat_tseries(v, just_get_params=True, default_params=True)
    with pytest.raises(OSError):
        concat_tseries(v, p)
    assert view_get(v, "groupNum", "Concatenation") is None
    assert os.path.isdir(os.path.join(home, "Concatenation", "TSeries"))
    assert headless_ui.warnings[-1] == (
        "(concatTSeries) Concatenate stopped with an error, so the group Concatenation it had "
        "made was removed again; mrSession.mat was changed by another program and not saved "
        "again: it lists the group Concatenation until the session is saved")


def test_a_failure_saving_projection_anal_leaves_a_complete_concatenation(sess3, monkeypatch):
    """projectionAnal is saved once the concatenation is complete (concatInfo saved): a failure
    there leaves the concatenation as it is (MATLAB saves projectionAnal first)."""
    from mrpytools.analysis import concat as cc
    v, _ = sess3

    def fail(*a, **k):
        raise OSError("(test) disk full")
    monkeypatch.setattr(cc, "_projection_analysis", fail)
    p = concat_tseries(v, just_get_params=True, default_params=True)
    p.projectOutMeanVector = 1
    with pytest.raises(OSError, match="disk full"):
        concat_tseries(v, p)
    g = view_get(v, "groupNum", "Concatenation")
    ci = view_get(v, "concatInfo", 1, g)
    assert view_get(v, "nScans", g) == 1 and ci.n == 3 and np.size(ci.projection) == 3
