"""Tests for analysis/average.py (Average Time Series)."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis import average as A
from mrpytools.analysis.average import average_reconcile_params, average_tseries
from mrpytools.analysis.averagegui import AverageGuiModel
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


def test_the_lists_are_written_with_matlabs_num2str(sess3, monkeypatch):
    """The description and the dialog's scanList / shiftList / reverseList texts are MATLAB's
    num2str of the rows (mlab.num2str: int2str's fields, no column for a minus sign) -- shifts
    0 -2 0 -2 are '0 -2  0 -2', as averageTSeriesGUI shows them (the port's own copy padded for
    the sign: '0  -2   0  -2')."""
    assert not hasattr(A, "num2str_row")                      # one num2str: mlab's
    p = average_reconcile_params("Raw", None)
    assert p.description == "Average from Raw of scans: 1  2  3"
    p.shiftList = np.array([[0.0, -2.0, -12.0]])
    seen = {}

    def dialog(title, info, defaults=None, **kw):
        seen.update({e[0]: e[1] for e in info})
        return None
    monkeypatch.setattr(mlr, "params_dialog", dialog)
    assert A.average_dialog("Raw", p) is None
    assert (seen["scanList"], seen["shiftList"], seen["reverseList"]) == \
        ("1  2  3", "0  -2 -12", "0  0  0")
    p.shiftList = np.array([[0.0, -2.0, 0.0]])
    A.average_dialog("Raw", p)
    assert seen["shiftList"] == "0 -2  0"


def test_the_gui_rounds_as_matlab(sess3):
    """averageTSeriesGUI's round (shiftText_Callback, setScan) is MATLAB's: mlab.mround -- the
    port's floor(abs(x)+0.5) copy rounded 0.49999999999999994 up to 1 and 2^52+1 to 2^52+2."""
    m = AverageGuiModel("Raw")
    assert m.shift_text_edited("0.49999999999999994") == "0" and m.shift[0] == 0.0
    assert m.shift_text_edited("-2.5") == "-3" and m.shift_text_edited("4503599627370497") == \
        "4503599627370497"                                    # 2^52 + 1
    assert m.set_scan(2.5) == 3 and m.set_scan(1.4999999999999998) == 1
    assert m.scan_text == "1"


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


#: a typeset minus sign (U+2212), as a value copied from a web page, a PDF or a tutorial's prose
#: holds it
MINUS = "\u2212"


def test_a_typeset_minus_sign_reads_as_a_minus(sess3, monkeypatch):
    """A port leniency (docs/differences.md, "Motion Compensation and Average Time Series: the
    dialogs"): MATLAB's str2double gives NaN for "−4" (U+2212), so the figure's shift box stored
    NaN, and the port's put the old shift back -- a pasted "−4" averaged without its shift. Now it
    is -4: in the figure's shift and Scan boxes (averagegui._typed_number) and in the typed lists
    of the generic dialog; text that is no number is still refused as before."""
    from mrpytools.analysis.averagegui import TYPESET_MINUS, AverageGuiModel, _typed_number
    v, datas = sess3
    assert TYPESET_MINUS == MINUS and MINUS != "-"
    assert _typed_number(MINUS + "4") == -4.0 and _typed_number(" " + MINUS + "4.5 ") == -4.5
    assert _typed_number("-4") == -4.0 and _typed_number("4") == 4.0
    assert np.isnan(_typed_number(MINUS)) and np.isnan(_typed_number("oops"))
    m = AverageGuiModel("Raw")
    m.set_scan(2)
    assert m.shift_text_edited(MINUS + "4") == "-4" and m.shift.tolist() == [0, -4, 0]
    assert m.shift_text_edited("oops") == "-4"                  # (no number: the old shift back)
    assert m.scan_text_edited(MINUS + "3") == 1                 # (kept between 1 and nScans)
    # the generic dialog's typed lists, and the average they make
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(
        d, scanList="1 2", shiftList="0 " + MINUS + "2", reverseList="0 1", aveGroupName="AvgM"))
    p = average_tseries(v)
    np.testing.assert_array_equal(p.shiftList, [[0, -2]])
    ave = load_tseries(v, 1, None, None, None, None, "double", view_get(v, "groupNum", "AvgM"))
    b = np.roll(datas[1][..., JUNK:], -2, axis=3)[..., ::-1]
    np.testing.assert_allclose(ave, (datas[0][..., JUNK:] + b) / 2, rtol=1e-5, atol=1e-5)


def test_the_boxes_read_text_with_matlabs_str2double(sess3):
    """averageTSeriesGUI reads the Scan and shift boxes with str2double: mlab.str2double's rules,
    not Python's float() (the port's own copy until 2026-12-16, tests/test_mlab_rule.py) -- '1_0'
    is NaN (float: 10), '1,000' is 1000 and '0x10' 16 (float: refused), '1d3' NaN, 'Inf' Inf; a
    complex number is NaN (the boxes take a real number). NaN keeps the old shift; in the Scan
    box it is scan 1 (MATLAB's min(max(1, NaN), nScans))."""
    from mrpytools.analysis.averagegui import AverageGuiModel, _typed_number
    assert np.isnan(_typed_number("1_0")) and np.isnan(_typed_number("1d3"))
    assert _typed_number("1,000") == 1000.0 and _typed_number("0x10") == 16.0
    assert _typed_number(" 2 ") == 2.0 and _typed_number("inf") == np.inf
    assert np.isnan(_typed_number("2i")) and np.isnan(_typed_number("1+2i"))
    m = AverageGuiModel("Raw")
    m.set_scan(2)
    assert m.shift_text_edited("0x2") == "2" and m.shift.tolist() == [0, 2, 0]
    assert m.shift_text_edited("1_0") == "2" and m.shift.tolist() == [0, 2, 0]   # (NaN: kept)
    assert m.shift_text_edited("-1,0") == "-10" and m.shift.tolist() == [0, -10, 0]
    assert m.scan_text_edited("1_0") == 1 and m.scan_text_edited("0x3") == 3


def test_a_shift_that_is_no_whole_number_is_refused(sess3, monkeypatch):
    """MATLAB's circshift refuses a shift that is no whole number; the port's np.roll took int()
    of it -- a script's -4.6 averaged with -4, without a word. Refused now (docs/differences.md),
    before the average's group is made or anything computed: a script's params with a ValueError
    that names the value (also NaN and Inf), the generic dialog's typed list with a warning; whole
    numbers written as floats (-4.0) average as before."""
    from mrpytools.analysis.average import bad_shifts
    v, datas = sess3
    assert bad_shifts([0.0, -4.0, 3]) == [] and bad_shifts(np.array([[0, -4.6]])) == [-4.6]
    assert bad_shifts([np.nan, 2.5, np.inf, -1])[1] == 2.5
    assert len(bad_shifts([np.nan, np.inf])) == 2
    for value, shown in ((-4.6, "-4.6 is"), (np.nan, "nan is"), (np.inf, "inf is")):
        p = average_reconcile_params("Raw", None, scan_list=[1, 2])
        p.shiftList = np.array([[0.0, value]])
        p.reverseList = np.array([[0.0, 1.0]])
        with pytest.raises(ValueError, match=r"\(averageTSeries\) shiftList: %s no whole number of "
                                             r"frames" % shown):
            average_tseries(v, p)
        assert view_get(v, "groupNames") == ["Raw"]               # (nothing made)
    assert average_tseries(v, p, just_get_params=True) is not None   # (params only: not refused)
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(
        d, scanList="1 2", shiftList="0 2.5", reverseList="0 1"))
    assert average_tseries(v) is None
    assert warned[-1] == ("(averageTSeries) shiftList: 2.5 is no whole number of frames (a scan is "
                          "shifted by whole frames, as MATLAB's circshift requires)")
    assert view_get(v, "groupNames") == ["Raw"]
    p.shiftList = np.array([[0.0, -4.0]])
    average_tseries(v, p)
    ave, _ = _ave_data(v)
    b = np.roll(datas[1][..., JUNK:], -4, axis=3)[..., ::-1]
    np.testing.assert_allclose(ave, (datas[0][..., JUNK:] + b) / 2, rtol=1e-5, atol=1e-5)


def test_scans_3_and_4_without_a_window(tmp_path, monkeypatch):
    """A script's average_tseries(v, scan_list=[3, 4]) without params and without a window: the
    generic dialog (which answers its defaults without a GUI) gives one shift and one reverse per
    listed scan; its params name the listed scans' files (as averageTSeriesGUI's OK does), so the
    reconcile pairs each scan with its own entries -- with tseriesfiles 'any' it looked them up by
    scan number and averaging scans 3 and 4 raised IndexError. Then the dialog's answers: a shift
    and a reverse of scan 4 applied to scan 4, and a scan that is not in the group refused."""
    rng = np.random.default_rng(3)
    datas = [(rng.standard_normal(DIMS + (T,)) + 10 * k).astype(np.float32) for k in range(4)]
    v = make_session(str(tmp_path / "s"), datas, junk=JUNK, monkeypatch=monkeypatch)
    try:
        p = average_tseries(v, scan_list=[3, 4])
        np.testing.assert_array_equal(p.scanList, [[3, 4]])
        np.testing.assert_array_equal(p.shiftList, [[0, 0]])
        np.testing.assert_array_equal(p.reverseList, [[0, 0]])
        assert list(np.ravel(p.tseriesfiles)) == ["run03.nii", "run04.nii"]
        assert p.description == "Average from Raw of scans: 3  4"
        ave, g = _ave_data(v)
        np.testing.assert_allclose(ave, (datas[2][..., JUNK:] + datas[3][..., JUNK:]) / 2,
                                   rtol=1e-5, atol=1e-5)
        assert view_get(v, "description", 1, g) == "Average from Raw of scans: 3  4"
        # the dialog's answers, per listed scan
        monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(
            d, shiftList="0 -2", reverseList="0 1", aveGroupName="Avg34"))
        p = average_tseries(v, scan_list=[3, 4])
        np.testing.assert_array_equal(p.shiftList, [[0, -2]])
        np.testing.assert_array_equal(p.reverseList, [[0, 1]])
        g = view_get(v, "groupNum", "Avg34")
        ave = load_tseries(v, 1, None, None, None, None, "double", g)
        b = np.roll(datas[3][..., JUNK:], -2, axis=3)[..., ::-1]
        np.testing.assert_allclose(ave, (datas[2][..., JUNK:] + b) / 2, rtol=1e-5, atol=1e-5)
        warned = []
        monkeypatch.setattr(mlr, "warn", warned.append)
        monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(
            d, scanList="3 5", shiftList="0 0", reverseList="0 0"))
        assert average_tseries(v, scan_list=[3, 4]) is None
        assert warned and "scanList: 5 not a scan of group Raw (1 to 4)" in warned[-1]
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
