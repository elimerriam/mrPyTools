"""The guard against a second writer of mrSession.mat (core/mlr.py ``save_session``, io/session.py
stamps; not in MATLAB). The same session may be open in MATLAB's mrLoadRet and in mrPyTools; each
keeps it in memory, and whoever saved last used to discard silently what the other had added.

Synthetic sessions (tests/_session_factory.py); "MATLAB" saving the session is simulated by
rewriting mrSession.mat with a scan or a group added and a MATLAB header, as MATLAB's save does.
"""

import hashlib
import os
import time

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import (CANCEL, OVERWRITE, SessionChangedError, as_struct_array, mlr,
                                open_session, save_session)
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io import session as ses
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list

MATLAB_HEADER = "MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Wed Nov 25 10:41:17 2026"


@pytest.fixture
def view(tmp_path, monkeypatch):
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    del mlr.warn                                           # (silenced for mrInit only)
    yield v
    mlr.reset()


def _file(v=None):
    return os.path.join(mlr.home_dir, "mrSession.mat")


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _matlab_saves(home, *, scan=None, group=None, header=MATLAB_HEADER):
    """What the other program does: add a scan (file name ``scan``) to the first group and/or a
    group named ``group`` (one scan), and save mrSession.mat."""
    path = os.path.join(home, "mrSession.mat")
    d = matfile.loadmat(path)
    groups = as_struct_array(d["groups"])
    first = groups[0]
    scans = as_list(first.scanParams)
    if scan is not None:
        extra = scans[0].copy(deep=False)
        extra.fileName = scan
        first.scanParams = MatStructArray(scans + [extra], None, (1, len(scans) + 1))
    if group is not None:
        g = first.copy(deep=False)
        g.name = group
        g.scanParams = MatStructArray([scans[0]], None, (1, 1))
        groups = MatStructArray(list(groups) + [g], groups.fieldnames, (1, len(groups) + 1))
    matfile.savemat(path, {"session": d["session"], "groups": groups}, header_text=header)
    return _sha(path)


def _answer(monkeypatch, headless_ui, answer):
    """mlr.ui.ask_question answers ``answer`` (the call is still recorded)."""
    asked = headless_ui.ask_question

    def ask(question, choices, default=None):
        asked(question, choices, default)
        return answer
    monkeypatch.setattr(headless_ui, "ask_question", ask)


def _questions(headless_ui):
    return [c for c in headless_ui.calls_to("ask_question") if "mrSession.mat" in c.args[0]]


# ----------------------------------------------------------------------------- stamps
def test_open_stamps_the_file_and_save_restamps_it(view, headless_ui):
    stamp = mlr.session_stamp
    path = _file()
    data = open(path, "rb").read()
    assert stamp.path == os.path.realpath(path) and stamp.size == len(data)
    assert stamp.sha256 == hashlib.sha256(data).hexdigest()
    assert stamp.content_sha256 == hashlib.sha256(data[128:]).hexdigest()
    assert stamp.mtime_ns == os.stat(path).st_mtime_ns
    assert ses.session_stamp(mlr.home_dir) == stamp          # (taken is not compared)
    assert ses.load_session(mlr.home_dir, return_stamp=True)[3] == stamp
    assert len(ses.load_session(mlr.home_dir)) == 3          # the old call is unchanged
    mlr.session.description = "changed here"
    assert save_session() == path
    assert mlr.session_stamp.sha256 == _sha(path) != stamp.sha256
    assert _questions(headless_ui) == []                     # our own file: nothing asked
    view_set(view, "newGroup", "Averages")                   # (saves again, no question)
    assert _questions(headless_ui) == [] and mlr.session_stamp.sha256 == _sha(path)
    mlr.reset()
    assert mlr.session_stamp is None


# ----------------------------------------------------------------------------- the guard
def test_without_a_gui_a_changed_file_is_not_overwritten(view, headless_ui):
    path = _file()
    theirs = _matlab_saves(mlr.home_dir, scan="tseries-261125-104012.nii")
    with pytest.raises(SessionChangedError) as e:
        view_set(view, "newGroup", "Averages")
    assert _sha(path) == theirs                              # MATLAB's file is untouched
    (q,) = _questions(headless_ui)
    assert q.args[1] == [OVERWRITE, CANCEL] and q.args[2] == CANCEL
    assert "changed by another program" in q.args[0] and "mrLoadRet" in q.args[0]
    assert "1 scan of group Raw (tseries-261125-104012.nii)" in q.args[0]
    msg = str(e.value)
    assert msg.startswith("mrSession.mat was not saved") and "save_session(force=True)" in msg
    assert "tseries-261125-104012.nii" in msg
    assert e.value.change.current.sha256 == theirs
    # the change is in memory only, and the next save asks again
    assert view_get(view, "groupNames") == ["Raw", "Averages"]
    with pytest.raises(SessionChangedError):
        save_session()
    assert len(_questions(headless_ui)) == 2
    assert not [f for f in os.listdir(mlr.home_dir) if f.startswith("mrSession.overwritten")]


def test_overwrite_keeps_the_other_version(view, headless_ui, monkeypatch):
    path = _file()
    theirs_bytes = None
    _matlab_saves(mlr.home_dir, group="Concatenation")
    theirs_bytes = open(path, "rb").read()
    _answer(monkeypatch, headless_ui, OVERWRITE)
    view_set(view, "newGroup", "Averages")
    (q,) = _questions(headless_ui)
    assert "group Concatenation (1 scan)" in q.args[0]
    saved = matfile.loadmat(path)
    assert [g.name for g in as_list(saved["groups"])] == ["Raw", "Averages"]
    kept = [f for f in os.listdir(mlr.home_dir) if f.startswith("mrSession.overwritten-")]
    assert len(kept) == 1 and kept[0].endswith(".mat")
    assert open(os.path.join(mlr.home_dir, kept[0]), "rb").read() == theirs_bytes
    assert open(path + ".bak", "rb").read() == theirs_bytes  # (the usual backup, too)
    assert any("overwritten" in m and kept[0] in m for m in headless_ui.messages)
    assert mlr.session_stamp.sha256 == _sha(path)
    save_session()                                           # ours again: no new question
    assert len(_questions(headless_ui)) == 1


def test_force_overwrites_without_asking(view, headless_ui):
    _matlab_saves(mlr.home_dir, scan="other.nii")
    save_session(force=True)
    assert _questions(headless_ui) == []
    assert [f for f in os.listdir(mlr.home_dir) if f.startswith("mrSession.overwritten-")]
    assert len(as_list(as_list(matfile.loadmat(_file())["groups"])[0].scanParams)) == 1


def test_the_same_session_saved_again_is_no_change(view, headless_ui):
    """MATLAB's save puts the time in the file's header: the same session saved again (another
    hash) and a file only touched (another mtime) are not changes."""
    path = _file()
    d = matfile.loadmat(path)
    matfile.savemat(path, d, header_text=MATLAB_HEADER)
    assert _sha(path) != mlr.session_stamp.sha256
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
    assert ses.session_change(mlr.home_dir, mlr.session_stamp) is None
    save_session()
    assert _questions(headless_ui) == []


def test_a_deleted_file_is_asked_about(view, headless_ui, monkeypatch):
    path = _file()
    os.remove(path)
    with pytest.raises(SessionChangedError, match="deleted or renamed"):
        save_session()
    (q,) = _questions(headless_ui)
    assert q.args[1] == ["Save", CANCEL] and q.args[2] == CANCEL
    assert not os.path.exists(path)
    _answer(monkeypatch, headless_ui, "Save")
    save_session()
    assert os.path.isfile(path) and mlr.session_stamp.sha256 == _sha(path)


def test_cancel_stops_the_command_that_saves(view, headless_ui):
    """save_new_tseries (averaging, concatenation, motion compensation) writes the time series,
    then viewSet newScan saves the session: the exception reaches the command's caller."""
    from mrpytools.io.tseries import save_new_tseries
    _matlab_saves(mlr.home_dir, scan="theirs.nii")
    hdr = view_get(view, "niftiHdr", 1)
    with pytest.raises(SessionChangedError):
        save_new_tseries(view, np.zeros((4, 4, 3, 5), np.float32), hdr=hdr)
    assert view_get(view, "nScans") == 2                     # in memory
    on_disk = as_list(as_list(matfile.loadmat(_file())["groups"])[0].scanParams)
    assert [s.fileName for s in on_disk][-1] == "theirs.nii"


def test_sessions_made_in_memory_and_other_home_dirs_are_not_compared(tmp_path, headless_ui):
    # a session built in memory (no stamp): written as before, then stamped
    mlr.reset()
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(mrLoadRetVersion=4.7, description="d")
    mlr.groups = MatStructArray([MatStruct(auxParams=None, name="Raw", scanParams=None)],
                                ["auxParams", "name", "scanParams"], (1, 1))
    assert mlr.session_stamp is None
    save_session()
    assert mlr.session_stamp is not None and mlr.session_stamp.sha256 == _sha(_file())
    # the home directory changed (viewSet homeDir): the stamp is another file's
    other = tmp_path / "other"
    other.mkdir()
    v = new_view()
    view_set(v, "homeDir", str(other))
    assert ses.session_change(mlr.home_dir, mlr.session_stamp) is None
    save_session()
    assert os.path.isfile(other / "mrSession.mat") and _questions(headless_ui) == []
    mlr.reset()


def test_session_differences_lists_what_would_go():
    def g(name, *files):
        return MatStruct(name=name, auxParams=None, scanParams=MatStructArray(
            [MatStruct(fileName=f) for f in files], None, (1, len(files))) if files else None)
    disk = MatStructArray([g("Raw", "a.nii", "b.nii"), g("Averages", "x.nii", "y.nii", "z.nii",
                                                         "w.nii"), g("Concat", "c.nii")],
                          None, (1, 3))
    mem = MatStructArray([g("Raw", "a.nii", "b.nii"), g("Averages", "x.nii"), g("New")],
                         None, (1, 3))
    assert ses.session_differences(disk, mem) == [
        "3 scans of group Averages (y.nii, z.nii, w.nii)", "group Concat (1 scan)"]
    assert ses.session_differences(mem, mem) == []
    many = MatStructArray([g(f"G{i}", "a.nii") for i in range(9)], None, (1, 9))
    out = ses.session_differences(many, mem, limit=4)
    assert len(out) == 4 and out[-1] == "... and 6 more"


def test_reopening_takes_a_new_stamp(view, headless_ui):
    _matlab_saves(mlr.home_dir, scan="theirs.nii")
    open_session(mlr.home_dir)                                # MATLAB's version, freshly read
    assert mlr.session_stamp.sha256 == _sha(_file())
    v = new_view()
    view_set(v, "newGroup", "Averages")
    assert _questions(headless_ui) == []
    groups = as_list(matfile.loadmat(_file())["groups"])
    assert [x.name for x in groups] == ["Raw", "Averages"]
    assert [s.fileName for s in as_list(groups[0].scanParams)][-1] == "theirs.nii"


def test_a_declined_save_is_a_warning_in_the_gui_not_an_error_dialog(headless_ui):
    # report_error (what every GUI handler calls) shows a SessionChangedError's short summary as
    # a warning -- the log and the status bar -- instead of an error dialog with a traceback: in
    # the GUI the user has just answered Cancel to the question that explained everything.
    from mrpytools.core.ui import report_error
    text = report_error(SessionChangedError("the long message for scripts"))
    assert text == SessionChangedError.summary
    assert headless_ui.warnings == [SessionChangedError.summary]
    assert not headless_ui.errors
