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


# ----------------------------------------------------------------------------- review fixes
def _utf8_char_str(self, s, name):
    """matfile's writer, but text as MATLAB writes it (miUTF8) instead of UTF-16."""
    dims = (0, 0) if not s else (1, len(s))
    return self._header(matfile.mxCHAR, dims, name) + self.elem(matfile.miUTF8, s.encode("utf-8"))


def _write_as_matlab(path, variables, header=MATLAB_HEADER):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(matfile._Writer, "_char_str", _utf8_char_str)
        matfile.savemat(path, variables, header_text=header)


def test_the_same_session_encoded_as_matlab_does_is_no_change(view, headless_ui):
    """MATLAB writes text as UTF-8 and mrPyTools as UTF-16: MATLAB re-saving a session that
    mrPyTools wrote (Save Session, Edit mrSession > OK) changes both byte hashes. The decoded
    content is compared then: the same session is no change, a real change still is one."""
    path = _file()
    view_set(view, "newGroup", "Averages")                    # mrPyTools writes (UTF-16)
    d = matfile.loadmat(path)
    _write_as_matlab(path, d)                                 # MATLAB saves it unchanged
    stamp = mlr.session_stamp
    current = ses.session_stamp(mlr.home_dir)
    assert current.sha256 != stamp.sha256 and current.content_sha256 != stamp.content_sha256
    assert current.content_digest == stamp.content_digest is not None
    assert ses.session_change(mlr.home_dir, stamp) is None
    view_set(view, "newGroup", "Concatenation")               # saves without a question
    assert _questions(headless_ui) == []
    assert [g.name for g in as_list(matfile.loadmat(path)["groups"])] == \
        ["Raw", "Averages", "Concatenation"]
    # a real change written the MATLAB way is one
    d = matfile.loadmat(path)
    d["session"].description = "edited in MATLAB"
    _write_as_matlab(path, d)
    change = ses.session_change(mlr.home_dir, mlr.session_stamp)
    assert change is not None and not change.moved
    with pytest.raises(SessionChangedError):
        save_session()


def test_content_digest_normalises_types_not_values():
    D = ses.content_digest
    assert D({"a": 1.0}) == D({"a": np.float32(1)}) == D({"a": np.array([[1]], np.uint8)}) \
        == D({"a": True})
    assert D({"a": None}) == D({"a": ""}) == D({"a": np.zeros((0, 3))})
    assert D({"a": np.nan}) == D({"a": np.array([[-np.nan]])}) and D({"a": -0.0}) == D({"a": 0.0})
    assert D({"a": 1.0}) != D({"a": 2.0}) and D({"a": "x"}) != D({"a": "y"})
    assert D({"a": np.ones((1, 2))}) != D({"a": np.ones((2, 1))})
    assert D(MatStruct(a=1.0, b=2.0)) != D(MatStruct(b=2.0, a=1.0))           # field order kept
    assert D(MatStruct(a=1.0)) == D(MatStructArray([MatStruct(a=1.0)], ["a"], (1, 1)))
    assert D(np.array([[1.0, "x"]], dtype=object)) != D(np.array([["x", 1.0]], dtype=object))
    assert D({"a": 1.0, "b": 2.0}) == D({"b": 2.0, "a": 1.0})                  # variables by name
    with pytest.raises(TypeError):
        D({"a": object()})


@pytest.mark.session
def test_matlabs_own_encoding_of_the_example_session_is_no_change(session_dir, tmp_path):
    """On a copy of the example mrSession.mat (MATLAB-written: UTF-8 text, doubles stored as
    small integers): mrPyTools writes it its own way, then MATLAB's original bytes are put back --
    as if MATLAB had saved the unchanged session. No change, no question."""
    import shutil
    original = open(os.path.join(session_dir, "mrSession.mat"), "rb").read()
    shutil.copy(os.path.join(session_dir, "mrSession.mat"), tmp_path / "mrSession.mat")
    open_session(tmp_path)
    try:
        save_session()
        ours = mlr.session_stamp
        (tmp_path / "mrSession.mat").write_bytes(original)
        theirs = ses.session_stamp(tmp_path)
        assert theirs.sha256 != ours.sha256 and theirs.content_sha256 != ours.content_sha256
        assert ses.session_change(tmp_path, ours) is None
    finally:
        mlr.reset()


def test_another_session_in_a_new_home_dir_is_asked_about(view, headless_ui, tmp_path):
    """viewSet homeDir to a directory holding another session's mrSession.mat: that file is
    compared (and asked about) instead of being overwritten without a word. An identical copy
    is no change; a directory without a session file is written as before."""
    other = tmp_path / "other"
    os.makedirs(other / "Raw" / "TSeries")
    d = matfile.loadmat(_file())
    d["session"].description = "another session"
    matfile.savemat(str(other / "mrSession.mat"), d)
    theirs = _sha(str(other / "mrSession.mat"))
    view_set(view, "homeDir", str(other))
    change = ses.session_change(mlr.home_dir, mlr.session_stamp)
    assert change is not None and change.moved
    with pytest.raises(SessionChangedError, match="another session's file"):
        save_session()
    (q,) = _questions(headless_ui)
    assert "is not the file mrPyTools read or last wrote" in q.args[0]
    assert "viewSet homeDir" in q.args[0] and "close and reopen" not in q.args[0]
    assert _sha(str(other / "mrSession.mat")) == theirs
    # an identical copy: nothing to lose
    copy = tmp_path / "copy"
    copy.mkdir()
    import shutil
    shutil.copy(mlr.session_stamp.path, copy / "mrSession.mat")
    view_set(view, "homeDir", str(copy))
    assert ses.session_change(mlr.home_dir, mlr.session_stamp) is None


def test_a_relinked_session_file_is_compared(tmp_path, headless_ui, monkeypatch):
    """mrSession.mat a link, re-pointed to another file after mrPyTools read it."""
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    home = mlr.home_dir
    try:
        real_a = tmp_path / "a.mat"
        os.replace(_file(), real_a)
        os.symlink(real_a, _file())
        open_session(home)
        d = matfile.loadmat(str(real_a))
        d["session"].description = "file b"
        real_b = tmp_path / "b.mat"
        matfile.savemat(str(real_b), d)
        os.remove(_file())
        os.symlink(real_b, _file())
        change = ses.session_change(home, mlr.session_stamp)
        assert change is not None and change.moved
        with pytest.raises(SessionChangedError):
            save_session()
        assert os.path.islink(_file()) and matfile.loadmat(str(real_b))["session"].description \
            == "file b"
    finally:
        del v
        mlr.reset()


def test_the_stamp_is_of_the_bytes_written_not_the_file_read_back(view, headless_ui, monkeypatch):
    """A save by the other program right after mrPyTools' rename must not be taken for
    mrPyTools' own: the stamp comes from the bytes written, so the next save notices it."""
    real_replace = os.replace
    state = {"armed": True}

    def replace(src, dst):
        real_replace(src, dst)
        if state["armed"] and os.path.basename(dst) == "mrSession.mat":
            state["armed"] = False
            _matlab_saves(mlr.home_dir, scan="theirs-right-after.nii")
    monkeypatch.setattr(os, "replace", replace)
    mlr.session.description = "ours"
    save_session()
    assert not state["armed"]
    on_disk = _sha(_file())
    assert mlr.session_stamp.sha256 != on_disk                 # ours, not theirs
    with pytest.raises(SessionChangedError, match="theirs-right-after.nii"):
        save_session()


def test_the_file_is_checked_after_the_session_is_serialised(view, headless_ui, monkeypatch):
    """The check comes immediately before the rename, not before the (slow) serialisation: a
    save by the other program while mrPyTools serialises is noticed."""
    real_init = ses.PendingSessionFile.__init__
    state = {}

    def init(self, *a, **k):
        real_init(self, *a, **k)
        state["theirs"] = _matlab_saves(mlr.home_dir, scan="theirs-meanwhile.nii")
    monkeypatch.setattr(ses.PendingSessionFile, "__init__", init)
    with pytest.raises(SessionChangedError, match="theirs-meanwhile.nii"):
        save_session()
    assert _sha(_file()) == state["theirs"]                    # theirs, untouched
    assert [f for f in os.listdir(mlr.home_dir) if f.startswith(".mrpy_")] == []  # no temp left


def test_overwrite_asks_again_if_the_file_changes_during_the_question(view, headless_ui,
                                                                     monkeypatch):
    path = _file()
    _matlab_saves(mlr.home_dir, scan="first.nii")
    answers = []

    def ask(question, choices, default=None):
        answers.append(question)
        if len(answers) == 1:                          # the other program saves again meanwhile
            _matlab_saves(mlr.home_dir, scan="second.nii")
        return OVERWRITE
    monkeypatch.setattr(headless_ui, "ask_question", ask)
    save_session()
    assert len(answers) == 2 and "second.nii" in answers[1]
    kept = sorted(f for f in os.listdir(mlr.home_dir) if f.startswith("mrSession.overwritten-"))
    assert len(kept) == 2
    assert mlr.session_stamp.sha256 == _sha(path)


def test_a_v73_file_is_named_and_no_reopen_is_advised(view, headless_ui):
    """MATLAB's saveSession passes no format: with MATLAB's MAT-file preference at v7.3 the file
    is HDF5, which mrPyTools cannot read -- the question says so (and what to do), and does not
    advise reopening the session."""
    path = _file()
    with open(path, "wb") as f:
        f.write(b"MATLAB 7.3 MAT-file, Platform: MACA64, Created on: Wed Nov 25 10:41:17 2026 "
                b"HDF5 schema 1.00 .".ljust(128, b" ") + b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
    with pytest.raises(SessionChangedError) as e:
        save_session()
    (q,) = _questions(headless_ui)
    assert "MAT v7.3 (HDF5)" in q.args[0] and "MAT-Files" in q.args[0] and "-v7" in q.args[0]
    assert "reopen" not in q.args[0]
    assert "Reopen" not in str(e.value) and "force=True" in str(e.value)


def test_a_declined_save_is_remembered_until_a_save_succeeds(view, headless_ui):
    assert mlr.unsaved_change is None
    _matlab_saves(mlr.home_dir, scan="theirs.nii")
    with pytest.raises(SessionChangedError):
        view_set(view, "newGroup", "Averages")
    assert isinstance(mlr.unsaved_change, ses.SessionChange)
    save_session(force=True)
    assert mlr.unsaved_change is None
    _matlab_saves(mlr.home_dir, scan="theirs2.nii")
    with pytest.raises(SessionChangedError):
        save_session()
    assert mlr.unsaved_change is not None
    open_session(mlr.home_dir)
    assert mlr.unsaved_change is None


def test_a_cancelled_new_group_does_not_make_the_session_unopenable(view, headless_ui):
    """The scenario of the review: MATLAB saves; New Group is cancelled (the default) but the
    group stays in memory; the user selects it and quits. mrLastView.mat must not name a group
    mrSession.mat lacks -- MATLAB's mrOpenWindow would stop in mrErrorDlg, mrPyTools could not
    start: it is fitted to the file, with a warning, and the session opens."""
    from mrpytools.core.lastview import mr_open_window, mr_save_view
    home = mlr.home_dir
    _matlab_saves(home, scan="theirs.nii")
    with pytest.raises(SessionChangedError):
        view_set(view, "newGroup", "Averages")
    view_set(view, "curGroup", 2)
    assert view_get(view, "groupName") == "Averages"
    path = mr_save_view(view)
    assert any("fitted to the mrSession.mat on disk" in w and "Averages" in w
               for w in headless_ui.warnings)
    saved, _ = ses.load_last_view(home)
    n_file_groups = len(as_list(matfile.loadmat(_file())["groups"]))
    assert n_file_groups == 1 and saved.curGroup == 1.0 and path.endswith("mrLastView.mat")
    mlr.reset()
    open_session(home)
    v2 = mr_open_window()
    assert view_get(v2, "curGroup") == 1 and view_get(v2, "groupName") == "Raw"


def test_a_stale_last_view_opens_with_a_warning(view, headless_ui):
    """A mrLastView.mat that names a group mrSession.mat lacks (written when another program had
    more groups): mrPyTools shows the nearest group, with a warning, instead of failing."""
    from mrpytools.core.lastview import mr_open_window, mr_save_view
    home = mlr.home_dir
    view_set(view, "newGroup", "Averages")
    view_set(view, "curGroup", 2)
    mr_save_view(view)                                       # consistent: group 2 of 2
    d = matfile.loadmat(_file())                             # MATLAB deletes the group
    matfile.savemat(_file(), {"session": d["session"], "groups": as_list(d["groups"])[0]},
                    header_text=MATLAB_HEADER)
    mlr.reset()
    open_session(home)
    v2 = mr_open_window()
    assert view_get(v2, "curGroup") == 1
    assert any("mrLastView.mat names group 2, but the session has 1 group" in w
               for w in headless_ui.warnings)


def test_fit_view_maps_groups_by_name_and_scans_by_file():
    """A cancelled deleteGroup leaves memory with one group less: mrLastView.mat's per-group
    entries must follow the groups by name, not by index."""
    from mrpytools.core.lastview import fit_view_to_groups

    def g(name, *files):
        return MatStruct(name=name, auxParams=None, scanParams=MatStructArray(
            [MatStruct(fileName=f) for f in files], None, (1, len(files))) if files else None)
    disk = MatStructArray([g("Raw", "a.nii", "b.nii"), g("MotionComp", "m.nii"),
                           g("Averages", "x.nii", "y.nii")], None, (1, 3))
    mem = MatStructArray([g("Raw", "a.nii", "b.nii"), g("Averages", "y.nii")], None, (1, 2))
    gs = MatStructArray([MatStruct(curAnalysis=None), MatStruct(curAnalysis=1.0)], None, (1, 2))
    s = MatStruct(curGroup=2.0, curScan=1.0, analyses=["A"], curAnalysis=1.0,
                  loadedAnalyses=[["raw analysis"], []], groupScanNum=np.array([[2.0, 1.0]]),
                  groupSettings=gs)
    notes = fit_view_to_groups(s, mem, disk)
    assert s.curGroup == 3.0 and s.curScan == 2.0                # Averages, y.nii
    assert s.analyses == ["A"] and s.curAnalysis == 1.0
    assert s.loadedAnalyses == [["raw analysis"], None, []]
    np.testing.assert_array_equal(s.groupScanNum, [[2.0, 0.0, 2.0]])
    assert [e.curAnalysis for e in as_list(s.groupSettings)] == [None, None, 1.0]
    assert any("is group 3 in the file" in n for n in notes)
    # the current group is not in the file at all: the nearest one, without its analyses
    s = MatStruct(curGroup=2.0, curScan=1.0, analyses=["A"], curAnalysis=1.0,
                  loadedAnalyses=[], groupScanNum=None)
    notes = fit_view_to_groups(s, MatStructArray([g("Raw", "a.nii"), g("New", "n.nii")], None,
                                                 (1, 2)), disk)
    assert s.curGroup == 2.0 and s.curScan == 1.0 and s.analyses == [] and s.curAnalysis is None
    assert any("not in the file: group New" in n for n in notes)


# ----------------------------------------------------------------------------- quitting
def test_quitting_with_a_declined_save_asks(view, headless_ui, monkeypatch):
    """core/mlr.py confirm_quit (the window's closeEvent): nothing to ask without a declined
    save; with one, Cancel (the default) keeps the window open, Quit without saving leaves the
    file alone, Overwrite writes mrPyTools' session (and keeps the other version)."""
    from mrpytools.core.mlr import QUIT_WITHOUT_SAVING, confirm_quit
    assert confirm_quit() is True and _questions(headless_ui) == []
    _matlab_saves(mlr.home_dir, scan="theirs.nii")
    with pytest.raises(SessionChangedError):
        view_set(view, "newGroup", "Averages")
    theirs = _sha(_file())
    assert confirm_quit() is False                           # (no GUI: Cancel)
    q = _questions(headless_ui)[-1]
    assert q.args[1] == [OVERWRITE, QUIT_WITHOUT_SAVING, CANCEL] and q.args[2] == CANCEL
    assert "Only in mrPyTools, and lost if you quit without saving: group Averages" in q.args[0]
    assert "Only in the file, and lost if you overwrite it: 1 scan of group Raw (theirs.nii)" \
        in q.args[0]
    _answer(monkeypatch, headless_ui, QUIT_WITHOUT_SAVING)
    assert confirm_quit() is True and _sha(_file()) == theirs
    _answer(monkeypatch, headless_ui, OVERWRITE)
    assert confirm_quit() is True and mlr.unsaved_change is None
    assert [g.name for g in as_list(matfile.loadmat(_file())["groups"])] == ["Raw", "Averages"]
    assert [f for f in os.listdir(mlr.home_dir) if f.startswith("mrSession.overwritten-")]


def test_quitting_after_the_file_was_deleted_offers_save(view, headless_ui, monkeypatch):
    from mrpytools.core.mlr import QUIT_WITHOUT_SAVING, confirm_quit
    os.remove(_file())
    with pytest.raises(SessionChangedError):
        view_set(view, "newGroup", "Averages")
    _answer(monkeypatch, headless_ui, "Save")
    assert confirm_quit() is True
    q = _questions(headless_ui)[-1]
    assert q.args[1] == ["Save", QUIT_WITHOUT_SAVING, CANCEL]
    assert os.path.isfile(_file()) and mlr.unsaved_change is None


def test_the_upfront_check_asks_once_and_records_nothing(view, headless_ui, monkeypatch):
    """check_session_file (Average, Concatenate, motion compensation): asks before the command
    starts. Cancel raises with the command named, changes nothing and sets no unsaved change;
    Overwrite writes at once, so the command's own saves ask nothing."""
    from mrpytools.core.mlr import check_session_file
    check_session_file("Average time series")                 # unchanged file: nothing
    assert _questions(headless_ui) == []
    _matlab_saves(mlr.home_dir, scan="theirs.nii")
    with pytest.raises(SessionChangedError) as e:
        check_session_file("Average time series")
    (q,) = _questions(headless_ui)
    assert q.args[0].startswith("Before 'Average time series': mrSession.mat was changed")
    assert "Cancel: 'Average time series' is not run" in q.args[0]
    assert e.value.summary.startswith("'Average time series' was not run")
    assert mlr.unsaved_change is None
    _answer(monkeypatch, headless_ui, OVERWRITE)
    check_session_file("Average time series")
    assert mlr.session_stamp.sha256 == _sha(_file()) and len(_questions(headless_ui)) == 2
    view_set(view, "newGroup", "Averages")
    assert len(_questions(headless_ui)) == 2
