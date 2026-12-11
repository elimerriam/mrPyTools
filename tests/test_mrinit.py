"""Tests for core/mrinit.py (mrInit, makeEmptyMLRDir, mrReadme, fixFramePeriods)."""

import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import (make_empty_mlr_dir, mr_init, put_on_top_of_list, isgroup,
                                   _match_stim_files)
from mrpytools.core.view import new_view, view_get
from mrpytools.io import matfile, mlrimage, nifti
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, as_list, savemat


# ---------------------------------------------------------------------------- helpers
def _write(path, shape, tr=1.5, xyzt=10.0, pix=(2.0, 2.0, 3.0)):
    pd = np.ones((8, 1))
    pd[1:4, 0] = pix
    if len(shape) > 3:
        pd[4, 0] = tr
    q = np.diag([*pix, 1.0])
    h = MatStruct(pixdim=pd, xyzt_units=xyzt, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    data = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape, order="F")
    nifti.write_nifti(str(path), data, h, "float32")
    return data


def _raw_session(root, extra=True):
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    _write(os.path.join(ts, "run01.nii"), (4, 5, 3, 6), tr=1.5, xyzt=10.0)          # mm + s
    _write(os.path.join(ts, "run02.hdr"), (4, 5, 3, 7), tr=2000.0, xyzt=18.0)       # mm + ms
    if extra:
        _write(os.path.join(ts, "anat.nii"), (4, 5, 3))                             # 3-D: 1 frame
        _write(os.path.join(ts, "bad.name.nii"), (4, 5, 3, 2))                      # dot: skipped
        open(os.path.join(ts, "notes.txt"), "w").close()
    return root


@pytest.fixture
def hooks(monkeypatch):
    log = {"warn": [], "disp": [], "asked": []}
    monkeypatch.setattr(mlr, "warn", log["warn"].append)
    monkeypatch.setattr(mlr, "disp", log["disp"].append)
    real_ask = mlr.ask

    def ask(q, choices=None, default=None):
        log["asked"].append((q, default))
        return real_ask(q, choices, default)
    monkeypatch.setattr(mlr, "ask", ask)
    yield log
    mlr.reset()


def _answer(monkeypatch, log, answers):
    """Answer yes/no questions containing a key with the given value."""
    def ask(q, choices=None, default=None):
        log["asked"].append((q, default))
        for k, a in answers.items():
            if isinstance(q, str) and k in q:
                return a
        return default
    monkeypatch.setattr(mlr, "ask", ask)


# ---------------------------------------------------------------------------- helpers
def test_put_on_top_of_list_and_isgroup():
    assert put_on_top_of_list("b", ["a", "b", "c"]) == ["b", "a", "c"]
    assert put_on_top_of_list(None, ["a"]) == ["a"]
    assert put_on_top_of_list("x", None) == ["x"]
    assert put_on_top_of_list("x", "y") == ["x", "y"]
    tf, g = isgroup(MatStruct(name="Raw", scanParams=None))
    assert tf and list(g.keys()) == ["auxParams", "name", "scanParams"] and g.auxParams is None


def test_match_stim_files():
    names = ["a: ", "b: ", "c: "]
    m = _match_stim_files(names, [100.0, 2.0, 100.0], [168.0, 168.0])
    # b has too few volumes (< totalFrames/10) and is skipped; c matches scan 2
    assert [x[0] for x in m] == ["a: ", "c: "]
    assert m[0] == ["a: ", "b: ", "c: ", "None"]
    m = _match_stim_files(names[:1], [100.0], [168.0, 168.0, 168.0])
    assert [x[0] for x in m] == ["a: ", "None", "None"]


# ---------------------------------------------------------------------------- mrInit
def test_get_params_defaults(tmp_path, hooks):
    root = _raw_session(str(tmp_path / "s"))
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    assert sp["description"] == "" and sp["subject"] == "" and sp["operator"] == ""
    assert sp["magnet"] == "Allegra 3T" and sp["coil"] == "LifeService"
    assert sp["pulseSequence"] == "cbi_ep2d_bold" and sp["pulseSequenceText"] == ""
    assert gp["name"] == ["anat.nii", "run01.nii", "run02.hdr"]
    # numeric grouped params are 1xN rows, as mrParamsDefault returns them
    np.testing.assert_array_equal(gp["totalFrames"], [[1.0, 6.0, 7.0]])
    np.testing.assert_array_equal(gp["nFrames"], [[1.0, 6.0, 7.0]])
    np.testing.assert_array_equal(gp["junkFrames"], [[0.0, 0.0, 0.0]])
    assert gp["description"] == ["", "", ""]
    assert gp["scanNum"] == 1 and gp["copy"] == "" and "stimFile" not in gp
    assert any("bad.name.nii" in w for w in hooks["warn"])
    assert not os.path.exists(os.path.join(root, "mrSession.mat"))
    # without a GUI the dialogs return their defaults: same as default_params
    sp2, gp2 = mr_init(home_dir=root, just_get_params=True)
    assert gp2.keys() == gp.keys()
    for k in gp:
        if k != "paramInfo":
            np.testing.assert_equal(gp2[k], gp[k])


def test_mr_init_writes_session(tmp_path, hooks):
    root = _raw_session(str(tmp_path / "s"), extra=False)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    sp.update(description="test session", subject="s01", operator="me", pulseSequenceText="mb2")
    gp.update(description=["cw", "ccw"], junkFrames=[2, 1], nFrames=[4, 6])
    mr_init(sp, gp, home_dir=root)
    d = matfile.loadmat(os.path.join(root, "mrSession.mat"))
    s = d["session"]
    assert list(s.keys()) == ["mrLoadRetVersion", "description", "subject", "operator", "magnet",
                              "coil", "protocol"]
    assert s.mrLoadRetVersion == 4.7 and s.protocol == "cbi_ep2d_bold: mb2" and s.subject == "s01"
    g = d["groups"]
    assert list(g.keys()) == ["name", "scanParams", "auxParams"] and g.name == "Raw"
    assert g.auxParams is None
    sps = as_list(g.scanParams)
    assert len(sps) == 2
    assert list(sps[0].keys()) == ["dataSize", "description", "fileName", "fileType",
                                   "framePeriod", "junkFrames", "nFrames", "niftiHdr",
                                   "originalFileName", "originalGroupName", "totalFrames",
                                   "totalJunkedFrames", "vol2mag", "vol2tal", "voxelSize"]
    a, b = sps
    assert a.fileName == "run01.nii" and a.description == "cw" and a.fileType == "Nifti"
    assert a.framePeriod == pytest.approx(1.5) and b.framePeriod == pytest.approx(2.0)   # ms
    assert a.junkFrames == 2 and a.nFrames == 4 and a.totalFrames == 6 and b.totalFrames == 7
    np.testing.assert_array_equal(a.dataSize, [[4, 5, 3]])
    np.testing.assert_allclose(a.voxelSize, [[2, 2, 3]])
    assert a.originalFileName.shape == (1, 1) and a.originalFileName[0, 0] == "run01.nii"
    assert a.originalGroupName[0, 0] == "Raw"
    assert a.totalJunkedFrames is None and a.vol2mag is None
    ref = mlrimage.read_nifti_header(os.path.join(root, "Raw", "TSeries", "run01.nii"))
    assert list(a.niftiHdr.keys()) == list(ref.keys())
    # loadable as a session, usable by a view
    open_session(root)
    v = new_view()
    assert view_get(v, "nScans") == 2 and view_get(v, "groupNames") == ["Raw"]
    assert view_get(v, "framePeriod", 2) == pytest.approx(2.0)
    readme = open(os.path.join(root, "Readme.txt")).read().splitlines()
    assert readme[:6] == ["Description: test session", "Subject: s01", "Operator: me",
                          "Magnet: Allegra 3T", "Coil: LifeService", "Protocol name: cbi_ep2d_bold: mb2"]
    assert "1\tcw\trun01.nii\t[2 2 3]\t[4 5 3]\t6\t2\t4\t1.5\t" in readme
    assert readme[-2].startswith("** Readme created: ") and readme[-1] == ""


def test_existing_session_defaults_and_overwrite(tmp_path, hooks, monkeypatch):
    root = _raw_session(str(tmp_path / "s"), extra=False)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    sp.update(subject="s01", magnet="7T", pulseSequenceText="x")
    gp.update(description=["one", "two"])
    mr_init(sp, gp, home_dir=root)
    session_file = os.path.join(root, "mrSession.mat")
    before = os.path.getmtime(session_file)
    # defaults now come from the existing mrSession.mat
    sp2, gp2 = mr_init(home_dir=root, just_get_params=True, default_params=True)
    assert sp2["subject"] == "s01" and sp2["magnet"] == "7T"
    assert sp2["pulseSequence"] == "cbi_ep2d_bold: x"           # protocol on top of the list
    assert gp2["description"] == ["one", "two"]
    # overwrite question: default No -> nothing written
    mr_init(sp2, gp2, home_dir=root)
    assert os.path.getmtime(session_file) == before
    assert not os.path.exists(os.path.join(root, "mrSession.old.mat"))
    assert ("(mrInit) mrSession.mat already exists. Overwrite?", "No") in hooks["asked"]
    # answering Yes moves the old file away
    _answer(monkeypatch, hooks, {"Overwrite": "Yes"})
    sp2["subject"] = "s02"
    mr_init(sp2, gp2, home_dir=root)
    assert os.path.exists(os.path.join(root, "mrSession.old.mat"))
    assert matfile.loadmat(session_file)["session"].subject == "s02"
    # Readme existed: default No -> note appended instead of a new file
    assert "may be out of sync" in open(os.path.join(root, "Readme.txt")).read()


def test_microsecond_time_units_give_seconds(tmp_path, hooks):
    """NIfTI time code 24 is microseconds: divide by 1e6. mrInit.m divides by 10e6 (= 1e7),
    turning a 2 s TR into 0.2 s without a warning -- fixed on purpose (docs/differences.md)."""
    root = str(tmp_path / "s")
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    _write(os.path.join(ts, "r.nii"), (3, 3, 2, 4), tr=2.0e6, xyzt=26.0)          # mm + us
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    a = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)[0]
    assert a.framePeriod == pytest.approx(2.0)


def test_weird_frame_period(tmp_path, hooks, monkeypatch):
    root = str(tmp_path / "s")
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    data = _write(os.path.join(ts, "r.nii"), (3, 3, 2, 4), tr=1500.0, xyzt=10.0)   # "s" but ms
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    a = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)[0]
    assert a.framePeriod == 1500                     # default answer No: unchanged
    os.remove(os.path.join(root, "mrSession.mat"))
    _answer(monkeypatch, hooks, {"Abnormal frame periods": "Yes"})
    mr_init(sp, gp, home_dir=root, make_readme=False)
    a = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)[0]
    assert a.framePeriod == pytest.approx(1.5)
    h = nifti.read_header(os.path.join(ts, "r.nii"))
    assert h.pixdim[4, 0] == pytest.approx(1.5) and h.xyzt_units == 10
    d, _ = nifti.read_nifti(os.path.join(ts, "r.nii"))
    np.testing.assert_array_equal(d, data)           # only the header was rewritten
    assert a.niftiHdr.pixdim[4, 0] == pytest.approx(1.5)


def test_stimfiles(tmp_path, hooks):
    root = _raw_session(str(tmp_path / "s"), extra=False)
    os.makedirs(os.path.join(root, "Etc"))
    savemat(os.path.join(root, "Etc", "260102_stim01.mat"),
            {"myscreen": MatStruct(volnum=6.0, starttime="02-Jan-2026 10:00:00")})
    savemat(os.path.join(root, "Etc", "other.mat"), {"x": 1.0})
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    assert gp["stimFile"] == ["260102_stim01.mat: [6 vols] 02-Jan-2026 10:00:00 ", "None"]
    mr_init(sp, gp, home_dir=root, make_readme=False)
    aux = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].auxParams)
    assert [a.stimFileName for a in aux] == ["260102_stim01.mat", ""]
    # stimfileMatchList puts a chosen file first
    _, gp = mr_init(home_dir=root, just_get_params=True, default_params=True,
                    stimfile_match_list=["", "260102_stim01"])
    assert gp["stimFile"][1].startswith("260102_stim01.mat")


def test_no_scans(tmp_path, hooks):
    root = str(tmp_path / "s")
    os.makedirs(os.path.join(root, "Raw", "TSeries"))
    assert mr_init(home_dir=root, default_params=True) == (None, None)
    assert any("Could not find any valid scans" in m for m in hooks["disp"])


def test_cancel(tmp_path, hooks, monkeypatch):
    root = _raw_session(str(tmp_path / "s"), extra=False)
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: None)
    assert mr_init(home_dir=root) == (None, None)
    assert not os.path.exists(os.path.join(root, "mrSession.mat"))


# ---------------------------------------------------------------------------- makeEmptyMLRDir
def test_make_empty_mlr_dir(tmp_path, hooks):
    d = str(tmp_path / "empty")
    p = make_empty_mlr_dir(d, description="empty dir", subject="me", operator="you",
                           default_params=True)
    assert p == os.path.join(d, "mrSession.mat")
    for sub in ("Raw", "Raw/TSeries", "Anatomy", "Etc"):
        assert os.path.isdir(os.path.join(d, sub))
    m = matfile.loadmat(p)
    assert m["session"].description == "empty dir" and m["session"].protocol == "cbi_ep2d_bold: "
    g = m["groups"]
    assert list(g.keys()) == ["auxParams", "name", "scanParams"] and g.name == "Raw"
    assert g.scanParams is None and g.auxParams is None
    open_session(d)
    assert view_get(new_view(), "nScans") == 0
    mlr.reset()
    # existing mrSession -> abort; a file -> abort with a warning
    assert make_empty_mlr_dir(d, default_params=True) is None
    f = tmp_path / "afile"
    f.write_text("")
    assert make_empty_mlr_dir(str(f), default_params=True) is None and hooks["warn"]
    # other default group
    p = make_empty_mlr_dir(str(tmp_path / "e2"), default_group="MotionComp", default_params=True)
    assert matfile.loadmat(p)["groups"].name == "MotionComp"
    assert os.path.isdir(str(tmp_path / "e2" / "MotionComp" / "TSeries"))


# ---------------------------------------------------------------------------- review regressions
def test_pref_from_matlab_cell(tmp_path, hooks, monkeypatch):
    from mrpytools.core import prefs
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0], cell[0, 1] = "Prisma", "Allegra"
    old = prefs.get_pref("magnet")
    prefs.set_pref("magnet", cell)
    try:
        root = _raw_session(str(tmp_path / "s"), extra=False)
        sp, _ = mr_init(home_dir=root, just_get_params=True, default_params=True)
        assert sp["magnet"] == "Prisma"
        p = make_empty_mlr_dir(str(tmp_path / "e"), default_params=True)
        assert matfile.loadmat(p)["session"].magnet == "Prisma"
    finally:
        prefs.set_pref("magnet", old)


def test_rerun_keeps_other_groups_and_relative_names(tmp_path, hooks, monkeypatch):
    root = _raw_session(str(tmp_path / "s"), extra=False)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    f = os.path.join(root, "mrSession.mat")
    d = matfile.loadmat(f)
    a = as_list(d["groups"].scanParams)[0]
    assert a.niftiHdr.hdr_name == os.path.join("Raw", "TSeries", "run01.nii")
    b = as_list(d["groups"].scanParams)[1]
    assert b.niftiHdr.hdr_name == os.path.join("Raw", "TSeries", "run02.hdr")
    assert b.niftiHdr.img_name == os.path.join("Raw", "TSeries", "run02.img")
    # add a second group and an extra session field, as other tools would
    from mrpytools.io.matfile import MatStructArray
    g = d["groups"]
    g2 = MatStruct(name="MotionComp", scanParams=None, auxParams=None)
    groups = MatStructArray([g, g2], g.fieldnames, (1, 2))
    d["session"].extraField = "keep me"
    savemat(f, {"session": d["session"], "groups": groups})
    _answer(monkeypatch, hooks, {"Overwrite": "Yes"})
    mr_init(home_dir=root, default_params=True, make_readme=False)
    d2 = matfile.loadmat(f)
    assert [x.name for x in as_list(d2["groups"])] == ["Raw", "MotionComp"]
    assert d2["session"].extraField == "keep me"
    assert len(as_list(as_list(d2["groups"])[0].scanParams)) == 2


def test_stimfile_match_list_as_cell(tmp_path, hooks):
    root = _raw_session(str(tmp_path / "s"), extra=False)
    os.makedirs(os.path.join(root, "Etc"))
    savemat(os.path.join(root, "Etc", "260102_stim01.mat"), {"myscreen": MatStruct(volnum=6.0)})
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0], cell[0, 1] = "", "260102_stim01"
    _, gp = mr_init(home_dir=root, just_get_params=True, default_params=True,
                    stimfile_match_list=cell)
    assert gp["stimFile"][1].startswith("260102_stim01.mat")


def test_zero_scans_in_group_params(tmp_path, hooks):
    root = str(tmp_path / "s")
    os.makedirs(os.path.join(root, "Raw", "TSeries"))
    sp = {"description": "", "subject": "", "operator": "", "magnet": "m", "coil": "c",
          "pulseSequence": "p", "pulseSequenceText": ""}
    gp = {"name": [], "description": [], "totalFrames": [], "nFrames": [], "junkFrames": []}
    mr_init(sp, gp, home_dir=root, make_readme=False)
    g = matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"]
    assert list(g.keys()) == ["name", "auxParams"]      # MATLAB never creates scanParams


# ============================================================================ the group dialog
# mrInit's 'Choose group parameters' (core/mrinit.py MrInitGroupDialog): its rows, the callbacks
# that keep each scan's values (mrInitJunkFrames, mrInitCopyParameters), and mr_init driven
# through a dialog that does with them what QtUI's does (tests/test_gui.py drives the real one)
from mrpytools.core import paramsinfo as PI                                    # noqa: E402
from mrpytools.core.mrinit import MrInitGroupDialog, SESSION_DIALOG_TITLE     # noqa: E402
from mrpytools.core.ui import FieldCallbacks                                   # noqa: E402
from mrpytools.io.matfile import MatStructArray                               # noqa: E402

S1 = "260102_stim01.mat: [6 vols] 02-Jan-2026 10:00:00 (End: 02-Jan-2026 10:01:39) "
S2 = "260102_stim02.mat: [8 vols] 02-Jan-2026 10:06:41 (End: 02-Jan-2026 10:09:09) "
STIM_MATCH = [[S1, S2, "None"], [S2, S1, "None"], ["None", S1, S2]]     # matchStimFiles' lists
ROWS = ("name", "totalFrames", "description", "nFrames", "junkFrames")


def _init_session(root, stimfiles=True):
    """A new session folder: run01.nii, run02.nii, run03.nii (6, 8 and 10 frames) in Raw/TSeries
    and, with ``stimfiles``, two mgl stimfiles in Etc (260102_stim01.mat, 260102_stim02.mat, each a
    ``myscreen`` with volnum, starttime and endtime), which mrInit matches to scans 1 and 2 -- scan
    3 'None' (STIM_MATCH). Returns the folder (str). tests/test_gui.py uses it too."""
    root = str(root)
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    for k, nt in enumerate((6, 8, 10), start=1):
        _write(os.path.join(ts, f"run0{k}.nii"), (4, 5, 3, nt), tr=1.5, xyzt=10.0)
    if stimfiles:
        etc = os.path.join(root, "Etc")
        os.makedirs(etc)
        for k, (vols, start, end) in enumerate(
                ((6.0, "02-Jan-2026 10:00:00", "02-Jan-2026 10:01:39"),
                 (8.0, "02-Jan-2026 10:06:41", "02-Jan-2026 10:09:09")), start=1):
            savemat(os.path.join(etc, f"260102_stim0{k}.mat"),
                    {"myscreen": MatStruct(volnum=vols, starttime=start, endtime=end)})
    return root


def _group_dialog(stim=True, info=None):
    """A MrInitGroupDialog for _init_session's three scans, untouched."""
    return MrInitGroupDialog(["run01.nii", "run02.nii", "run03.nii"], [6.0, 8.0, 10.0],
                             ["", "", ""], [6.0, 8.0, 10.0], [0.0, 0.0, 0.0],
                             STIM_MATCH if stim else None, info)


def _mat_diffs(a, b, where="") -> list:
    """The differences between two values read from MAT files (structs and struct arrays field
    by field, in order)."""
    if isinstance(a, MatStructArray) or isinstance(b, MatStructArray):
        la, lb = as_list(a), as_list(b)
        if len(la) != len(lb):
            return [f"{where}: {len(la)} vs {len(lb)} elements"]
        return [d for i, (x, y) in enumerate(zip(la, lb)) for d in _mat_diffs(x, y, f"{where}({i + 1})")]
    if isinstance(a, MatStruct) or isinstance(b, MatStruct):
        if not (isinstance(a, MatStruct) and isinstance(b, MatStruct)) or list(a.keys()) != list(b.keys()):
            return [f"{where}: {a!r} vs {b!r}"]
        return [d for k in a.keys() for d in _mat_diffs(a[k], b[k], f"{where}.{k}")]
    try:
        np.testing.assert_equal(a, b)
    except AssertionError:
        return [f"{where}: {a!r} vs {b!r}"]
    return []


def _unchanged(old, new):
    """gui/paramsdialog.py _same, which ParamsDialog._set asks before it calls back: NaN the
    same as NaN; text and objects (isnan raises TypeError) compared as array_equal compares
    them."""
    try:
        return bool(np.array_equal(old, new, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(old, new))


class DialogLikeQt:
    """What QtUI.ask_params (gui/dialogs.py) and gui/paramsdialog.py's ParamsDialog do with a
    paramsInfo and its seed, without Qt -- the field callbacks run through core/ui.py's real
    FieldCallbacks, as in the dialog:

    * the values start as the dialog's: defaults_of the rows, updated with the seed's names it
      has, the contingent popups switched as at its start (start_contingent_popups, keep=seed);
    * ``edit(name, value)``: a committed edit (ParamsDialog._set): the value; the popups
      contingent on the field switched (switch_contingent_popups: stimFile by scanNum); then, if
      the value changed (NaN the same as NaN: _unchanged), FieldCallbacks(params_info, seed)
      called with all the values (the callbacks of the fields that changed, in the rows' order);
    * ``step(name, s)``: the field's arrow (ParamsDialog._step: the value plus s, read back, the
      old value kept outside minmax); ``push(name)``: a push button (passParams: the values);
    * ``mlr.ui.params_set`` (a callback's mrParamsSet; QtUI.params_set -> set_values): the names
      the dialog has, no callback; then FieldCallbacks.seen(values) (gui/dialogs.py
      _track_set_values) -- recorded in ``set_calls``;
    * ``answer()``: what QtUI.ask_params returns at OK, the seed updated with the values."""

    def __init__(self, info, seed, ui):
        self.info = info
        self.params = {p.name: p for p in PI.parse_params_info(info)}
        self.seed = dict(seed or {})
        self.values = PI.defaults_of(list(self.params.values()))
        given = {k: v for k, v in self.seed.items() if k in self.values}
        self.values.update(given)
        self.popups = PI.start_contingent_popups(list(self.params.values()), self.values,
                                                 keep=given)
        self.fields = FieldCallbacks(info, self.seed)
        self.set_calls = []
        ui.params_set = self._params_set          # (the test's HeadlessUI: mlr.ui)

    def _params_set(self, values):
        self.set_calls.append(dict(values))
        self.values.update({k: v for k, v in values.items() if k in self.values})
        self.fields.seen(dict(self.values))

    def edit(self, name, value):
        same = _unchanged(self.values[name], value)
        self.values[name] = value
        PI.switch_contingent_popups(self.popups, name, self.values)
        if not same:
            self.fields(dict(self.values))

    def step(self, name, step):
        p = self.params[name]
        text = PI.step_text(p, PI.format_value(p, self.values[name]), step)
        self.edit(name, PI.parse_value(p, text, self.values[name]))

    def push(self, name):
        p = self.params[name]
        assert p.kind == "pushbutton"
        return p.callback(dict(self.values)) if p.pass_params else p.callback()

    def shown(self, *names):
        return tuple(self.values[n] for n in names)

    def answer(self):
        out = dict(self.seed)
        out.update(self.values)
        return out


def _drive(monkeypatch, ui, script=None, session=None):
    """mr_init's two dialogs answered: the session dialog with its defaults updated with
    ``session``; the group dialog by ``script(dialog)`` on a DialogLikeQt (None: OK at once; a
    script returning 'cancel' cancels). Returns a dict that gets the dialog ('dlg')."""
    box = {}

    def ask_params(title, info, default=None):
        if title == SESSION_DIALOG_TITLE:
            out = dict(default)
            out.update(session or {})
            return out
        assert title == MrInitGroupDialog.TITLE
        dlg = box["dlg"] = DialogLikeQt(info, default, ui)
        if script is not None and script(dlg) == "cancel":
            return None
        return dlg.answer()
    monkeypatch.setattr(ui, "ask_params", ask_params)
    return box


def _chooser(monkeypatch, ui, answers):
    """select_from_list (buttondlg) answering ``answers[0]``; returns the list of what was asked."""
    asked = []

    def select(title, items, preselected=None, *, default=None):
        asked.append((title, list(items)))
        return answers[0]
    monkeypatch.setattr(ui, "select_from_list", select)
    return asked


def test_group_dialog_rows_are_mrinits(tmp_path, hooks, headless_ui, monkeypatch):
    """The dialog's rows are MATLAB's (mrInit.m:138-172: the paramsInfo mr_init keeps as
    paramInfo) -- order, kinds, help texts, scanNum's stepper and minmax, what is not editable,
    group=scanNum -- with scan 1's values, and a callback on every row that keeps per-scan
    values; the stimFile popup holds each scan's list; no stimFile row without stimfiles."""
    root = _init_session(tmp_path / "s")
    box = _drive(monkeypatch, headless_ui)
    _, gp = mr_init(home_dir=root, just_get_params=True)
    ours = PI.parse_params_info(box["dlg"].info)
    matlab = PI.parse_params_info(gp["paramInfo"])
    names = ["scanNum", "name", "totalFrames", "description", "nFrames", "junkFrames", "stimFile",
             "copy"]
    assert [p.name for p in ours] == [p.name for p in matlab] == names
    for a, b in zip(ours, matlab):
        assert (a.kind, a.description, a.editable, a.incdec, a.minmax, a.contingent, a.grouped,
                a.button_string, a.pass_params) == \
               (b.kind, b.description, b.editable, b.incdec, b.minmax, b.contingent, b.grouped,
                b.button_string, b.pass_params), a.name
    rows = {p.name: p for p in ours}
    assert rows["scanNum"].incdec == (-1.0, 1.0) and rows["scanNum"].minmax == (1.0, 3.0)
    assert not rows["scanNum"].editable and not rows["name"].editable
    assert not rows["totalFrames"].editable and rows["description"].editable
    assert rows["stimFile"].all_values == STIM_MATCH and rows["copy"].kind == "pushbutton"
    assert all(callable(rows[n].callback) for n in names if n not in ("name", "totalFrames"))
    assert PI.defaults_of(ours) == {"scanNum": 1.0, "name": "run01.nii", "totalFrames": 6.0,
                                    "description": "", "nFrames": 6.0, "junkFrames": 0.0,
                                    "stimFile": S1, "copy": 0}
    assert box["dlg"].seed == {"scanNum": 1.0, "name": "run01.nii", "totalFrames": 6.0,
                               "description": "", "nFrames": 6.0, "junkFrames": 0.0,
                               "stimFile": S1}
    assert [r[0] for r in _group_dialog(stim=False).rows()] == \
        ["scanNum", "name", "totalFrames", "description", "nFrames", "junkFrames", "copy"]


def test_the_scan_stepper_shows_each_scans_rows(headless_ui):
    """scanNum's arrows: each scan's name, totalFrames, description, nFrames and junkFrames are
    shown (mrParamsSet from scanNum's callback); a step outside 1..n does nothing."""
    d = _group_dialog()
    d.descriptions[2] = "third"
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    assert dlg.shown(*ROWS) == ("run01.nii", 6.0, "", 6.0, 0.0)
    dlg.step("scanNum", -1)
    assert dlg.values["scanNum"] == 1.0 and dlg.set_calls == []
    dlg.step("scanNum", 1)
    assert dlg.set_calls == [{"name": "run02.nii", "totalFrames": 8.0, "description": "",
                              "nFrames": 8.0, "junkFrames": 0.0}]
    dlg.step("scanNum", 1)
    assert dlg.shown(*ROWS) == ("run03.nii", 10.0, "third", 10.0, 0.0) and d.scan == 3
    dlg.step("scanNum", 1)
    assert dlg.values["scanNum"] == 3.0 and len(dlg.set_calls) == 2
    dlg.step("scanNum", -1)
    dlg.step("scanNum", -1)
    assert dlg.shown(*ROWS) == ("run01.nii", 6.0, "", 6.0, 0.0) and d.scan == 1


def test_scan_numbers_and_values_as_ints_arrays_or_text(headless_ui, monkeypatch):
    """The dialog's values may come as floats, ints, 1-element arrays or numeric text."""
    shown = []
    monkeypatch.setattr(headless_ui, "params_set", shown.append)
    d = _group_dialog()
    d.scan_num_changed(dict(d.defaults(), scanNum=np.array([2])))
    assert d.scan == 2 and shown[-1]["name"] == "run02.nii"
    d.junk_frames_changed({"scanNum": 2, "junkFrames": np.array([[3]]), "nFrames": 8,
                           "description": "two"})
    assert (d.junk_frames[1], d.n_frames[1], d.descriptions[1]) == (3.0, 5.0, "two")
    assert shown[-1] == {"nFrames": 5.0}
    d.n_frames_changed({"scanNum": "2", "nFrames": "4", "junkFrames": 3.0, "description": "two"})
    assert d.n_frames == [6.0, 4.0, 10.0] and isinstance(d.n_frames[1], float)
    d.scan_num_changed(dict(d.shown_values(2), scanNum=7.0))        # (kept within 1..n)
    assert d.scan == 3 and shown[-1]["name"] == "run03.nii"
    d.scan_num_changed(dict(d.shown_values(3)))                      # (no scanNum: the same)
    assert d.scan == 3


def test_junk_frames_sets_n_frames(headless_ui):
    """mrInitJunkFrames: the scan shown's nFrames becomes totalFrames - junkFrames, shown at
    once; nFrames may still be edited; both are kept per scan."""
    d = _group_dialog()
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    dlg.step("scanNum", 1)
    dlg.edit("junkFrames", 3.0)
    assert dlg.set_calls[-1] == {"nFrames": 5.0} and dlg.shown("junkFrames", "nFrames") == (3.0, 5.0)
    dlg.edit("nFrames", 4.0)
    dlg.step("scanNum", -1)
    assert dlg.shown("junkFrames", "nFrames") == (0.0, 6.0)
    dlg.step("scanNum", 1)
    assert dlg.shown("junkFrames", "nFrames") == (3.0, 4.0)
    assert d.junk_frames == [0.0, 3.0, 0.0] and d.n_frames == [6.0, 4.0, 10.0]


def test_copy_parameters(headless_ui, monkeypatch):
    """mrInitCopyParameters: the scans chosen in buttondlg's list (select_from_list, the scans'
    names) get the description and junkFrames of the scan shown and nFrames = their own
    totalFrames - junkFrames; the stimfile is not copied; the scan shown, when chosen, gets its
    nFrames reset too (both as MATLAB); Cancel -- or none chosen -- changes nothing."""
    answers = [[1, 3]]
    asked = _chooser(monkeypatch, headless_ui, answers)
    d = _group_dialog()
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    dlg.step("scanNum", 1)
    dlg.edit("description", "wedges")
    dlg.edit("junkFrames", 2.0)                       # (nFrames 6)
    dlg.edit("stimFile", "None")
    dlg.push("copy")
    assert asked == [("Copy parameters to scans:", ["run01.nii", "run02.nii", "run03.nii"])]
    assert d.descriptions == ["wedges", "wedges", "wedges"]
    assert d.junk_frames == [2.0, 2.0, 2.0] and d.n_frames == [4.0, 6.0, 8.0]
    assert d.stim_files == [S1, "None", "None"]
    assert dlg.set_calls[-1] == {"description": "wedges", "nFrames": 6.0, "junkFrames": 2.0}
    dlg.step("scanNum", -1)
    assert dlg.shown("description", "junkFrames", "nFrames") == ("wedges", 2.0, 4.0)
    assert dlg.values["stimFile"] == S1
    dlg.step("scanNum", 1)
    dlg.edit("nFrames", 5.0)                          # by hand ...
    answers[0] = [2]
    dlg.push("copy")                                  # ... reset: the scan shown is chosen
    assert d.n_frames[1] == 6.0 and dlg.values["nFrames"] == 6.0
    dlg.edit("nFrames", 5.0)
    before = (list(d.descriptions), list(d.junk_frames), list(d.n_frames), len(dlg.set_calls))
    answers[0] = None                                 # Cancel
    dlg.push("copy")
    answers[0] = []                                   # (OK with none chosen)
    dlg.push("copy")
    assert (list(d.descriptions), list(d.junk_frames), list(d.n_frames),
            len(dlg.set_calls)) == before
    assert d.n_frames == [4.0, 5.0, 8.0]


def test_stim_file_is_kept_per_scan(headless_ui):
    """Each scan's stimfile: at a scan switch the dialog shows the new scan's list (its choice on
    top: ContingentPopup) before the field callbacks run -- scanNum's first, then stimFile's
    (FieldCallbacks: the rows' order) --, so the choice is stored for the scan it belongs to,
    and nothing else is taken from that round's values (they still hold the old scan's
    description)."""
    d = _group_dialog()
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    dlg.edit("description", "rings")
    dlg.edit("stimFile", "None")
    dlg.step("scanNum", 1)                            # the popup: scan 2's list, S2 (a change)
    assert dlg.values["stimFile"] == S2 and d.stim_files == ["None", S2, "None"]
    assert d.descriptions == ["rings", "", ""] and dlg.values["description"] == ""
    dlg.edit("stimFile", S1)
    dlg.step("scanNum", 1)
    assert dlg.values["stimFile"] == "None" and d.stim_files == ["None", S1, "None"]
    dlg.step("scanNum", -1)
    assert dlg.values["stimFile"] == S1               # scan 2's choice comes back
    dlg.step("scanNum", -1)
    assert dlg.values["stimFile"] == "None" and dlg.values["description"] == "rings"
    d.finish(dlg.answer())
    assert d.params()["stimFile"] == ["None", S1, "None"] and d.params()["scanNum"] == 1.0
    # the callback reads the scan from the values, whatever ran before it
    d2 = _group_dialog()
    d2.stim_file_changed({"scanNum": 2.0, "stimFile": "None", "description": "x"})
    assert d2.stim_files == [S1, "None", "None"] and d2.descriptions == ["", "", ""]
    assert d2.scan == 1


def test_finish_and_params_round_trip(headless_ui):
    """Edits on several scans, OK on the last: params() holds every scan's values in mr_init's
    form (1 x N rows, lists, the scan shown, copy '', the paramInfo given); an answer that ran
    no callback (a caller's) counts for the scan it names."""
    info = [["the MATLAB rows"]]
    d = _group_dialog(info=info)
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    dlg.edit("description", "rings")
    dlg.edit("junkFrames", 1.0)                       # (nFrames 5)
    dlg.step("scanNum", 1)
    dlg.edit("description", "wedges")
    dlg.edit("nFrames", 7.0)
    dlg.step("scanNum", 1)
    dlg.edit("junkFrames", 4.0)                       # (nFrames 6)
    dlg.edit("stimFile", S2)
    dlg.edit("description", "bars")
    d.finish(dlg.answer())
    p = d.params()
    assert list(p) == ["scanNum", "name", "totalFrames", "description", "nFrames", "junkFrames",
                       "stimFile", "copy", "paramInfo"]
    assert p["scanNum"] == 3.0 and p["name"] == ["run01.nii", "run02.nii", "run03.nii"]
    for k, want in (("totalFrames", [[6.0, 8.0, 10.0]]), ("nFrames", [[5.0, 7.0, 6.0]]),
                    ("junkFrames", [[1.0, 0.0, 4.0]])):
        assert p[k].shape == (1, 3) and p[k].dtype == float
        np.testing.assert_array_equal(p[k], want)
    assert p["description"] == ["rings", "wedges", "bars"]
    assert p["stimFile"] == [S1, S2, S2] and p["copy"] == "" and p["paramInfo"] is info
    d = _group_dialog()
    d.finish({"scanNum": 2, "description": "two", "nFrames": np.array([5.0]), "junkFrames": 3,
              "stimFile": "None"})
    p = d.params()
    assert p["scanNum"] == 2.0 and p["description"] == ["", "two", ""]
    assert p["stimFile"] == [S1, "None", "None"]
    np.testing.assert_array_equal(p["nFrames"], [[6.0, 5.0, 10.0]])
    np.testing.assert_array_equal(p["junkFrames"], [[0.0, 3.0, 0.0]])


def test_an_answer_in_the_params_own_form_sets_every_scan(tmp_path, hooks, headless_ui,
                                                          monkeypatch):
    """A caller answering mlr.ask itself with the group params' own form (one entry per scan, as
    default_params gives them) sets every scan's value -- not the text of a list as the scan
    shown's description --; a list of another length than the scans' is refused."""
    root = _init_session(tmp_path / "s")
    _, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    answer = dict(gp, description=["a", "b", "c"], junkFrames=np.array([[1.0, 2.0, 3.0]]),
                  nFrames=[5, 6, 7], stimFile=("None", S1, S2))

    def ask_params(title, info, default=None):
        return dict(default) if title == SESSION_DIALOG_TITLE else answer
    monkeypatch.setattr(headless_ui, "ask_params", ask_params)
    _, gp2 = mr_init(home_dir=root, just_get_params=True)
    assert gp2["description"] == ["a", "b", "c"] and gp2["stimFile"] == ["None", S1, S2]
    np.testing.assert_array_equal(gp2["junkFrames"], [[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(gp2["nFrames"], [[5.0, 6.0, 7.0]])
    answer["description"] = ["a", "b"]
    with pytest.raises(ValueError, match=r"description: 2 values for 3 scans"):
        mr_init(home_dir=root, just_get_params=True)


def test_without_a_gui_the_group_dialog_answers_mrparamsdefaults(tmp_path, hooks):
    """No GUI: the dialog answers its scan-1 values, and the group params are exactly what
    default_params gives (mrParamsDefault), stimfiles and paramInfo included."""
    root = _init_session(tmp_path / "s")
    _, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    _, gp2 = mr_init(home_dir=root, just_get_params=True)
    assert list(gp2) == list(gp)
    for k in gp:
        np.testing.assert_equal(gp2[k], gp[k])
    assert gp["stimFile"] == [S1, S2, "None"]


def test_mr_init_through_a_dialog_that_runs_the_callbacks(tmp_path, hooks, headless_ui,
                                                          monkeypatch):
    """The whole of mrInit with its group dialog driven as the real one is (DialogLikeQt): the
    mrSession.mat written holds each scan's description, junkFrames, nFrames and stimfile as
    edited -- the file the scripted route (mr_init(sp, gp)) writes for the same answers; Cancel
    in the group dialog writes nothing."""
    root = _init_session(tmp_path / "s")
    asked = _chooser(monkeypatch, headless_ui, [[2]])

    def script(dlg):
        dlg.edit("description", "rings")
        dlg.edit("junkFrames", 2.0)                   # scan 1: nFrames 4
        dlg.push("copy")                              # -> scan 2: rings, 2, nFrames 6
        dlg.step("scanNum", 1)
        assert dlg.shown("description", "junkFrames", "nFrames") == ("rings", 2.0, 6.0)
        dlg.edit("description", "wedges")
        dlg.edit("stimFile", "None")
        dlg.step("scanNum", 1)
        dlg.edit("junkFrames", 4.0)                   # scan 3: nFrames 6
        dlg.edit("stimFile", S2)
    _drive(monkeypatch, headless_ui, script, session={"subject": "s01", "description": "init"})
    sp, gp = mr_init(home_dir=root)
    assert asked == [("Copy parameters to scans:", ["run01.nii", "run02.nii", "run03.nii"])]
    assert gp["scanNum"] == 3.0
    d = matfile.loadmat(os.path.join(root, "mrSession.mat"))
    assert d["session"].subject == "s01" and d["session"].description == "init"
    g = d["groups"]
    sps = as_list(g.scanParams)
    assert [s.description for s in sps] == ["rings", "wedges", ""]
    assert [s.junkFrames for s in sps] == [2, 2, 4] and [s.nFrames for s in sps] == [4, 6, 6]
    assert [s.totalFrames for s in sps] == [6, 8, 10]
    assert [a.stimFileName for a in as_list(g.auxParams)] == ["260102_stim01.mat", "",
                                                             "260102_stim02.mat"]
    # the scripted route, the same answers: the same files
    other = _init_session(tmp_path / "script")
    sp2, gp2 = mr_init(home_dir=other, just_get_params=True, default_params=True)
    sp2.update(subject="s01", description="init")
    gp2.update(description=["rings", "wedges", ""], junkFrames=[2, 2, 4], nFrames=[4, 6, 6],
               stimFile=[S1, "None", S2])
    mr_init(sp2, gp2, home_dir=other)
    e = matfile.loadmat(os.path.join(other, "mrSession.mat"))
    assert _mat_diffs(d["session"], e["session"], "session") == []
    assert _mat_diffs(d["groups"], e["groups"], "groups") == []

    def readme(folder):
        text = open(os.path.join(folder, "Readme.txt")).read().splitlines()
        return [line for line in text if not line.startswith("** Readme created:")]
    assert readme(root) == readme(other)
    assert "1\trings\trun01.nii\t[2 2 3]\t[4 5 3]\t6\t2\t4\t1.5\t" in readme(root)
    # Cancel in the group dialog: (None, None), nothing written
    third = _init_session(tmp_path / "cancel")
    _drive(monkeypatch, headless_ui, lambda dlg: "cancel")
    assert mr_init(home_dir=third) == (None, None)
    assert sorted(os.listdir(third)) == ["Etc", "Raw"]


def test_overwrite_keyword(tmp_path, hooks):
    """overwrite=None asks (No without a GUI), False keeps the file without asking, True replaces
    it without asking (the old one mrSession.old.mat, as for Yes); a kept file is said so."""
    root = _raw_session(str(tmp_path / "s"), extra=False)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    f, old = os.path.join(root, "mrSession.mat"), os.path.join(root, "mrSession.old.mat")
    stamp = os.stat(f).st_mtime_ns
    question = "(mrInit) mrSession.mat already exists. Overwrite?"
    kept = "(mrInit) mrSession.mat already exists and was not overwritten: nothing saved"
    sp["subject"] = "s02"
    for overwrite, asks in ((None, True), (False, False)):
        hooks["asked"].clear()
        hooks["disp"].clear()
        mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=overwrite)
        assert ((question, "No") in hooks["asked"]) is asks, overwrite
        assert hooks["disp"][-1] == kept, overwrite
        assert os.stat(f).st_mtime_ns == stamp and not os.path.exists(old)
    hooks["asked"].clear()
    hooks["disp"].clear()
    mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=True)
    assert not any(q == question for q, _ in hooks["asked"]) and kept not in hooks["disp"]
    assert "(mrInit) Copying old mrSession.mat mrSession.old.mat" in hooks["disp"]
    assert matfile.loadmat(f)["session"].subject == "s02"
    assert matfile.loadmat(old)["session"].subject == ""


def test_too_many_frames_are_saved_with_a_warning(tmp_path, hooks):
    """junkFrames + nFrames beyond a scan's frames: a warning per such scan, the scan saved as
    given (MATLAB saves it without a word); a 3-D image has one frame."""
    root = _raw_session(str(tmp_path / "s"))          # anat.nii (3-D), run01.nii (6), run02.hdr (7)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    gp.update(junkFrames=[0, 2, 1], nFrames=[1, 6, 6])
    hooks["warn"].clear()
    mr_init(sp, gp, home_dir=root, make_readme=False)
    assert hooks["warn"] == ["(mrInit) Scan 2 (run01.nii): junkFrames 2 + nFrames 6 = 8 is more "
                             "than its 6 frames"]
    sps = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)
    assert (sps[1].junkFrames, sps[1].nFrames, sps[1].totalFrames) == (2, 6, 6)
    os.remove(os.path.join(root, "mrSession.mat"))
    gp.update(junkFrames=[0, 0, 1.5], nFrames=[2, 6, 6])
    hooks["warn"].clear()
    mr_init(sp, gp, home_dir=root, make_readme=False)
    assert hooks["warn"] == [
        "(mrInit) Scan 1 (anat.nii): junkFrames 0 + nFrames 2 = 2 is more than its 1 frame",
        "(mrInit) Scan 3 (run02.hdr): junkFrames 1.5 + nFrames 6 = 7.5 is more than its 7 frames"]


def test_mr_init_warns_for_a_compressed_scan(tmp_path, hooks):
    """mrInit makes a scan of x.nii.gz as MATLAB's does (mlrImageGetAllFilenames lists it), but
    its time series cannot be read (io/nifti.py, as cbiReadNiftiHeader): the port warns at the
    save, and the scan is saved as given."""
    import gzip
    import shutil
    ts = tmp_path / "s" / "Raw" / "TSeries"
    ts.mkdir(parents=True)
    _write(str(ts / "run01.nii"), (4, 5, 3, 6))
    with open(ts / "run01.nii", "rb") as fi, gzip.open(ts / "run02.nii.gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    root = str(tmp_path / "s")
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    assert gp["name"] == ["run01.nii", "run02.nii.gz"]
    mr_init(sp, gp, home_dir=root, make_readme=False)
    warned = [w for w in hooks["warn"] if "compressed" in w]
    assert warned == ["(mrInit) Scan 2 (run02.nii.gz) is a compressed NIfTI file: its time "
                      "series cannot be read (in MATLAB neither). Decompress it in Raw/TSeries "
                      "(gunzip) and make the session again"]
    names = [s.fileName for s in as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))
                                         ["groups"].scanParams)]
    assert names == ["run01.nii", "run02.nii.gz"]
    with pytest.raises(ValueError, match="No support for zipped NIFTI-1 format"):
        nifti.read_nifti(str(ts / "run02.nii.gz"))


# ======================================================================= review fixes, 2026-12-05
# NaN in the group dialog's rows (core/ui.py FieldCallbacks compares NaN as equal), the callback
# round of a scan switch, the answer without a GUI, overwrite=, the frames and frame-period
# warnings, the name mlrImageGetAllFilenames proposes for a file with a '.' in its name
from mrpytools.core.mrinit import fix_frame_periods                           # noqa: E402
from mrpytools.core.ui import _same_value                                     # noqa: E402

NAN = float("nan")


def test_field_callbacks_compare_nan_as_the_same_value():
    """core/ui.py _same_value (what FieldCallbacks asks): NaN -- alone, in an array -- is the
    same as NaN, so a field holding NaN is no edit at every round; numbers, arrays, text, None
    and lists of text compare as before; a NaN field that changes is a change."""
    assert _same_value(NAN, NAN) and _same_value(np.array([[1.0, NAN]]), np.array([[1.0, NAN]]))
    assert _same_value(np.float64(NAN), NAN) and not _same_value(NAN, 0.0)
    assert not _same_value(np.array([1.0, NAN]), np.array([NAN, 1.0]))
    assert _same_value("abc", "abc") and not _same_value("abc", "abd")
    assert _same_value(None, None) and _same_value(["a", "b"], ["a", "b"])
    assert not _same_value(1.0, "1") and not _same_value(NAN, "NaN") and _same_value(2, 2.0)
    fields = FieldCallbacks([["x", NAN, "callback", lambda p: None]])
    assert fields({"x": NAN}) == [] and fields({"x": 1.0}) == ["x"] and fields({"x": NAN}) == ["x"]


def test_nan_junk_frames_then_a_scan_switch_keeps_the_new_scans_values(headless_ui):
    """junkFrames typed 'nan' for scan 1 (mrInitJunkFrames makes its nFrames NaN), then scanNum's
    arrow: scan 2 shows and keeps its own description, nFrames and junkFrames, and nothing more is
    shown -- scan 1's NaN fields are no edit in the switch's round (before, its rows were written
    into scan 2's and junkFrames' callback showed scan 2's nFrames as NaN, which was then saved)."""
    d = _group_dialog()
    d.descriptions[1], d.n_frames[1], d.junk_frames[1] = "two", 7.0, 1.0
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    dlg.edit("description", "rings")
    dlg.edit("junkFrames", NAN)
    assert np.isnan(dlg.values["nFrames"]) and np.isnan(d.n_frames[0])
    shown = len(dlg.set_calls)
    dlg.step("scanNum", 1)
    assert dlg.set_calls[shown:] == [{"name": "run02.nii", "totalFrames": 8.0, "description": "two",
                                      "nFrames": 7.0, "junkFrames": 1.0}]
    assert (d.descriptions[1], d.n_frames[1], d.junk_frames[1]) == ("two", 7.0, 1.0)
    assert dlg.shown("description", "nFrames", "junkFrames") == ("two", 7.0, 1.0)
    assert d.descriptions[0] == "rings" and np.isnan(d.n_frames[0]) and np.isnan(d.junk_frames[0])
    dlg.step("scanNum", -1)
    assert dlg.values["description"] == "rings" and np.isnan(dlg.values["junkFrames"])
    d.finish(dlg.answer())
    assert d.params()["description"] == ["rings", "two", ""]
    np.testing.assert_array_equal(d.params()["nFrames"], [[NAN, 7.0, 10.0]])   # (was NaN, 2)
    np.testing.assert_array_equal(d.params()["junkFrames"], [[NAN, 1.0, 0.0]])


def test_a_nan_frame_count_read_from_the_session_is_no_edit(tmp_path, hooks, headless_ui,
                                                             monkeypatch):
    """mrInit on a session whose mrSession.mat holds a NaN nFrames for scan 1 (a script's):
    stepping to scan 2 changes nothing -- scan 2's description and frames stay its own (before,
    scan 1's description and NaN were written into scan 2's at the step, while the dialog showed
    scan 2's; leaving scan 2 or OK on it then took what was shown, so only a callback reading
    them meanwhile saw the wrong ones) --, and OK gives the session's values."""
    root = _init_session(tmp_path / "s")
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    gp.update(description=["one", "two", "three"])
    mr_init(sp, gp, home_dir=root, make_readme=False)
    f = os.path.join(root, "mrSession.mat")
    d = matfile.loadmat(f)
    sps = as_list(d["groups"].scanParams)
    sps[0].nFrames = NAN
    d["groups"].scanParams = MatStructArray(sps, sps[0].fieldnames, (1, 3))
    savemat(f, {"session": d["session"], "groups": d["groups"]})

    def script(dlg):
        assert np.isnan(dlg.values["nFrames"])
        state = dlg.params["scanNum"].callback.__self__          # (the MrInitGroupDialog)
        dlg.step("scanNum", 1)
        assert dlg.shown("description", "nFrames", "junkFrames") == ("two", 8.0, 0.0)
        assert state.descriptions == ["one", "two", "three"]
        assert state.n_frames[1:] == [8.0, 10.0] and np.isnan(state.n_frames[0])
    _drive(monkeypatch, headless_ui, script)
    _, gp2 = mr_init(home_dir=root, just_get_params=True)
    assert gp2["description"] == ["one", "two", "three"] and gp2["scanNum"] == 2.0
    np.testing.assert_array_equal(gp2["nFrames"], [[NAN, 8.0, 10.0]])
    np.testing.assert_array_equal(gp2["junkFrames"], [[0.0, 0.0, 0.0]])


def test_n_frames_can_be_set_while_junk_frames_is_nan(headless_ui):
    """With junkFrames NaN, an nFrames typed is kept and shown (before, junkFrames' callback ran
    in the same round, as if NaN had been typed again, and put nFrames back to NaN); a round in
    which nothing changed calls no callback."""
    d = _group_dialog()
    dlg = DialogLikeQt(d.rows(), d.defaults(), headless_ui)
    dlg.edit("junkFrames", NAN)
    dlg.edit("nFrames", 5.0)
    assert dlg.values["nFrames"] == 5.0 and d.n_frames == [5.0, 8.0, 10.0]
    assert np.isnan(d.junk_frames[0])
    assert dlg.fields(dict(dlg.values)) == []
    assert d.n_frames[0] == 5.0


def test_a_scan_switch_round_changes_only_what_scannum_and_stimfile_should(headless_ui,
                                                                          monkeypatch):
    """A round in which scanNum changed and description, nFrames and junkFrames look changed too
    (FieldCallbacks calls the callbacks of all of them with one values dict): scanNum's callback
    keeps what the rows show for the scan they showed and shows the new scan's; the other three
    take nothing from that round (its values are the old scan's rows; MATLAB runs no field
    callback on a scan switch) -- junkFrames' does not reset the new scan's nFrames --; stimFile's
    keeps the new scan's popup choice. The next round is an edit again."""
    shown = []
    monkeypatch.setattr(headless_ui, "params_set", shown.append)
    d = _group_dialog()
    d.n_frames[1] = 7.0                                # (by hand: not totalFrames - junkFrames)
    fields = FieldCallbacks(d.rows(), d.defaults())
    # (the popup switched to scan 2's list, showing the choice it keeps for scan 2)
    values = dict(d.defaults(), scanNum=2.0, description="typed", nFrames=5.0, junkFrames=1.0,
                  stimFile="None")
    assert fields(values) == ["scanNum", "description", "nFrames", "junkFrames", "stimFile"]
    assert d.scan == 2 and d.descriptions == ["typed", "", ""]
    assert d.n_frames == [5.0, 7.0, 10.0] and d.junk_frames == [1.0, 0.0, 0.0]
    assert d.stim_files == [S1, "None", "None"]
    assert shown == [{"name": "run02.nii", "totalFrames": 8.0, "description": "", "nFrames": 7.0,
                      "junkFrames": 0.0}]
    fields.seen(shown[0])                              # (gui/dialogs.py _track_set_values)
    assert fields({**values, **shown[0], "junkFrames": 3.0}) == ["junkFrames"]
    assert d.junk_frames == [1.0, 3.0, 0.0] and d.n_frames == [5.0, 5.0, 10.0]
    assert shown[-1] == {"nFrames": 5.0}


def test_without_a_gui_an_existing_session_gives_what_default_params_gives(tmp_path, hooks):
    """No GUI, an existing mrSession.mat whose scan 1 has a description that is a number and scan
    2 a NaN nFrames: the group dialog's answer gives exactly mrParamsDefault's params -- the
    number kept as it is (before: its text, '7.0')."""
    root = _init_session(tmp_path / "s")
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    f = os.path.join(root, "mrSession.mat")
    d = matfile.loadmat(f)
    sps = as_list(d["groups"].scanParams)
    sps[0].description, sps[1].nFrames = 7.0, NAN
    d["groups"].scanParams = MatStructArray(sps, sps[0].fieldnames, (1, 3))
    savemat(f, {"session": d["session"], "groups": d["groups"]})
    _, want = mr_init(home_dir=root, just_get_params=True, default_params=True)
    _, got = mr_init(home_dir=root, just_get_params=True)
    assert want["description"] == [7.0, "", ""] and np.isnan(want["nFrames"][0, 1])
    assert list(got) == list(want)
    for k in want:
        np.testing.assert_equal(got[k], want[k])
    assert type(got["description"][0]) is float


def test_without_a_gui_stimfile_match_list_gives_what_default_params_gives(tmp_path, hooks):
    """No GUI, stimfile_match_list given (each scan's list starts with the stimfile it names --
    without 'None', as MATLAB's): the dialog's answer gives exactly mrParamsDefault's params."""
    root = _init_session(tmp_path / "s")
    kw = dict(home_dir=root, just_get_params=True,
              stimfile_match_list=["260102_stim02", "", "260102_stim01"])
    _, want = mr_init(default_params=True, **kw)
    _, got = mr_init(**kw)
    assert want["stimFile"] == [S2, S1, S1]
    assert list(got) == list(want)
    for k in want:
        np.testing.assert_equal(got[k], want[k])


def test_overwrite_takes_only_none_true_or_false(tmp_path, hooks):
    """overwrite= is None, True or False (0 and 1 too); anything else -- 'no', whose truth would
    replace the file, a float, a list, an array -- raises TypeError before anything is asked,
    read or written."""
    root = _raw_session(str(tmp_path / "s"), extra=False)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    f, old = os.path.join(root, "mrSession.mat"), os.path.join(root, "mrSession.old.mat")
    stamp = os.stat(f).st_mtime_ns
    for bad in ("no", "yes", 2, 1.0, [True], np.array([1])):
        hooks["asked"].clear()
        with pytest.raises(TypeError, match=r"\(mrInit\) overwrite must be None, True or False"):
            mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=bad)
        with pytest.raises(TypeError):
            mr_init(home_dir=root, overwrite=bad)
        assert hooks["asked"] == [], bad
        assert os.stat(f).st_mtime_ns == stamp and not os.path.exists(old), bad
    kept = "(mrInit) mrSession.mat already exists and was not overwritten: nothing saved"
    for no in (0, np.False_):
        hooks["disp"].clear()
        mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=no)
        assert hooks["disp"][-1] == kept and not os.path.exists(old)
    mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=1)
    assert os.path.exists(old) and hooks["asked"] == []


def test_frames_that_are_no_number_of_frames_are_saved_with_a_warning(tmp_path, hooks):
    """junkFrames or nFrames NaN, Inf or negative: a warning per such value (MATLAB saves them
    without a word; NaN + nFrames was never 'more than its frames'), the scan saved as given."""
    root = _init_session(tmp_path / "s", stimfiles=False)         # 6, 8 and 10 frames
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    gp.update(junkFrames=[float("inf"), NAN, 0.0], nFrames=[NAN, 8.0, -1.0])
    hooks["warn"].clear()
    mr_init(sp, gp, home_dir=root, make_readme=False)
    assert hooks["warn"] == [
        "(mrInit) Scan 1 (run01.nii): junkFrames Inf is not a number of frames",
        "(mrInit) Scan 1 (run01.nii): nFrames NaN is not a number of frames",
        "(mrInit) Scan 2 (run02.nii): junkFrames NaN is not a number of frames",
        "(mrInit) Scan 3 (run03.nii): nFrames -1 is not a number of frames"]
    sps = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)
    assert np.isinf(sps[0].junkFrames) and np.isnan(sps[0].nFrames)
    assert np.isnan(sps[1].junkFrames) and sps[2].nFrames == -1


def test_abnormal_frame_periods_kept_are_said(tmp_path, hooks, monkeypatch):
    """fixFramePeriods' question answered No -- the answer without a GUI, which a script never
    sees --: mrInit says which frame periods it keeps (MATLAB says nothing) and saves them, the
    files untouched; Yes rewrites the headers as before, and nothing is said. importTSeries'
    use (no warn_kept) says nothing."""
    root = str(tmp_path / "s")
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    names = ("run01.nii", "run02.nii", "run03.nii")
    data = [_write(os.path.join(ts, n), (3, 3, 2, 4), tr=tr, xyzt=10.0)
            for n, tr in zip(names, (1500.0, 0.0015, 2.0))]       # ms as s, ks as s, right

    def headers():
        return [open(os.path.join(ts, n), "rb").read(352) for n in names]
    before = headers()
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    hooks["warn"].clear()
    mr_init(sp, gp, home_dir=root, make_readme=False)
    assert hooks["warn"] == ["(mrInit) Abnormal frame period(s) kept as they are: run01.nii "
                             "1500 s, run02.nii 0.0015 s"]
    sps = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)
    assert sps[0].framePeriod == 1500 and sps[1].framePeriod == pytest.approx(0.0015)
    assert sps[2].framePeriod == 2 and headers() == before
    os.remove(os.path.join(root, "mrSession.mat"))
    _answer(monkeypatch, hooks, {"Abnormal frame periods": "Yes"})
    hooks["warn"].clear()
    mr_init(sp, gp, home_dir=root, make_readme=False)
    assert not [w for w in hooks["warn"] if "Abnormal" in w]
    sps = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].scanParams)
    assert [s.framePeriod for s in sps] == pytest.approx([1.5, 1.5, 2.0])
    for k in (0, 1):
        h = nifti.read_header(os.path.join(ts, names[k]))
        assert h.pixdim[4, 0] == pytest.approx(1.5) and h.xyzt_units == 10
        np.testing.assert_array_equal(nifti.read_nifti(os.path.join(ts, names[k]))[0], data[k])
    assert headers()[2] == before[2]
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None: default)
    hooks["warn"].clear()
    fix_frame_periods([MatStruct(fileName="x.nii", framePeriod=500.0)], [500.0], 0.01, 100.0,
                      ts, home_dir=root)
    assert hooks["warn"] == []


def test_a_name_with_a_dot_is_proposed_with_its_own_extension(tmp_path, hooks):
    """mlrImageGetAllFilenames' warning for a name with a '.' other than the extension's proposes
    the file's own extension -- x.nii -> x_y.nii, x.nii.gz -> x_y.nii.gz, x.hdr -> x_y.hdr --, the
    rest of the text MATLAB's; renamed so, a single-file NIfTI is listed and read (MATLAB's
    proposal, 'bold_2_5mm.hdr', was listed but its data were looked for in bold_2_5mm.img)."""
    import gzip
    import shutil
    ts = tmp_path / "TSeries"
    ts.mkdir()
    data = _write(str(ts / "bold_2.5mm.nii"), (3, 3, 2, 4))
    _write(str(ts / "run.02.hdr"), (3, 3, 2, 4))                  # (and run.02.img)
    _write(str(ts / "good.nii"), (3, 3, 2, 4))
    with open(ts / "good.nii", "rb") as fi, gzip.open(ts / "run.03.nii.gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    assert mlrimage.get_all_filenames(str(ts), must_not_have_dot_in_filename=True) == ["good.nii"]
    text = ("(mlrImageGetAllFilenames) Ignoring file {} because it has a . in the filename that "
            "does not mark the file extension. If you want to use this file, consider renaming "
            "to {}")
    assert hooks["warn"] == [text.format("bold_2.5mm.nii", "bold_2_5mm.nii"),
                             text.format("run.02.hdr", "run_02.hdr"),
                             text.format("run.03.nii.gz", "run_03.nii.gz")]
    os.rename(ts / "bold_2.5mm.nii", ts / "bold_2_5mm.nii")
    assert "bold_2_5mm.nii" in mlrimage.get_all_filenames(str(ts), True)
    np.testing.assert_array_equal(nifti.read_nifti(str(ts / "bold_2_5mm.nii"))[0], data)
