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
    savemat(os.path.join(root, "Etc", "171026_stim01.mat"),
            {"myscreen": MatStruct(volnum=6.0, starttime="26-Oct-2017 20:08:21")})
    savemat(os.path.join(root, "Etc", "other.mat"), {"x": 1.0})
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    assert gp["stimFile"] == ["171026_stim01.mat: [6 vols] 26-Oct-2017 20:08:21 ", "None"]
    mr_init(sp, gp, home_dir=root, make_readme=False)
    aux = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"].auxParams)
    assert [a.stimFileName for a in aux] == ["171026_stim01.mat", ""]
    # stimfileMatchList puts a chosen file first
    _, gp = mr_init(home_dir=root, just_get_params=True, default_params=True,
                    stimfile_match_list=["", "171026_stim01"])
    assert gp["stimFile"][1].startswith("171026_stim01.mat")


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
    savemat(os.path.join(root, "Etc", "171026_stim01.mat"), {"myscreen": MatStruct(volnum=6.0)})
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0], cell[0, 1] = "", "171026_stim01"
    _, gp = mr_init(home_dir=root, just_get_params=True, default_params=True,
                    stimfile_match_list=cell)
    assert gp["stimFile"][1].startswith("171026_stim01.mat")


def test_zero_scans_in_group_params(tmp_path, hooks):
    root = str(tmp_path / "s")
    os.makedirs(os.path.join(root, "Raw", "TSeries"))
    sp = {"description": "", "subject": "", "operator": "", "magnet": "m", "coil": "c",
          "pulseSequence": "p", "pulseSequenceText": ""}
    gp = {"name": [], "description": [], "totalFrames": [], "nFrames": [], "junkFrames": []}
    mr_init(sp, gp, home_dir=root, make_readme=False)
    g = matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"]
    assert list(g.keys()) == ["name", "auxParams"]      # MATLAB never creates scanParams
