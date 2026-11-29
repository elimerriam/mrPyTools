"""Tests for core/viewset_session.py (session / group / scan / base viewSet params)."""

import os
import shutil

import numpy as np
import pytest

from mrpytools.core import prefs, viewset_session, xforms
from mrpytools.core.mlr import mlr, close_session, open_session
from mrpytools.core.registry import SETTERS
from mrpytools.core.validate import isbase
from mrpytools.core.view import (View, new_view, view_get, view_set, view_set_tf,
                                 _ensure_handlers)
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.core.viewset_session import _massign, mlr_image_read_nifti_header
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, loadmat
from mrpytools.io.session import load_last_view


# ---------------------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def _clean_state():
    close_session()               # (the hooks tests assign end with the test: conftest headless_ui)
    yield
    close_session()


@pytest.fixture
def gui_log():
    calls = []
    mlr.gui_set = lambda view, param, value=None, *a: calls.append((param, value))
    return calls


@pytest.fixture
def stub_analysis_setters(monkeypatch):
    """Stand-ins for 'newAnalysis'/'curAnalysis' if viewset_analysis does not provide them yet."""
    _ensure_handlers()
    log = []
    if "newanalysis" not in SETTERS:
        def _new(v, param, val, args):
            log.append(("new", val))
            v.s.analyses = list(v.s.analyses or []) + [val]
            v.s.curAnalysis = float(len(v.s.analyses))
        monkeypatch.setitem(SETTERS, "newanalysis", _new)
    if "currentanalysis" not in SETTERS and "curanalysis" not in SETTERS:
        def _cur(v, param, val, args):
            log.append(("cur", val))
            if val is not None and 0 < val <= len(v.s.analyses or []):
                v.s.curAnalysis = float(val)
        monkeypatch.setitem(SETTERS, "curanalysis", _cur)
        monkeypatch.setitem(SETTERS, "currentanalysis", _cur)
    return log


def _write_tseries(path, shape=(4, 5, 6, 7), pixdim=(2.0, 2.0, 3.0, 1.5), xyzt=10.0):
    pd = np.ones((8, 1))
    pd[1:5, 0] = pixdim
    q = np.diag([pixdim[0], pixdim[1], pixdim[2], 1.0])
    q[:3, 3] = [-3, -4, -5]
    h = MatStruct(pixdim=pd, xyzt_units=xyzt, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(path, np.zeros(shape, dtype=np.float32), h, "float32")


def _make_session(tmp_path, groups=("Raw", "MotionComp")):
    """Synthetic session in tmp_path with empty groups; returns a view."""
    mlr.reset()
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(mrLoadRetVersion=4.7, subject="s", description="d", operator="o",
                            magnet="m", coil="c", protocol="p")
    mlr.groups = MatStructArray([MatStruct(auxParams=None, name=n, scanParams=None) for n in groups],
                                ["auxParams", "name", "scanParams"], (1, len(groups)))
    for n in groups:
        os.makedirs(tmp_path / n / "TSeries", exist_ok=True)
    return new_view()


def _add_scans(v, n, group_dir="Raw", **kw):
    for i in range(n):
        fname = f"scan{i + 1}.nii"
        _write_tseries(str(v.s and os.path.join(mlr.home_dir, group_dir, "TSeries", fname)), **kw)
        view_set(v, "newScan", MatStruct(fileName=fname, description=f"scan {i + 1}"))


# ---------------------------------------------------------------------------- base helpers
def _hdr(sform, qform, code=1.0):
    return MatStruct(sform44=sform, qform44=qform, sform_code=code, srow_x=sform[0:1].copy(),
                     srow_y=sform[1:2].copy(), srow_z=sform[2:3].copy(),
                     pixdim=np.array([[1.0], [1.5], [2.0], [2.5], [1], [0], [0], [0]]))


def _xf(scale=1.0, shift=(0, 0, 0)):
    m = np.diag([scale, 2 * scale, 3 * scale, 1.0])
    m[:3, 3] = shift
    return m


def _vol_base(name, shape=(4, 5, 6), **extra):
    b = MatStruct(data=np.arange(np.prod(shape), dtype=float).reshape(shape),
                  hdr=_hdr(_xf(1, (1, 2, 3)), _xf(2, (4, 5, 6))), name=name,
                  permutationMatrix=np.array([[0., 1, 0], [1, 0, 0], [0, 0, 1]]), **extra)
    return b


def _flat_base(name):
    b = _vol_base(name, shape=(6, 6))
    b.type = 1.0
    return b


# ---------------------------------------------------------------------------- unit helpers
def test_massign_grows_like_matlab():
    np.testing.assert_array_equal(_massign(None, 3, 5.0), [[0, 0, 5.0]])
    np.testing.assert_array_equal(_massign(np.array([[1.0], [2.0]]), 3, 7), [[1], [2], [7]])
    np.testing.assert_array_equal(_massign(np.zeros((8, 1)), [2, 3, 4], np.array([[1], [2], [3]])).ravel(),
                                  [0, 1, 2, 3, 0, 0, 0, 0])
    with pytest.raises(MatlabError):
        _massign(np.zeros((2, 2)), 7, 1.0)


# ---------------------------------------------------------------------------- session / group
def test_homedir_viewtype(tmp_path):
    v = _make_session(tmp_path)
    view_set(v, "homeDir", "/x/y")
    assert mlr.home_dir == "/x/y"
    view_set(v, "viewType", "Surface")
    assert v.s.viewType == "Surface"


def test_curscan(tmp_path, gui_log):
    v = _make_session(tmp_path)
    _add_scans(v, 3)
    assert view_get(v, "nScans") == 3
    view_set(v, "curScan", 2)
    assert view_get(v, "curScan") == 2 and ("scan", 2) in gui_log
    msgs = []
    mlr.disp = msgs.append
    view_set(v, "curScan", 4)
    assert view_get(v, "curScan") == 2 and "out of range" in msgs[-1]
    view_set(v, "curScan", 0)          # MATLAB quirk: 0 accepted
    assert v.s.curScan == 0


def test_newscan_builds_scanparams(tmp_path):
    v = _make_session(tmp_path)
    _write_tseries(str(tmp_path / "Raw" / "TSeries" / "a.nii"), shape=(4, 5, 6, 7))
    view_set(v, "newScan", MatStruct(fileName="a.nii", junkFrames=2.0))
    sp = mlr.groups[0].scanParams[0]
    assert list(sp.keys()) == sorted(sp.keys())
    assert sp.fileType == "Nifti" and sp.description == ""
    np.testing.assert_array_equal(sp.voxelSize, [[2.0, 2.0, 3.0]])
    np.testing.assert_array_equal(sp.dataSize, [[4, 5, 6]])
    assert sp.totalFrames == 7 and sp.nFrames == 7 and sp.junkFrames == 2
    assert sp.framePeriod == pytest.approx(1.5)          # xyzt_units 10 -> seconds
    assert sp.originalFileName.shape == (1, 1) and sp.originalFileName[0, 0] == "a.nii"
    assert sp.originalGroupName[0, 0] == "Raw"
    assert sp.niftiHdr.matlab_datatype == "float32" and sp.niftiHdr.magic == ""
    assert sp.niftiHdr.hdr_name.endswith("a.nii")
    # first scan: dummy auxParams, current scan 1, saved
    assert mlr.groups[0].auxParams.fieldnames == ["auxParams"]
    assert mlr.groups[0].auxParams[0].auxParams == 1
    assert view_get(v, "curScan") == 1
    assert os.path.isfile(tmp_path / "mrSession.mat")
    # second scan: auxParams copied with empty values
    view_set(v, "auxParam", "stimFile", "x.mat", 1)
    _write_tseries(str(tmp_path / "Raw" / "TSeries" / "b.img"), shape=(4, 5, 6, 3), xyzt=18.0)
    view_set(v, "newScan", MatStruct(fileName="b.img", description="b",
                                     originalFileName="orig.img"))
    assert view_get(v, "nScans") == 2
    ap = mlr.groups[0].auxParams
    assert len(ap) == 2 and ap[1].auxParams is None and ap[1].stimFile is None
    sp2 = mlr.groups[0].scanParams[1]
    assert sp2.framePeriod == pytest.approx(1.5 / 1000)  # time unit 16 -> ms
    assert sp2.originalFileName == "orig.img"            # MATLAB quirk: stays a string
    assert sp2.originalGroupName is None
    assert sp2.niftiHdr.hdr_name.endswith("b.nii") and sp2.niftiHdr.single_file == 1  # quirk
    # updatescan replaces in place
    view_set(v, "updateScan", MatStruct(fileName="a.nii", description="upd"), 2)
    assert mlr.groups[0].scanParams[1].description == "upd"
    with pytest.raises(MatlabError):
        view_set(v, "updateScan", MatStruct(fileName="a.nii"))
    with pytest.raises(MatlabError):
        view_set(v, "newScan", MatStruct(fileName="missing.nii"))


def test_newscan_reconciles_when_available(tmp_path, monkeypatch):
    from mrpytools.core import viewset_analysis
    called = []
    monkeypatch.setattr(viewset_analysis, "reconcile_analyses", lambda v: called.append(v), raising=False)
    v = _make_session(tmp_path)
    _add_scans(v, 2)
    view_set(v, "deleteScan", 1)
    assert called == [v, v, v]


def test_deletescan(tmp_path, gui_log):
    v = _make_session(tmp_path)
    _add_scans(v, 3)
    view_set(v, "curScan", 3)
    view_set(v, "deleteScan", 2)
    names = [s.fileName for s in as_list(mlr.groups[0].scanParams)]
    assert names == ["scan1.nii", "scan3.nii"]
    assert view_get(v, "curScan") == 2               # curscan > scannum -> decremented
    assert len(mlr.groups[0].auxParams) == 2         # its auxParams go too (fixed on purpose)
    view_set(v, "deleteScan", 1)
    view_set(v, "deleteScan", 1)
    assert view_get(v, "nScans") == 0 and view_get(v, "curScan") in (0, 1)
    assert ("nScans", 0) in gui_log


def _linked_session(tmp_path):
    """Three scans linked to the stimfiles s1.mat, s2.mat and s3.mat."""
    v = _make_session(tmp_path)
    os.makedirs(tmp_path / "Etc", exist_ok=True)
    _add_scans(v, 3)
    for s in (1, 2, 3):
        view_set(v, "stimFilename", f"s{s}.mat", s)
    return v


def _saved_aux(tmp_path, g=1):
    return as_list(loadmat(str(tmp_path / "mrSession.mat"))["groups"][g - 1].auxParams)


def test_deletescan_removes_the_scans_auxparams(tmp_path):
    """MATLAB's deleteScan removes scanParams(n) but not auxParams(n), so every later scan reads
    its predecessor's stimfile -- in mrSession.mat too. Fixed: auxParams(n) goes with the scan;
    fixAuxParams false reproduces MATLAB's layout."""
    v = _linked_session(tmp_path)
    view_set(v, "deleteScan", 1)
    aux = _saved_aux(tmp_path)
    assert len(aux) == 2 and [a.stimFileName for a in aux] == ["s2.mat", "s3.mat"]
    assert view_get(v, "stimFileName", 1) == [str(tmp_path / "Etc" / "s2.mat")]
    assert mlr.groups[0].auxParams.fieldnames == ["auxParams", "stimFileName"]
    # MATLAB's: three entries for two scans, scan 1 (scan2.nii) linked to s1.mat
    v = _linked_session(tmp_path / "matlab")
    view_set(v, "deleteScan", 1, False)
    aux = _saved_aux(tmp_path / "matlab")
    assert [a.stimFileName for a in aux] == ["s1.mat", "s2.mat", "s3.mat"]
    assert view_get(v, "tSeriesFile", 1) == "scan2.nii"
    assert view_get(v, "stimFileName", 1) == [str(tmp_path / "matlab" / "Etc" / "s1.mat")]


def test_deletescan_of_the_last_and_the_only_scan(tmp_path):
    """The last scan: the entries before it stay; the only scan: a 1x0 auxParams with its fields
    (MATLAB reads it as no auxParams), which the next new scan replaces as MATLAB does."""
    v = _linked_session(tmp_path)
    view_set(v, "deleteScan", 3)
    assert [a.stimFileName for a in _saved_aux(tmp_path)] == ["s1.mat", "s2.mat"]
    view_set(v, "deleteScan", 7)                       # not a scan: nothing removed
    assert view_get(v, "nScans") == 2 and len(mlr.groups[0].auxParams) == 2
    view_set(v, "deleteScan", 1)
    view_set(v, "deleteScan", 1)
    ap = loadmat(str(tmp_path / "mrSession.mat"))["groups"][0].auxParams
    assert isinstance(ap, MatStructArray) and ap.shape == (1, 0)
    assert ap.fieldnames == ["auxParams", "stimFileName"]
    open_session(tmp_path)                             # MATLAB-readable, and read back the same
    assert mlr.groups[0].auxParams.shape == (1, 0)
    v = new_view()
    view_set(v, "newScan", MatStruct(fileName="scan1.nii"))
    assert mlr.groups[0].auxParams.fieldnames == ["auxParams"] and len(mlr.groups[0].auxParams) == 1


def test_deletescan_with_fewer_auxparams_than_scans(tmp_path):
    """A group whose auxParams are shorter than its scans (newGroup's auxParams [] is not grown):
    deleting a scan past their end removes none; within it removes that entry."""
    v = _make_session(tmp_path)
    _add_scans(v, 3)
    mlr.groups[0].auxParams = MatStructArray([MatStruct(stimFileName="a.mat")], ["stimFileName"],
                                             (1, 1))
    view_set(v, "deleteScan", 3)
    assert len(mlr.groups[0].auxParams) == 1 and view_get(v, "stimFileName", 1) != []
    view_set(v, "deleteScan", 1)
    assert mlr.groups[0].auxParams.shape == (1, 0) and view_get(v, "nScans") == 1
    mlr.groups[0].auxParams = None                     # (MATLAB's []: nothing to remove)
    view_set(v, "deleteScan", 1)
    assert mlr.groups[0].auxParams is None and view_get(v, "nScans") == 0


@pytest.mark.session
def test_deletescan_keeps_the_example_sessions_dicominfo_aligned(session_dir, tmp_path):
    """The reviewer's case on a copy of the example session: after Raw's scan 1 is deleted, scan
    1 (run02) reports run02's dicomInfo, not run01's, and 15 auxParams go with 15 scans. With
    MATLAB's deleteScan, run01's -- and 16 entries for 15 scans."""
    for d in ("fixed", "matlab"):
        os.makedirs(tmp_path / d)
        shutil.copy(os.path.join(session_dir, "mrSession.mat"), tmp_path / d / "mrSession.mat")
    open_session(tmp_path / "fixed")
    series = [a.dicomInfo.SeriesNumber for a in as_list(mlr.groups[0].auxParams)]
    files = [sp.fileName for sp in as_list(mlr.groups[0].scanParams)]
    assert len(series) == len(files) == 16 and len(set(series)) == 16
    v = new_view()
    view_set(v, "curGroup", "Raw")
    view_set(v, "deleteScan", 1)
    assert view_get(v, "tSeriesFile", 1) == files[1]
    assert view_get(v, "auxParam", "dicomInfo", 1).SeriesNumber == series[1]
    saved = loadmat(str(tmp_path / "fixed" / "mrSession.mat"))["groups"][0]
    assert len(as_list(saved.scanParams)) == len(as_list(saved.auxParams)) == 15
    assert [a.dicomInfo.SeriesNumber for a in as_list(saved.auxParams)] == series[1:]
    open_session(tmp_path / "matlab")
    v = new_view()
    view_set(v, "curGroup", "Raw")
    view_set(v, "deleteScan", 1, False)
    assert view_get(v, "tSeriesFile", 1) == files[1]
    assert view_get(v, "auxParam", "dicomInfo", 1).SeriesNumber == series[0]
    saved = loadmat(str(tmp_path / "matlab" / "mrSession.mat"))["groups"][0]
    assert len(as_list(saved.scanParams)) == 15 and len(as_list(saved.auxParams)) == 16


def test_scan_field_setters(tmp_path):
    v = _make_session(tmp_path)
    _add_scans(v, 2)
    view_set(v, "framePeriod", 2.5, 2)
    assert mlr.groups[0].scanParams[1].framePeriod == 2.5
    view_set(v, "framePeriod", 9.0, 3)               # out of range: ignored
    view_set(v, "sformCode", 3.0, 1, "Raw")
    assert mlr.groups[0].scanParams[0].niftiHdr.sform_code == 3.0
    M = np.array([[0, 2, 0, 1], [3, 0, 0, 2], [0, 0, 4, 3], [0, 0, 0, 1.0]])
    view_set(v, "scanXform", M, 1)
    h = mlr.groups[0].scanParams[0].niftiHdr
    assert h.sform_code == 1 and np.array_equal(h.sform44, M)
    view_set(v, "scanSform", M, 2)
    sp = mlr.groups[0].scanParams[1]
    _, r = np.linalg.qr(M)
    # the implied voxel sizes |diag(R)| (MATLAB_PIXDIM_SIGNS: QR's signs, [-3 -2 4] here)
    np.testing.assert_allclose(sp.voxelSize, np.abs(np.diag(r)[:3]).reshape(1, 3))
    np.testing.assert_allclose(sp.niftiHdr.pixdim[1:4, 0], np.abs(np.diag(r)[:3]))
    assert np.diag(r)[0] < 0
    assert sp.niftiHdr.pixdim.shape == (8, 1)
    view_set(v, "scanVoxelSize", np.array([[1.0, 2.0, 3.0]]), 1)
    np.testing.assert_array_equal(mlr.groups[0].scanParams[0].niftiHdr.pixdim[1:4, 0], [1, 2, 3])
    view_set(v, "scanVol2mag", np.eye(4), 1)
    view_set(v, "scanVol2tal", 2 * np.eye(4), 1)
    assert np.array_equal(mlr.groups[0].scanParams[0].vol2mag, np.eye(4))
    with pytest.raises(MatlabError):
        view_set(v, "scanVol2mag", np.eye(3), 1)
    newhdr = MatStruct(foo=1)
    view_set(v, "niftiHdr", newhdr, 1)
    assert mlr.groups[0].scanParams[0].niftiHdr is newhdr


def test_scanparams_setter(tmp_path):
    v = _make_session(tmp_path)
    _add_scans(v, 2)
    sp = view_get(v, "scanParams", 1)
    sp.description = "changed"
    view_set(v, "scanParams", sp, 2)
    assert mlr.groups[0].scanParams[1].description == "changed"
    msgs = []
    mlr.disp = msgs.append
    bad = sp.copy()
    bad.extra = 1
    view_set(v, "scanParams", bad, 1)
    assert msgs[-1] == "(viewSet) Invalid scanParams"
    assert "extra" not in mlr.groups[0].scanParams[0]


def test_aux_setters(tmp_path, monkeypatch):
    v = _make_session(tmp_path)
    _add_scans(v, 2)
    saves = []
    monkeypatch.setattr(viewset_session, "save_session", lambda *a, **k: saves.append(1))
    view_set(v, "auxParam", "my param", 7.0, 2)
    ap = mlr.groups[0].auxParams
    assert ap[1].my_param == 7.0 and ap[0].my_param is None
    assert not saves
    view_set(v, "stimFilename", "stim.mat", 1)
    # value semantics (as MATLAB): the auxParams fetched before the viewSet are not changed
    assert "stimFileName" not in ap[0]
    ap = mlr.groups[0].auxParams
    assert ap[0].stimFileName == "stim.mat" and saves == [1]
    view_set(v, "stimFilename", "", 1)
    assert mlr.groups[0].auxParams[0].stimFileName is None
    view_set(v, "eyepos", "eye.edf", 3, 2)
    ap = mlr.groups[0].auxParams
    assert ap[1].eyeposFileName == "eye.edf" and ap[1].eyeposNum == 3
    view_set(v, "spikeinfo", MatStruct(a=1), 2)
    assert mlr.groups[0].auxParams[1].spikeinfo.a == 1
    assert mlr.groups[0].auxParams[0].spikeinfo is None and view_get(v, "spikeinfo", 1) is None
    assert view_get(v, "spikeinfo", 2).a == 1                     # (no filename: not checked)
    view_set(v, "spikeinfo", MatStruct(a=2), 9)                   # out of range: nothing
    assert view_get(v, "spikeinfo", 2).a == 1
    msgs = []
    mlr.disp = msgs.append
    view_set(v, "auxParam", "x")
    assert "Must pass in a paramName" in msgs[-1]


def test_curgroup_stashes_and_restores_analyses(tmp_path, stub_analysis_setters, gui_log):
    v = _make_session(tmp_path, groups=("Raw", "MotionComp", "Averages"))
    _add_scans(v, 3)
    view_set(v, "curScan", 3)
    a = MatStruct(name="corAnal", type="corAnal", groupName="Raw")
    v.s.analyses = [a]
    v.s.curAnalysis = 1.0
    view_set(v, "curGroup", "MotionComp")
    assert view_get(v, "curGroup") == 2
    assert v.s.analyses == [] and v.s.curAnalysis is None or len(v.s.analyses) == 0
    assert v.s.loadedAnalyses[0] == [a]
    assert v.s.groupSettings[0].curAnalysis == 1
    np.testing.assert_array_equal(v.s.groupScanNum, [[3]])
    assert view_get(v, "curScan") == 0                # empty group: min(1, 0)
    assert ("group", 2) in gui_log and ("analysisPopup", ["none"]) in gui_log
    view_set(v, "curGroup", 1)
    assert view_get(v, "curScan") == 3
    assert [x.name for x in v.s.analyses] == ["corAnal"]
    assert v.s.loadedAnalyses[0] == []
    assert view_get(v, "curAnalysis") == 1
    with pytest.raises(MatlabError):
        view_set(v, "curGroup", 9)
    warns = []
    mlr.warn = warns.append
    with pytest.raises(MatlabError):
        view_set(v, "curGroup", "nope")
    assert "No group nope found" in warns[0]
    view_set(v, "groupName", "Averages")
    assert view_get(v, "curGroup") == 3


def test_loadedanalyses_groupscannum(tmp_path):
    v = _make_session(tmp_path, groups=("Raw", "MotionComp", "Averages"))
    view_set(v, "loadedAnalyses", ["x"], 3)
    assert v.s.loadedAnalyses == [None, None, ["x"]]
    view_set(v, "loadedAnalyses", ["y"], 4)            # out of range: ignored
    assert len(v.s.loadedAnalyses) == 3
    view_set(v, "groupScanNum", 5, 2)
    np.testing.assert_array_equal(v.s.groupScanNum, [[0, 5]])
    view_set(v, "groupScanNum", None, 1)
    np.testing.assert_array_equal(v.s.groupScanNum, [[0, 5]])
    assert view_get(v, "groupScanNum", 2) == 5


def test_newgroup_deletegroup_renamegroup(tmp_path, stub_analysis_setters, gui_log):
    v = _make_session(tmp_path)
    view_set(v, "newGroup", "Concatenation")
    assert view_get(v, "groupNames") == ["Raw", "MotionComp", "Concatenation"]
    assert mlr.groups.fieldnames == ["auxParams", "name", "scanParams"]
    assert os.path.isdir(tmp_path / "Concatenation" / "TSeries")
    saved = loadmat(str(tmp_path / "mrSession.mat"))
    assert len(as_list(saved["groups"])) == 3
    warns = []
    mlr.warn = warns.append
    view_set(v, "newGroup", "Raw")
    assert "already exists" in warns[-1] and view_get(v, "nGroups") == 3
    # rename (moves the directory)
    view_set(v, "renameGroup", "Concat", "Concatenation")
    assert view_get(v, "groupNames")[2] == "Concat"
    assert os.path.isdir(tmp_path / "Concat" / "TSeries") and not os.path.exists(tmp_path / "Concatenation")
    assert ("groupPopup", ["Raw", "MotionComp", "Concat"]) in gui_log
    # delete: refused by the dialog, refused for Raw, then done
    mlr.ask = lambda q, c=None, d=None: "No"
    view_set(v, "deleteGroup", "Concat")
    assert view_get(v, "nGroups") == 3
    mlr.ask = lambda q, c=None, d=None: d
    view_set(v, "deleteGroup", "Raw")
    assert view_get(v, "nGroups") == 3 and "Cannot delete Raw group" in warns[-1]
    view_set(v, "curGroup", 3)
    w = new_view()
    view_set(v, "deleteGroup", 3)
    assert view_get(v, "groupNames") == ["Raw", "MotionComp"]
    assert view_get(v, "curGroup") == 2 and view_get(w, "curGroup") == 1
    assert len(v.s.loadedAnalyses) == 2 and len(w.s.loadedAnalyses) == 2


# ---------------------------------------------------------------------------- transforms
def test_base2scan_scan2base(tmp_path):
    v = _make_session(tmp_path)
    _add_scans(v, 1)
    view_set(v, "newBase", _vol_base("anat"))
    M = np.array([[1, 0, 0, 2], [0, 0.5, 0, 1], [0, 0, 2, -1], [0, 0, 0, 1.0]])
    view_set(v, "base2scan", M)
    assert view_get(v, "baseSformCode") == 1
    np.testing.assert_allclose(view_get(v, "base2scan"), M, atol=1e-12)
    view_set(v, "scan2base", np.linalg.inv(M) @ np.diag([1, 1, 2, 1.0]))
    assert view_get(v, "scanSformCode") == 1
    np.testing.assert_allclose(np.linalg.inv(view_get(v, "base2scan")),
                               np.linalg.inv(M) @ np.diag([1, 1, 2, 1.0]), atol=1e-12)


# ---------------------------------------------------------------------------- bases
def test_newbase_curbase_deletebase(tmp_path, gui_log):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _vol_base("a"))
    assert view_get(v, "curBase") == 1
    assert view_get(v, "sliceOrientation") == 3       # first base: axial
    view_set(v, "newBase", _vol_base("b", sliceOrientation=1.0))
    view_set(v, "newBase", _flat_base("flat"))
    assert view_get(v, "baseNames") == ["a", "b", "flat"]
    assert view_get(v, "curBase") == 3
    b3 = v.s.baseVolumes[2]
    assert b3.sliceOrientation == 3                   # 2-D image -> 3 (after flat -> 1)
    # flat with empty depth: centre of the ribbon, quantised
    np.testing.assert_allclose(b3.curCorticalDepth, [[0.5, 0.5]])
    view_set(v, "curBase", 2)
    assert view_get(v, "sliceOrientation") == 1
    view_set(v, "curBase", 1)
    assert v.s.baseVolumes[0].sliceOrientation == 3
    view_set(v, "curBase", 7)                         # out of range: nothing
    assert view_get(v, "curBase") == 1
    assert ("basePopup", ["a", "b", "flat"]) in gui_log
    # delete the current base -> base 1 again; delete a lower one -> shift
    view_set(v, "curBase", 3)
    view_set(v, "deleteBase", 1)
    assert view_get(v, "baseNames") == ["b", "flat"] and view_get(v, "curBase") == 2
    view_set(v, "deleteBase", 2)
    assert view_get(v, "curBase") == 1
    view_set(v, "deleteBase", 1)
    assert view_get(v, "numBase") == 0 and v.s.curBase is None
    assert ("basePopup", ["none"]) in gui_log


def test_newbase_duplicate_names(tmp_path):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _vol_base("a"))
    asked = []
    mlr.warn = lambda m: None

    def ask(q, c=None, d=None):
        asked.append(d)
        return d
    mlr.ask = ask
    _, tf = view_set_tf(v, "newBase", _vol_base("a"))   # default answer would loop in MATLAB
    assert tf is False and view_get(v, "numBase") == 1
    assert asked[0] == {"baseName": "a", "replace": 0}
    mlr.ask = lambda q, c=None, d=None: {"baseName": "a2", "replace": 0}
    view_set(v, "newBase", _vol_base("a"))
    assert view_get(v, "baseNames") == ["a", "a2"]
    mlr.ask = lambda q, c=None, d=None: {"baseName": "a", "replace": 1}
    view_set(v, "newBase", _vol_base("a", shape=(3, 3, 3)))
    assert view_get(v, "baseNames") == ["a2", "a"]
    assert view_get(v, "baseDims", 2).tolist() == [[3, 3, 3]]
    mlr.ask = lambda q, c=None, d=None: None
    _, tf = view_set_tf(v, "newBase", _vol_base("a"))
    assert tf is False
    with pytest.raises(MatlabError):
        view_set(v, "newBase", MatStruct(name="x"))


def test_newbase_callbacks(tmp_path):
    v = _make_session(tmp_path)
    seen = []
    mlr.callbacks["newbase"] = [lambda w: seen.append("new")]
    mlr.callbacks["curbasechange"] = [lambda w: seen.append("cur")]
    view_set(v, "newBase", _vol_base("a"))
    assert seen == []                                  # no figure -> no callbacks
    v.s.figure = 1.0
    # (with a figure, curCoords must be set: MATLAB indexes it in sliceOrientation)
    view_set(v, "newBase", _vol_base("b", curCoords=np.array([[1.0, 1.0, 1.0]])))
    assert seen == ["cur", "new"]


def test_slice_orientation_rotate_tilt(tmp_path, gui_log):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _vol_base("a", curCoords=np.array([[2.0, 3.0, 4.0]])))
    # permutation swaps dims 1/2: sagittal (1) -> data dim 2
    assert view_get(v, "baseSliceIndex") == 3
    view_set(v, "curSlice", 5)
    np.testing.assert_array_equal(v.s.baseVolumes[0].curCoords, [[2, 3, 5]])
    msgs = []
    mlr.disp = msgs.append
    view_set(v, "curSlice", 7)
    assert "out of range" in msgs[-1]
    view_set(v, "sliceOrientation", "sagittal")
    assert view_get(v, "sliceOrientation") == 1 and view_get(v, "baseSliceIndex") == 2
    view_set(v, "baseSliceIndex", 1)                  # data dim 1 -> orientation 2
    assert view_get(v, "sliceOrientation") == 2
    view_set(v, "rotate", 30.0)
    assert v.s.baseVolumes[0].rotate == 30.0 and ("rotate", 30.0) in gui_log
    view_set(v, "baseMultiAxis", 1.0)
    view_set(v, "rotate", 45.0)
    assert v.s.baseVolumes[0].surfaceRotate == 45.0 and v.s.baseVolumes[0].rotate == 30.0
    view_set(v, "tilt", 10.0)
    assert v.s.baseVolumes[0].tilt == 10.0
    view_set(v, "baseMultiAxis", 0.0)
    view_set(v, "tilt", 20.0)                         # single-axis volume: not tiltable
    assert v.s.baseVolumes[0].tilt == 10.0
    view_set(v, "curCoords", np.array([[1.0, 1.0, 1.0]]))
    np.testing.assert_array_equal(view_get(v, "curCoords"), [[1, 1, 1]])
    assert gui_log[-1][0] == "curCoords"


def test_slice_orientation_with_figure(tmp_path, gui_log):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _vol_base("a", curCoords=np.array([[2.0, 3.0, 4.0]])))
    v.s.figure = 1.0
    view_set(v, "sliceOrientation", 2)
    # MATLAB quirk: slice taken from curCoords(sliceOrientation)
    assert ("nSlices", 4.0) in gui_log
    assert ("slice", 3.0) in gui_log


def test_cortical_depth_quantised(tmp_path, gui_log):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _flat_base("f"))
    bins = prefs.get_pref("corticalDepthBins")
    view_set(v, "corticalDepth", 0.33)
    q = np.sign(0.33 * (bins - 1)) * np.floor(abs(0.33 * (bins - 1)) + 0.5) / (bins - 1)
    np.testing.assert_allclose(v.s.baseVolumes[0].curCorticalDepth, [[q, q]])
    view_set(v, "corticalDepth", np.array([0.9, 0.1]))
    np.testing.assert_allclose(view_get(v, "corticalDepth"), [[0.1, 0.9]])
    view_set(v, "corticalMaxDepth", 0.66, 1)
    assert view_get(v, "corticalMaxDepth") == pytest.approx(round(0.66 * (bins - 1)) / (bins - 1))
    assert ("corticalMinDepth", pytest.approx(0.1)) in gui_log


def test_simple_base_setters(tmp_path, gui_log):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _vol_base("a"))
    view_set(v, "newBase", _vol_base("b"))
    view_set(v, "baseMin", -1.0, 1)
    view_set(v, "baseMax", 99.0, 1)
    np.testing.assert_array_equal(view_get(v, "baseClip", 1)[0, :2].tolist() if
                                  np.ndim(view_get(v, "baseClip", 1)) == 2 else view_get(v, "baseClip", 1),
                                  [-1.0, 99.0])
    view_set(v, "baseRange", np.array([[0.0, 5.0]]))
    np.testing.assert_array_equal(view_get(v, "baseRange", 2), [[0, 5]])
    view_set(v, "baseGamma", 0.5)
    assert view_get(v, "baseGamma") == 0.5 and ("baseGamma", 0.5) in gui_log
    for p, f, val in [("baseOverlay", "overlay", "red"), ("baseOverlayAlpha", "overlayAlpha", 0.3),
                      ("baseAlpha", "alpha", 0.7), ("baseHandle", "h", 12.0),
                      ("surfaceROIHandle", "hROI", 13.0), ("baseMultiDisplay", "multiDisplay", True),
                      ("baseMultiDisplayContours", "multiDisplayContours", True),
                      ("baseDisplayOverlay", "displayOverlay", False),
                      ("baseVol2mag", "vol2mag", np.eye(4)), ("baseVol2tal", "vol2tal", 2 * np.eye(4)),
                      ("baseTalInfo", "talInfo", MatStruct(AC=1))]:
        view_set(v, p, val, 1)
        assert v.s.baseVolumes[0][f] is val
    view_set(v, "baseName", "renamed", 2)
    assert view_get(v, "baseNames") == ["a", "renamed"]
    assert ("basePopup", ["a", "renamed"]) in gui_log
    b = v.s.baseVolumes[0].copy()
    b.name = "copy"
    view_set(v, "base", b, 2)
    assert view_get(v, "baseNames") == ["a", "copy"]
    with pytest.raises(MatlabError):
        view_set(v, "base", MatStruct(name="x"), 2)
    view_set(v, "displayGyrusSulcusBoundary", 1.0)
    assert view_get(v, "displayGyrusSulcusBoundary") == 1.0
    # coordMap path on a volume (coordMap []): MATLAB turns [] into a struct
    view_set(v, "baseCoordMapPath", "/p", 1)
    assert v.s.baseVolumes[0].coordMap.path == "/p"
    view_set(v, "baseCoordMap", None, 1)
    assert v.s.baseVolumes[0].coordMap is None


def test_base_sform_setters(tmp_path, monkeypatch):
    v = _make_session(tmp_path)
    view_set(v, "newBase", _vol_base("a"))
    M = np.array([[0, 2, 0, 1], [3, 0, 0, 2], [0, 0, 4, 3], [0, 0, 0, 1.0]])
    view_set(v, "baseSformCode", 3.0)
    view_set(v, "baseSform", M)
    h = v.s.baseVolumes[0].hdr
    assert h.sform_code == 3.0 and np.array_equal(h.sform44, M)
    np.testing.assert_array_equal(h.srow_y, M[1:2])
    _, r = np.linalg.qr(M)
    np.testing.assert_allclose(h.pixdim[1:4, 0], np.abs(np.diag(r)[:3]))     # [3 2 4]
    np.testing.assert_allclose(view_get(v, "baseVoxelSize"), [[3, 2, 4]])
    # MATLAB's signs: R's diagonal as LAPACK's QR gives it, [-3 -2 4] for this sform
    monkeypatch.setattr(viewset_session, "MATLAB_PIXDIM_SIGNS", True)
    view_set(v, "baseSform", M)
    np.testing.assert_allclose(v.s.baseVolumes[0].hdr.pixdim[1:4, 0], np.diag(r)[:3])
    np.testing.assert_allclose(view_get(v, "baseVoxelSize"), [[-3, -2, 4]])
    monkeypatch.setattr(viewset_session, "MATLAB_PIXDIM_SIGNS", False)
    view_set(v, "baseXform", 2 * M)
    h = v.s.baseVolumes[0].hdr
    assert h.sform_code == 1.0 and np.array_equal(h.sform44, 2 * M)


def test_base_setters_copy_before_they_change(tmp_path):
    """MATLAB value semantics: viewSet replaces what it changes, so structs fetched earlier -- and
    the struct a base was installed from -- keep their values (the memo caches and the shallow
    validators rely on nothing being edited in place)."""
    v = _make_session(tmp_path)
    src = _vol_base("a")
    view_set(v, "newBase", src)
    bases, elem = v.s.baseVolumes, v.s.baseVolumes[0]
    view_set(v, "baseGamma", 0.5)                             # _sa_set_field
    view_set(v, "baseSformCode", 3.0)                         # header shared with src
    view_set(v, "newBase", _vol_base("b"))                    # _sa_assign appends
    assert len(bases) == 1 and elem.gamma == 1.0 and len(v.s.baseVolumes) == 2
    assert src.hdr.sform_code == 1.0 and v.s.baseVolumes[0].hdr.sform_code == 3.0
    assert v.s.baseVolumes[0].gamma == 0.5 and v.s.baseVolumes[0].data is src.data


# ---------------------------------------------------------------------------- example session
def _no_save(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("save_session called on the read-only example session")
    monkeypatch.setattr(viewset_session, "save_session", boom)


@pytest.mark.session
def test_session_header_matches_stored(session_dir):
    open_session(session_dir)
    for g in as_list(mlr.groups)[2:]:
        sp = g.scanParams[0]
        path = os.path.join(session_dir, g.name, "TSeries", sp.fileName)
        h = mlr_image_read_nifti_header(path)
        ref = sp.niftiHdr
        assert list(h.keys()) == list(ref.keys())
        for k in ref.keys():
            if k in ("hdr_name", "img_name"):
                continue
            a, b = h[k], ref[k]
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=0,
                                           atol=1e-12, err_msg=k)
            else:
                assert a == b, k


@pytest.mark.session
def test_session_bases_and_groups(session_dir, monkeypatch, stub_analysis_setters):
    _no_save(monkeypatch)
    open_session(session_dir)
    v = new_view()
    lv, _ = load_last_view(session_dir)
    lview = View.from_matlab(lv)
    for b in as_list(lview.s.baseVolumes):
        view_set(v, "newBase", b)
    names = [b.name for b in as_list(lview.s.baseVolumes)]
    assert view_get(v, "baseNames") == names
    assert view_get(v, "curBase") == len(names)
    for i, b in enumerate(as_list(lview.s.baseVolumes), start=1):
        view_set(v, "curBase", i)
        assert view_get(v, "curBase") == i
        so = view_get(v, "sliceOrientation")
        assert so in (1, 2, 3)
    # group switching through every group
    for g in range(1, view_get(v, "nGroups") + 1):
        view_set(v, "curGroup", g)
        n = view_get(v, "nScans")
        assert view_get(v, "curGroup") == g
        assert view_get(v, "curScan") == (1 if n else 0)
    assert len(v.s.loadedAnalyses) == view_get(v, "nGroups")


@pytest.mark.session
def test_session_copy_scan_and_group_ops(session_dir, tmp_path, stub_analysis_setters):
    shutil.copy(os.path.join(session_dir, "mrSession.mat"), tmp_path / "mrSession.mat")
    shutil.copytree(os.path.join(session_dir, "Averages"), tmp_path / "Averages")
    open_session(tmp_path)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    ref = view_get(v, "scanParams", 1)
    view_set(v, "newScan", MatStruct(fileName=ref.fileName, description="dup",
                                     junkFrames=ref.junkFrames, nFrames=ref.nFrames))
    assert view_get(v, "nScans") == 2
    sp = view_get(v, "scanParams", 2)
    for f in ("voxelSize", "dataSize", "totalFrames", "framePeriod", "nFrames", "junkFrames"):
        np.testing.assert_allclose(np.asarray(sp[f], float), np.asarray(ref[f], float), err_msg=f)
    assert sp.originalGroupName[0, 0] == "Averages"
    for k in ("dim", "qform44", "sform44", "sform_code", "qform_code", "quatern_b", "quatern_c",
              "quatern_d", "qoffset_x", "xyzt_units", "datatype"):
        np.testing.assert_allclose(np.asarray(sp.niftiHdr[k], float),
                                   np.asarray(ref.niftiHdr[k], float), rtol=0, atol=1e-12, err_msg=k)
    ap = mlr.groups[2].auxParams
    assert len(ap) == 2 and ap[1].auxParams is None
    # persisted to the tmp copy only
    open_session(tmp_path)
    assert len(mlr.groups[2].scanParams) == 2
    v = new_view()
    view_set(v, "curGroup", 3)
    view_set(v, "deleteScan", 2)
    open_session(tmp_path)
    assert len(mlr.groups[2].scanParams) == 1
    # groups
    v = new_view()
    view_set(v, "newGroup", "Test")
    assert view_get(v, "groupNames")[-1] == "Test"
    view_set(v, "renameGroup", "Test2", "Test")
    assert os.path.isdir(tmp_path / "Test2" / "TSeries")
    view_set(v, "deleteGroup", "Test2")
    open_session(tmp_path)
    assert [g.name for g in as_list(mlr.groups)] == ["Raw", "MotionComp", "Averages", "Retinotopy"]
