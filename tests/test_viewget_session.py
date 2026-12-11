"""Tests for mrpytools.core.viewget_session (session/group/scan viewGet params)."""

import os

import numpy as np
import pytest

from mrpytools.core import xforms
from mrpytools.core.mlr import mlr, open_session, close_session
from mrpytools.core.registry import GETTERS
from mrpytools.core.view import new_view, view_get
from mrpytools.io.matfile import MatStruct, MatStructArray


# ----------------------------------------------------------------------------------------------
# synthetic session
# ----------------------------------------------------------------------------------------------
def _hdr(code=1.0, sform=None, qform=None):
    sform = np.diag([2.0, 2.0, 3.0, 1.0]) if sform is None else sform
    qform = np.diag([2.0, 2.0, 3.0, 1.0]) if qform is None else qform
    return MatStruct(sform_code=code, sform44=sform, qform_code=1.0, qform44=qform)


def _cell(*x):
    c = np.empty((1, len(x)), dtype=object)
    for i, y in enumerate(x):
        c[0, i] = y
    return c


def _sp(fname, desc, ofn=None, ogn=None, tjf=None, hdr=None, dims=(64.0, 64.0, 5.0)):
    return MatStruct(dataSize=np.array([dims]), description=desc, fileName=fname,
                     fileType="Nifti", framePeriod=1.5, junkFrames=2.0, nFrames=100.0,
                     niftiHdr=hdr or _hdr(), originalFileName=ofn, originalGroupName=ogn,
                     totalFrames=102.0, totalJunkedFrames=tjf, vol2mag=None, vol2tal=None,
                     voxelSize=np.array([[2.0, 2.0, 3.0]]))


def _group(name, sps, aux=None):
    spa = MatStructArray(sps, sps[0].fieldnames, (1, len(sps)))
    g = MatStruct(auxParams=None, name=name, scanParams=spa)
    if aux is not None:
        g.auxParams = MatStructArray(aux, aux[0].fieldnames, (1, len(aux)))
    return g


@pytest.fixture
def syn(tmp_path):
    close_session()
    raw = _group("Raw", [_sp("r1.nii", "CCW wedges", _cell("r1.nii"), _cell("Raw")),
                         _sp("r2.nii", "CW wedges", _cell("r2.nii"), _cell("Raw"))],
                 aux=[MatStruct(stimFileName="stim1.mat"), MatStruct(stimFileName="stim2.mat")])
    avg = _group("Averages", [_sp("tseries-avg.nii", "Average of 1 2",
                                  _cell("r1.nii", "r2.nii"), _cell("Raw", "Raw"), tjf=None,
                                  hdr=_hdr(code=0.0))],
                 aux=[MatStruct(other=1.0)])
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(mrLoadRetVersion=4.7, description="desc", subject="subj",
                            operator="op", magnet="mag", coil="coil", protocol="prot")
    mlr.groups = MatStructArray([raw, avg], raw.fieldnames, (1, 2))
    v = new_view()
    yield v
    close_session()


def test_session_info(syn):
    v = syn
    assert view_get(v, "subject") == "subj"
    assert view_get(None, "sessionDescription") == "desc"
    assert [view_get(v, p) for p in ("operator", "magnet", "coil", "protocol")] == \
        ["op", "mag", "coil", "prot"]


def test_dirs_not_created(syn, tmp_path):
    v = syn
    assert view_get(v, "anatomydir") == os.path.join(str(tmp_path), "Anatomy")
    assert view_get(v, "datadir") == os.path.join(str(tmp_path), "Raw")
    assert view_get(v, "datadir", 2) == os.path.join(str(tmp_path), "Averages")
    assert view_get(v, "datadir", None) == os.path.join(str(tmp_path), "Raw")
    assert view_get(v, "tseriesdir", 2) == os.path.join(str(tmp_path), "Averages", "TSeries")
    assert view_get(v, "roidir") == os.path.join(str(tmp_path), "ROIs")
    assert view_get(v, "etcdir") is None
    assert os.listdir(tmp_path) == []          # nothing created
    os.mkdir(tmp_path / "Etc")
    assert view_get(v, "etcdir") == os.path.join(str(tmp_path), "Etc")


def test_analysisdir(syn, tmp_path, monkeypatch):
    v = syn
    if "currentanalysis" not in GETTERS:   # viewget_analysis not ported yet: stand-in
        monkeypatch.setitem(GETTERS, "currentanalysis",
                            lambda vv, p, a: None if vv.s.curAnalysis is None else int(vv.s.curAnalysis))
    with pytest.warns(UserWarning):
        assert view_get(v, "analysisdir") is None
    v.s.analyses = [MatStruct(type="corAnal", name="corAnal")]
    v.s.curAnalysis = 1.0
    assert view_get(v, "analysisdir", 2) == os.path.join(str(tmp_path), "Averages", "corAnal")
    assert view_get(v, "overlaydir", None, 1) == os.path.join(str(tmp_path), "Raw", "corAnal")


def test_groups(syn):
    v = syn
    assert view_get(v, "groupname") == "Raw"
    assert view_get(v, "groupname", 2) == "Averages"
    assert view_get(v, "groupname", "Averages") == "Averages"
    assert view_get(v, "groupname", "nope") == "Raw"       # MATLAB quirk: falls back
    g = view_get(v, "group", 2)
    assert g.name == "Averages"
    g.name = "changed"                                     # value semantics
    assert mlr.groups[1].name == "Averages"
    with pytest.raises(IndexError):
        view_get(v, "group", 3)
    assert view_get(v, "groupscannum") == 1
    v.s.groupScanNum = np.array([[2.0, 1.0]])
    assert view_get(v, "groupscannum", 1) == 2
    assert view_get(v, "groupscannum", 5) == 1
    assert view_get(v, "loadedanalyses", 2) is None
    v.s.loadedAnalyses = [["a"], None]
    assert view_get(v, "loadedanalyses") == ["a"]


def test_scan_fields(syn):
    v = syn
    sp = view_get(v, "scanParams", 2, 1)
    assert sp.fileName == "r2.nii"
    sp.fileName = "x"
    assert mlr.groups[0].scanParams[1].fileName == "r2.nii"
    assert view_get(v, "scanParams", 3, 1) is None
    assert view_get(v, "scanParams", 0) is None
    assert view_get(v, "nFrames", 1) == 100.0
    assert view_get(v, "totalFrames", 1, "Raw") == 102.0
    assert view_get(v, "junkFrames", 1) == 2.0
    assert view_get(v, "framePeriod", 1, 2) == 1.5
    assert view_get(v, "description", 2) == "CW wedges"
    np.testing.assert_array_equal(view_get(v, "scanDims", 1), [[64, 64, 5]])
    np.testing.assert_array_equal(view_get(v, "scanVoxelSize", 1), [[2, 2, 3]])
    assert view_get(v, "sformCode", 1, 2) == 0.0
    assert view_get(v, "scanQformCode", 1) == 1.0
    assert view_get(v, "scanVol2mag", 1) is None
    assert view_get(v, "tseriesFile", 1, 2) == "tseries-avg.nii"
    assert view_get(v, "tseriesFile", 5, 2) is None
    assert view_get(v, "tseriesPath", 1, 2).endswith(os.path.join("Averages", "TSeries", "tseries-avg.nii"))
    assert view_get(v, "auxParams", 1).stimFileName == "stim1.mat"


def test_original_and_junk(syn):
    v = syn
    assert view_get(v, "originalFileName", 1, 1) is None     # same as fileName
    assert list(view_get(v, "originalFileName", 1, 2).ravel()) == ["r1.nii", "r2.nii"]
    assert view_get(v, "originalGroupName", 1, 1) is None
    assert list(view_get(v, "originalGroupName", 1, 2).ravel()) == ["Raw", "Raw"]
    s, g = view_get(v, "originalScanNum", 1, 2)
    np.testing.assert_array_equal(s, [[1, 2]])
    np.testing.assert_array_equal(g, [[1, 1]])
    assert view_get(v, "originalScanNum", 1, 1) == (None, None)
    np.testing.assert_array_equal(view_get(v, "totalJunkedFrames", 1, 2), [[0.0, 0.0]])
    np.testing.assert_array_equal(view_get(v, "totalJunkedFrames", 1, 1), [[0.0]])


def test_scannum(syn):
    v = syn
    assert view_get(v, "scanNum", "/some/dir/r2.img") == (2, 1)
    assert view_get(v, "scanNum", "r2", 2) == (None, None)
    assert view_get(v, "scanNum", "r2", "nope") == (None, None)
    # duplicate file names in one group -> warning + first only
    mlr.groups[0].scanParams[1].fileName = "r1.nii"
    with pytest.warns(UserWarning, match="same filename"):
        assert view_get(v, "scanNum", "r1.nii") == (1, 1)


def test_scannumfromdescription(syn):
    v = syn
    np.testing.assert_array_equal(view_get(v, "scanNumFromDescription", "cw"), [[1, 2]])
    assert view_get(v, "scanNumFromDescription", "CW", 1, "anywhereCaseSensitive") is not None
    assert view_get(v, "scanNumFromDescription", "cw", 1, "anywhereCaseSensitive") is None
    assert view_get(v, "scanNumFromDescription", "CW wedges", 1, "exact") == 2
    assert view_get(v, "scanNumFromDescription", "cw WEDGES", 1, "exactCaseInsensitive") == 2
    assert view_get(v, "scanNumFromDescription", "^CW ", 1, "regexp") == 2
    assert view_get(v, "scanNumFromDescription", "", 1) is None   # strfind('' ) -> []
    assert view_get(v, "scanNumFromDescription", "x", 1, "bogus") is None


def test_auxparam(syn):
    v = syn
    assert view_get(v, "auxParam", "stimFileName", 2, 1) == "stim2.mat"
    # missing in the average -> collected from the originals (cell -> list)
    assert view_get(v, "auxParam", "stimFileName", 1, 2) == ["stim1.mat", "stim2.mat"]
    assert view_get(v, "auxParam", "stimFileName", 1, 2, lambda vv, x: x.upper()) == \
        ["STIM1.MAT", "STIM2.MAT"]
    mlr.groups[0].auxParams[1].stimFileName = None
    assert view_get(v, "auxParam", "stimFileName", 1, 2) == ["stim1.mat", None]
    assert view_get(v, "auxParam", "stimFileName", 1, 2, None, True) == ["stim1.mat"]
    assert view_get(v, "auxParam", "other", 1, 2) == 1.0
    # stored 1x1 cell is unwrapped
    mlr.groups[0].auxParams[0].stimFileName = _cell("s.mat")
    assert view_get(v, "auxParam", "stimFileName", 1, 1) == "s.mat"
    assert view_get(v, "auxParam") is None


def test_xforms(syn):
    v = syn
    sp1 = mlr.groups[0].scanParams[0]
    sp_avg = mlr.groups[1].scanParams[0]
    np.testing.assert_array_equal(view_get(v, "scan2mag", 1, 1), xforms.scan2mag(sp1))
    np.testing.assert_array_equal(view_get(v, "scanXform", 1, 1), xforms.scan_xform(sp1))
    np.testing.assert_array_equal(view_get(v, "scan2mag", 1, 2), xforms.scan2mag(sp_avg))
    assert view_get(v, "scan2tal", 1, 1) is None
    np.testing.assert_array_equal(view_get(v, "scanSform", 1, 2), sp_avg.niftiHdr.qform44)
    np.testing.assert_array_equal(view_get(v, "scanQform", 1), sp1.niftiHdr.qform44)
    np.testing.assert_array_equal(view_get(v, "scan2scan", 1, 1, 2, 1), np.eye(4))
    assert view_get(v, "scan2scan", 1, 1, 3, 1) is None
    # scan2roi
    roi = MatStruct(name="r", voxelSize=np.array([[1.0, 1.0, 1.0]]), xform=np.eye(4),
                    sformCode=1.0, vol2mag=None, vol2tal=None, coords=None)
    v.s.ROIs = MatStructArray([roi], roi.fieldnames, (1, 1))
    v.s.curROI = 1.0
    np.testing.assert_allclose(view_get(v, "scan2roi", 1, 1, 1), xforms.scan2roi(roi, sp1))
    np.testing.assert_allclose(view_get(v, "scan2roi"), xforms.scan2roi(roi, sp1))
    assert view_get(v, "scan2roi", 2, 1, 1) is None


def test_volume_get(syn, monkeypatch):
    v = syn
    np.testing.assert_array_equal(view_get(v, "tseriesSize", 1), [[64, 64, 5, 100]])
    np.testing.assert_array_equal(view_get(v, "dataSize", 1), [[64, 64, 5]])
    np.testing.assert_array_equal(view_get(v, "dims", 1), [[64, 64, 5]])
    np.testing.assert_array_equal(view_get(v, "sliceDims", 1), [[64, 64]])
    assert view_get(v, "nSlices", 1) == 5
    assert view_get(v, "nSlices", 9) is None
    assert view_get(None, "nSlices", 1, 1) is None      # viewGet([] ...) -> otherwise branch
    import mrpytools.core.viewget_session as m
    monkeypatch.setattr(m, "get_pref", lambda name: {"site": "NYU", "verbose": "No"}[name])
    np.testing.assert_array_equal(view_get(v, "sliceOrder", 1), [[1, 3, 5, 2, 4]])
    np.testing.assert_allclose(view_get(v, "sliceTimes", 1),
                               [[0, 3 / 5, 1 / 5, 4 / 5, 2 / 5]])
    mlr.groups[0].scanParams[0].dataSize = np.array([[64.0, 64.0, 4.0]])
    np.testing.assert_array_equal(view_get(v, "sliceOrder", 1), [[2, 4, 1, 3]])
    mlr.groups[0].scanParams[0].dataSize = np.array([[64.0, 64.0, 10.0]])
    monkeypatch.setattr(m, "get_pref", lambda name: {"site": "Nottingham", "verbose": "No"}[name])
    # jump = round(sqrt(10)) = 3
    np.testing.assert_array_equal(view_get(v, "sliceOrder", 1),
                                  [[1, 4, 7, 10, 2, 5, 8, 3, 6, 9]])
    monkeypatch.setattr(m, "get_pref", lambda name: {"site": "Elsewhere", "verbose": "No"}[name])
    with pytest.warns(UserWarning, match="Slice ordering is unknown"):
        np.testing.assert_array_equal(view_get(v, "sliceOrder", 1), [np.arange(1, 11)])
    v.s.viewType = "Surface"
    with pytest.raises(ValueError):
        view_get(v, "nSlices", 1)


def test_panel_and_callback(syn):
    v = syn
    assert view_get(v, "panelHandle") is None
    mlr.panels = [("A", 1), ("B", 2), ("A", 3)]
    assert view_get(v, "panelHandle", "A") == 3
    assert view_get(v, "panelHandle", "C") is None
    f = lambda *a: None
    mlr.callbacks = {"basechange": [f]}
    assert view_get(v, "callback", "baseChange") == [f]
    assert view_get(v, "callback", "other") == []
    assert view_get(v, "callback") == []


@pytest.mark.parametrize("name", ["fidinfo",
                                  "stimfileold", "stimfilenameold",
                                  "eyepos", "eyeposfilename"])
def test_not_ported(syn, name):
    # (mouseDownScanCoords / mouseDownBaseCoords are ported now: tests/test_makeflat.py;
    # transforms and params: tests/test_plots.py; spikeinfo: test_spikeinfo below; dicom,
    # dicomName, tr and 3d: tests/test_dicominfo.py; fidFilename: tests/test_editstimfile.py)
    with pytest.raises(NotImplementedError):
        view_get(syn, name, 1, 1)


def test_spikeinfo(syn):
    """viewGet 'spikeinfo': auxParams(s).spikeinfo (mlrSpikeDetector), None where the field is
    missing or empty, out of range, or computed for another time-series file."""
    v = syn
    assert view_get(v, "spikeinfo", 1, 1) is None            # no such field
    info = MatStruct(filename="r2.nii", n=3.0, slice=np.array([[1.0, 2.0, 2.0]]))
    mlr.groups[0].auxParams = MatStructArray(
        [MatStruct(stimFileName="stim1.mat", spikeinfo=None),
         MatStruct(stimFileName="stim2.mat", spikeinfo=info)], ["stimFileName", "spikeinfo"],
        (1, 2))
    got = view_get(v, "spikeInfo", 2, 1)
    assert got.n == 3.0 and got is not info and got.slice is not info.slice   # (a copy)
    assert view_get(v, "spikeinfo", 1, 1) is None             # empty for scan 1
    assert view_get(v, "spikeinfo", 3, 1) is None and view_get(v, "spikeinfo", 0, 1) is None
    assert view_get(v, "spikeinfo", 1, 2) is None             # (the other group has none)
    assert view_get(v, "spikeinfo", 2, "Raw").n == 3.0
    info2 = info.copy()
    info2.filename = "r1.nii"
    mlr.groups[0].auxParams[1].spikeinfo = info2              # computed for another file
    assert view_get(v, "spikeinfo", 2, 1) is None
    del info2.filename                                         # no file name: not checked
    assert view_get(v, "spikeinfo", 2, 1).n == 3.0


def test_stimfilename_and_stimfile(syn):
    """stimFile/stimFileName are ported now (they were 'not ported' stubs).

    The synthetic session has stimFileName auxParams but no Etc directory, so the names come
    back unprefixed and loading them fails the way MATLAB's mrErrorDlg does."""
    assert view_get(syn, "stimFileName", 1, 1) == ["stim1.mat"]
    assert view_get(syn, "stimFileName", 1, 2) == ["stim1.mat", "stim2.mat"]   # average -> originals
    with pytest.raises(FileNotFoundError):
        view_get(syn, "stimFile", 1, 1)


# ----------------------------------------------------------------------------------------------
# example session (read-only)
# ----------------------------------------------------------------------------------------------
@pytest.fixture
def sess(session_dir):
    before = sorted(os.listdir(session_dir))
    open_session(session_dir)
    v = new_view()
    yield v
    close_session()
    assert sorted(os.listdir(session_dir)) == before    # nothing written / created


@pytest.mark.session
def test_session_basic(sess, session_dir):
    v = sess
    from mrpytools.io import matfile
    stored = matfile.loadmat(os.path.join(session_dir, "mrSession.mat"))["session"]
    assert isinstance(stored.subject, str) and stored.subject      # (the file's own subject code)
    assert view_get(v, "subject") == stored.subject
    assert view_get(v, "datadir", 1) == os.path.join(session_dir, "Raw")   # not created
    assert view_get(v, "tseriesdir", "Raw") is not None
    assert view_get(v, "groupname", 3) == "Averages"
    assert view_get(v, "nFrames", 1, "Averages") == 160.0
    np.testing.assert_array_equal(view_get(v, "tseriesSize", 1, 3), [[168, 204, 54, 160]])
    assert view_get(v, "nSlices", 1, 3) == 54


@pytest.mark.session
def test_session_originals(sess):
    v = sess
    fname = view_get(v, "tseriesFile", 1, 3)
    assert view_get(v, "scanNum", fname) == (1, 3)
    s, g = view_get(v, "originalScanNum", 1, 3)
    np.testing.assert_array_equal(s, [np.arange(1, 17)])
    np.testing.assert_array_equal(g, [np.full(16, 2)])
    assert view_get(v, "originalScanNum", 1, 2) == (1, 1)
    assert view_get(v, "originalFileName", 1, 1) is None
    assert view_get(v, "totalJunkedFrames", 1, 3) == 8.0
    np.testing.assert_array_equal(view_get(v, "totalJunkedFrames", 1, 2), [[0.0]])
    # dicomInfo lives in Raw's auxParams; the average collects one per original (via MotionComp)
    di = view_get(v, "auxParam", "dicomInfo", 1, 3)
    assert isinstance(di, list) and len(di) == 16 and isinstance(di[0], MatStruct)


@pytest.mark.session
def test_session_xforms(sess):
    v = sess
    for g in range(1, len(mlr.groups) + 1):
        sp = mlr.groups[g - 1].scanParams[0]
        np.testing.assert_array_equal(view_get(v, "scan2mag", 1, g), xforms.scan2mag(sp))
        np.testing.assert_array_equal(view_get(v, "scanSform", 1, g), xforms.scan_sform(sp))
    m = view_get(v, "scan2scan", 1, 3, 1, 4)
    np.testing.assert_allclose(
        m, np.linalg.inv(xforms.scan2mag(mlr.groups[3].scanParams[0])) @ xforms.scan2mag(mlr.groups[2].scanParams[0]))
    np.testing.assert_array_equal(view_get(v, "scan2scan", 1, 3, 1, 3), np.eye(4))
