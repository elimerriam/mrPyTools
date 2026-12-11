"""Tests for core/lastview.py (mrOpenWindow restore, mlrLoadLastView, mrSaveView)."""

import os

import numpy as np
import pytest

import _example_data
from mrpytools.core.lastview import (load_first_anatomy, mlr_load_last_view, mr_open_window,
                                     mr_save_view, restore_last_view)
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set, to_cell
from mrpytools.io import nifti
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, savemat


# ---------------------------------------------------------------------------- synthetic session
def _write_anat(path, shape=(6, 8, 10)):
    q = np.diag([1.0, 1.0, 1.0, 1.0])
    h = MatStruct(pixdim=np.ones((8, 1)), xyzt_units=10.0, qform44=q, qform_code=1.0,
                  sform44=q.copy(), sform_code=1.0)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape, order="F")
    nifti.write_nifti(str(path), data, h, "float32")


def _make_session(root, groups=("Raw", "MotionComp", "Averages")):
    """A minimal session directory with mrSession.mat, empty groups and two anatomies."""
    root = str(root)
    os.makedirs(os.path.join(root, "Anatomy"), exist_ok=True)
    for g in groups:
        os.makedirs(os.path.join(root, g, "TSeries"), exist_ok=True)
    session = MatStruct(mrLoadRetVersion=4.7, subject="s", description="d", operator="o",
                        magnet="m", coil="c", protocol="p")
    grp = MatStructArray([MatStruct(name=g, scanParams=None, auxParams=None) for g in groups],
                         ["name", "scanParams", "auxParams"], (1, len(groups)))
    savemat(os.path.join(root, "mrSession.mat"), {"session": session, "groups": grp})
    _write_anat(os.path.join(root, "Anatomy", "b_anat.img"))
    _write_anat(os.path.join(root, "Anatomy", "a_anat.img"), shape=(4, 4, 4))
    return root


def _roi(name, color="blue"):
    return MatStruct(name=name, voxelSize=np.array([[1.0, 1.0, 1.0]]), xform=np.eye(4),
                     coords=np.array([[1.0], [2.0], [3.0], [1.0]]), color=color)


@pytest.fixture
def session(tmp_path):
    root = _make_session(tmp_path / "s")
    open_session(root)
    yield root
    mlr.reset()


@pytest.fixture
def hooks(monkeypatch):
    log = {"gui": [], "refresh": [], "warn": [], "disp": []}
    monkeypatch.setattr(mlr, "gui_set", lambda v, p, val=None, *a: log["gui"].append((p, val)))
    monkeypatch.setattr(mlr, "refresh_display", lambda n: log["refresh"].append(n))
    monkeypatch.setattr(mlr, "warn", log["warn"].append)
    monkeypatch.setattr(mlr, "disp", log["disp"].append)
    return log


def test_open_without_last_view_loads_first_anatomy(session, hooks):
    v = mr_open_window()
    # first Anatomy/*.img in alphabetical order, coronal, middle slice; last group
    assert view_get(v, "baseNames") == ["a_anat"]
    assert view_get(v, "sliceOrientation") == 2
    assert view_get(v, "curSlice") == 2
    assert view_get(v, "curGroup") == 3
    assert view_get(v, "showROIs") == "all perimeter" and view_get(v, "labelROIs") == 1
    assert hooks["refresh"] == [1]
    assert ("nSlices", 0) in hooks["gui"]


def test_open_with_last_view_none_and_empty_anatomy(tmp_path, hooks):
    root = _make_session(tmp_path / "s")
    for f in os.listdir(os.path.join(root, "Anatomy")):
        os.remove(os.path.join(root, "Anatomy", f))
    open_session(root)
    v = mr_open_window(last_view=None)
    assert view_get(v, "numberofBaseVolumes") == 0 and hooks["refresh"] == []
    mlr.reset()


def test_save_and_restore_round_trip(session, hooks, tmp_path):
    from mrpytools.io.anat import load_anat
    v = mr_open_window()
    load_anat(v, "b_anat.img")
    view_set(v, "curBase", 1)
    view_set(v, "curGroup", 2)
    view_set(v, "newROI", _roi("r1"))
    view_set(v, "newROI", _roi("r2", color="red"))
    view_set(v, "currentROI", 1)
    view_set(v, "showROIs", "selected perimeter")
    view_set(v, "labelROIs", 0)
    view_set(v, "roiGroup", ["r2"])
    view_set(v, "groupScanNum", 1.0, 3)
    path = mr_save_view(v)
    assert path == os.path.join(session, "mrLastView.mat")
    saved, settings = session_io.load_last_view(session)
    assert settings.version == 2.0 and settings.panels is None
    assert saved.figure is None

    # reopen the session from scratch and restore
    mlr.reset()
    open_session(session)
    w = mr_open_window()
    assert view_get(w, "baseNames") == ["a_anat", "b_anat"]
    assert view_get(w, "curBase") == 1 and view_get(w, "curGroup") == 2
    assert view_get(w, "roiNames") == ["r1", "r2"] and view_get(w, "curROI") == 1
    assert view_get(w, "showROIs") == "selected perimeter"
    assert view_get(w, "labelROIs") == 0
    assert w.s.roiGroup == ["r2"]
    assert np.asarray(w.s.groupScanNum).ravel()[2] == 1
    for a, b in zip(as_list(v.s.baseVolumes), as_list(w.s.baseVolumes)):
        np.testing.assert_array_equal(a.data, b.data)
        assert a.name == b.name and np.array_equal(a.curCoords, b.curCoords)


def test_restore_details(session, hooks):
    from mrpytools.io.anat import load_anat
    v = new_view()
    load_anat(v, "b_anat.img")
    lv = v.to_matlab()
    b = lv.baseVolumes[0].copy(deep=False)
    b.sliceOrientation = 0.0            # must become 1
    lv.baseVolumes = MatStructArray([b], b.fieldnames, (1, 1))
    lv.someOldField = 5.0               # reported as unknown
    lv.rmfield("labelROIs")             # isview default 0 -> labelROIs set to 0
    settings = MatStruct(panels=to_cell([to_cell(["Overlay", None, None, False]),
                                         to_cell(["ROI", None, None, True])]), version=2.0)
    w = new_view()
    restore_last_view(w, lv, settings)
    assert view_get(w, "sliceOrientation") == 1
    assert any("Unknown view field(s): someOldField" in m for m in hooks["disp"])
    assert view_get(w, "labelROIs") == 0
    assert ("hidePanel", "Overlay") in hooks["gui"] and ("hidePanel", "ROI") not in hooks["gui"]


def test_load_last_view_missing(session, hooks):
    assert mlr_load_last_view("nothere") == (None, None)
    assert "Could not find" in hooks["warn"][-1]


# ---------------------------------------------------------------------------- example session
def _diff(x, y, path, out):
    """Recursive comparison of stored MATLAB values; appends paths that differ."""
    if isinstance(x, MatStructArray) or isinstance(y, MatStructArray):
        xs = list(x) if isinstance(x, MatStructArray) else [x]
        ys = list(y) if isinstance(y, MatStructArray) else [y]
        if len(xs) != len(ys):
            out.append(path)
            return
        for i, (p, q) in enumerate(zip(xs, ys)):
            _diff(p, q, f"{path}({i + 1})", out)
        return
    if isinstance(x, MatStruct) and isinstance(y, MatStruct):
        if list(x.keys()) != list(y.keys()):
            out.append(path + " [fields]")
        for k in x.keys():
            if k in y:
                _diff(x[k], y[k], f"{path}.{k}", out)
        return
    if isinstance(x, np.ndarray) and x.dtype == object:
        if not (isinstance(y, np.ndarray) and y.dtype == object and x.shape == y.shape):
            out.append(path)
            return
        for i, (p, q) in enumerate(zip(x.ravel(order="F"), y.ravel(order="F"))):
            _diff(p, q, f"{path}{{{i + 1}}}", out)
        return
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)) or x.shape != y.shape \
                or x.dtype != y.dtype or not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
            out.append(path)
        return
    if type(x) is not type(y) or x != y:
        out.append(path)


@pytest.fixture
def example(session_dir, hooks):
    open_session(session_dir)
    yield session_dir
    mlr.reset()


def _example_base_names(session_dir):
    """The five bases of the example session's mrLastView.mat, in its order, named as the files
    they were made from -- found by the part of the name that is not the subject's ID or a date
    (tests/_example_data.py) --: the left and right white-matter surfaces, their Rad45 flat
    patches, the Averages scan's tseries."""
    anat = os.path.join(session_dir, "Anatomy")
    names = [os.path.splitext(_example_data.find_name(anat, pattern))[0] for pattern in (
        "*_left_WM.hdr", "*_right_WM.hdr", "*_left_WM_Flat_77_44_114_Rad45.hdr",
        "*_right_WM_Flat_114_53_118_Rad45.hdr")]
    tseries = _example_data.find_name(os.path.join(session_dir, "Averages", "TSeries"),
                                      "tseries-*.img")
    return names + [os.path.splitext(tseries)[0]]


@pytest.mark.session
def test_example_restore(example):
    v = mr_open_window()
    assert view_get(v, "baseNames") == _example_base_names(example)
    assert view_get(v, "curBase") == 3
    assert view_get(v, "groupName") == "Averages" and view_get(v, "curScan") == 1
    assert view_get(v, "analysisNames") == ["corAnal"] and view_get(v, "curAnalysis") == 1
    assert view_get(v, "overlayNames") == ["co", "amp", "ph"] and view_get(v, "curOverlay") == 3
    assert view_get(v, "roiNames") == ["lV1"] and view_get(v, "curROI") == 1
    assert view_get(v, "showROIs") == "all perimeter" and view_get(v, "labelROIs") == 0
    assert v.s.roiGroup == ["lV1"]
    np.testing.assert_array_equal(v.s.groupScanNum, [[1, 1, 1, 1]])
    la = v.s.loadedAnalyses
    assert [None if x is None else [a.name for a in x] for x in la] == [[], None, [], ["corAnal"]]
    assert la[3][0].groupName == "Retinotopy"


@pytest.mark.session
def test_example_restore_then_save_reproduces_file(example, tmp_path):
    """Restoring mrLastView.mat and saving it again gives MATLAB's file back, except for what
    only a GUI produces: graphics handles (base.h), the figure number and the curslice
    coordinates written by refreshMLRDisplay."""
    v = mr_open_window()
    mr_save_view(v, home_dir=str(tmp_path))
    orig, orig_vs = session_io.load_last_view(example)
    new, new_vs = session_io.load_last_view(str(tmp_path))
    out = []
    _diff(orig, new, "view", out)
    expected = {f"view.baseVolumes({i}).h" for i in range(1, 6)} | {
        "view.figure", "view.curslice.baseCoords", "view.curslice.overlayCoords"}
    assert set(out) <= expected, sorted(set(out) - expected)
    _diff(orig_vs, new_vs, "viewSettings", out)
    assert set(out) <= expected

    # and the re-saved file restores to the same state
    w = mr_open_window(last_view=os.path.join(str(tmp_path), "mrLastView.mat"))
    for p in ("baseNames", "curBase", "curGroup", "curScan", "analysisNames", "curOverlay",
              "roiNames", "showROIs", "labelROIs"):
        assert view_get(w, p) == view_get(v, p), p


# ---------------------------------------------------------------------------- review regressions
def test_panel_flag_empty_not_hidden(session, hooks):
    w = new_view()
    lv = new_view().to_matlab()
    settings = MatStruct(panels=to_cell([to_cell(["A", None, None, None]),
                                         to_cell(["B", None, None, np.array([[1.0, 0.0]])]),
                                         to_cell(["C", None, None, np.array([[0.0, 0.0]])])]))
    restore_last_view(w, lv, settings)
    hidden = [val for p, val in hooks["gui"] if p == "hidePanel"]
    assert hidden == ["C"]          # if ~[] / if ~[1 0] do nothing; ~[0 0] hides


def test_missing_slice_orientation_struct_array_semantics(session, hooks, monkeypatch):
    from mrpytools.io.anat import load_anat
    v = new_view()
    load_anat(v, "a_anat.img")
    load_anat(v, "b_anat.img")
    lv = v.to_matlab()
    bases = [b.copy(deep=False) for b in as_list(lv.baseVolumes)]
    for b in bases:
        b.rmfield("sliceOrientation")
    lv.baseVolumes = MatStructArray(bases, bases[0].fieldnames, (1, 2))
    passed = []
    import mrpytools.core.lastview as lvmod
    real = lvmod.view_set

    def spy(view, p, val=None, *a):
        if p == "newBase":
            passed.append(val.get("sliceOrientation", "missing"))
        return real(view, p, val, *a)
    monkeypatch.setattr(lvmod, "view_set", spy)
    restore_last_view(new_view(), lv)
    # MATLAB adds the field to the whole struct array: element 1 gets 1, the others []
    assert passed == [1.0, None]
