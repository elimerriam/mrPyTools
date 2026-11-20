"""Tests for core/viewset_analysis.py (analysis / overlay / ROI / misc view_set params)."""

import os
import warnings

import numpy as np
import pytest

from mrpytools.analysis.reconcile import isequal, isequaln
from mrpytools.core import viewset_analysis as vsa
from mrpytools.core.mlr import mlr, close_session, open_session
from mrpytools.core.mlrutil import jet, hot, gray, hsv
from mrpytools.core.prefs import get_pref, set_pref
from mrpytools.core.validate import isanalysis, isroi
from mrpytools.core.view import new_view, view_get, view_set, view_set_tf
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io.matfile import MatStruct, MatStructArray

DIMS = (4, 5, 2)


def _cell(*items):
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


def _scans(names):
    return MatStructArray([MatStruct(fileName=n, dataSize=np.array([list(map(float, DIMS))]))
                           for n in names])


@pytest.fixture
def env(tmp_path):
    close_session()
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(description="synthetic")
    mlr.groups = MatStructArray([
        MatStruct(name="G1", scanParams=_scans(["ts-a.nii", "ts-b.nii", "ts-c.nii"]), auxParams=None),
        MatStruct(name="G2", scanParams=_scans(["ts-x.nii"]), auxParams=None)])
    warned, gui = [], []
    mlr.warn = warned.append
    mlr.gui_set = lambda view, p, val=None, *a: gui.append((p, val))
    old_prec = get_pref("defaultPrecision")
    v = new_view()
    yield v, warned, gui
    set_pref("defaultPrecision", old_prec)
    mlr.warn = lambda msg: warnings.warn(msg)
    mlr.gui_set = lambda view, param, value=None, *a: None
    mlr.ask = lambda question, choices=None, default=None: default
    close_session()


def _rand(seed, shape=DIMS):
    return np.random.default_rng(seed).standard_normal(shape)


def _overlay(name, data, params=None, group="G1", **kw):
    o = MatStruct(groupName=group, name=name,
                  params=params if params is not None else MatStruct(scanList=np.array([[1.0, 2.0, 3.0]])),
                  range=np.array([[0.0, 1.0]]), data=data)
    for k, x in kw.items():
        o[k] = x
    return o


def _analysis(name="ana", overlays=None, group="G1", **kw):
    a = MatStruct(name=name, groupName=group, type="test", overlays=overlays,
                  params=MatStruct(scanList=np.array([[1.0, 2.0, 3.0]])))
    for k, x in kw.items():
        a[k] = x
    return a


def _install(v, n_overlays=2, **kw):
    ovs = MatStructArray([_overlay("ov%d" % i, _cell(_rand(i), None, _rand(10 + i)))
                          for i in range(1, n_overlays + 1)])
    view_set(v, "newAnalysis", _analysis(overlays=ovs, **kw))
    return ovs


# ------------------------------------------------------------------------------- newAnalysis
def test_new_analysis_basic(env):
    v, warned, gui = env
    ovs = _install(v, curOverlay=1.0)
    assert view_get(v, "numberofAnalyses") == 1
    assert view_get(v, "curAnalysis") == 1
    assert view_get(v, "overlayNames") == ["ov1", "ov2"]
    assert view_get(v, "curOverlay") == 1           # val.curOverlay
    an = v.s.analyses[0]
    # default reconcile: tseriesFile added to params (first time)
    assert list(an.params.tseriesFile.ravel()) == ["ts-a.nii", "ts-b.nii", "ts-c.nii"]
    assert list(an.overlays[0].params.tseriesFile.ravel()) == ["ts-a.nii", "ts-b.nii", "ts-c.nii"]
    assert np.array_equal(an.overlays[0].data[0, 0], ovs[0].data[0, 0])
    assert an.overlays[0].data[0, 1] is None
    assert an.overlays[0].data.dtype == object and an.overlays[0].data.shape == (1, 3)
    assert isanalysis(an)[0]
    assert ("analysisPopup", ["ana"]) in gui
    assert not warned
    assert "tseriesFile" not in ovs[0].params        # input untouched


def test_new_analysis_curoverlay_default_is_last_installed(env):
    v, _, _ = env
    _install(v, n_overlays=3)
    assert view_get(v, "curOverlay") == 3


def test_new_analysis_replace_same_name(env):
    v, _, _ = env
    _install(v)
    view_set(v, "newAnalysis", _analysis(name="other"))
    assert view_get(v, "analysisNames") == ["ana", "other"]
    assert view_get(v, "curAnalysis") == 2
    view_set(v, "newAnalysis", _analysis(name="ana", type="replaced"))
    assert view_get(v, "analysisNames") == ["ana", "other"]
    assert view_get(v, "curAnalysis") == 1
    assert view_get(v, "analysisType", 1) == "replaced"
    assert view_get(v, "numberofOverlays", 1) == 0


def test_new_analysis_wrong_group_warns_but_installs(env):
    v, warned, _ = env
    view_set(v, "newAnalysis", _analysis(group="G2", overlays=None))
    assert any("incompatible with group: G1" in w for w in warned)
    assert view_get(v, "numberofAnalyses") == 1


def test_new_analysis_invalid_warns(env):
    v, warned, _ = env
    with pytest.raises(AttributeError):          # MATLAB errors on analysis.groupName
        view_set(v, "newAnalysis", MatStruct(name="x"))
    assert "(viewSet:newAnalysis) Invalid analysis" in warned


def test_new_analysis_with_d(env):
    v, _, _ = env
    view_set(v, "newAnalysis", _analysis(d=_cell("d1", "d2", "d3")))
    assert list(v.s.analyses[0].d.ravel()) == ["d1", "d2", "d3"]


# ------------------------------------------------------------------------------- newOverlay
def test_new_overlay_wrong_nscans_returns(env):
    v, warned, _ = env
    _install(v)
    view_set(v, "newOverlay", MatStructArray([_overlay("bad", _cell(_rand(1))),
                                              _overlay("good", _cell(None, None, None))]))
    assert any("Incorrect number of scans in overlaybad" in w for w in warned)
    # MATLAB quirk: return leaves viewSet, the second overlay is not installed
    assert view_get(v, "overlayNames") == ["ov1", "ov2"]


def test_new_overlay_no_data(env):
    v, warned, _ = env
    _install(v)
    view_set(v, "newOverlay", _overlay("nodata", None))
    assert any("No data in overlaynodata" in w for w in warned)


def test_new_overlay_wrong_dims_and_invalid(env):
    v, warned, _ = env
    _install(v)
    view_set(v, "newOverlay", MatStructArray([
        _overlay("baddims", _cell(np.zeros((3, 3, 3)), None, None)),
        _overlay("othergroup", _cell(None, None, None), group="G2"),
        _overlay("ok", _cell(None, None, None))]))
    # (in a struct array missing fields exist as [], so an invalid overlay must be a lone struct)
    view_set(v, "newOverlay", MatStruct(name="noparams", groupName="G1"))
    assert any("Incorrect data array sizeoverlay in overlaybaddims" in w for w in warned)
    assert any("Cannot install overlay noparams" in w for w in warned)
    assert any("Cannot install overlay othergroup" in w for w in warned)
    assert view_get(v, "overlayNames") == ["ov1", "ov2", "ok"]
    assert view_get(v, "curOverlay") == 3


def test_new_overlay_single_slice_2d(env):
    v, warned, _ = env
    mlr.groups[0].scanParams = MatStructArray(
        [MatStruct(fileName=n, dataSize=np.array([[4.0, 5.0, 1.0]])) for n in ["ts-a.nii", "ts-b.nii", "ts-c.nii"]])
    view_set(v, "newAnalysis", _analysis(overlays=_overlay("flat", _cell(np.ones((4, 5)), None, None))))
    assert view_get(v, "overlayNames") == ["flat"]
    assert not warned


def test_new_overlay_merge_same_name(env):
    v, _, _ = env
    _install(v)
    a0 = v.s.analyses[0].overlays[0].data[0, 0]
    # same name, identical params (after reconcile): empty scans filled from the old overlay
    new = _overlay("ov1", _cell(None, _rand(99), None))
    view_set(v, "newOverlay", new)
    d = v.s.analyses[0].overlays[0].data
    assert view_get(v, "numberofOverlays") == 2
    assert np.array_equal(d[0, 0], a0) and np.array_equal(d[0, 1], _rand(99))
    assert np.array_equal(d[0, 2], _rand(11))
    assert view_get(v, "curOverlay") == 1
    # different params: replaced entirely
    view_set(v, "newOverlay", _overlay("ov1", _cell(None, None, _rand(5)),
                                       params=MatStruct(scanList=np.array([[3.0]]))))
    d = v.s.analyses[0].overlays[0].data
    assert d[0, 0] is None and d[0, 1] is None


def test_new_overlay_single_precision(env):
    v, _, _ = env
    set_pref("defaultPrecision", "single")
    _install(v)
    d = v.s.analyses[0].overlays[0].data
    assert d[0, 0].dtype == np.float32 and d[0, 1] is None


def test_new_overlay_no_analysis(env):
    v, _, _ = env
    with pytest.raises(MatlabError):
        view_set(v, "newOverlay", _overlay("x", _cell(None, None, None)))


# ------------------------------------------------------------------------------- overlays
def test_cur_overlay(env):
    v, _, gui = env
    _install(v, n_overlays=3)
    view_set(v, "curOverlay", 2)
    assert v.s.analyses[0].curOverlay == 2.0
    view_set(v, "curOverlay", "ov3")
    assert view_get(v, "curOverlay") == 3
    view_set(v, "curOverlay", np.array([[1.0, 2.0]]))
    assert np.array_equal(view_get(v, "curOverlay"), np.array([[1.0, 2.0]]))
    view_set(v, "curOverlay", 7)
    assert view_get(v, "curOverlay") is None
    assert ("overlay", 1) in gui


def test_delete_overlay(env):
    v, _, _ = env
    _install(v, n_overlays=3)
    assert view_get(v, "curOverlay") == 3
    view_set(v, "deleteOverlay", [1, 3])
    assert view_get(v, "overlayNames") == ["ov2"]
    assert view_get(v, "curOverlay") == 1
    view_set(v, "deleteOverlay", 1)
    assert view_get(v, "numberofOverlays") == 0
    assert view_get(v, "overlayNames") is None


def test_overlay_field_setters(env):
    v, _, _ = env
    _install(v)
    held = view_get(v, "overlay", 2)
    view_set(v, "overlayName", "renamed")
    view_set(v, "overlayType", "t", 1)
    view_set(v, "overlayMin", -0.5)
    view_set(v, "overlayMax", 3.0)
    view_set(v, "overlayRange", np.array([[-1.0, 4.0]]))
    view_set(v, "overlayColorRange", np.array([[0.0, 2.0]]), [1, 2])
    view_set(v, "alpha", 0.25)
    view_set(v, "alphaOverlay", 1)
    view_set(v, "alphaOverlayExponent", 3.0)
    view_set(v, "overlayCmap", "hot")
    o1, o2 = v.s.analyses[0].overlays[0], v.s.analyses[0].overlays[1]
    assert o2.name == "renamed" and o1.type == "t"
    assert np.array_equal(o2.clip, np.array([[-0.5, 3.0]]))
    assert np.array_equal(o2.range, np.array([[-1.0, 4.0]]))
    assert np.array_equal(o1.colorRange, np.array([[0.0, 2.0]])) and np.array_equal(o2.colorRange, o1.colorRange)
    assert o2.alpha == 0.25 and o1.alpha == 1.0
    assert o2.alphaOverlay == "ov1" and o2.alphaOverlayExponent == 3.0
    assert np.array_equal(o2.colormap, hot(256))
    # copy-on-write: struct obtained before is unchanged
    assert held.name == "ov2" and held.alpha == 1.0
    # explicit [] overlayNum does nothing
    view_set(v, "overlayName", "zzz", None)
    assert view_get(v, "overlayNames") == ["ov1", "renamed"]
    with pytest.raises(NotImplementedError):
        view_set(v, "overlayCmap", "noSuchColormap")


def test_overlay_data_replace(env):
    v, _, _ = env
    _install(v)
    v.s.curScan = 2.0           # (curScan setter lives in viewset_session)
    new = np.full(DIMS, 7.0)
    view_set(v, "overlayDataReplace", new, "ov1")
    assert np.array_equal(v.s.analyses[0].overlays[0].data[0, 1], new)
    view_set(v, "overlayDataReplace", np.zeros((2, 2)), "ov1")   # wrong dims: ignored
    assert np.array_equal(v.s.analyses[0].overlays[0].data[0, 1], new)


def test_interrogators(env):
    v, _, _ = env
    _install(v)
    view_set(v, "interrogator", "myPlot")
    assert v.s.analyses[0].overlays[1].interrogator == "myPlot"
    assert v.s.analyses[0].overlays[0].interrogator == "timecoursePlot"
    view_set(v, "analysisInterrogator", "allPlot")
    assert [o.interrogator for o in v.s.analyses[0].overlays] == ["allPlot", "allPlot"]


# ------------------------------------------------------------------------------- analysis setters
def test_analysis_setters_and_delete(env):
    v, _, gui = env
    _install(v)
    view_set(v, "newAnalysis", _analysis(name="b"))
    view_set(v, "newAnalysis", _analysis(name="c"))
    view_set(v, "analysisName", "B", 2)
    view_set(v, "analysisGuiFunction", "g")
    view_set(v, "analysisMergeFunction", "m")
    view_set(v, "analysisReconcileFunction", "r")
    view_set(v, "analysisType", "tt")
    view_set(v, "clipAcrossOverlays", 0.0, 1)
    an3 = v.s.analyses[2]
    assert (an3.guiFunction, an3.mergeFunction, an3.reconcileFunction, an3.type) == ("g", "m", "r", "tt")
    assert view_get(v, "analysisNames") == ["ana", "B", "c"]
    assert v.s.analyses[0].clipAcrossOverlays == 0.0
    view_set(v, "newd", "dd", 2)
    assert list(v.s.analyses[2].d.ravel()) == [None, "dd"]
    with pytest.raises(MatlabError):
        view_set(v, "newd", "dd", 9)
    with pytest.raises(MatlabError):
        view_set(v, "newd", "dd")
    view_set(v, "curAnalysis", 1)
    view_set(v, "deleteAnalysis", [1, 2])
    assert view_get(v, "analysisNames") == ["c"]
    assert view_get(v, "curAnalysis") == 1
    view_set(v, "curAnalysis", 5)
    assert view_get(v, "curAnalysis") is None
    view_set(v, "deleteAnalysis", 1)        # curAnalysis empty -> nothing happens
    assert view_get(v, "numberofAnalyses") == 1
    view_set(v, "curAnalysis", 1)
    view_set(v, "deleteAnalysis", 1)
    assert view_get(v, "numberofAnalyses") == 0 and view_get(v, "curAnalysis") is None
    assert ("analysisPopup", ["none"]) in gui


# ------------------------------------------------------------------------------- reconcile_analyses
def test_reconcile_analyses_after_scan_change(env):
    v, _, _ = env
    _install(v)
    v2 = new_view()
    v2.s.analyses = list(v.s.analyses)
    v2.s.curAnalysis = 1.0
    # scan ts-b deleted, ts-c moved first
    mlr.groups[0].scanParams = _scans(["ts-c.nii", "ts-a.nii"])
    vsa.reconcile_analyses(v)
    for view in (v, v2):
        an = view.s.analyses[0]
        assert np.array_equal(an.params.scanList, np.array([[2.0, 1.0]]))
        o = an.overlays[0]
        assert np.array_equal(o.params.scanList, np.array([[2.0, 1.0]]))
        assert np.array_equal(o.data[0, 0], _rand(11)) and np.array_equal(o.data[0, 1], _rand(1))


# ------------------------------------------------------------------------------- ROIs
def _roi(name, **kw):
    r = MatStruct(name=name, voxelSize=np.array([[1.0, 1.0, 1.0]]), xform=np.eye(4),
                  coords=np.array([[1.0], [2.0], [3.0], [1.0]]))
    for k, x in kw.items():
        r[k] = x
    return r


def test_new_roi_and_duplicates(env):
    v, warned, gui = env
    view_set(v, "newROI", _roi("r1"))
    view_set(v, "newROI", _roi("r2"))
    assert view_get(v, "roiNames") == ["r1", "r2"]
    assert v.s.roiGroup == ["r1", "r2"]
    assert isroi(v.s.ROIs[0])[0]
    # dialog default (unchanged name, no replace) -> treated as cancel
    _, tf = view_set_tf(v, "newROI", _roi("r1"))
    assert tf is False and view_get(v, "roiNames") == ["r1", "r2"]
    # user renames
    mlr.ask = lambda q, c=None, d=None: {"roiName": "r1b", "replace": 0}
    view_set(v, "newROI", _roi("r1"))
    assert view_get(v, "roiNames") == ["r1", "r2", "r1b"]
    # user ticks replace
    mlr.ask = lambda q, c=None, d=None: {"roiName": "r2", "replace": 1}
    view_set(v, "newROI", _roi("r2", color="red"))
    assert view_get(v, "roiNames") == ["r1", "r2", "r1b"] and v.s.ROIs[1].color == "red"
    # cancel
    mlr.ask = lambda q, c=None, d=None: None
    assert view_set_tf(v, "newROI", _roi("r1"))[1] is False
    # replaceDuplicates argument
    view_set(v, "newROI", _roi("r1", color="green"), 1)
    assert view_get(v, "roiNames") == ["r1", "r2", "r1b"] and v.s.ROIs[0].color == "green"
    assert v.s.roiGroup[-1] == "r1"
    with pytest.raises(MatlabError):
        view_set(v, "newROI", MatStruct(name="bad"))


def test_delete_and_current_roi(env):
    v, _, gui = env
    for n in ("a", "b", "c"):
        view_set(v, "newROI", _roi(n))
    view_set(v, "curROI", 3)
    assert view_get(v, "curROI") == 3 and v.s.prevROIcoords == ""
    view_set(v, "curROI", 9)            # out of range -> unchanged
    assert view_get(v, "curROI") == 3
    view_set(v, "deleteROI", 1)
    assert view_get(v, "roiNames") == ["b", "c"] and view_get(v, "curROI") == 2
    view_set(v, "deleteROI", 2)
    assert view_get(v, "curROI") == 1
    view_set(v, "deleteROI", 1)
    assert view_get(v, "numberofROIs") == 0 and v.s.curROI is None
    assert ("roiPopup", ["none"]) in gui


def test_roi_field_setters(env):
    v, _, _ = env
    view_set(v, "newROI", _roi("a"))
    view_set(v, "newROI", _roi("b"))
    view_set(v, "curROI", 1)
    held = view_get(v, "roi", 1)
    c = np.array([[5.0], [5.0], [5.0], [1.0]])
    view_set(v, "roiCoords", c)
    view_set(v, "roiColor", "red", 2)
    for p, f, val in [("roiNotes", "notes", "n"), ("roiVol2mag", "vol2mag", np.eye(4)),
                      ("roiVol2tal", "vol2tal", 2 * np.eye(4)), ("roiSformCode", "sformCode", 2.0),
                      ("roiXform", "xform", 3 * np.eye(4)), ("roiVoxelSize", "voxelSize", np.array([[2.0, 2.0, 2.0]])),
                      ("roiCreatedBy", "createdBy", "me"), ("roiBranchNum", "branchNum", 4.0),
                      ("roiCreatedOnBase", "createdOnBase", "base"), ("roiCreatedFromSession", "createdFromSession", "s"),
                      ("roiDisplayOnBase", "displayOnBase", "d"), ("roiSubjectID", "subjectID", "sid")]:
        view_set(v, p, val)
        assert isequal(v.s.ROIs[0][f], val), p
    assert np.array_equal(v.s.ROIs[0].coords, c) and v.s.ROIs[1].color == "red"
    assert np.array_equal(held.coords, np.array([[1.0], [2.0], [3.0], [1.0]]))   # copy-on-write
    view_set(v, "roiNotes", "x", None)       # explicit [] -> nothing
    assert v.s.ROIs[0].notes == "n"
    # MATLAB quirk: assigning past the end grows the struct array
    view_set(v, "roiColor", "blue", 4)
    assert view_get(v, "numberofROIs") == 4 and v.s.ROIs[2].name is None


def test_roi_name(env):
    v, warned, gui = env
    view_set(v, "newROI", _roi("a"))
    view_set(v, "newROI", _roi("b"))
    view_set(v, "curROI", 1)
    view_set(v, "roiName", "a")              # its own name: fine
    view_set(v, "roiName", "z")
    assert view_get(v, "roiNames") == ["z", "b"]
    assert view_set_tf(v, "roiName", "b")[1] is False    # dialog default -> cancel
    mlr.ask = lambda q, c=None, d=None: {"roiName": "y"}
    view_set(v, "roiName", "b")
    assert view_get(v, "roiNames") == ["y", "b"]
    assert ("roipopup", ["y", "b"]) in gui


def test_roi_display_setters(env):
    v, _, gui = env
    view_set(v, "showROIs", "group perimeter")
    assert v.s.showROIs == "group perimeter"
    view_set(v, "showROIs", "bogus")
    assert v.s.showROIs == "group perimeter" and ("showROIs", "bogus") in gui
    view_set(v, "roiGroup", _cell("a", "b"))
    assert v.s.roiGroup == ["a", "b"]
    view_set(v, "labelROIs", 1.0)
    assert v.s.labelROIs == 1.0


# ------------------------------------------------------------------------------- misc
def test_misc_setters(env):
    v, _, _ = env
    held = v.s.curslice
    view_set(v, "figure", 3.0)
    view_set(v, "curSliceBaseCoords", np.ones((2, 3)))
    view_set(v, "curSliceOverlayCoords", np.zeros((2, 3)))
    assert v.s.figure == 3.0
    assert np.array_equal(view_get(v, "curSliceBaseCoords"), np.ones((2, 3)))
    assert np.array_equal(view_get(v, "curSliceOverlayCoords"), np.zeros((2, 3)))
    assert held.baseCoords is None
    view_set(v, "defaultInterrogators", "a")
    view_set(v, "defaultInterrogators", ["b", "c"])
    assert view_get(v, "defaultInterrogators") == ["a", "b", "c"]
    view_set(v, "defaultInterrogators", "d", True)
    assert view_get(v, "defaultInterrogators") == ["d"]
    view_set(v, "colormaps", ["hotColdCmap", "notAColormap"])
    view_set(v, "colormaps", "red")
    assert view_get(v, "colormaps") == ["hotColdCmap", "red"]
    f = lambda *a: None
    view_set(v, "callback", "baseChange", f)
    view_set(v, "callback", "baseChange", f)
    view_set(v, "callback", "unknown", f)
    view_set(v, "callback", "newBase")
    assert mlr.callbacks == {"basechange": [f, f]}


def test_colormaps():
    assert np.array_equal(vsa.eval_colormap("jet"), jet(256))
    assert np.array_equal(vsa.eval_colormap("gray"), gray(256))
    hc = vsa.eval_colormap("hotColdCmap")
    assert hc.shape == (257, 3) and np.array_equal(hc[128], [0, 0, 0])   # MATLAB quirk: odd branch
    assert np.array_equal(hc[129:], hot(128))
    assert vsa.eval_colormap("redGreenCmap").shape == (352, 3)
    r = vsa.eval_colormap("red")
    assert np.allclose(r[-1], [1, 0, 0]) and np.allclose(r[0], [0.2 + 0.8 / 256, 0, 0])
    o = vsa.eval_colormap("orange")
    assert np.allclose(o[-1], [1, 165 / 255, 0])
    assert vsa.eval_colormap("grayCirc").shape == (256, 3)
    assert vsa.eval_colormap("twoCondCmap").shape == (258, 3)
    assert vsa.eval_colormap("twoCondCircCmap").shape == (260, 3)
    m = vsa.eval_colormap("modifiedHot")
    assert np.array_equal(m, hot(312)[-256:])
    s = vsa.eval_colormap("statsColorMap")
    assert s.shape == (256, 3)
    ch = vsa.eval_colormap("cmapHSV")
    assert ch.shape == (256, 3) and np.allclose(np.sort(ch, axis=0), np.sort(hsv(256), axis=0))
    assert vsa.eval_colormap("overlapCmap").shape == (352, 3)
    assert vsa.eval_colormap("hsvDoubleCmap").shape == (352, 3)
    assert vsa.eval_colormap("coolCmap").shape == (352, 3)
    assert np.allclose(vsa._rgb2hsv(np.array([[1.0, 0.5, 0.0]])), [[30 / 360, 1.0, 1.0]])
    with pytest.raises(NotImplementedError):
        vsa.eval_colormap("bicolorCmap")


# ------------------------------------------------------------------------------- example session
@pytest.mark.session
def test_session_new_analysis_coranal(session_dir):
    from mrpytools.io.session import load_analysis_file
    open_session(session_dir)
    try:
        v = new_view()
        v.s.curGroup = 4.0          # Retinotopy (set directly: curGroup setter is another module)
        a = load_analysis_file(os.path.join(session_dir, "Retinotopy", "corAnal", "corAnal.mat"))
        orig = a.copy()
        view_set(v, "newAnalysis", a)
        inst = v.s.analyses[0]
        assert isequaln(a, orig)                           # input untouched
        assert view_get(v, "overlayNames") == ["co", "amp", "ph"]
        assert view_get(v, "curOverlay") == 3
        assert list(inst.keys()) == list(orig.keys())
        assert isequal(inst.params, orig.params)
        assert isequaln(inst.d, orig.d)
        for o, oo in zip(inst.overlays, orig.overlays):
            assert list(o.keys()) == list(oo.keys())
            assert isequaln(o, oo), o.name
        tf, a2 = isanalysis(inst)
        assert tf and isequaln(a2, inst) and list(a2.keys()) == list(inst.keys())
        # loading again replaces (same name)
        view_set(v, "newAnalysis", load_analysis_file(
            os.path.join(session_dir, "Retinotopy", "corAnal", "corAnal.mat")))
        assert view_get(v, "numberofAnalyses") == 1
        # corAnal shortcuts work on the installed analysis
        assert view_get(v, "ncycles", 1) == 10.0
    finally:
        close_session()


@pytest.mark.session
def test_session_new_roi(session_dir):
    from mrpytools.io.session import load_last_view
    open_session(session_dir)
    try:
        v = new_view()
        lv, _ = load_last_view(session_dir)
        roi = lv.ROIs if isinstance(lv.ROIs, MatStruct) else lv.ROIs[0]
        view_set(v, "newROI", roi)
        assert view_get(v, "roiNames") == ["lV1"]
        assert v.s.roiGroup == ["lV1"]
        assert np.array_equal(view_get(v, "roiCoords", 1), roi.coords)
        assert isequal(v.s.ROIs[0], isroi(roi)[1])
        view_set(v, "curROI", 1)
        view_set(v, "roiColor", "red")
        assert roi.color == "black" and v.s.ROIs[0].color == "red"
    finally:
        close_session()
