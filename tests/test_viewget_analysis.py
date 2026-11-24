"""Tests for core/viewget_analysis.py (analysis / overlay / corAnal view_get params)."""

import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr, close_session, open_session
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import new_view, view_get
from mrpytools.core import viewget_analysis as vga
from mrpytools.io.matfile import MatStruct, MatStructArray


# ---------------------------------------------------------------------------- synthetic setup
def _cell(*items):
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


def _overlay(name, data, clip=(0.0, 1.0), alpha_overlay=None, **kw):
    o = MatStruct(groupName="G1", name=name, params=MatStruct(), range=np.array([[0.0, 2.0]]),
                  data=data, clip=np.array([list(clip)]), alphaOverlay=alpha_overlay)
    for k, v in kw.items():
        o[k] = v
    return isoverlay(o)[1]


@pytest.fixture
def synth(tmp_path):
    close_session()
    sp = MatStructArray([MatStruct(dataSize=np.array([[4.0, 5.0, 2.0]])) for _ in range(3)])
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(description="synthetic")
    mlr.groups = MatStructArray([MatStruct(name="G1", scanParams=sp, auxParams=None),
                                 MatStruct(name="G2", scanParams=None, auxParams=None)])
    v = new_view()
    rng = np.random.default_rng(0)
    a1 = rng.standard_normal((4, 5, 2))
    a2 = rng.standard_normal((4, 5, 2)).astype(np.float32)
    b1 = rng.standard_normal((4, 5, 2))
    ovs = MatStructArray([
        _overlay("a", _cell(a1, a2), clip=(-1.0, 1.0)),
        _overlay("b", _cell(b1), alpha=0.5),
        _overlay("c", _cell(None, None, None), alpha_overlay="a", alphaOverlayExponent=2.0),
    ])
    an = isanalysis(MatStruct(name="ana", groupName="G1", type="glm", overlays=ovs,
                              curOverlay=1.0, d=_cell("d1", None), clipAcrossOverlays=0.0))[1]
    an2 = isanalysis(MatStruct(name="ana2", groupName="G1", type="corAnal", overlays=None,
                               curOverlay=None,
                               params=MatStruct(ncycles=np.array([[8.0, 10.0]]),
                                                detrend=_cell("None", "Highpass"),
                                                spatialnorm=_cell("x", "y"),
                                                scanParams=_cell(MatStruct(), MatStruct()))))[1]
    v.s.analyses = [an, an2]
    v.s.curAnalysis = 1.0
    v.s.loadedAnalyses = [None, [an2]]
    yield v, dict(a1=a1, a2=a2, b1=b1)
    close_session()


# ---------------------------------------------------------------------------- analyses
def test_analysis_basic(synth):
    v, _ = synth
    assert view_get(v, "numberofAnalyses") == 2
    assert view_get(v, "nAnalyses", 1) == 2
    assert view_get(v, "nAnalyses", 2) == 1          # loadedAnalyses{2}
    assert view_get(v, "nAnalyses", 5) is None
    with pytest.raises(vga.MatlabError):
        view_get(v, "nAnalyses", None)               # MATLAB: [] && ... errors
    assert view_get(v, "curAnalysis") == 1
    assert view_get(v, "analysisNum", "ana2") == 2
    assert view_get(v, "analysisNum", "zzz") is None
    assert view_get(v, "analysis").name == "ana"
    assert view_get(v, "analysis", 2).name == "ana2"
    assert view_get(v, "analysis", 1, 2).name == "ana2"   # from loadedAnalyses
    assert view_get(v, "analysis", 3) is None
    assert view_get(v, "analysis", 0) is None
    assert view_get(v, "analysisNames") == ["ana", "ana2"]
    assert view_get(v, "analysisNames", 2) == ["ana2"]
    assert view_get(v, "analysisTypes") == ["glm", "corAnal"]
    assert view_get(v, "analysisType", 2) == "corAnal"
    assert view_get(v, "analysisName", []) == "ana"
    assert view_get(v, "analysisGroupName") == "G1"
    assert view_get(v, "reconcileFunction") == "defaultReconcileParams"
    assert view_get(v, "mergefunction") == "defaultMergeParams"
    assert view_get(v, "overlayInterpFunction") is None
    assert view_get(v, "d") == "d1"
    assert view_get(v, "d", 2) is None
    assert view_get(v, "d", 3) is None
    assert view_get(v, "clipAcrossOverlays") == 0.0
    assert view_get(v, "clipAcrossOverlays", 2) == 1.0
    assert view_get(v, "clipAcrossOverlays", 7) is True


def test_no_analyses(synth):
    v, _ = synth
    v.s.analyses = []
    v.s.curAnalysis = None
    assert view_get(v, "numberofAnalyses") == 0
    assert view_get(v, "analysis") is None
    assert view_get(v, "analysisNames") is None
    assert view_get(v, "overlays") is None
    assert view_get(v, "nOverlays") is None
    assert view_get(v, "overlay") is None
    assert view_get(v, "overlayNames") is None
    assert view_get(v, "alpha") == 1.0
    assert view_get(v, "overlayMin") == 0.0
    assert view_get(v, "overlayMax") == 1.0
    assert view_get(v, "coranal") is None
    assert view_get(v, "ncycles", 1) is None
    assert view_get(v, "clippingOverlayList") is None
    assert view_get(v, "alphaOverlayExponent") == 1.0


# ---------------------------------------------------------------------------- overlays
def test_overlay_basic(synth):
    v, _ = synth
    assert view_get(v, "nOverlays") == 3
    assert view_get(v, "nOverlays", 2) == 0
    assert view_get(v, "curOverlay") == 1
    assert view_get(v, "overlayNames") == ["a", "b", "c"]
    assert view_get(v, "overlayNum", "b") == 2
    # MATLAB: find(ismember(names,query)) -> overlay order
    assert np.array_equal(view_get(v, "overlayNum", ["c", "a"]), [[1, 3]])
    assert view_get(v, "overlayNum", "zz") is None
    assert view_get(v, "overlayNum", 2) == 2
    assert np.array_equal(view_get(v, "overlayNum", np.array([[0, 2, 7]])), [[2, 7]])  # quirk
    assert view_get(v, "overlayNum", 9) is None
    assert view_get(v, "overlay").name == "a"
    assert view_get(v, "overlay", "c").name == "c"
    sub = view_get(v, "overlay", [1, 3])
    assert isinstance(sub, MatStructArray) and sub["name"] == ["a", "c"]
    assert view_get(v, "overlay", 4) is None
    assert view_get(v, "overlayName", 2) == "b"
    assert view_get(v, "overlayName", "b") == "b"
    assert view_get(v, "overlayName", [2, 3]) == "b"   # cs-list -> first
    assert view_get(v, "overlayType", "b") is None      # no string conversion in MATLAB
    assert np.array_equal(view_get(v, "overlayClip"), [[-1, 1]])
    assert np.array_equal(view_get(v, "overlayRange", 2), [[0, 2]])
    assert view_get(v, "overlayCtype") == "normal"
    assert view_get(v, "overlayCmap").shape == (256, 3)
    assert view_get(v, "overlayAlpha", 2) == 0.5
    assert view_get(v, "overlayGroupName") == "G1"
    assert view_get(v, "interrogator") == "timecoursePlot"
    assert view_get(v, "overlayAlpha", 1, 2) is None    # analysis 2 has no overlays
    v.s.analyses[0].overlays[1].colorRange = None
    assert np.array_equal(view_get(v, "overlayColorRange", 2), [[0, 2]])


def test_alpha_overlay(synth):
    v, _ = synth
    assert view_get(v, "alphaOverlay") == ""
    assert view_get(v, "alphaOverlay", 3) == "a"
    assert view_get(v, "alphaOverlay", [1, 3]) == ["", "a"]
    assert view_get(v, "alphaOverlayExponent", 3) == 2.0
    assert np.array_equal(view_get(v, "alphaOverlayExponent", [1, 3]), [[1, 2]])
    v.s.analyses[0].curOverlay = 3.0
    assert np.array_equal(view_get(v, "clippingOverlayList"), [[3, 1]])
    v.s.analyses[0].curOverlay = np.array([[1.0, 3.0]])
    assert np.array_equal(view_get(v, "clippingOverlayList"), [[1, 3]])


def test_overlaydata(synth):
    v, d = synth
    assert np.array_equal(view_get(v, "overlayData", 1), d["a1"])
    assert view_get(v, "overlayData", 2).dtype == np.float32
    # missing scan -> NaN(scanDims)
    x = view_get(v, "overlayData", 2, 2)
    assert x.shape == (4, 5, 2) and np.all(np.isnan(x))
    # vector overlayNum -> 4D
    x = view_get(v, "overlayData", 1, [1, 2, 3])
    assert x.shape == (4, 5, 2, 3)
    assert np.array_equal(x[..., 0], d["a1"]) and np.array_equal(x[..., 1], d["b1"])
    assert np.all(np.isnan(x[..., 2]))
    # class of the first overlay is kept
    x = view_get(v, "overlayData", 2, [1, 2])
    assert x.dtype == np.float32 and np.all(np.isnan(x[..., 1]))
    # scan [] -> all scans (length from the last overlay's data)
    allx = view_get(v, "overlayData", None, [1, 3])
    assert isinstance(allx, list) and len(allx) == 3
    assert allx[0].shape == (4, 5, 2, 2) and np.all(np.isnan(allx[0][..., 1]))
    assert np.array_equal(allx[1][..., 0], d["a2"])
    assert len(view_get(v, "overlayData", None, [3, 1])) == 2
    assert np.all(np.isnan(allx[2]))   # nothing at scan 3
    allx = view_get(v, "overlayData", None)
    assert len(allx) == 2
    # scan without dims (scan 9 does not exist) -> []
    assert view_get(v, "overlayData", 9, 3) is None
    assert view_get(v, "overlayData", 1, 7) is None
    assert view_get(v, "overlayData", 1, 1, 2) is None   # analysis 2 has no overlays
    with pytest.raises(vga.MatlabError):
        view_get(v, "overlayData")


def test_overlay_misc(synth):
    v, d = synth
    assert np.array_equal(view_get(v, "overlayDims", 1), [[4, 5, 2]])
    assert np.array_equal(view_get(v, "overlayDims", 1, 3), [[0, 0]])
    assert view_get(v, "overlayDataVal", 2, 3, 1) == d["a1"][1, 2, 0]
    assert view_get(v, "maxOverlayData") == pytest.approx(max(d["a1"].max(), d["a2"].max()))
    assert view_get(v, "minOverlayData", 1, 1, [1]) == pytest.approx(d["a1"].min())
    assert view_get(v, "minOverlayData", 1, 1, [2, 5]) == pytest.approx(float(d["a2"].min()))
    assert view_get(v, "maxOverlayData", 3) is None
    assert view_get(v, "alpha") == 1.0
    assert view_get(v, "alpha", 2) == 0.5
    assert view_get(v, "overlayMin") == -1.0
    assert view_get(v, "overlayMax", "b") == 1.0
    assert view_get(v, "colorBlending") == "Alpha blend"
    assert view_get(v, "curClippingOverlay") == 1
    assert view_get(v, "fignum") is None
    assert view_get(v, "cursliceoverlaycoords") is None
    assert view_get(v, "defaultInterrogators") is None
    mlr.default_interrogators = ["foo"]
    assert view_get(v, "defaultInterrogators") == ["foo"]
    assert view_get(v, "colormaps") is None


def test_gui_state_hook(synth):
    v, _ = synth
    # (mlr.gui_state is mlr.ui.gui_state: the fresh HeadlessUI of this test, so no reset needed)
    mlr.gui_state = {"clippingOverlaysListbox": ["  a", "* c"], "clippingOverlaysValue": 2,
                     "clipAcrossOverlays": 1, "colorBlendingPopup": "Additive",
                     "alphaSlider": 0.3}
    assert mlr.ui.gui_state is mlr.gui_state
    assert view_get(v, "curClippingOverlay") == 3
    assert np.array_equal(view_get(v, "clippingOverlayList"), [[1, 2, 3]])
    assert view_get(v, "colorBlending") == "Additive"
    assert view_get(v, "alpha") == 1.0          # no figure -> stored value
    v.s.figure = 1.0
    assert view_get(v, "alpha") == 0.3
    assert view_get(v, "alpha", 2) == 0.5       # explicit overlay -> stored value
    mlr.gui_state["clippingOverlaysListbox"] = []
    assert view_get(v, "curClippingOverlay") is None


def test_coranal_synthetic(synth):
    v, _ = synth
    assert view_get(v, "corAnal").name == "ana2"
    assert view_get(v, "ncycles", 2) == 10.0
    assert np.array_equal(view_get(v, "ncycles", [1, 2]), [[8, 10]])
    assert view_get(v, "detrend", 2) == "Highpass"
    assert view_get(v, "spatialnorm", 1) == "x"
    assert view_get(v, "trigonometricFunction", 1) == "Sine"   # default
    with pytest.raises(vga.MatlabError):
        view_get(v, "ncycles")
    # co/amp/ph are looked up in the current analysis
    assert view_get(v, "co") is None


# ---------------------------------------------------------------------------- example session
@pytest.fixture
def session_view(session_dir):
    from mrpytools.io.session import load_analysis_file
    open_session(session_dir)
    v = new_view()
    v.s.curGroup = 4.0
    a = load_analysis_file(os.path.join(session_dir, "Retinotopy", "corAnal", "corAnal.mat"))
    tf, a = isanalysis(a)
    assert tf
    v.s.analyses.append(a)
    v.s.curAnalysis = 1.0
    yield v
    close_session()


@pytest.mark.session
def test_session_coranal(session_view):
    v = session_view
    assert view_get(v, "groupNames")[3] == "Retinotopy"
    assert view_get(v, "nAnalyses") == 1
    assert view_get(v, "analysisNames") == ["corAnal"]
    assert view_get(v, "analysisType") == "corAnal"
    assert view_get(v, "overlayInterpFunction") == "corAnalInterp"
    assert view_get(v, "overlayNames") == ["co", "amp", "ph"]
    assert view_get(v, "curOverlay") == 3
    assert view_get(v, "overlayName") == "ph"
    assert view_get(v, "corAnal") is v.s.analyses[0]
    assert view_get(v, "co").name == "co"
    assert view_get(v, "amp").name == "amp"
    assert view_get(v, "ph").name == "ph"
    assert view_get(v, "ncycles", 2) == 10.0
    assert view_get(v, "detrend", 1) == "Highpass"
    assert view_get(v, "spatialnorm", 1) == "Divide by mean"
    assert view_get(v, "trigonometricFunction", 1) in ("Sine", "Cosine")
    x = view_get(v, "overlayData", 1)
    assert x.shape == (168, 204, 54)
    x = view_get(v, "overlayData", 2, [1, 2, 3])
    assert x.shape == (168, 204, 54, 3)
    allx = view_get(v, "overlayData", [], 1)
    assert isinstance(allx, list) and len(allx) == 2
    assert np.array_equal(view_get(v, "overlayDims", 1), [[168, 204, 54]])
    ph = view_get(v, "overlayData", 1, 3)
    assert view_get(v, "maxOverlayData", 3, 1, [1]) == pytest.approx(np.nanmax(ph))
    assert view_get(v, "overlayMin") == 0.0
    assert view_get(v, "overlayMax") == pytest.approx(2 * np.pi)
    assert np.array_equal(view_get(v, "clippingOverlayList"), [[3]])
    assert view_get(v, "clipAcrossOverlays") == 1.0
