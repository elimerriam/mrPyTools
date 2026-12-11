"""Tests for core/viewget_base_roi.py (base anatomy and ROI viewGet params)."""

import os

import numpy as np
import pytest

from mrpytools.core import prefs, xforms
from mrpytools.core.mlr import mlr, close_session, open_session
from mrpytools.core.validate import isbase, isroi
from mrpytools.core.view import new_view, view_get
from mrpytools.core.viewget_base_roi import mcolon
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list

S = xforms.shift_origin_xform()


# ---------------------------------------------------------------------------- helpers
def _xf(scale=1.0, shift=(0, 0, 0)):
    m = np.diag([scale, 2 * scale, 3 * scale, 1.0])
    m[:3, 3] = shift
    return m


def _hdr(sform, qform, code=1.0):
    return MatStruct(sform44=sform, qform44=qform, sform_code=code,
                     pixdim=np.array([[1.0], [1.5], [2.0], [2.5], [1], [0], [0], [0]]))


def _vol_base(name, code=1.0, sform=None, qform=None, data=None):
    b = MatStruct(data=np.arange(4 * 5 * 6, dtype=float).reshape(4, 5, 6) if data is None else data,
                  hdr=_hdr(_xf(1, (1, 2, 3)) if sform is None else sform,
                           _xf(2, (4, 5, 6)) if qform is None else qform, code),
                  name=name, permutationMatrix=np.array([[0., 1, 0], [1, 0, 0], [0, 0, 1]]),
                  curCoords=np.array([[2.0, 3.0, 4.0]]), sliceOrientation=3.0,
                  curCorticalDepth=np.array([[0.7, 0.2]]))
    return isbase(b)[1]


def _surf_base(name, nv=7):
    rng = np.random.default_rng(0)
    inner = rng.random((1, nv, 1, 3))
    outer = inner + 1.0
    cm = MatStruct(path="/nonexistent/path/surfRelax", innerSurfaceFileName="s01_WM.off",
                   innerCoordsFileName="s01_WM.off", outerSurfaceFileName="s01_GM.off",
                   outerCoordsFileName="s01_GM.off", curvFileName="c.vff",
                   anatFileName="s01_anat.hdr", innerCoords=inner, outerCoords=outer,
                   innerVtcs=rng.random((nv, 3)), outerVtcs=rng.random((nv, 3)),
                   tris=np.array([[1.0, 2, 3]]), coords=inner, dims=np.array([[10.0, 20, 30]]))
    b = MatStruct(data=rng.random((1, nv)), hdr=_hdr(_xf(), _xf()), name=name,
                  permutationMatrix=np.eye(3), coordMap=cm, type=2.0,
                  curCorticalDepth=np.array([[0.25, 0.75]]))
    return isbase(b)[1]


def _flat_base(name, n=6):
    rng = np.random.default_rng(1)
    inner = rng.random((n, n, 1, 3))
    cm = MatStruct(path="/nonexistent", flatFileName="f.off", innerCoordsFileName="i.off",
                   outerCoordsFileName="o.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=inner, outerCoords=inner + 2.0, coords=inner,
                   dims=np.array([[10.0, 20, 30]]))
    b = MatStruct(data=rng.random((n, n)), hdr=_hdr(_xf(), _xf()), name=name,
                  permutationMatrix=np.eye(3), coordMap=cm, type=1.0, rotate=33.0,
                  curCorticalDepth=np.array([[0.5, 0.5]]))
    return isbase(b)[1]


def _roi(name, code=1.0, color="red", xform=None):
    r = MatStruct(name=name, voxelSize=np.array([[1.0, 2.0, 3.0]]),
                  xform=_xf(1, (1, 2, 3)) if xform is None else xform,
                  coords=np.ones((4, 5)), color=color, sformCode=code, notes="hi")
    return isroi(r)[1]


@pytest.fixture
def synth():
    close_session()
    mlr.home_dir = "/nonexistent_home"
    mlr.session = MatStruct(description="synthetic")
    sp = MatStruct(niftiHdr=MatStruct(sform44=_xf(3, (1, 1, 1)), qform44=_xf(4), sform_code=1.0))
    sp0 = MatStruct(niftiHdr=MatStruct(sform44=np.eye(4), qform44=_xf(5, (2, 2, 2)), sform_code=0.0))
    mlr.groups = MatStructArray([MatStruct(name="Raw", scanParams=MatStructArray([sp, sp0]),
                                           auxParams=None)])
    v = new_view()
    bases = [_vol_base("vol1"), _vol_base("vol0", code=0.0), _surf_base("surf"), _flat_base("flat")]
    v.s.baseVolumes = MatStructArray(bases)
    v.s.curBase = 1.0
    v.s.ROIs = MatStructArray([_roi("r1"), _roi("r2", color="cyan", xform=_xf(2))])
    v.s.curROI = 1.0
    v.s.roiGroup = ["r2"]
    yield v
    close_session()


# ---------------------------------------------------------------------------- synthetic
def test_mcolon_matches_matlab():
    c = mcolon(0, 1 / 10, 1)
    assert c.shape == (1, 11)
    # MATLAB: (0:0.1:1)(7) == 0.6 exactly, (0:0.1:1)(4) == 0.30000000000000004
    assert c[0, 6] == 0.6 and c[0, 3] == 0.1 * 3 and c[0, -1] == 1.0
    assert mcolon(0, np.inf, 1).tolist() == [[0.0]]
    assert mcolon(1, 1, 0).shape == (1, 0)


def test_base_names_and_fields(synth):
    v = synth
    assert view_get(v, "baseNames") == ["vol1", "vol0", "surf", "flat"]
    assert view_get(v, "baseNum", "surf") == 3 and view_get(v, "baseNum", "nope") is None
    assert view_get(v, "baseNum", 2) == 2
    assert view_get(v, "currentBaseName") == "vol1"
    assert view_get(v, "baseName") == "vol1" and view_get(v, "baseName", 4) == "flat"
    assert view_get(v, "baseName", 5) is None and view_get(v, "baseName", 0) is None
    assert view_get(v, "baseName", "surf") is None   # MATLAB: char codes > n
    assert view_get(v, "baseVolume", 2).name == "vol0"
    assert view_get(v, "baseType", 1) is False and view_get(v, "baseType", 3) == 2
    assert view_get(v, "baseGamma") == 1.0 and view_get(v, "baseAlpha") == 1.0
    assert view_get(v, "baseOverlayAlpha", 9) == 1.0
    assert view_get(v, "baseHandle") is None and view_get(v, "surfaceROIHandle") is None
    assert view_get(v, "displayGyrusSulcusBoundary") == 0.0
    assert view_get(v, "base", 1).name == "vol1"
    assert np.array_equal(view_get(v, "baseDims"), [[4, 5, 6]])
    assert np.array_equal(view_get(v, "baseDims", 3), [[1, 7, 1]])
    assert np.array_equal(view_get(v, "baseSurfaceDims", 3), [[20, 10, 30]])
    assert view_get(v, "baseSurfaceDims", 1) is None
    assert np.array_equal(view_get(v, "baseVoxelSize"), [[1.5, 2.0, 2.5]])
    assert np.array_equal(view_get(v, "baseCorticalDepth"), [[0.2, 0.7]])
    assert view_get(v, "corticalMinDepth") == 0.2 and view_get(v, "maxCorticalDepth") == 0.7
    assert np.array_equal(view_get(v, "baseCurCoords"), [[2, 3, 4]])
    v.s.curBase = None
    assert view_get(v, "currentBaseName") == "NoBase"
    assert view_get(v, "baseName") is None
    assert np.array_equal(view_get(v, "baseSform"), np.eye(4))
    assert view_get(v, "baseSformCode") is None
    assert view_get(v, "rotate") == 0.0


def test_slice_and_rotate(synth):
    v = synth
    # perm [[0,1,0],[1,0,0],[0,0,1]] axial -> dim 3
    assert view_get(v, "baseSliceIndex") == 3 and view_get(v, "baseSlice") == 4
    v.s.baseVolumes[0].sliceOrientation = 1.0
    assert view_get(v, "baseSliceIndex") == 2 and view_get(v, "curSlice") == 3
    # quirk: base 2's slice index uses the *current* base's sliceOrientation
    assert view_get(v, "baseSliceIndex", 2) == 2
    assert view_get(v, "baseSliceIndex", 3) == 1 and view_get(v, "baseSliceIndex", 4) == 3
    assert view_get(v, "baseSlice", 3) == 1   # surface: no curCoords -> 1
    sl = view_get(v, "baseRawSlice", 2, 3)
    assert np.array_equal(sl, v.s.baseVolumes[0].data[:, 2, :])
    assert view_get(v, "baseRawSlice", 3, 99) is None and view_get(v, "baseRawSlice", 1) is None
    assert view_get(v, "baseRotate", 4) == 33.0 and view_get(v, "baseRotate", 3) == 0.0
    v.s.curBase = 4.0
    assert view_get(v, "rotate") == 33.0 and view_get(v, "surfaceRotate") == 0.0
    v.s.curBase = 3.0
    v.s.baseVolumes[2].surfaceRotate = 90.0
    assert view_get(v, "rotate") == 0.0 and view_get(v, "rotateSurface") == 90.0


def test_base_transforms(synth):
    v = synth
    b1, b0 = v.s.baseVolumes[0], v.s.baseVolumes[1]
    assert np.allclose(view_get(v, "base2mag"), b1.hdr.sform44 @ S)
    assert np.allclose(view_get(v, "baseXform"), b1.hdr.sform44)
    assert view_get(v, "base2tal") is None
    # quirk: sform_code 0 on a non-current base uses the *current* base's qform
    assert np.allclose(view_get(v, "base2mag", 2), b1.hdr.qform44 @ S)
    v.s.curBase = 2.0
    assert np.allclose(view_get(v, "base2mag", 2), b0.hdr.qform44 @ S)
    v.s.curBase = 1.0
    bb = view_get(v, "base2base", 1, 2)
    assert np.allclose(bb, np.linalg.inv(b1.hdr.sform44 @ S) @ (b1.hdr.qform44 @ S))
    assert np.allclose(view_get(v, "base2base", "vol1"), np.eye(4))
    assert view_get(v, "base2base") is None
    # base2scan
    sp = mlr.groups[0].scanParams[0]
    assert np.allclose(view_get(v, "base2scan", 1, 1, 1), xforms.base2scan(sp, b1))
    assert np.allclose(view_get(v, "base2scan"), xforms.base2scan(sp, b1))
    assert view_get(v, "base2scan", 3, 1, 1) is None
    # scan 2 has sform_code 0 -> magnet via its qform
    sp0 = mlr.groups[0].scanParams[1]
    assert np.allclose(view_get(v, "base2scan", 2, 1, 1),
                       np.linalg.inv(sp0.niftiHdr.qform44 @ S) @ b1.hdr.sform44 @ S)
    # base2roi
    r1 = v.s.ROIs[0]
    assert np.allclose(view_get(v, "base2roi", 1, 1), np.linalg.inv(r1.xform @ S) @ b1.hdr.sform44 @ S)
    assert np.allclose(view_get(v, "base2roi"), xforms.base2roi(r1, b1))
    assert view_get(v, "base2roi", 3) is None


def test_base2base_of_a_singular_base2mag_is_matlabs(synth, headless_ui):
    """inv(base2magTo)*base2magFrom: for a base whose sform is singular MATLAB's inv prints
    'Warning: Matrix is singular to working precision.' and returns Inf(4), so base2base holds
    only Inf and NaN (callers then place nothing); numpy's inv raised. Other matrices are as
    before, bit for bit; a singular *from* base gives a singular, finite product, as MATLAB's."""
    v = synth
    good = view_get(v, "base2base", 2, 1)
    assert np.array_equal(good, xforms.inv(view_get(v, "base2mag", 2)) @ view_get(v, "base2mag", 1))
    b = v.s.baseVolumes[1].copy(deep=False)
    flat = np.diag([1.0, 2.0, 0.0, 1.0])
    b.hdr = _hdr(flat, flat.copy(), 1.0)
    v.s.baseVolumes[1] = b
    n = len(headless_ui.messages)
    bb = view_get(v, "base2base", 2, 1)
    assert bb.shape == (4, 4) and not np.any(np.isfinite(bb))
    assert headless_ui.messages[n:] == ["Warning: Matrix is singular to working precision."]
    # the product MATLAB makes: Inf(4) * base2mag of the other base (Inf*0 is NaN)
    frm = view_get(v, "base2mag", 1)
    with np.errstate(invalid="ignore"):
        expect = np.full((4, 4), np.inf) @ frm
    np.testing.assert_array_equal(bb, expect)
    # singular the other way round: no warning here (only the 'to' base is inverted)
    n = len(headless_ui.messages)
    out = view_get(v, "base2base", 1, 2)
    assert np.all(np.isfinite(out)) and headless_ui.messages[n:] == []
    assert np.linalg.matrix_rank(out) == 3


def test_coordmap_and_surfaces(synth):
    v = synth
    cm = view_get(v, "baseCoordMap", 3)
    inner = v.s.baseVolumes[2].coordMap.innerCoords
    bins = int(prefs.get_pref("corticalDepthBins"))
    assert cm.coords.shape == inner.shape + (bins,)
    assert np.array_equal(cm.corticalDepths, mcolon(0, 1 / (bins - 1), 1))
    assert np.array_equal(cm.coords[..., 0], inner)
    assert np.allclose(cm.coords[..., -1], inner + 1.0)
    assert "corticalDepths" not in v.s.baseVolumes[2].coordMap   # copy, view untouched
    one = view_get(v, "baseCoordMap", 4, 0.5)
    assert one.coords.shape == (6, 6, 1, 3)  # trailing singleton dropped like MATLAB
    assert view_get(v, "baseCoordMap", 1) is None
    surf = view_get(v, "baseSurface", 3)
    c = v.s.baseVolumes[2].coordMap
    exp = c.innerVtcs + 0.5 * (c.outerVtcs - c.innerVtcs)
    assert np.allclose(surf.vtcs, exp[:, [1, 0, 2]]) and np.array_equal(surf.tris, c.tris)
    sc = view_get(v, "baseSurfaceCoords", 3, 0.0)
    assert np.allclose(sc.vtcs, c.innerCoords[0, :, 0, :][:, [1, 0, 2]])
    with pytest.raises(AttributeError):   # MATLAB bug: flat has no innerVtcs/tris
        view_get(v, "baseSurfaceCoords", 4)
    assert view_get(v, "baseSurface", 1) is None


def test_coordmappath_search(synth, tmp_path):
    v = synth
    old = prefs.get_pref("volumeDirectory")
    try:
        (tmp_path / "s01" / "surfRelax").mkdir(parents=True)
        (tmp_path / "s01" / "surfRelax" / "s01_WM.off").write_text("x")
        prefs.set_pref("volumeDirectory", str(tmp_path))
        assert view_get(v, "baseCoordMapPath", 3) == os.path.join(str(tmp_path), "s01", "surfRelax")
        prefs.set_pref("volumeDirectory", str(tmp_path / "empty"))
        before = sorted(os.listdir(tmp_path))
        assert view_get(v, "baseCoordMapPath", 3) == "/nonexistent/path/surfRelax"
        assert sorted(os.listdir(tmp_path)) == before   # nothing created
    finally:
        prefs.set_pref("volumeDirectory", old)
    assert view_get(v, "baseCoordMapPath", 1) is None


def test_rois(synth):
    v = synth
    assert view_get(v, "roiNames") == ["r1", "r2"]
    assert view_get(v, "roiNum", "r2") == 2 and view_get(v, "roiNum", "x") is None
    assert view_get(v, "roiNum", 1.5) == 2 and view_get(v, "roiNum", 2.4) is None and view_get(v, "roiNum", 3) is None
    assert view_get(v, "roiName") == "r1" and view_get(v, "roiName", "r2") == "r2"
    assert view_get(v, "roiName", np.array([[1.0, 2.0]])) == ["r1", "r2"]
    assert view_get(v, "roi", 2).name == "r2"
    with pytest.raises(AssertionError):
        view_get(v, "roi", "nonexistent")
    assert np.array_equal(view_get(v, "roiColorRGB"), [[1, 0, 0]])
    assert np.array_equal(view_get(v, "roiColorRGB", 2), [[0, 1, 1]])
    assert view_get(v, "roiVolume") == 6.0 * 5
    assert view_get(v, "roiNotes") == "hi" and view_get(v, "roiNotes", 7) == ""
    assert view_get(v, "roiSubjectID", 7) == "" and view_get(v, "roiBranchNum") is None
    assert view_get(v, "roiSformCode") == 1.0
    assert np.array_equal(view_get(v, "roiGroup"), [[2]])
    assert view_get(v, "roiGroupNames") == ["r2"]
    v.s.showROIs = "all perimeter"
    assert np.array_equal(view_get(v, "visibleROIs"), [[2, 1]])
    v.s.showROIs = "selected"
    assert view_get(v, "visibleROIs") == 1
    v.s.showROIs = "group"
    assert np.array_equal(view_get(v, "visibleROIs"), [[2]])
    v.s.showROIs = "hide"
    assert view_get(v, "visibleROIs") is None


def test_roi_transforms(synth):
    v = synth
    r1, r2 = v.s.ROIs[0], v.s.ROIs[1]
    assert np.allclose(view_get(v, "roi2mag"), r1.xform @ S)
    assert np.allclose(view_get(v, "roiXform", 2), r2.xform)
    assert np.array_equal(view_get(v, "roi2mag", 5), np.eye(4))   # MATLAB: eye(4) if no ROI
    assert view_get(v, "roi2tal") is None
    assert np.array_equal(view_get(v, "roi2tal", 5), np.eye(4))
    assert np.allclose(view_get(v, "roi2roi", 1, 2), np.linalg.inv(r2.xform @ S) @ r1.xform @ S)
    assert np.array_equal(view_get(v, "roi2roi", 1, 1), np.eye(4))
    v.s.curROI = None
    assert view_get(v, "roi2roi") is None
    assert np.array_equal(view_get(v, "roi2mag"), np.eye(4))


# ---------------------------------------------------------------------------- session
_LV = {}


def _last_view(path):
    if path not in _LV:
        from mrpytools.io import session as ses
        _LV[path] = ses.load_last_view(path)[0]
    return _LV[path]


@pytest.fixture
def sview(session_dir):
    from mrpytools.core.view import View
    lv = View.from_matlab(_last_view(session_dir)).s
    open_session(session_dir)
    v = new_view()
    v.s.baseVolumes = MatStructArray([isbase(b)[1] for b in as_list(lv.baseVolumes)])
    v.s.ROIs = MatStructArray([isroi(r)[1] for r in as_list(lv.ROIs)])
    v.s.curBase = lv.curBase
    v.s.curROI = lv.curROI
    v.s.showROIs = lv.showROIs
    v.s.roiGroup = lv.roiGroup
    v.s.curGroup = lv.curGroup
    v.s.curScan = lv.curScan
    yield v
    close_session()


@pytest.mark.session
def test_session_bases(sview, session_dir):
    from _example_data import find_name
    v = sview
    names = view_get(v, "baseNames")
    # the first base is the left white-matter surface, named as its file in the session's Anatomy
    left_wm = os.path.splitext(find_name(os.path.join(session_dir, "Anatomy"), "*_left_WM.hdr"))[0]
    assert len(names) == 5 and names[0] == left_wm
    assert view_get(v, "currentBaseName") == names[int(v.s.curBase) - 1]
    types = [view_get(v, "baseType", b) for b in range(1, 6)]
    assert types[:4] == [2, 2, 1, 1] and types[4] is False
    assert np.array_equal(view_get(v, "baseDims", 5), [[168, 54, 204]])
    assert np.array_equal(view_get(v, "baseDims", 1), [[1, 140663, 1]])
    assert np.array_equal(view_get(v, "baseDims", 3), [[361, 361, 1]])
    assert view_get(v, "baseSliceIndex", 1) == 1 and view_get(v, "baseSliceIndex", 3) == 3
    assert view_get(v, "baseSlice", 5) == 102   # curCoords [84 27 102], axial
    for b in range(1, 6):
        base = v.s.baseVolumes[b - 1]
        assert np.allclose(view_get(v, "base2mag", b), xforms.base2mag(base))
    vol = v.s.baseVolumes[4]
    for g in range(1, view_get(v, "nGroups") + 1):
        for s in range(1, view_get(v, "nScans", g) + 1):
            sp = mlr.groups[g - 1].scanParams[s - 1]
            assert np.allclose(view_get(v, "base2scan", s, g, 5), xforms.base2scan(sp, vol))
    assert np.allclose(view_get(v, "base2base", 5, 3),
                       np.linalg.inv(xforms.base2mag(vol)) @ xforms.base2mag(v.s.baseVolumes[2]))


@pytest.mark.session
def test_session_coordmap(sview, tmp_path):
    v = sview
    cm = view_get(v, "baseCoordMap", 3)
    c0 = v.s.baseVolumes[2].coordMap
    bins = int(prefs.get_pref("corticalDepthBins"))
    assert cm.coords.shape == (361, 361, 1, 3, bins)
    assert np.array_equal(cm.coords[..., 0], c0.innerCoords)
    assert np.allclose(cm.coords[..., -1], c0.outerCoords)
    surf = view_get(v, "baseSurface", 1)
    c1 = v.s.baseVolumes[0].coordMap
    assert surf.vtcs.shape == (140663, 3)
    assert np.allclose(surf.vtcs, (c1.innerVtcs + 0.5 * (c1.outerVtcs - c1.innerVtcs))[:, [1, 0, 2]])
    sc = view_get(v, "baseSurfaceCoords", 1)
    assert sc.vtcs.shape == (140663, 3)
    with pytest.raises(AttributeError):
        view_get(v, "baseSurfaceCoords", 3)
    old = prefs.get_pref("volumeDirectory")
    cm1 = v.s.baseVolumes[0].coordMap
    old_path = cm1.path
    try:
        # an existing stored path is returned unchanged (on some machines the surfRelax
        # directory stored in the base, a path of the computer that made it, really exists)
        cm1.path = str(tmp_path)
        assert view_get(v, "baseCoordMapPath", 1) == str(tmp_path)
        # a missing one is searched for in volumeDirectory: a subject folder whose name the
        # anatomy file's name starts with (the part before its first '_'), holding
        # surfRelax/<inner coords file>
        cm1.path = str(tmp_path / "does" / "not" / "exist")
        subject = str(cm1.anatFileName).split("_")[0]
        (tmp_path / subject / "surfRelax").mkdir(parents=True)
        (tmp_path / subject / "surfRelax" / str(cm1.innerCoordsFileName)).write_text("")
        prefs.set_pref("volumeDirectory", str(tmp_path))
        assert view_get(v, "baseCoordMapPath", 1) == str(tmp_path / subject / "surfRelax")
    finally:
        prefs.set_pref("volumeDirectory", old)
        cm1.path = old_path


@pytest.mark.session
def test_session_roi(sview, session_dir):
    from _example_data import find_name
    v = sview
    assert view_get(v, "roiNames") == ["lV1"] and view_get(v, "roiNum", "lV1") == 1
    assert np.array_equal(view_get(v, "roiColorRGB"), [[0, 0, 0]])
    assert view_get(v, "roiVolume") == 1379.0
    roi = v.s.ROIs[0]
    assert np.allclose(view_get(v, "roi2mag"), xforms.roi2mag(roi))
    for b in range(1, 6):
        assert np.allclose(view_get(v, "base2roi", 1, b),
                           xforms.base2roi(roi, v.s.baseVolumes[b - 1],
                                           cur_base_qform=view_get(v, "baseQform")))
    assert np.array_equal(view_get(v, "roiGroup"), [[1]])
    assert np.array_equal(view_get(v, "visibleROIs"), [[1]])
    # drawn on the left flat base, named as its file in the session's Anatomy
    flat = os.path.splitext(find_name(os.path.join(session_dir, "Anatomy"),
                                      "*_left_WM_Flat_77_44_114_Rad45.hdr"))[0]
    assert view_get(v, "roiCreatedOnBase") == flat
