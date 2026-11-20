"""Tests for mlrutil, prefs, validate and xforms (synthetic data)."""

import numpy as np
import pytest

from mrpytools.core import mlrutil, prefs, validate, xforms
from mrpytools.io.matfile import MatStruct


# ---------------------------------------------------------------------------- mlrutil
@pytest.mark.parametrize("inp,out", [
    ("my roi-1.5", "my_roi_1_period_5"), ("1abc", "x1abc"), ("a b(c)[d]", "a_bcd"),
    ("x/y=z^2", "x_div_y_eq_z_pow_2"), ("ok_name", "ok_name"), ("A+B*C%D", "AplusBstarCpercentD"),
    ("", ""),
])
def test_fix_bad_chars(inp, out):
    assert mlrutil.fix_bad_chars(inp) == out


def test_fix_bad_chars_clip():
    assert len(mlrutil.fix_bad_chars("a" * 100)) == 63


def test_colormaps_shape_and_known_values():
    j = mlrutil.jet(256)
    assert j.shape == (256, 3) and np.allclose(j[0], [0, 0, 0.515625]) and np.allclose(j[-1], [0.5, 0, 0])
    assert np.allclose(mlrutil.jet(4), [[0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0]])
    h = mlrutil.hot(8)
    assert np.allclose(h[-1], [1, 1, 1]) and np.allclose(h[0], [1 / 3, 0, 0])
    hs = mlrutil.hsv(6)
    assert np.allclose(hs, [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]])
    g = mlrutil.gray(3)
    assert np.allclose(g[:, 0], [0, 0.5, 1])


def test_color2rgb():
    assert mlrutil.color2rgb("red") == (1.0, 0.0, 0.0)
    assert np.allclose(mlrutil.color2rgb("orange"), [1, 165 / 255, 0])
    assert mlrutil.color2rgb("nonsense") == (1.0, 1.0, 1.0)  # MATLAB falls back to white
    assert mlrutil.color2rgb("Mine", [("mine", [0.1, 0.2, 0.3])]) == (0.1, 0.2, 0.3)


def test_datestr_format():
    import datetime
    assert mlrutil.datestr_now(datetime.datetime(2023, 5, 18, 16, 12, 57)) == "18-May-2023 16:12:57"


# ---------------------------------------------------------------------------- prefs
def test_pref_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(tmp_path / "none.mat"))
    prefs.reload_prefs()
    assert prefs.get_pref("interpMethod") == "nearest"
    assert prefs.get_pref("colorBlending") == "Additive"
    assert prefs.get_pref("corticalDepthBins") == 11
    assert prefs.get_pref("CORTICALDEPTHBINS") == 11  # case-insensitive like mrGetPref
    assert prefs.get_pref("magnet") == ["Allegra 3T", "other"]
    assert prefs.get_pref("defaultInterrogators") == ["timecoursePlot", "makeFlat", "searchForVoxel"]
    assert prefs.get_pref("selectedROIColor") == "yellow"
    assert prefs.get_pref("notAPref") is None


def test_pref_file(monkeypatch, tmp_path):
    from mrpytools.io import matfile
    fn = tmp_path / "mrd.mat"
    matfile.savemat(fn, {"prefs": MatStruct(interpMethod="linear", corticalDepthBins=5.0), "figloc": None})
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(fn))
    prefs.reload_prefs()
    assert prefs.get_pref("interpMethod") == "linear" and prefs.get_pref("corticalDepthBins") == 5
    prefs.set_pref("roiContourWidth", 2.0, save=True)
    assert matfile.loadmat(fn)["prefs"].roiContourWidth == 2.0
    assert matfile.loadmat(fn)["prefs"].interpMethod == "linear"
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(tmp_path / "none.mat"))
    prefs.reload_prefs()


# ---------------------------------------------------------------------------- validate
def test_isscan():
    s = MatStruct(description="d", fileName="f.img", fileType="Nifti", niftiHdr=MatStruct(),
                  voxelSize=np.ones((1, 3)), totalFrames=10.0, junkFrames=0.0, nFrames=10.0,
                  dataSize=np.ones((1, 3)), framePeriod=1.5)
    tf, s2 = validate.isscan(s)
    assert tf and s2.originalFileName == "f.img" and s2.vol2mag is None
    assert s2.fieldnames == sorted(s2.fieldnames)
    s.extra = 1.0
    tf, _ = validate.isscan(s)
    assert not tf  # MATLAB marks scans with unknown fields invalid


def test_isroi_strips_and_pads():
    r = MatStruct(name="r", voxelSize=np.array([[1.0], [1.0], [1.0]]), xform=np.eye(4),
                  coords=np.ones((3, 5)), junk=1.0)
    tf, r2 = validate.isroi(r)
    assert tf and "junk" not in r2 and r2.coords.shape == (4, 5) and r2.voxelSize.shape == (1, 3)
    assert r2.color == "blue" and r2.sformCode == 1


def test_isoverlay_defaults():
    o = MatStruct(groupName="g", name="co", params=None, range=None)
    tf, o2 = validate.isoverlay(o)
    assert tf and np.array_equal(o2.range, [[-1, 1]]) and np.array_equal(o2.clip, [[-1, 1]])
    assert o2.colormap.shape == (256, 3) and o2.interrogator == "timecoursePlot" and o2.type == "co"


def test_isanalysis_defaults():
    tf, a = validate.isanalysis(MatStruct(name="x", groupName="g", type="glmAnal"))
    assert tf and a.clipAcrossOverlays == 0 and a.reconcileFunction == "defaultReconcileParams"
    tf, a = validate.isanalysis(MatStruct(name="x", groupName="g"))
    assert a.clipAcrossOverlays == 1 and a.type == "x"


def test_isbase_defaults_and_type():
    data = np.arange(1000.0).reshape(10, 10, 10)
    b = MatStruct(data=data, hdr=MatStruct(), name="/some/path/anat", permutationMatrix=np.eye(3), extra=1)
    tf, b2 = validate.isbase(b)
    assert tf and b2.name == "anat" and "extra" not in b2 and b2.type is False
    assert np.array_equal(b2.range, [[0, 999]])
    assert b2.clip.shape == (1, 2)


def test_matlab_hist_and_default_clip():
    cnt, centers = validate.matlab_hist(np.array([0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 10)
    assert np.allclose(centers, np.arange(0.5, 10.5, 1.0)) and cnt.sum() == 11 and cnt[-1] == 2
    cnt, centers = validate.matlab_hist(np.ones(5), 4)  # constant data
    assert cnt.sum() == 5 and np.allclose(centers, [-1, 0, 1, 2])


def test_isview_strips_unknown():
    v = MatStruct(**{f: None for f in validate._VIEW_REQUIRED}, bogus=1.0)
    tf, v2, unk = validate.isview(v)
    assert tf and unk == ["bogus"] and "bogus" not in v2 and v2.labelROIs == 0


# ---------------------------------------------------------------------------- xforms
def _scan(sform, code=1.0, qform=None, v2m=None, v2t=None):
    h = MatStruct(sform_code=code, sform44=sform, qform44=sform if qform is None else qform)
    return MatStruct(niftiHdr=h, vol2mag=v2m, vol2tal=v2t)


def _base(sform, code=1.0, qform=None, v2m=None, v2t=None):
    return MatStruct(hdr=MatStruct(sform_code=code, sform44=sform, qform44=sform if qform is None else qform),
                     vol2mag=v2m, vol2tal=v2t)


def test_shift_origin():
    S = xforms.shift_origin_xform()
    assert np.array_equal(S @ [1, 1, 1, 1], [0, 0, 0, 1])


def test_base2scan_magnet_case():
    scan = _scan(np.diag([2.0, 2, 2, 1]))
    base = _base(np.eye(4))
    M = xforms.base2scan(scan, base)
    # base voxel (1-based) 3 -> magnet 2 -> scan 0-based 1 -> 1-based 2
    assert np.allclose(M @ [3, 3, 3, 1], [2, 2, 2, 1])


def test_base2scan_talairach_case():
    v2m = np.eye(4)
    v2t = np.eye(4)
    v2t[:3, 3] = 10
    scan = _scan(np.eye(4), code=3.0, v2m=v2m, v2t=v2t)
    base = _base(np.eye(4), code=3.0, v2m=v2m, v2t=v2t)
    assert np.allclose(xforms.base2scan(scan, base), np.eye(4))
    assert xforms.scan2mag(scan) is not None and xforms.scan2tal(scan) is not None


def test_sform_code_zero_uses_qform():
    q = np.eye(4)
    q[:3, 3] = 5
    scan = _scan(np.eye(4) * 0, code=0.0, qform=q)
    assert np.allclose(xforms.scan2mag(scan), q @ xforms.shift_origin_xform())
    other_q = np.eye(4)
    base = _base(np.eye(4), code=0.0, qform=np.eye(4))
    # MATLAB quirk: base2mag(code 0) uses the *current* base's qform when given
    assert np.allclose(xforms.base2mag(base, cur_base_qform=q), q @ xforms.shift_origin_xform())
    assert np.allclose(xforms.base2mag(base), other_q @ xforms.shift_origin_xform())


def test_scan2scan_identity_shortcut():
    s = _scan(np.diag([1.1, 1.2, 1.3, 1]))
    assert np.array_equal(xforms.scan2scan(s, s), np.eye(4))


def test_roi_xforms():
    r = MatStruct(xform=np.eye(4), sformCode=1.0, vol2mag=None, vol2tal=None)
    b = _base(np.eye(4))
    assert np.allclose(xforms.base2roi(r, b), np.eye(4))
    r0 = MatStruct(xform=None, sformCode=0.0)
    assert np.allclose(xforms.roi2mag(r0), xforms.shift_origin_xform())


def test_permutation_matrix():
    h = MatStruct(sform_code=1.0, sform44=np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1]]))
    P, idx = xforms.get_permutation_matrix(h)
    assert np.allclose(P.sum(0), 1) and sorted(idx) == [1, 2, 3]
