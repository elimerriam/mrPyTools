"""Tests for mlrutil, prefs, validate and xforms (synthetic data)."""

import warnings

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


@pytest.mark.parametrize("text,value", [
    ("0.3", 0.3), (" 0.3 ", 0.3), ("-7.25", -7.25), (".5", 0.5), ("1e-3", 1e-3), ("+5", 5.0),
    ("1/2", 0.5), ("pi/4", np.pi / 4), ("45+10", 55.0), ("45 + 10", 55.0), ("2*pi", 2 * np.pi),
    ("sqrt(4)", 2.0), ("((1))", 1.0), ("nan", np.nan), ("-inf", -np.inf), ("Inf", np.inf),
    ("1 2", [[1.0, 2.0]]), ("45 +10", [[45.0, 10.0]]), ("1,2", [[1.0, 2.0]]),
    ("1;2", [[1.0], [2.0]]), ("[0 inf]", [[0.0, np.inf]]), ("1 < 2", 1.0),
])
def test_str2num_evaluates_as_matlab(text, value):
    """MATLAB's str2num evaluates '[' text ']': numbers, MATLAB's matrix rules (a sign after a
    space starts an element), arithmetic, constants and built-ins."""
    got = mlrutil.str2num(text)
    if np.ndim(value) == 0:
        assert isinstance(got, float)
        np.testing.assert_array_equal(got, value)
    else:
        assert isinstance(got, np.ndarray) and got.shape == np.shape(value)
        np.testing.assert_array_equal(got, np.asarray(value, dtype=float))


@pytest.mark.parametrize("text", [
    "", "   ", "abc", "sixty", "1 % comment", "'a'", "1i", "@sin", "sqrt (4)", "rand",
    # (refused rather than evaluated: arrays of a size given as a number, ranges)
    "ones(1e5)", "zeros(3)", "NaN(1e6)", "Inf(2)", "1:1e10", "1:3",
])
def test_str2num_gives_none_where_matlab_gives_empty_or_mrpytools_refuses(text):
    assert mlrutil.str2num(text) is None


def test_mr_str2num_does_not_evaluate_function_names():
    """mrStr2num: str2num unless a space-delimited word of the text -- lowered, with 'nan', 'inf'
    and '-' taken out -- names a function: 'pi' alone is not a number, 'pi/4' (one word) is."""
    m = mlrutil.mr_str2num
    assert m("pi") is None and m("-pi") is None and m("eps") is None and m("true") is None
    assert m("pi 2") is None and m("sqrt (4)") is None and m("x") is None
    assert m("pi/4") == np.pi / 4 and m("2*pi") == 2 * np.pi and m("sqrt(4)") == 2.0
    assert m("45+10") == 55.0 and m("30") == 30.0 and m("-7.25") == -7.25
    assert np.isnan(m("NaN")) and m("-Inf") == -np.inf and m("") is None
    np.testing.assert_array_equal(m("1 2"), [[1.0, 2.0]])
    np.testing.assert_array_equal(m("[0 inf]"), [[0.0, np.inf]])
    # str2num itself evaluates them
    assert mlrutil.str2num("pi") == np.pi and mlrutil.str2num("true") == 1.0
    # values that are not text pass through (analysis/reconcile.py's callers), and the old name
    from mrpytools.analysis.reconcile import mr_str2num
    assert mr_str2num is m and m(3.0) == 3.0 and m(None) is None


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
    # MATLAB's hist(0:10,10) is [2 1 1 1 1 1 1 1 1 1]: a value on an interior bin edge counts in
    # the bin below (hist.m shifts its edges by eps: "( ]" intervals; mlab.hist)
    assert np.allclose(centers, np.arange(0.5, 10.5, 1.0)) and cnt.sum() == 11 and cnt[0] == 2 \
        and cnt[-1] == 1
    cnt, centers = validate.matlab_hist(np.ones(5), 4)  # constant data
    assert cnt.sum() == 5 and np.allclose(centers, [-1, 0, 1, 2])


def test_isview_strips_unknown():
    v = MatStruct(**{f: None for f in validate._VIEW_REQUIRED}, bogus=1.0)
    tf, v2, unk = validate.isview(v)
    assert tf and unk == ["bogus"] and "bogus" not in v2 and v2.labelROIs == 0


def _cell1(x):
    c = np.empty((1, 1), dtype=object)
    c[0, 0] = x
    return c


def test_validators_share_big_arrays_instead_of_copying_them():
    """isanalysis/isoverlay/isroi/isbase return a new struct holding the input's own arrays (they
    used to deep-copy: ~400 MB per install or group switch for the 7T erAnal). The input struct
    itself is never changed."""
    ehdr = np.zeros((8, 8, 8, 5, 25), np.float32)
    d = _cell1(MatStruct(ehdr=ehdr))
    a = MatStruct(name="erAnal", groupName="g", d=d, params=MatStruct(scanNum=1.0), overlays=None)
    tf, a2 = validate.isanalysis(a)
    assert tf and a2 is not a and a2.d is d and a2.d[0, 0].ehdr is ehdr and a2.params is a.params
    assert "reconcileFunction" in a2 and "reconcileFunction" not in a

    data = _cell1(np.zeros((4, 5, 6)))
    o = MatStruct(groupName="g", name="r2", params=MatStruct(), range=np.array([[0.0, 1.0]]),
                  data=data)
    tf, o2 = validate.isoverlay(o)
    assert tf and o2.data is data and o2.params is o.params
    assert "colormap" in o2 and "colormap" not in o and o2.clip is not o.range

    coords = np.ones((4, 100))
    roi = MatStruct(name="r", voxelSize=np.array([[1.0, 1, 1]]), xform=np.eye(4), coords=coords,
                    bogus=1)
    tf, r2 = validate.isroi(roi)
    assert tf and r2.coords is coords and "bogus" not in r2 and "bogus" in roi
    tf, r3 = validate.isroi(MatStruct(name="r", voxelSize=1.0, xform=np.eye(4), coords=coords[:3]))
    assert r3.coords.shape == (4, 100) and coords.shape == (4, 100)      # 3 rows -> a new array

    inner = np.zeros((1, 7, 1, 3))
    vtcs = np.zeros((7, 3))
    cm = MatStruct(path="p", innerSurfaceFileName="i.off", innerCoordsFileName="Same as surface",
                   outerSurfaceFileName="o.off", outerCoordsFileName="o.off", curvFileName="c.vff",
                   anatFileName="a.hdr", innerCoords=inner, outerCoords=inner + 1, innerVtcs=vtcs,
                   outerVtcs=vtcs + 1, tris=np.array([[1.0, 2, 3]]), dims=np.array([[1.0, 7, 1]]))
    b = MatStruct(data=np.zeros((1, 7)), hdr=MatStruct(), name="s", permutationMatrix=np.eye(3),
                  coordMap=cm, type=2.0)
    tf, b2 = validate.isbase(b)
    assert tf and b2.data is b.data and b2.coordMap is not cm
    assert b2.coordMap.innerCoords is inner and b2.coordMap.innerVtcs is vtcs
    assert b2.coordMap.innerCoordsFileName == "i.off"
    assert cm.innerCoordsFileName == "Same as surface"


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


def test_base2scan_one_time_warnings_are_keyed_on_scan_group_and_base_numbers(monkeypatch):
    """oneTimeWarning is keyed like MATLAB's 'scanBaseMismatch_s_g_b'. The key used to be the
    id() of the scan and base structs, which are not kept alive: a new struct at a reused
    address could silence the warning about a different pair."""
    monkeypatch.setattr(xforms, "_warned", set())

    def warns(sp, b, key):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            xforms.base2scan(sp, b, warn_key=key)
        return [str(x.message) for x in w]

    def pair():          # the scan has a talairach transform, the base only a magnet one: CASE 2
        return _scan(np.eye(4), code=3.0, v2m=np.eye(4), v2t=np.eye(4)), _base(np.eye(4), code=1.0)

    assert len(warns(*pair(), (1, 1, 1))) == 1
    assert warns(*pair(), (1, 1, 1)) == []           # same numbers, new structs: already warned
    assert len(warns(*pair(), (2, 1, 1))) == 1       # another scan: warned, whatever the ids
    assert len(warns(*pair(), None)) == 1            # no stable key: always warns
    assert len(warns(*pair(), None)) == 1
    assert xforms._warned == {("scanBaseMismatch", 1, 1, 1), ("scanBaseMismatch", 2, 1, 1)}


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
