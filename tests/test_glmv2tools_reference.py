"""Compare ROI > Transform and Apply MotionComp Transforms with MATLAB: validation/glmv2tools_check.m
(suite 'glmv2tools' of tests/_reference.py; the tests skip while validation/reference_glmv2tools.mat
is missing). A part MATLAB could not run is skipped with its error message.

A. expandROI and divideROI on the script's synthetic ROI, with MATLAB's arithmetic
   (``matlab=True``; the fixed kernels are tested in tests/test_roi_transform.py) -- margins of 0
   and with a 0 element among them, and an ROI without voxels --, and divideROI's random
   duplication after rng(20261128,'twister') -- numpy's Mersenne twister seeded alike.
B. On the example session: getROICoordinates as transformROIs calls it, and transformROIs' eight
   cases replayed on the same view, with transform functions of MATLAB's arithmetic and the
   script's answers to the dialogs: the same ROIs installed, under the same names.
C. applyMotionCompTransform: the script's session rebuilt from the data it recorded, MATLAB's
   motion compensations (their transforms and params) beside the 'first echo' scans, applied to
   the 'second echo' scans: the warped scans (equal; slice-time correction with linear
   interpolation within 2 float32 ulp: MATLAB's interpn adds in another order), their params and
   .mat files; and interpn's 'nearest' at ties, the rule the port uses with slice-time
   correction (case 4's data test it too: a slice sampled halfway between two frames)."""

import os

import numpy as np
import pytest

from _reference import reference
from _session_factory import make_session
from mrpytools.analysis import applymotioncomp as AMC
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.roi_coords import get_roi_coordinates
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.io.tseries import load_tseries
from mrpytools.mlab import cell_items
from mrpytools.roi import transform as T

from test_applymotioncomp import add_motion_comp_scans

pytestmark = pytest.mark.matlab_reference("glmv2tools")

#: words of transformROIs' additional arguments that MATLAB's str2num evaluates by calling the
#: MATLAB function of that name (mrPyTools passes them as text)
MATLAB_FUNCTION_WORDS = ("sphere",)


@pytest.fixture(scope="module")
def ref():
    return reference("glmv2tools")


def _part(ref, name):
    part = ref[name]
    if str(part.get("error") or ""):
        pytest.skip(f"MATLAB could not run part {name}: {part.error}")
    return part


def _cells(x):
    return [] if is_empty(x) else cell_items(x)


def _text(x):
    return "" if is_empty(x) else str(x)


@pytest.fixture(autouse=True)
def _transform_table():
    saved = dict(T.TRANSFORM_FUNCTIONS)
    yield
    T.TRANSFORM_FUNCTIONS.clear()
    T.TRANSFORM_FUNCTIONS.update(saved)


def _matlab_functions():
    """expandROI and divideROI with MATLAB's arithmetic in the table (transformROIs' calls)."""
    T.register_transform_function(
        "expandROI", lambda roi, *a: T.expand_roi(roi, *a, matlab=True), replace=True)
    T.register_transform_function(
        "divideROI", lambda roi, *a: T.divide_roi(roi, *a, matlab=True), replace=True)


# ==============================================================================================
# A. the functions
# ==============================================================================================
def synthetic_roi():
    """glmv2tools_check.m section A: ndgrid(3:11,-2:6,5:10), mod(X*7+Y*3+Z*5,4)==0 | X+Y==9, the
    voxels in column-major order."""
    X, Y, Z = np.meshgrid(np.arange(3.0, 12), np.arange(-2.0, 7), np.arange(5.0, 11),
                          indexing="ij")
    sel = (np.mod(X * 7 + Y * 3 + Z * 5, 4) == 0) | (X + Y == 9)
    f = sel.ravel(order="F")
    c = np.vstack([X.ravel(order="F")[f], Y.ravel(order="F")[f], Z.ravel(order="F")[f]])
    return MatStruct(name="synA", coords=np.vstack([c, np.ones((1, c.shape[1]))]),
                     xform=np.eye(4), voxelSize=np.array([[1.0, 1.0, 1.0]]), color="red")


def test_the_synthetic_roi_is_the_scripts(ref):
    a = _part(ref, "functions")
    np.testing.assert_array_equal(synthetic_roi().coords, a.coords)


def test_expand_roi(ref, headless_ui):
    a = _part(ref, "functions")
    roi = synthetic_roi()
    for k, e in enumerate(_cells(a.expand), start=1):
        margin, kernel = np.ravel(np.asarray(e.margin, float)), str(e.kernel)
        what = f"case {k}: expandROI(roi,{margin.tolist()},'{kernel}')"
        if _text(e.error):
            with pytest.raises(Exception):
                T.expand_roi(roi, margin, kernel, matlab=True)
            continue
        got = T.expand_roi(roi, margin, kernel, matlab=True)
        if float(np.ravel(e.empty)[0]):
            assert got is None, what
        elif np.size(e.coords) == 0:                   # (MATLAB's kernel was empty)
            assert got is not None and got.coords.size == 0, what
        else:
            assert got is not None, what
            np.testing.assert_array_equal(got.coords, np.asarray(e.coords, float), err_msg=what)


def _divide_case(roi, d, rand=None):
    cut = [int(x) for x in np.ravel(d.cut)]
    match = float(np.ravel(d.match)[0])
    if _text(d.error):
        with pytest.raises(Exception):
            T.divide_roi(roi, *cut, match, rand=rand, matlab=True)
        return
    parts = T.divide_roi(roi, *cut, match, rand=rand, matlab=True)
    assert [p.name for p in parts] == [str(x) for x in _cells(d.names)], cut
    for p, c in zip(parts, _cells(d.coords)):
        if np.size(c) == 0:                            # (an ROI without voxels)
            assert p.coords.size == 0, cut
        else:
            np.testing.assert_array_equal(p.coords, np.asarray(c, float), err_msg=str(cut))


def test_divide_roi(ref, headless_ui):
    a = _part(ref, "functions")
    roi = synthetic_roi()
    roi3 = roi.copy(deep=False)
    roi3.coords = roi.coords[:3]
    for d in _cells(a.divide):
        _divide_case(roi3, d)
    assert _text(a.divideNative.error)                 # MATLAB's reshape of 4-row coordinates
    _divide_case(roi, a.divideNative)
    if "divideEmpty" in a:                             # (recorded since 2026-11-28's fixes)
        empty = roi.copy(deep=False)
        empty.name, empty.coords = "synEmpty", np.zeros((4, 0))
        _divide_case(empty, a.divideEmpty)              # six ROIs without voxels
        assert T.divide_roi(empty, 2, 3, 1) is None     # (mrPyTools: skipped, a warning)
    # matchNumberVoxels 0: numpy's RandomState(s) is MATLAB's rng(s,'twister') (s > 0)
    seed = int(np.ravel(a.rngSeed)[0])
    np.testing.assert_array_equal(np.random.RandomState(seed).random_sample(5),
                                  np.ravel(a.randFirst))
    _divide_case(roi3, a.divideRandom, rand=np.random.RandomState(seed).random_sample)


# ==============================================================================================
# B. transformROIs on the example session
# ==============================================================================================
@pytest.fixture
def example(session_dir, monkeypatch):
    from mrpytools.io.anat import load_anat
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    view_set(v, "currentROI", 1)
    load_anat(v, "anat01_mr_0050.nii")
    yield v
    close_session()


def _same(got, want, what):
    if is_empty(want):
        assert is_empty(got), what
    else:
        np.testing.assert_array_equal(np.asarray(got, float), np.asarray(want, float),
                                      err_msg=what)


@pytest.mark.session
def test_roi_coordinates_of_the_two_spaces(ref, example):
    b = _part(ref, "transformROIs")
    v = example
    assert view_get(v, "roiName", 1) == b.roiName and view_get(v, "baseName") == b.baseName
    _same(view_get(v, "roiCoords", 1), b.roiCoords, "roiCoords")
    _same(get_roi_coordinates(v, 1, None)[0], b.scanCoords, "scan space")
    _same(get_roi_coordinates(v, 1, 0, base_num=view_get(v, "currentBase"))[0], b.baseCoords,
          "base space")
    for space, getter in (("scan", lambda f: view_get(v, f)),
                          ("base", lambda f: view_get(v, f, view_get(v, "currentBase")))):
        want = b[space]
        for field, name in (("xform", "Xform"), ("sformCode", "SformCode"),
                            ("vol2mag", "Vol2mag"), ("vol2tal", "Vol2tal"),
                            ("voxelSize", "VoxelSize")):
            _same(getter(space + name), want[field], f"{space} {field}")


@pytest.mark.session
def test_transform_rois_cases(ref, example, monkeypatch):
    """The script's cases on the same view, one after the other (the ROIs each one installs are
    there for the next): the ROI names after each case and every ROI installed."""
    b = _part(ref, "transformROIs")
    v = example
    _matlab_functions()
    for k, c in enumerate(_cells(b.cases), start=1):
        if _text(c.error):
            pytest.skip(f"MATLAB case {k} failed: {c.error}")
        answers = {f: _text(c[f]) for f in ("transformFunction", "customTransformFunction",
                                             "passRoiMode", "roiSpace", "additionalArgs")}
        names = [str(x) for x in _cells(c.newNames)]
        rois = [int(x) for x in np.ravel(c.roiList)]
        monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, _x=answers, **kw: dict(_x))
        monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, _r=rois, **kw: list(_r))
        monkeypatch.setattr(mlr.ui, "ask_params",
                            lambda t, i, d, _n=names: {"roiName": _n.pop(0), "replace": 0}
                            if _n else None)
        before = int(view_get(v, "numberofROIs"))
        T.transform_rois(v)
        want_names = [str(x) for x in _cells(c.roiNames)]
        after = int(view_get(v, "numberofROIs"))
        parsed = T.parse_arguments(answers["additionalArgs"])
        words = [a for a in parsed
                 if not isinstance(a, T._Code) and a.strip() in MATLAB_FUNCTION_WORDS]
        quoted = [a for a in parsed if len(a.strip()) > 1 and a.strip()[0] == "'" and
                  a.strip()[-1] == "'"]
        if (words or quoted) and len(want_names) == before and after > before:
            # MATLAB's str2num called the function the word names (sphere): expandROI got a
            # matrix as its kernel and failed; or str2num gave [] for quoted text, which
            # parseArguments quoted once more and the call could not parse -- a warning, nothing
            # installed either way; mrPyTools passes the text (docs/differences.md). The ROIs it
            # installed go again.
            view_set(v, "deleteROI", list(range(before + 1, after + 1)))
            continue
        assert view_get(v, "roiNames") == want_names, f"case {k}"
        installed = list(range(before + 1, after + 1))
        want = _cells(c.rois)
        assert len(installed) == len(want), f"case {k}"
        for n, w in zip(installed, want):
            got = view_get(v, "roi", n)
            assert got.name == w.name
            for field in ("coords", "xform", "sformCode", "voxelSize", "vol2mag", "vol2tal"):
                _same(got[field], w[field], f"case {k} {w.name} {field}")


# ==============================================================================================
# C. applyMotionCompTransform
# ==============================================================================================
def _cmp_params(got, want, what):
    """The five fields of applyMotionCompTransform's params and its paramInfo (the dialog's three
    rows: name, popup list, type, help)."""
    for f in ("motionCorrectedGroupName", "targetsGroupName", "destinationGroupName"):
        assert str(got[f]) == str(want[f]), f"{what}: {f}"
    for f in ("motionCorrectedScanList", "targetScanList"):
        np.testing.assert_array_equal(np.ravel(np.asarray(got[f], float)),
                                      np.ravel(np.asarray(want[f], float)), err_msg=f"{what} {f}")
    if "paramInfo" in want:
        g_rows, w_rows = _cells(got.paramInfo), _cells(want.paramInfo)
        assert len(g_rows) == len(w_rows), what
        for g, w in zip(g_rows, w_rows):
            g, w = _cells(g), _cells(w)
            assert str(g[0]) == str(w[0]) and str(g[2]) == str(w[2]) and str(g[3]) == str(w[3])
            assert [str(x) for x in _cells(g[1])] == [str(x) for x in _cells(w[1])], what


def _cmp_data(got, want, interp_stc, what):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    assert got.shape == want.shape, what
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{what}: NaN pattern"
    f = np.isfinite(want)
    if interp_stc:
        np.testing.assert_array_max_ulp(got[f], want[f], maxulp=2)
    else:
        np.testing.assert_array_equal(got[f], want[f], err_msg=what)


def test_apply_motion_comp_transform(ref, tmp_path, headless_ui, monkeypatch):
    m = _part(ref, "applyMotionComp")
    raw = [np.asarray(x, np.float32) for x in _cells(m.raw)]
    descriptions = ["echo1 run1", "echo1 run2", "echo2 run1", "echo2 run2"]
    prefs = ref.prefs
    from mrpytools.core import prefs as P
    from mrpytools.core import viewget_session as VS
    real = P.get_pref
    mine = {"site": _text(prefs.site) or "NYU",
            "defaultPrecision": _text(prefs.defaultPrecision) or "double",
            "niftiFileExtension": _text(prefs.niftiFileExtension) or ".img"}
    pref = lambda name: mine[name] if name in mine else real(name)    # noqa: E731
    for mod in (VS, AMC):
        monkeypatch.setattr(mod, "get_pref", pref)
    monkeypatch.setattr("mrpytools.io.tseries.get_pref", pref)
    v = make_session(str(tmp_path / "s"), raw, junk=0, tr=1.5, pix=(2.0, 2.0, 3.0),
                     descriptions=descriptions)
    try:
        np.testing.assert_array_equal(view_get(v, "scanSform", 3), np.asarray(m.xform, float))
        np.testing.assert_array_equal(np.ravel(view_get(v, "sliceTimes", 3, 1)),
                                      np.ravel(m.sliceTimes))
        # the dialogs as the script's stand-ins answer them: the defaults, the lists given
        monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: pre)
        for k, c in enumerate(_cells(m.cases), start=1):
            if _text(c.error):
                pytest.skip(f"MATLAB could not run case {k}: {c.error}")
            transforms = [[np.asarray(t, float) for t in _cells(x)] for x in _cells(c.transforms)]
            motion = _cells(c.motionParams)
            add_motion_comp_scans(v, [1, 2], transforms, motion)
            mc_scans = [int(x) for x in np.ravel(c.motionCompScans)]
            assert mc_scans == [2 * k - 1, 2 * k]
            params = MatStruct(motionCorrectedGroupName="MotionComp", targetsGroupName="Raw",
                               destinationGroupName="Applied",
                               motionCorrectedScanList=np.array([mc_scans], float),
                               targetScanList=np.array([[3.0, 4.0]]))
            out = AMC.apply_motion_comp_transform(v, params, ask=True)
            _cmp_params(out, c.paramsOut, f"case {k} params")
            g = view_get(v, "groupNum", "Applied")
            assert int(view_get(v, "nScans", g)) == int(np.ravel(c.appliedScans)[-1])
            stc = bool(np.ravel(c.sliceTimeCorrection)[0])
            linear_stc = stc and str(c.interpMethod) == "linear"
            for i, sc in enumerate(int(x) for x in np.ravel(c.appliedScans)):
                what = f"case {k} (stc {int(stc)}, {c.interpMethod}) scan {sc}"
                _cmp_data(load_tseries(v, sc, None, None, None, None, "single", g),
                          _cells(c.warped)[i], linear_stc, what)
                sp, want = view_get(v, "scanParams", sc, g), _cells(c.scanParams)[i]
                assert sp.description == want.description, what
                for f in ("originalFileName", "originalGroupName"):
                    assert [str(x) for x in _cells(sp[f])] == \
                        [str(x) for x in _cells(want[f])], f"{what} {f}"
                for f in ("junkFrames", "nFrames", "totalFrames"):
                    assert float(np.ravel(sp[f])[0]) == float(np.ravel(want[f])[0]), what
                np.testing.assert_array_equal(sp.niftiHdr.qform44, want.qform44, err_msg=what)
                np.testing.assert_array_equal(sp.niftiHdr.sform44, want.sform44, err_msg=what)
                side, want_side = view_get(v, "params", sc, g), _cells(c.sidecar)[i]
                assert side.evalstr == want_side.evalstr, what
                assert side.tseriesFileName == sp.fileName
                assert want_side.tseriesFileName == want.fileName
                for t, w in zip(_cells(side.transforms), _cells(want_side.transforms)):
                    np.testing.assert_array_equal(t, w, err_msg=what)
                _cmp_params(side.params, want_side.params, f"{what} .mat params")
        # scans without transforms: skipped, nothing added
        sk = m.skipped
        if not _text(sk.error):
            g = view_get(v, "groupNum", "Applied")
            n = int(view_get(v, "nScans", g))
            assert n == int(np.ravel(sk.nBefore)[0])
            assert AMC.apply_motion_comp_transform(v, MatStruct(
                motionCorrectedGroupName="Raw", targetsGroupName="Raw",
                destinationGroupName="Applied", motionCorrectedScanList=1.0,
                targetScanList=3.0), ask=True) is None
            assert int(view_get(v, "nScans", g)) == int(np.ravel(sk.nAfter)[0]) == n
    finally:
        close_session()


def test_interpn_nearest_at_ties(ref):
    """interpn's 'nearest' as warpAffineInterp3 calls it, at points halfway between two samples:
    MATLAB's values are those of the rule the port uses (analysis/applymotioncomp.py
    warp_affine_interp3_frames, checked against the same rule in tests/test_applymotioncomp.py)
    -- the sample at floor(c + 0.5) on every axis (ties up), NaN outside [1, n]."""
    m = _part(ref, "applyMotionComp")
    if "nearestTies" not in m:
        pytest.skip("the reference predates the nearestTies record: run glmv2tools_check again")
    t = m.nearestTies
    if _text(t.error):
        pytest.skip(f"MATLAB could not run the interpn probe: {t.error}")
    vol, q = np.asarray(t.volume, float), np.asarray(t.q, float)
    want = []
    for point in q.T:
        if all(1 <= c <= n for c, n in zip(point, vol.shape)):
            want.append(vol[tuple(int(np.floor(c + 0.5)) - 1 for c in point)])
        else:
            want.append(np.nan)
    np.testing.assert_array_equal(np.ravel(np.asarray(t["values"], float)), want)
