"""loadROITSeries (io/roitseries.py), getArgs (core/getargs.py), getROICoordinates' struct form and
getROICoordinatesMatching (core/roi_coords.py) on a synthetic session.

The session: three Raw scans of different geometry -- scan 1 10 x 8 x 6 voxels of 2 x 2 x 3 mm,
12 frames, one junk frame, voxel (7,4,2) NaN in frame 5; scan 2 8 x 7 x 5 voxels of 2.5 x 2.5 x
3.5 mm with a shifted sform, 10 frames, voxel (5,4,2) NaN in every frame (so scan2scan from scan
1 is no identity: matched voxels repeat, and those at x = 1 fall outside); scan 3 as scan 1
shifted one voxel in x --, a group MotionComp holding a copy of scan 1 (saveNewTSeries), the
ROIs lV1, rV1, edge, far and empty loaded in the view (in scan 1's voxels), and ROI files in
ROIs/ (one holding two ROI variables named otherwise than their variables, one an lV1 with other
voxels, one with a variable that is no struct) and one in the session folder (the current
folder). Every value of a voxel is ``1000*scan + 100*x + 10*y + z + frame/100`` (float32), so
each row of tSeries says where it came from."""

import inspect
import os

import numpy as np
import pytest

from mrpytools.core.getargs import get_args, parse_args
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mlrutil import disppercent_time
from mrpytools.core.mrinit import mr_init
from mrpytools.core.prefs import set_pref
from mrpytools.core.roi_coords import (get_roi_coordinates, get_roi_coordinates_matching,
                                       getROICoordinatesMatching)
from mrpytools.core.validate import isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile, nifti
from mrpytools.io import roitseries as R
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.io.roitseries import OUTPUT_FIELDS, load_roi_tseries, loadROITSeries
from mrpytools.io.tseries import save_new_tseries_file

S1 = np.array([[2.0, 0, 0, -10], [0, 2, 0, -8], [0, 0, 3, -9], [0, 0, 0, 1]])
S2 = np.array([[2.5, 0, 0, -7], [0, 2.5, 0, -10], [0, 0, 3.5, -7.5], [0, 0, 0, 1]])
S3 = S1.copy()
S3[0, 3] = -8.0
#: (dims, frames, sform, NaN voxels (x, y, z, frame or None for every frame))
SCANS = [((10, 8, 6), 12, S1, [(7, 4, 2, 5)]), ((8, 7, 5), 10, S2, [(5, 4, 2, None)]),
         ((10, 8, 6), 12, S3, [])]
JUNK = [1, 0, 0]
DATE = "05-Dec-2026 12:00:00"
TOOK = r"took \d+ secs \d+ ms"


def _data(k):
    dims, frames, _, nans = SCANS[k - 1]
    x, y, z, t = np.meshgrid(*[np.arange(1, n + 1) for n in (*dims, frames)], indexing="ij")
    d = (1000 * k + 100 * x + 10 * y + z + t / 100.0).astype(np.float32)
    for a, b, c, f in nans:
        if f is None:
            d[a - 1, b - 1, c - 1, :] = np.nan
        else:
            d[a - 1, b - 1, c - 1, f - 1] = np.nan
    return d


def _write_run(path, k):
    dims, frames, sform, _ = SCANS[k - 1]
    pd = np.ones((8, 1))
    pd[1:4, 0] = np.abs(np.diag(sform)[:3])
    pd[4, 0] = 1.5
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=sform, qform_code=1.0, sform44=sform,
                  sform_code=1.0)
    nifti.write_nifti(path, _data(k), h, "float32")


def _roi(name, xs, ys, zs, xform=S1):
    coords = np.array([[x, y, z, 1.0] for x in xs for y in ys for z in zs], dtype=float).T \
        if len(xs) else np.zeros((4, 0))
    return isroi(MatStruct(name=name, viewType="Volume", color="blue", coords=coords,
                           xform=xform, voxelSize=np.array([[2.0, 2.0, 3.0]]), sformCode=1.0,
                           date=DATE))[1]


LV1 = dict(xs=range(6, 9), ys=range(3, 6), zs=range(2, 4))        # 18 voxels, (7,4,2) NaN in 1
RV1 = dict(xs=range(1, 4), ys=range(6, 9), zs=range(4, 7))        # 27 voxels, x = 1 at the edge


def _view_rois():
    return [_roi("lV1", **LV1), _roi("rV1", **RV1), _roi("edge", range(9, 12), [1, 2], [1]),
            _roi("far", [50], [50], [50]), _roi("empty", [], [], [])]


@pytest.fixture
def ses(tmp_path, monkeypatch):
    root = str(tmp_path / "s")
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    for k in (1, 2, 3):
        _write_run(os.path.join(ts, f"run{k:02d}.nii"), k)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    gp.update(description=["one", "two", "three"], junkFrames=JUNK,
              nFrames=[f - j for (_, f, _, _), j in zip(SCANS, JUNK)])
    mr_init(sp, gp, home_dir=root)
    open_session(root)
    v = new_view()
    view_set(v, "newGroup", "MotionComp")
    view_set(v, "curGroup", 2)
    save_new_tseries_file(v, os.path.join(ts, "run01.nii"),
                          MatStruct(fileName="mc01.nii", junkFrames=0.0, description="mc"))
    view_set(v, "curGroup", 1)
    view_set(v, "curScan", 1)
    for r in _view_rois():
        view_set(v, "newROI", r)
    rd = os.path.join(root, "ROIs")
    os.makedirs(rd, exist_ok=True)
    matfile.savemat(os.path.join(rd, "lV1.mat"), {"lV1": _roi("lV1", [2, 3], [2, 3], [2])})
    matfile.savemat(os.path.join(rd, "onlyfile.mat"),
                    {"onlyfile": _roi("onlyfile", [4, 5], [4, 5], [3])})
    matfile.savemat(os.path.join(rd, "two.mat"), {"roiA": _roi("alpha", [2, 3], [2], [2]),
                                                  "roiB": _roi("beta", [8], [7, 8], [5])})
    matfile.savemat(os.path.join(rd, "cwdroi.mat"), {"cwdroi": _roi("cwdroi", [1], [1], [1])})
    matfile.savemat(os.path.join(root, "cwdroi.mat"), {"cwdroi": _roi("cwdroi", [2], [2], [2])})
    matfile.savemat(os.path.join(rd, "notroi.mat"), {"params": MatStruct(a=1.0)})
    matfile.savemat(os.path.join(rd, "mixed.mat"), {"good": _roi("good", [3], [3], [3]),
                                                    "junk": 5.0})
    monkeypatch.chdir(root)
    yield v, root
    mlr.reset()


def _rows(k, coords):
    """The data of scan k at coords (3 or 4 x n, 1-based) as loadROITSeries' rows (double)."""
    d = _data(k)
    c = np.asarray(coords, dtype=int)
    return d[c[0] - 1, c[1] - 1, c[2] - 1, :].astype(np.float64)


def _said(headless_ui, start=0):
    return list(headless_ui.messages[start:])


def _took(line, name, group, scan):
    """disppercent's last line as mgl's disppercent leaves it in a terminal ('<message>: took
    ...'; his MATLAB's, 2026-12-05: mgl/utils comes before mrTools' own on the lab's path)."""
    import re
    return re.fullmatch(rf"\(loadROITSeries\) Loading tSeries for {name} from {group}: {scan}: "
                        + TOOK, line) is not None


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


# ==============================================================================================
# help, view
# ==============================================================================================
def test_no_arguments_prints_the_help(capsys):
    assert load_roi_tseries() == []
    out = capsys.readouterr().out
    assert out.strip() == inspect.getdoc(load_roi_tseries).strip()
    assert loadROITSeries is load_roi_tseries
    for words in ("Arguments", "Options", "Returns", "Messages", "Examples",
                  "Differences from MATLAB", "See also", "keepNAN", "matchScanNum",
                  "matchGroupNum", "straightXform", "loadType", "matlab=True"):
        assert words in out, words


def test_a_view_that_is_not_valid(ses, headless_ui):
    v, _ = ses
    assert load_roi_tseries(MatStruct(a=1.0), "lV1") == []
    assert load_roi_tseries(1, "lV1") == []                     # (a view number: MATLAB too)
    assert headless_ui.messages[-2:] == ["(loadROITSeries) Passed in view is not valid"] * 2


def test_no_view_makes_a_new_one(ses):
    v, _ = ses
    n = len(mlr.views)
    r = load_roi_tseries(None, "onlyfile", 1, 1)      # (a new view has no ROI: from the file)
    assert len(mlr.views) == n + 1 and r.name == "onlyfile" and r.n == 4


# ==============================================================================================
# the ROI forms
# ==============================================================================================
def test_a_loaded_roi_by_name(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1)
    src = view_get(v, "roi", 1)
    assert r.fieldnames == src.fieldnames + list(OUTPUT_FIELDS)
    for f in src.fieldnames:
        if isinstance(src[f], np.ndarray):
            _same(r[f], src[f])
            assert r[f] is not src[f]                   # (a copy: rois{end+1} = roi.(name))
        else:
            assert r[f] == src[f]
    want, s2r = get_roi_coordinates(v, 1, 1, 1)
    keep = ~((want[0] == 7) & (want[1] == 4) & (want[2] == 2))      # the NaN voxel removed
    _same(r.scanCoords, want[:, keep])
    _same(r.tSeries, _rows(1, want[:, keep]))
    assert r.tSeries.dtype == np.float64 and r.tSeries.shape == (17, 12)   # (every frame)
    np.testing.assert_allclose(r.scan2roi, s2r)
    np.testing.assert_allclose(r.scan2roi, np.eye(4), atol=1e-12)
    assert (r.scanNum, r.groupNum, r.n) == (1.0, 1.0, 17.0)
    assert r.concatInfo is None and r.framePeriod == 1.5 and r.nFrames == 11.0
    said = _said(headless_ui, n0)
    assert len(said) == 2 and _took(said[0], "lV1", "Raw", 1)
    assert said[1] == ("(loadROITSeries) Deleted 1/18 (5.56%) voxels with NaNs in timeseries in "
                       "ROI lV1 Raw:1.")


def test_keep_nan(ses, headless_ui):
    v, _ = ses
    r = load_roi_tseries(v, "lV1", 1, 1, "keepNAN", True)
    want, _ = get_roi_coordinates(v, 1, 1, 1)
    _same(r.scanCoords, want)
    assert r.n == 18 and np.isnan(r.tSeries).sum() == 1
    np.testing.assert_array_equal(r.tSeries, _rows(1, want))
    assert headless_ui.messages[-1] == ("(loadROITSeries) lV1 Raw:1 has 1/18 (5.56%) voxels with "
                                        "NaNs in timeseries")


@pytest.mark.parametrize("precision", ["double", "single"])
def test_block_and_vox_give_the_same_values(ses, precision):
    """'block' and 'vox' read the same values; 'block' is double whatever defaultPrecision
    (nan(n, frames)), 'vox' loadTSeries' class."""
    v, _ = ses
    set_pref("defaultPrecision", precision)
    for name, scan in (("lV1", 1), ("lV1", 2), ("rV1", 3), ("edge", 1)):
        for keep in (False, True):
            b = load_roi_tseries(v, name, scan, 1, keep_nan=keep)
            x = load_roi_tseries(v, name, scan, 1, load_type="vox", keep_nan=keep)
            np.testing.assert_array_equal(b.tSeries, x.tSeries.astype(np.float64))
            _same(b.scanCoords, x.scanCoords)
            assert b.tSeries.dtype == np.float64
            assert x.tSeries.dtype == (np.float32 if precision == "single" else np.float64)
            _same(b.tSeries, _rows(scan, b.scanCoords))


def test_load_type_none(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1, "loadType=none")
    assert "tSeries" not in r and r.n == 18                 # (no NaN rule: all voxels)
    _same(r.scanCoords, get_roi_coordinates(v, 1, 1, 1)[0])
    said = _said(headless_ui, n0)
    assert _took(said[0], "lV1", "Raw", 1)
    assert said[1:] == ["(loadROITSeries) Not loading time series (loadType=none)"]
    # an ROI without voxels has tSeries [] even with 'none' (the empty branch comes first)
    e = load_roi_tseries(v, "far", 1, 1, load_type="none")
    assert "tSeries" in e and e.tSeries is None and e.n == 0


def test_numbers(ses, headless_ui):
    v, _ = ses
    r = load_roi_tseries(v, 2, 1, 1)
    assert r.name == "rV1" and r.n == 27
    both = load_roi_tseries(v, [1, 2], 1, 1)
    assert [x.name for x in both] == ["lV1", "rV1"]
    # a numpy vector is several numbers (MATLAB fails: [1 2] < 1 in ||)
    vec = load_roi_tseries(v, np.array([2, 1]), 1, 1)
    assert [x.name for x in vec] == ["rV1", "lV1"]
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, 9, 1, 1) == []
    assert load_roi_tseries(v, 0, 1, 1) == []
    assert load_roi_tseries(v, 1.5, 1, 1) == []              # (MATLAB: index error)
    assert load_roi_tseries(v, float("nan"), 1, 1) == []     # (MATLAB: index error)
    assert _said(headless_ui, n0) == [
        "(loadROITSeries) No ROI number 9 (number of ROIs = 5)",
        "(loadROITSeries) No ROI number 0 (number of ROIs = 5)",
        "(loadROITSeries) No ROI number 1.500000e+00 (number of ROIs = 5)",
        "(loadROITSeries) No ROI number NaN (number of ROIs = 5)"]


def test_files(ses, headless_ui):
    v, root = ses
    rd = os.path.join(root, "ROIs")
    import pathlib
    for name in ("onlyfile", "onlyfile.mat", os.path.join(rd, "onlyfile"),
                 os.path.join(rd, "onlyfile.mat"), os.path.join("ROIs", "onlyfile"),
                 pathlib.Path(rd) / "onlyfile.mat"):
        r = load_roi_tseries(v, name, 1, 1)
        assert r.name == "onlyfile" and r.n == 4, name
        _same(r.scanCoords, [[4, 4, 5, 5], [4, 5, 4, 5], [3, 3, 3, 3]])
    # every variable of the file is an ROI, named by its own name field (not the variable's)
    ab = load_roi_tseries(v, "two", [1, 3], 1)
    assert [(x.name, x.scanNum) for x in ab] == [("alpha", 1.0), ("alpha", 3.0), ("beta", 1.0),
                                                 ("beta", 3.0)]
    # the struct as the file holds it (its fields, its order)
    stored = matfile.loadmat(os.path.join(rd, "two.mat"))["roiA"]
    assert ab[0].fieldnames == stored.fieldnames + list(OUTPUT_FIELDS)
    # a file in the current folder wins over the ROI folder's
    c = load_roi_tseries(v, "cwdroi", 1, 1)
    _same(c.scanCoords, [[2], [2], [2]])
    # nothing was added to the view
    assert view_get(v, "roiNames") == ["lV1", "rV1", "edge", "far", "empty"]


def test_a_file_that_is_not_found(ses, headless_ui):
    v, root = ses
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, "nosuch", 1, 1) == []
    said = _said(headless_ui, n0)
    assert said[0] == f"(loadROITSeries) Could not find roi {os.path.join(root, 'ROIs', 'nosuch')}"
    listed = " ".join(said[1:]).split()
    assert listed == sorted(f for f in os.listdir(os.path.join(root, "ROIs")) if f.endswith(".mat"))


def test_a_name_with_another_extension(ses, headless_ui):
    """'onlyfile.5': looked for as onlyfile.5.mat (port). MATLAB's stripext takes any extension
    off: onlyfile.mat is not in the current folder, so it pastes the ROI directory on and loads
    ROIs/onlyfile.mat -- another ROI, silently (matlab=True); with onlyfile.mat in the current
    folder it keeps 'onlyfile.5' and its load('onlyfile.5') fails ('Could not read' here)."""
    v, root = ses
    rd = os.path.join(root, "ROIs")
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, "onlyfile.5", 1, 1) == []
    assert _said(headless_ui, n0)[0] == ("(loadROITSeries) Could not find roi "
                                         f"{os.path.join(rd, 'onlyfile.5')}")
    m = load_roi_tseries(v, "onlyfile.5", 1, 1, matlab=True)            # (MATLAB's onlyfile)
    assert m.name == "onlyfile" and m.n == 4
    # a file named with the extension: found by the port, not by MATLAB's lookup
    matfile.savemat(os.path.join(rd, "dotted.5.mat"), {"d": _roi("dotted", [3], [3], [3])})
    assert load_roi_tseries(v, "dotted.5", 1, 1).name == "dotted"
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, "dotted.5", 1, 1, matlab=True) == []
    assert _said(headless_ui, n0)[0] == ("(loadROITSeries) Could not find roi "
                                         f"{os.path.join(rd, 'dotted')}")
    # onlyfile.mat in the current folder: MATLAB keeps the name and load('onlyfile.5') fails
    matfile.savemat(os.path.join(root, "onlyfile.mat"), {"o": _roi("cwd", [1], [1], [1])})
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, "onlyfile.5", 1, 1, matlab=True) == []
    assert _said(headless_ui, n0)[0].startswith("(loadROITSeries) Could not read onlyfile.5: ")
    assert _stripext_cases() == [("V1.5", "V1"), ("a/b.c/d", "a/b.c/d"), ("x.y.mat", "x.y"),
                                 ("noext", "noext"), (".hidden", "")]


def _stripext_cases():
    """MATLAB's stripext.m (matlab=True) on a few names."""
    return [(n, R._stripext(n, True)) for n in ("V1.5", "a/b.c/d", "x.y.mat", "noext", ".hidden")]


def test_a_path_whose_last_part_names_a_loaded_roi(ses, tmp_path, monkeypatch):
    """MATLAB checks getLastDir(name) but looks the whole name up (viewGet roiNum of a path: [],
    then an error), whether or not the file exists. Here: the file <path>.mat when MATLAB's
    two checks find it (as given, then in the ROI directory), else the loaded ROI; a bare name
    is the loaded ROI (MATLAB's case), also when a file of that name exists."""
    v, root = ses
    loaded = get_roi_coordinates(v, 1, 1, 1)[0]
    in_file = [[2, 2, 3, 3], [2, 3, 2, 3], [2, 2, 2, 2]]           # (ROIs/lV1.mat's voxels)
    for name in (os.path.join(root, "ROIs", "lV1"), os.path.join(root, "ROIs", "lV1.mat"),
                 os.path.join("ROIs", "lV1")):
        r = load_roi_tseries(v, name, 1, 1, keep_nan=True)
        _same(r.scanCoords, in_file)
    # another session's file: that file, not the view's lV1
    other = tmp_path / "other" / "ROIs"
    other.mkdir(parents=True)
    matfile.savemat(str(other / "lV1.mat"), {"lV1": _roi("lV1", [9], [7], [5])})
    o = load_roi_tseries(v, str(other / "lV1"), 1, 1)
    _same(o.scanCoords, [[9], [7], [5]])
    # a path to no file: the loaded ROI
    gone = load_roi_tseries(v, str(tmp_path / "nowhere" / "lV1"), 1, 1, keep_nan=True)
    _same(gone.scanCoords, loaded)
    # a bare name: the loaded ROI, also with lV1.mat in the current folder
    matfile.savemat(os.path.join(root, "lV1.mat"), {"lV1": _roi("lV1", [9], [7], [5])})
    _same(load_roi_tseries(v, "lV1", 1, 1, keep_nan=True).scanCoords, loaded)
    assert view_get(v, "roiNames") == ["lV1", "rV1", "edge", "far", "empty"]


def test_structs_and_the_view_untouched(ses):
    v, _ = ses
    before = [view_get(v, "roi", n) for n in range(1, 6)]
    s = _roi("structroi", [4], [4, 5], [2])
    r = load_roi_tseries(v, s, 1, 1)
    assert r.name == "structroi" and r.n == 2 and "scanNum" not in s     # (s not changed)
    assert r.fieldnames == s.fieldnames + list(OUTPUT_FIELDS)
    # a struct with the name of a loaded ROI: its own voxels; the loaded lV1 stays
    other = _roi("lV1", [2], [2], [2])
    o = load_roi_tseries(v, other, 1, 1)
    _same(o.scanCoords, [[2], [2], [2]])
    assert view_get(v, "roiNames") == ["lV1", "rV1", "edge", "far", "empty"]
    assert all(view_get(v, "roi", n) is before[n - 1] for n in range(1, 6))
    # a struct array: each of its ROIs (the view's own ROIs here)
    every = load_roi_tseries(v, v.s.ROIs, 1, 1, load_type="none")
    assert [x.name for x in every] == ["lV1", "rV1", "edge", "far", "empty"]
    assert [x.n for x in every] == [18, 27, 4, 0, 0]
    # ... also inside a list (MATLAB fails on both)
    mixed = load_roi_tseries(v, [v.s.ROIs, "onlyfile"], 1, 1, load_type="none")
    assert [x.name for x in mixed] == ["lV1", "rV1", "edge", "far", "empty", "onlyfile"]


def test_the_result_is_a_copy(ses):
    """MATLAB returns copies (rois{end+1} = roi.(name)): editing a result -- its arrays in
    place too -- changes neither the view's ROI nor the struct passed, nor the other results."""
    v, _ = ses
    r = load_roi_tseries(v, "lV1", 1, 1)
    r.coords[0, 0] = 99.0
    r.xform[0, 0] = 99.0
    r.voxelSize[0, 0] = 99.0
    r.name = "changed"
    roi = view_get(v, "roi", 1)
    assert roi.coords[0, 0] == 6.0 and roi.xform[0, 0] == 2.0 and roi.voxelSize[0, 0] == 2.0
    assert roi.name == "lV1"
    s = _roi("structroi", [4], [4, 5], [2])
    before = s.coords.copy()
    both = load_roi_tseries(v, s, [1, 3], 1)
    both[0].coords[:] = 0.0
    _same(s.coords, before)
    _same(both[1].coords, before)


def test_a_file_variable_holding_a_struct_array(ses, headless_ui):
    """A variable of an ROI file that holds a struct array: each of its ROIs, as a struct array
    passed in (MATLAB fails on both: rois{end}.scanNum = ... on a struct array, fixBadChars of
    several names); an empty one gives the line for a variable that is no ROI."""
    v, root = ses
    arr = MatStructArray([_roi("p", [2], [2], [2]), _roi("q", [3], [3], [3])])
    path = os.path.join(root, "ROIs", "arr.mat")
    matfile.savemat(path, {"rois": arr, "single": _roi("s", [4], [4], [2]),
                           "none": MatStructArray([], fieldnames=["name"])})
    n0 = len(headless_ui.messages)
    got = load_roi_tseries(v, "arr", [1, 3], 1)
    assert [(r.name, r.scanNum, r.n) for r in got] == [
        ("p", 1.0, 1.0), ("p", 3.0, 1.0), ("q", 1.0, 1.0), ("q", 3.0, 1.0), ("s", 1.0, 1.0),
        ("s", 3.0, 1.0)]
    _same(got[2].scanCoords, [[3], [3], [3]])
    assert f"(loadROITSeries) Variable none of {path} is no ROI struct: ignored" in \
        _said(headless_ui, n0)


def test_an_roi_named_with_one_character(ses, headless_ui):
    """MATLAB's getROICoordinates installs the struct and looks its number up by name; viewGet
    roiNum takes 'a' as the number 97 (no such ROI) and getRoiNum falls back to the current
    ROI: its voxels (in the GUI), or none -- n = 0, no message -- in a view without one. Fixed
    by default (the ROI's own voxels); matlab=True reproduces MATLAB. The view never changes."""
    v, _ = ses
    names = ["lV1", "rV1", "edge", "far", "empty"]
    a = _roi("a", [4], [4], [2])
    r = load_roi_tseries(v, a, 1, 1)
    assert r.n == 1
    _same(r.scanCoords, [[4], [4], [2]])
    assert view_get(v, "currentROI") is None                  # (a script's view)
    n0 = len(headless_ui.messages)
    m = load_roi_tseries(v, a, 1, 1, matlab=True)
    assert (m.name, m.n, m.scanCoords, m.scan2roi, m.tSeries) == ("a", 0.0, None, None, None)
    assert _said(headless_ui, n0) == []
    # with a current ROI (the GUI): that ROI's voxels, under the name 'a'
    view_set(v, "curROI", 2)
    g = load_roi_tseries(v, a, 1, 1, keep_nan=True, matlab=True)
    rv1 = load_roi_tseries(v, "rV1", 1, 1, keep_nan=True)
    assert g.name == "a" and g.n == rv1.n == 27
    _same(g.scanCoords, rv1.scanCoords)
    _same(g.tSeries, rv1.tSeries)
    np.testing.assert_allclose(g.scan2roi, rv1.scan2roi)
    # matching: the current ROI's voxels in the match scan
    gm = load_roi_tseries(v, a, 2, 1, match_scan_num=1, load_type="none", matlab=True)
    _same(gm.scanCoords, load_roi_tseries(v, "rV1", 2, 1, match_scan_num=1,
                                          load_type="none").scanCoords)
    # several ROIs selected: the first (MATLAB then fails in viewGet scan2roi)
    v.s.curROI = np.array([[3.0, 1.0]])
    _same(load_roi_tseries(v, a, 1, 1, load_type="none", matlab=True).scanCoords,
          load_roi_tseries(v, "edge", 1, 1, load_type="none").scanCoords)
    # a loaded ROI named 'a', by number: installed in its own place, so as the current ROI
    # its own voxels, otherwise the current ROI's
    view_set(v, "newROI", _roi("a", [5], [5], [3]))
    view_set(v, "curROI", 6)
    _same(load_roi_tseries(v, 6, 1, 1, matlab=True).scanCoords, [[5], [5], [3]])
    _same(load_roi_tseries(v, a, 1, 1, matlab=True).scanCoords, [[4], [4], [2]])
    view_set(v, "curROI", 1)
    _same(load_roi_tseries(v, 6, 1, 1, load_type="none", matlab=True).scanCoords,
          load_roi_tseries(v, "lV1", 1, 1, load_type="none").scanCoords)
    _same(load_roi_tseries(v, 6, 1, 1).scanCoords, [[5], [5], [3]])
    # given as text, a one-character name is looked for as a file (viewGet roiNum: kept)
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, "a", 1, 1) == []
    assert _said(headless_ui, n0)[0].startswith("(loadROITSeries) Could not find roi ")
    assert view_get(v, "roiNames") == names + ["a"]


def test_a_struct_that_is_no_roi(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, MatStruct(name="bad", foo=1.0), 1, 1)
    assert (r.n, r.tSeries, r.scanCoords, r.scan2roi) == (0.0, None, None, None)
    assert r.fieldnames == ["name", "foo"] + list(OUTPUT_FIELDS)
    assert _said(headless_ui, n0) == ["(getROICoordinates) Invalid ROI passed in"]
    # without a name (MATLAB fails at roi.(fixBadChars(roiname{roinum}.name)))
    r2 = load_roi_tseries(v, MatStruct(foo=1.0), 1, 1)
    assert r2.n == 0.0


def test_rois_without_voxels(ses):
    v, _ = ses
    e = load_roi_tseries(v, "empty", 1, 1)                     # no coordinates at all
    assert (e.n, e.tSeries, e.scanCoords, e.scan2roi) == (0.0, None, None, None)
    f = load_roi_tseries(v, "far", 1, 1)                       # every voxel outside the scan
    assert f.scanCoords.shape == (3, 0) and f.n == 0.0 and f.tSeries is None
    np.testing.assert_allclose(f.scan2roi, np.eye(4), atol=1e-12)
    g = load_roi_tseries(v, "edge", 1, 1)                      # x = 11 outside scan 1
    assert g.n == 4 and g.scanCoords[0].max() == 10


def test_a_file_with_a_variable_that_is_no_struct(ses, headless_ui):
    v, root = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "mixed", 1, 1)               # (MATLAB fails at the number 5)
    assert r.name == "good" and r.n == 1
    path = os.path.join(root, "ROIs", "mixed.mat")
    assert f"(loadROITSeries) Variable junk of {path} is no ROI struct: ignored" in \
        _said(headless_ui, n0)
    p = load_roi_tseries(v, "notroi", 1, 1)              # a struct that is no ROI: n = 0
    assert p.n == 0 and headless_ui.messages[-1] == "(getROICoordinates) Invalid ROI passed in"


def test_entries_that_are_nothing(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    got = load_roi_tseries(v, ["lV1", None, True, ["rV1"]], 1, 1, load_type="none")
    assert got.name == "lV1"
    assert [m for m in _said(headless_ui, n0) if "Entry" in m] == [
        f"(loadROITSeries) Entry {k} of the ROI list is no ROI name, number or struct: ignored"
        for k in (2, 3, 4)]


def test_several_structs_matlab_repeats_the_rois_before(ses):
    """MATLAB's struct branch adds to the variable that holds the previous entry's ROIs
    (loadROITSeries.m:128-137: no clear roi): fixed by default, matlab=True reproduces it."""
    v, _ = ses
    s1, s2 = _roi("s1", [4], [4], [2]), _roi("s2", [5], [5], [3])
    names = lambda rois: [r.name for r in rois]                       # noqa: E731
    assert names(load_roi_tseries(v, [s1, s2], 1, 1)) == ["s1", "s2"]
    assert names(load_roi_tseries(v, [s1, s2], 1, 1, matlab=True)) == ["s1", "s1", "s2"]
    assert names(load_roi_tseries(v, ["lV1", s2], 1, 1, matlab=True)) == ["lV1", "lV1", "s2"]
    assert names(load_roi_tseries(v, ["two", s1], 1, 1, matlab=True)) == \
        ["alpha", "beta", "alpha", "beta", "s1"]
    assert names(load_roi_tseries(v, ["two", s1], 1, 1)) == ["alpha", "beta", "s1"]
    # a number clears it, a file replaces it; an entry not found leaves it
    assert names(load_roi_tseries(v, [s1, 2, s2], 1, 1, matlab=True)) == ["s1", "rV1", "rV1", "s2"]
    assert names(load_roi_tseries(v, [s1, "nosuch", s2], 1, 1, matlab=True)) == \
        ["s1", "s1", "s2"]
    # the same name: replaced in place (fieldnames keep their order)
    s1b = _roi("s1", [6], [6], [2])
    got = load_roi_tseries(v, [s1, s2, s1b], 1, 1, matlab=True)
    assert names(got) == ["s1", "s1", "s2", "s1", "s2"]
    _same(got[3].scanCoords, [[6], [6], [2]])


# ==============================================================================================
# scans and groups
# ==============================================================================================
def test_scans_and_groups(ses):
    v, _ = ses
    rois = load_roi_tseries(v, "lV1", [1, 2, 3], 1, keep_nan=True)
    assert [r.scanNum for r in rois] == [1.0, 2.0, 3.0]
    for r in rois:
        _same(r.tSeries, _rows(int(r.scanNum), r.scanCoords))
    assert [r.nFrames for r in rois] == [11.0, 10.0, 12.0]
    # the group by name: groupNum holds the name, the view moves to the group
    m = load_roi_tseries(v, "lV1", 1, "MotionComp", keep_nan=True)
    assert m.groupNum == "MotionComp" and int(view_get(v, "curGroup")) == 2
    _same(m.tSeries, _rows(1, m.scanCoords))                 # (mc01.nii: a copy of run01)
    n = load_roi_tseries(v, "lV1", 1, 1)
    assert n.groupNum == 1.0 and int(view_get(v, "curGroup")) == 1
    load_roi_tseries(v, "lV1", 1, 2, load_type="none")
    assert int(view_get(v, "curGroup")) == 2


def test_default_scan_and_group(ses):
    """scanList's default is the current scan, read before the view changes group (MATLAB's
    order): scan 3 of Raw is no scan of MotionComp."""
    v, _ = ses
    view_set(v, "curScan", 2)
    r = load_roi_tseries(v, "lV1")
    assert (r.scanNum, r.groupNum) == (2.0, 1.0)
    view_set(v, "curScan", 3)
    with pytest.raises(ValueError, match=r"Scan 3 is not a scan of group MotionComp, which has "
                                         r"one scan \(the default scan list: the view's current "
                                         r"scan, read in group Raw"):
        load_roi_tseries(v, "lV1", None, "MotionComp")
    assert int(view_get(v, "curGroup")) == 1                 # (refused before any change)
    view_set(v, "curScan", 1)
    r = load_roi_tseries(v, "lV1", None, "MotionComp", load_type="none")
    assert r.scanNum == 1.0 and int(view_get(v, "curGroup")) == 2


@pytest.mark.parametrize("scans, group, match", [
    (9, 1, r"Scan 9 is not a scan of group Raw, which has scans 1 to 3"),
    (0, 1, r"Scan 0 is not a scan of group Raw"),
    ([1, 2.5], 1, r"Scan 2\.500000e\+00 is not a scan"),
    (1, 3, r"No group 3 \(groupNum\); the session has groups 1 to 2 \(Raw, MotionComp\)"),
    (1, "NoGroup", r"No group NoGroup \(groupNum\); the groups are Raw, MotionComp"),
    (1, 0, r"No group 0"),
    ("1", 1, r"scanList must be scan numbers")])
def test_scans_and_groups_that_do_not_exist(ses, scans, group, match):
    v, _ = ses
    with pytest.raises(ValueError, match=match):
        load_roi_tseries(v, "lV1", scans, group)
    assert int(view_get(v, "curGroup")) == 1


def test_straight_xform(ses):
    v, _ = ses
    for name, n in (("lV1", 1), ("rV1", 2)):
        a = load_roi_tseries(v, name, 2, 1, "straightXform=1", keep_nan=True)
        b = load_roi_tseries(v, name, 2, 1, keep_nan=True)
        _same(a.scanCoords, get_roi_coordinates(v, n, 2, 1, straight_xform=True)[0])
        _same(b.scanCoords, get_roi_coordinates(v, n, 2, 1)[0])
        assert a.scanCoords.shape != b.scanCoords.shape        # (they differ in scan 2)
        _same(a.tSeries, _rows(2, a.scanCoords))
    c = load_roi_tseries(v, "lV1", 2, 1, straight_xform=True, keep_nan=True)
    _same(c.scanCoords, get_roi_coordinates(v, 1, 2, 1, straight_xform=True)[0])


# ==============================================================================================
# matching
# ==============================================================================================
def _matlab_matching(v, roi, scan, match_scan, group, match_group):
    """getROICoordinatesMatching.m:37-51 transcribed."""
    match, _ = get_roi_coordinates(v, roi, match_scan, match_group)
    match = np.vstack([match, np.ones((1, match.shape[1]))])
    s2s = view_get(v, "scan2scan", match_scan, match_group, scan, group)
    return np.column_stack([np.round(s2s @ match[:, k]) for k in range(match.shape[1])])


def test_matching(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 2, 1, "keepNAN", True, "matchScanNum=1")
    want = _matlab_matching(v, 1, 2, 1, 1, 1)
    assert want.shape == (4, 18) and np.all(want[3] == 1)
    assert np.unique(want.T, axis=0).shape[0] == 12             # (match voxels repeat)
    _same(r.scanCoords, want)
    assert "scan2roi" not in r and r.n == 18
    assert r.fieldnames == view_get(v, "roi", 1).fieldnames + [
        f for f in OUTPUT_FIELDS if f != "scan2roi"]
    _same(r.tSeries, _rows(2, want))
    said = _said(headless_ui, n0)
    assert said[0] == "(getROICoordinatesMatching) Matching Raw:2 ROI coordinates to Raw:1"
    assert _took(said[1], "lV1", "Raw", 2)
    assert said[2] == ("(loadROITSeries) lV1 Raw:2 has 2/18 (11.11%) voxels with NaNs in "
                       "timeseries")
    # without keepNAN the two NaN rows (one scan-2 voxel matched twice) go, with their columns
    d = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1)
    bad = (want[0] == 5) & (want[1] == 4) & (want[2] == 2)
    assert bad.sum() == 2 and d.n == 16
    _same(d.scanCoords, want[:, ~bad])
    # vox, the match group by number and by name (MotionComp scan 1: run01's copy)
    x = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, keep_nan=True, load_type="vox")
    np.testing.assert_array_equal(x.tSeries, r.tSeries)
    for mg in (2, "MotionComp", "matchGroupNum=MotionComp"):
        opts = (mg,) if isinstance(mg, str) and "=" in mg else ()
        kw = {} if opts else {"match_group_num": mg}
        g = load_roi_tseries(v, "lV1", 2, 1, "matchScanNum=1", *opts, keep_nan=True, **kw)
        _same(g.scanCoords, _matlab_matching(v, 1, 2, 1, 1, 2))
        assert headless_ui.messages[-3] == ("(getROICoordinatesMatching) Matching Raw:2 ROI "
                                            "coordinates to MotionComp:1")
    # straightXform is not used with matching
    s = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, straight_xform=1, keep_nan=True)
    _same(s.scanCoords, want)


def test_matched_voxels_outside_the_target_scan(ses, headless_ui):
    """rV1's voxels at x = 1 of scan 1 map to x = 0 of scan 2 (MATLAB's loadTSeries fails):
    NaN rows (block and vox), removed as NaN voxels or kept with keepNAN; with 'none' they stay
    in scanCoords."""
    v, _ = ses
    want = _matlab_matching(v, 2, 2, 1, 1, 1)
    out = (want[0] < 1)
    assert out.sum() == 9
    msg = ("(loadROITSeries) 9/27 voxels of ROI rV1 matched from Raw:1 are outside Raw:2 "
           "(8x7x5 voxels): ")
    for load_type in ("block", "vox"):
        n0 = len(headless_ui.messages)
        k = load_roi_tseries(v, "rV1", 2, 1, match_scan_num=1, keep_nan=True,
                             load_type=load_type)
        _same(k.scanCoords, want)
        assert k.n == 27 and np.isnan(k.tSeries[out]).all()
        _same(k.tSeries[~out], _rows(2, want[:, ~out]))
        said = _said(headless_ui, n0)
        assert said[1] == msg + "their time series are NaN (MATLAB stops with an error)"
        assert _took(said[2], "rV1", "Raw", 2)
        assert said[3] == ("(loadROITSeries) rV1 Raw:2 has 9/27 (33.33%) voxels with NaNs in "
                           "timeseries")
        d = load_roi_tseries(v, "rV1", 2, 1, match_scan_num=1, load_type=load_type)
        assert d.n == 18
        _same(d.scanCoords, want[:, ~out])
        assert headless_ui.messages[-1] == ("(loadROITSeries) Deleted 9/27 (33.33%) voxels with "
                                            "NaNs in timeseries in ROI rV1 Raw:2.")
    n0 = len(headless_ui.messages)
    c = load_roi_tseries(v, "rV1", 2, 1, match_scan_num=1, load_type="none")
    _same(c.scanCoords, want)
    assert _said(headless_ui, n0)[1] == msg + "they stay in scanCoords (loadType=none)"
    # every voxel outside: no read at all, all rows NaN
    far = _roi("left", [1], [6, 7], [4])
    f = load_roi_tseries(v, far, 2, 1, match_scan_num=1, keep_nan=True)
    assert f.tSeries.shape == (2, 10) and np.isnan(f.tSeries).all()
    # ... removed as NaN voxels: 0 x frames (MATLAB's tSeries(~nanVoxels,:)), not None
    e = load_roi_tseries(v, far, 2, 1, match_scan_num=1)
    assert e.n == 0 and e.tSeries.shape == (0, 10) and e.scanCoords.shape == (4, 0)


def test_matched_voxels_whose_box_has_the_scans_size(ses, headless_ui):
    """An ROI on every voxel of scan 1 matched into scan 3 (scan 1 shifted one voxel in x): the
    box of the matched voxels, x 0..9, has scan 3's size. MATLAB's 'block' then does not fail:
    cbiReadNifti's contiguous branch reads the whole file and the shift is lost, so voxel x gets
    the series of voxel x+1 (transcribed below); 'vox' fails (sub2ind). Here NaN rows for x = 0,
    the others their own series, and a message saying what MATLAB does."""
    v, _ = ses
    whole = _roi("whole", range(1, 11), range(1, 9), range(1, 7))
    want = _matlab_matching(v, whole, 3, 1, 1, 1)
    assert want.shape == (4, 480) and want[0].min() == 0 and want[0].max() == 9
    out = want[0] < 1
    assert out.sum() == 48
    head = ("(loadROITSeries) 48/480 voxels of ROI whole matched from Raw:1 are outside Raw:3 "
            "(10x8x6 voxels): their time series are NaN ")
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, whole, 3, 1, match_scan_num=1, keep_nan=True)
    _same(r.scanCoords, want)
    assert np.isnan(r.tSeries[out]).all()
    _same(r.tSeries[~out], _rows(3, want[:, ~out]))
    assert _said(headless_ui, n0)[1] == head + (
        "(MATLAB gives every voxel the series of the voxel at x+1, y+0: a box of the scan's size "
        "is read as the whole scan)")
    # MATLAB's block, transcribed: tSeriesBlock is the whole file (loadSize == headerdim, all
    # frames: no fseek), indexed with x - min(x) + 1
    c = want.astype(int)
    block = _data(3).astype(np.float64)
    matlab = block[c[0] - c[0].min(), c[1] - c[1].min(), c[2] - c[2].min(), :]
    shifted = c.copy()
    shifted[0] += 1
    _same(matlab, _rows(3, shifted))                       # (each voxel: its neighbour's series)
    n0 = len(headless_ui.messages)
    load_roi_tseries(v, whole, 3, 1, match_scan_num=1, keep_nan=True, load_type="vox")
    assert _said(headless_ui, n0)[1] == head + "(MATLAB stops with an error)"


def test_matching_with_a_match_scan_that_does_not_exist(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=7)       # (MATLAB: n = 0, no error)
    assert r.n == 0 and r.scanCoords is None and r.tSeries is None
    assert _said(headless_ui, n0) == [
        "(getRoiCoordinates) No xform available",
        "(getROICoordinatesMatching) Matching Raw:2 ROI coordinates to Raw:7"]
    for bad in (0, 1.5, [1, 2], "matchScanNum=[1 2]"):
        args = (bad,) if isinstance(bad, str) else ()
        kw = {} if args else {"match_scan_num": bad}
        with pytest.raises(ValueError, match="is no scan number"):
            load_roi_tseries(v, "lV1", 2, 1, *args, **kw)
    with pytest.raises(ValueError, match=r"No group Nope \(matchGroupNum\)"):
        load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, match_group_num="Nope")


def test_get_roi_coordinates_matching_itself(ses, headless_ui):
    v, _ = ses
    coords, s2r = get_roi_coordinates_matching(v, "lV1", 2, 1)
    assert s2r is None and getROICoordinatesMatching is get_roi_coordinates_matching
    _same(coords, _matlab_matching(v, 1, 2, 1, 1, 1))
    s = view_get(v, "roi", 1)
    _same(get_roi_coordinates_matching(v, s, 2, 1, 1, 2)[0], _matlab_matching(v, 1, 2, 1, 1, 2))
    assert get_roi_coordinates_matching(v, "far", 2, 1) == (None, None)
    with pytest.raises(ValueError, match="No transform from scan 1"):
        get_roi_coordinates_matching(v, "lV1", 9, 1)


# ==============================================================================================
# getROICoordinates with a struct
# ==============================================================================================
def test_get_roi_coordinates_of_a_struct_is_that_of_the_loaded_roi(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    for n in range(1, 6):
        s = view_get(v, "roi", n)
        for scan, group in ((1, 1), (2, 1), (3, "Raw"), (1, 2)):
            for straight in (False, True):
                a = get_roi_coordinates(v, n, scan, group, straight_xform=straight)
                b = get_roi_coordinates(v, s, scan, group, straight_xform=straight)
                for x, y in zip(a, b):
                    assert (x is None) == (y is None)
                    if x is not None:
                        _same(x, y)
    assert _said(headless_ui, n0) == []                      # (quiet unless messages=True)
    assert get_roi_coordinates(v, MatStruct(name="x"), 1, messages=True) == (None, None)
    assert get_roi_coordinates(v, view_get(v, "roi", 1), 9, 1, messages=True) == (None, None)
    assert _said(headless_ui, n0) == ["(getROICoordinates) Invalid ROI passed in",
                                      "(getRoiCoordinates) No xform available"]
    # a struct with 3-row coordinates (isroi adds the row of ones) and without sformCode
    s = MatStruct(name="three", xform=S1, voxelSize=np.array([2.0, 2.0, 3.0]),
                  coords=np.array([[4.0], [4.0], [2.0]]))
    _same(get_roi_coordinates(v, s, 1, 1)[0], [[4], [4], [2]])
    assert view_get(v, "roiNames") == ["lV1", "rV1", "edge", "far", "empty"]


# ==============================================================================================
# options: getArgs forms, keywords, messages
# ==============================================================================================
def test_get_args_messages(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1, "keepnan=1", "foo=3", 5)
    assert r.n == 18                                          # (keepNAN corrected)
    said = _said(headless_ui, n0)
    assert said[:3] == ["(getArgs:loadROITSeries) Argument 3 is not a variable name",
                        "(loadROITSeries) Mis-capitalized argument keepnan changed to keepNAN",
                        "(loadROITSeries) Unknown argument foo"]
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1, "loadType=vox", "loadType=none")
    assert "tSeries" not in r
    assert _said(headless_ui, n0)[0] == ("(loadROITSeries) Warning: Variable 'loadType' has "
                                         "been set 2 times")
    # the first occurrence decides whether the default applies (getArgs.m:204-210)
    r = load_roi_tseries(v, "lV1", 1, 1, "loadType=[]", "loadType=none")
    assert "tSeries" in r                                     # (the default, 'block')
    # unknown options are ignored (MATLAB assigns them in loadROITSeries' workspace)
    r = load_roi_tseries(v, "lV1", 1, 1, "scanList=[1 2]", "groupNum=2", "roidir=/nowhere")
    assert r.scanNum == 1.0 and r.groupNum == 1.0


@pytest.mark.parametrize("options, keywords, keep, load_type", [
    (("keepNAN",), {}, True, "block"),                         # a bare name at the end: 1
    (("keepNAN", "loadType=vox"), {}, True, "vox"),            # before a name=value: 1
    (("loadType", "vox", "keepNAN", 0), {}, False, "vox"),     # a name and its value
    (("keepNAN=1", "loadType=vox"), {}, True, "vox"),
    ((), {"keep_nan": True, "load_type": "vox"}, True, "vox"),
    ((), {"keepNAN": True, "loadType": "vox"}, True, "vox"),   # MATLAB's names as keywords
    (("loadType=vox",), {"keep_nan": 1}, True, "vox"),
    (("loadType='vox'",), {}, False, "vox"),                   # a quoted value (eval)
    (("keepNAN=",), {}, False, "block"),                       # '=' at the end: [] -> default
    (("keepNAN", []), {}, False, "block")])
def test_option_forms(ses, options, keywords, keep, load_type):
    v, _ = ses
    r = load_roi_tseries(v, "lV1", 1, 1, *options, **keywords)
    assert r.n == (18 if keep else 17)
    np.testing.assert_array_equal(r.tSeries, load_roi_tseries(v, "lV1", 1, 1, keep_nan=keep,
                                                              load_type=load_type).tSeries)
    assert r.tSeries.dtype == np.float64


def test_keywords_are_taken_after_the_strings(ses, headless_ui):
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1, "keepNAN=1", keep_nan=False)
    assert r.n == 17                                          # (the last one, the keyword)
    assert _said(headless_ui, n0)[0] == ("(loadROITSeries) Warning: Variable 'keepNAN' has been "
                                         "set 2 times")
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1, "nosuch=1", KeepNan=True)
    assert r.n == 18
    assert _said(headless_ui, n0)[:2] == [
        "(loadROITSeries) Unknown argument nosuch",
        "(loadROITSeries) Mis-capitalized argument KeepNan changed to keepNAN"]


@pytest.mark.parametrize("keywords", [{"scan": 2, "group": "MotionComp"}, {"nosuch": 1},
                                      {"scanList": [1, 2]}, {"keep_NaN": True},
                                      {"loadtype": "none", "groupnum": 2}])
def test_unknown_keywords_raise(ses, headless_ui, keywords):
    """A keyword that is no option -- neither a snake_case name nor MATLAB's name of one in any
    capitalization -- raises TypeError before anything (MATLAB has no keywords; the strings
    keep getArgs' 'Unknown argument')."""
    v, _ = ses
    n0 = len(headless_ui.messages)
    with pytest.raises(TypeError, match=r"unknown keyword argument\(s\): .*the view, the ROIs, "
                                        r"the scans and the group are the arguments v, roiname, "
                                        r"scan_list and group_num"):
        load_roi_tseries(v, "lV1", 1, 2, **keywords)
    assert _said(headless_ui, n0) == [] and int(view_get(v, "curGroup")) == 1
    with pytest.raises(TypeError):
        load_roi_tseries(scan=2)                              # (no help printed either)


def test_the_option_messages_come_after_the_dialog(ses, headless_ui, monkeypatch):
    v, root = ses
    order = []
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: order.append(("dialog", a, k))
                        or [os.path.join(root, "ROIs", "onlyfile.mat"),
                            os.path.join(root, "ROIs", "two.mat")])
    n0 = len(headless_ui.messages)
    rois = load_roi_tseries(v, None, 1, 2, "foo=1")
    assert [r.name for r in rois] == ["onlyfile", "alpha", "beta"]
    assert order[0][1] == ("Choose one or more ROIs",)
    assert order[0][2] == {"start_path": os.path.join(root, "ROIs"), "filterspec": "*.mat",
                           "multi_select": True}
    assert _said(headless_ui, n0)[0] == "(loadROITSeries) Unknown argument foo"
    assert int(view_get(v, "curGroup")) == 2
    # Cancel: [] (MATLAB fails), the group changed all the same, the messages said
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: None)
    n0 = len(headless_ui.messages)
    assert load_roi_tseries(v, [], 1, 1, "bar=1") == []
    assert _said(headless_ui, n0) == ["(loadROITSeries) Unknown argument bar"]
    assert int(view_get(v, "curGroup")) == 1


# ==============================================================================================
# the traps in the options
# ==============================================================================================
def test_text_values_of_the_options(ses):
    """('keepNAN','false') gives MATLAB the text 'false', which ``if keepNAN`` takes as true;
    ('straightXform','0') makes ``~straightXform`` false (the straight transform); a text
    matchScanNum is its character codes. Read as numbers / true / false by default;
    matlab=True reproduces MATLAB."""
    v, _ = ses
    for opts in (("keepNAN", "false"), ("keepNAN=false",), ("keepNAN", "0"), ("keepNAN", "[]")):
        assert load_roi_tseries(v, "lV1", 1, 1, *opts).n == 17, opts
        assert load_roi_tseries(v, "lV1", 1, 1, *opts, matlab=True).n == 18, opts
    assert load_roi_tseries(v, "lV1", 1, 1, keep_nan="true").n == 18
    assert load_roi_tseries(v, "lV1", 1, 1, "keepNAN=true").n == 18
    straight = get_roi_coordinates(v, 1, 2, 1, straight_xform=True)[0]
    default = get_roi_coordinates(v, 1, 2, 1)[0]
    _same(load_roi_tseries(v, "lV1", 2, 1, "straightXform", "0", load_type="none").scanCoords,
          default)
    _same(load_roi_tseries(v, "lV1", 2, 1, "straightXform", "0", load_type="none",
                           matlab=True).scanCoords, straight)
    _same(load_roi_tseries(v, "lV1", 2, 1, "straightXform", "1", load_type="none").scanCoords,
          straight)
    m = load_roi_tseries(v, "lV1", 2, 1, "matchScanNum", "1", load_type="none")
    assert m.scanCoords.shape == (4, 18)
    t = load_roi_tseries(v, "lV1", 2, 1, "matchScanNum", "1", load_type="none", matlab=True)
    assert t.n == 0                                           # (scan 49: no xform)
    g = load_roi_tseries(v, "lV1", 2, 1, "matchScanNum=1", "matchGroupNum", "2",
                         load_type="none")
    _same(g.scanCoords, _matlab_matching(v, 1, 2, 1, 1, 2))
    with pytest.raises(ValueError, match=r"keepNAN='maybe' cannot be read"):
        load_roi_tseries(v, "lV1", 1, 1, "keepNAN", "maybe")
    with pytest.raises(ValueError, match=r"straightXform='yes' cannot be read"):
        load_roi_tseries(v, "lV1", 1, 1, straight_xform="yes")
    with pytest.raises(ValueError, match=r"matchScanNum='one' cannot be read"):
        load_roi_tseries(v, "lV1", 1, 1, "matchScanNum", "one")


@pytest.mark.parametrize("value", ["Block", "vox ", "blocks", 1.0, None])
def test_an_unknown_load_type_is_refused_before_anything(ses, headless_ui, value):
    v, _ = ses
    if value is None:            # ('loadType=vox','loadType=[]'): getArgs leaves [] (no default)
        args = ("loadType=vox", "loadType=[]")
    else:
        args = ("loadType", value)
    with pytest.raises(ValueError, match=r"Unknown loadType .*: give 'block', 'vox' or 'none'"):
        load_roi_tseries(v, "lV1", 1, 2, *args)
    assert int(view_get(v, "curGroup")) == 1                  # (nothing changed)


def test_options_matlab_does_not_use_are_not_read(ses):
    """MATLAB never looks at matchGroupNum without matchScanNum, at straightXform with it, at
    keepNAN with loadType 'none': any value passes there (the port refuses an unreadable one
    only where it is used)."""
    v, _ = ses
    plain = load_roi_tseries(v, "lV1", 1, 1)
    for opts, kw in ((("matchGroupNum=Nope",), {}), ((), {"match_group_num": 99}),
                     ((), {"match_group_num": "Nope"}), (("matchGroupNum", [1, 2]), {})):
        r = load_roi_tseries(v, "lV1", 1, 1, *opts, **kw)
        assert r.n == 17 and "scan2roi" in r
        _same(r.tSeries, plain.tSeries)
    matched = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, keep_nan=True)
    for value in ("yes", float("nan"), [1, 0]):
        s = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, keep_nan=True,
                             straight_xform=value)
        _same(s.scanCoords, matched.scanCoords)
    for value in ("maybe", float("nan")):
        k = load_roi_tseries(v, "lV1", 1, 1, load_type="none", keep_nan=value)
        assert k.n == 18 and "tSeries" not in k
    # where MATLAB uses them, they are read
    with pytest.raises(ValueError, match=r"No group Nope \(matchGroupNum\)"):
        load_roi_tseries(v, "lV1", 2, 1, "matchScanNum=1", "matchGroupNum=Nope")
    with pytest.raises(ValueError, match=r"straightXform='yes' cannot be read"):
        load_roi_tseries(v, "lV1", 2, 1, straight_xform="yes")
    with pytest.raises(ValueError, match=r"keepNAN='maybe' cannot be read"):
        load_roi_tseries(v, "lV1", 1, 1, keep_nan="maybe")


def test_getargs_lines_come_before_the_match_group_lookup(ses, headless_ui):
    """MATLAB prints getArgs' lines (loadROITSeries.m:97) before looking matchGroupNum up (in
    the loop); the main group is looked up before getArgs (line 71)."""
    v, _ = ses
    n0 = len(headless_ui.messages)
    with pytest.raises(ValueError, match=r"No group Nope \(matchGroupNum\); the groups are Raw, "
                                         r"MotionComp"):
        load_roi_tseries(v, "lV1", 2, 1, "foo=1", "matchScanNum=1", "matchGroupNum=Nope",
                         "keepnan=1")
    assert _said(headless_ui, n0) == [
        "(loadROITSeries) Unknown argument foo",
        "(loadROITSeries) Mis-capitalized argument keepnan changed to keepNAN",
        "(viewGet) Could not find group: Nope"]
    n0 = len(headless_ui.messages)
    with pytest.raises(ValueError, match=r"No group NoGroup \(groupNum\)"):
        load_roi_tseries(v, "lV1", 2, "NoGroup", "foo=1")
    assert _said(headless_ui, n0) == ["(viewGet) Could not find group: NoGroup"]
    assert int(view_get(v, "curGroup")) == 1


def test_a_text_match_group(ses):
    """A text matchGroupNum is a group's name, as MATLAB takes it; one that names no group is
    read as a number -- MATLAB fails on it (no such group name) -- also with matlab=True."""
    v, _ = ses
    want = _matlab_matching(v, 1, 2, 1, 1, 2)
    for opts in (("matchGroupNum", "2"), ("matchGroupNum", "MotionComp"),
                 ("matchGroupNum=MotionComp",), ("matchGroupNum", " 2 ")):
        for matlab in (False, True):
            g = load_roi_tseries(v, "lV1", 2, 1, "matchScanNum=1", *opts, load_type="none",
                                 matlab=matlab)
            _same(g.scanCoords, want)
    d = load_roi_tseries(v, "lV1", 2, 1, "matchScanNum=1", "matchGroupNum", "[]",
                         load_type="none")
    _same(d.scanCoords, _matlab_matching(v, 1, 2, 1, 1, 1))     # ([]: the default, Raw)
    with pytest.raises(ValueError, match=r"No group 5 \(matchGroupNum\)"):
        load_roi_tseries(v, "lV1", 2, 1, "matchScanNum=1", "matchGroupNum", "5")


def test_true_and_false_are_one_and_zero(ses):
    """MATLAB indexes with logicals: true is group 1, scan 1, match scan 1 (MLR.groups(true));
    false is 0 -- no group, no scan."""
    v, _ = ses
    one = load_roi_tseries(v, "lV1", 1, 1, keep_nan=True)
    t = load_roi_tseries(v, "lV1", True, True, keep_nan=True)
    assert (t.scanNum, t.groupNum) == (1.0, 1.0)
    _same(t.tSeries, one.tSeries)
    m1 = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, match_group_num=2, load_type="none")
    mt = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=True, match_group_num=2,
                          load_type="none")
    _same(mt.scanCoords, m1.scanCoords)
    g1 = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, match_group_num=1, load_type="none")
    gt = load_roi_tseries(v, "lV1", 2, 1, match_scan_num=1, match_group_num=np.bool_(True),
                          load_type="none")
    _same(gt.scanCoords, g1.scanCoords)
    for args, kw, match in (((1, False), {}, r"No group 0 \(groupNum\)"),
                            ((False, 1), {}, r"Scan 0 is not a scan"),
                            ((1, 1), {"match_scan_num": False}, r"matchScanNum=0 is no scan"),
                            ((1, 1), {"match_scan_num": 1, "match_group_num": False},
                             r"No group 0 \(matchGroupNum\)")):
        with pytest.raises(ValueError, match=match):
            load_roi_tseries(v, "lV1", *args, **kw)
    assert int(view_get(v, "curGroup")) == 1


def test_an_unknown_option_naming_one_of_matlabs_variables(ses, headless_ui):
    """getArgs sets an unknown option in loadROITSeries' workspace: 'scanList=[1 2]' or
    'groupNum=2' change MATLAB's call. Ignored here, with a line after getArgs' saying how to
    give it; names MATLAB sets again before use (roinum), or of no variable (another case),
    only get getArgs' line."""
    v, _ = ses
    n0 = len(headless_ui.messages)
    r = load_roi_tseries(v, "lV1", 1, 1, "scanList=[1 2]", "groupNum=2", "foo=3", "scanlist=2",
                         "roinum=4", "roidir=/nowhere")
    assert (r.scanNum, r.groupNum, r.nFrames) == (1.0, 1.0, 11.0)
    note = ("(loadROITSeries) {} is a variable of MATLAB's loadROITSeries, which getArgs sets "
            "all the same (MATLAB's call changes); ignored here: {}")
    assert _said(headless_ui, n0)[:9] == [
        "(loadROITSeries) Unknown argument scanList",
        note.format("scanList", "give the scans as the third argument"),
        "(loadROITSeries) Unknown argument groupNum",
        note.format("groupNum", "give the group as the fourth argument"),
        "(loadROITSeries) Unknown argument foo",
        "(loadROITSeries) Unknown argument scanlist",
        "(loadROITSeries) Unknown argument roinum",
        "(loadROITSeries) Unknown argument roidir",
        note.format("roidir", "give an ROI file by its path")]
    assert set(R._VARIABLE_HINTS) == {"view", "roiname", "scanList", "groupNum", "groupName",
                                      "roidir", "rois", "roi"}


# ==============================================================================================
# a previous result passed back in
# ==============================================================================================
def test_a_previous_result_passed_back(ses):
    """MATLAB overwrites the fields one by one: 'none' keeps the old tSeries, 'vox' writes into
    the old array (rows past the new n survive), matching keeps the old scan2roi. Fixed by
    default (the result describes this call), matlab=True reproduces it."""
    v, _ = ses
    old = load_roi_tseries(v, "rV1", 1, 1, keep_nan=True)         # 27 rows of scan 1
    fresh = load_roi_tseries(v, "rV1", 3, 1, load_type="vox")     # 18 voxels in scan 3
    new = load_roi_tseries(v, old, 3, 1, load_type="vox")
    assert new.fieldnames == old.fieldnames
    np.testing.assert_array_equal(new.tSeries, fresh.tSeries)
    _same(new.scanCoords, fresh.scanCoords)
    m = load_roi_tseries(v, old, 3, 1, load_type="vox", matlab=True)
    assert m.n == 18 and m.tSeries.shape == (27, 12)             # (old rows 19-27 survive)
    np.testing.assert_array_equal(m.tSeries[:18], fresh.tSeries)
    np.testing.assert_array_equal(m.tSeries[18:], old.tSeries[18:])
    # a different number of frames: MATLAB's assignment error
    with pytest.raises(ValueError, match="size of the left side is 1-by-12 and the size of the "
                                         "right side is 10-by-1"):
        load_roi_tseries(v, old, 2, 1, load_type="vox", matlab=True)
    # 'none': the old tSeries stays with matlab=True (a copy of it), none by default
    n = load_roi_tseries(v, old, 3, 1, load_type="none")
    assert "tSeries" not in n
    k = load_roi_tseries(v, old, 3, 1, load_type="none", matlab=True)
    np.testing.assert_array_equal(k.tSeries, old.tSeries)
    assert k.tSeries is not old.tSeries and k.n == 18
    # matching: no scan2roi by default, the old one kept with matlab=True
    j = load_roi_tseries(v, old, 2, 1, match_scan_num=1, keep_nan=True)
    assert "scan2roi" not in j
    h = load_roi_tseries(v, old, 2, 1, match_scan_num=1, keep_nan=True, matlab=True)
    np.testing.assert_array_equal(h.scan2roi, old.scan2roi)
    assert h.fieldnames == old.fieldnames


# ==============================================================================================
# literal transcriptions, the helpers
# ==============================================================================================
def test_block_load_is_matlabs_block_load(ses):
    """loadROITSeries.m:181-188 transcribed: the box from loadTSeries, each voxel copied into
    nan(n, frames)."""
    v, _ = ses
    for name, scan in (("lV1", 1), ("rV1", 2), ("edge", 3)):
        r = load_roi_tseries(v, name, scan, 1, keep_nan=True)
        c = r.scanCoords.astype(int)
        x, y, s = c[0], c[1], c[2]
        d = _data(scan)
        block = d[x.min() - 1:x.max(), y.min() - 1:y.max(), s.min() - 1:s.max(), :]
        ts = np.full((c.shape[1], block.shape[3]), np.nan)
        for k in range(c.shape[1]):
            ts[k, :] = block[x[k] - x.min(), y[k] - y.min(), s[k] - s.min(), :]
        np.testing.assert_array_equal(r.tSeries, ts)


def test_the_existing_callers_name_hands_over(ses, monkeypatch):
    import mrpytools.io.tseries as TS
    v, _ = ses
    a = TS.load_roi_tseries(v, 1, 1)
    b = load_roi_tseries(v, 1, 1)
    np.testing.assert_array_equal(a.tSeries, b.tSeries)
    calls = []
    monkeypatch.setattr(R, "load_roi_tseries", lambda *x, **k: calls.append((x, k)) or "x")
    assert TS.load_roi_tseries(v, 2, keep_nan=True) == "x" and calls == [((v, 2),
                                                                         {"keep_nan": True})]


@pytest.mark.parametrize("elapsed, text", [
    (0.052, "0 secs 52 ms"), (0.0, "0 secs 0 ms"), (0.9996, "0 secs 1000 ms"),
    (60.4, "60 secs 400 ms"), (61.0, "1 min 1 secs 0 ms"), (3600.25, "60 min 0 secs 250 ms"),
    (3661.5, "1 hours 1 min 1 secs 500 ms"), (7322.001, "2 hours 2 min 2 secs 1 ms")])
def test_disppercent_time(elapsed, text):
    assert disppercent_time(elapsed) == text


def test_get_args_itself(headless_ui):
    said = []
    valid = ["a=1", "b", False, "c=[]", "d=text"]
    a = get_args(["b", "c=[2 3]", "A=5", "e=x", 7, "d='q r'"], valid, funname="f", disp=said.append)
    assert a.values["b"] == 1.0 and a.values["a"] == 5.0 and a.values["d"] == "q r"
    np.testing.assert_array_equal(a.values["c"], [[2.0, 3.0]])
    assert a.invalid == ["e", "x"] and a.values["e"] == "x"
    assert said == ["(getArgs:f) Argument 5 is not a variable name",
                    "(f) Mis-capitalized argument A changed to a",
                    "(f) Unknown argument e"]
    b = get_args([], valid, funname="f", disp=said.append)
    assert b.values == {"a": 1.0, "b": False, "c": None, "d": "text"} and b.given == set()
    said.clear()
    c = get_args(["z=1", "y", 4, "z", 2, "y=3"], ["y", "z"], funname="g", disp=said.append)
    assert said == ["(g) Warning: Variable 'y' has been set 2 times",
                    "(g) Warning: Variable 'z' has been set 2 times"]
    assert c.values == {"z": 2, "y": 3.0}
    assert get_args(["x=1"], ["y"], nargout=3, disp=said.append).invalid == ["x", 1.0]
    assert parse_args(["a=b=c", "n=", "m==", "t=[]", "u={}"], disp=said.append) == \
        (["a", "n", "m", "t", "u"], ["b=c", None, "=", None, None])
    with pytest.raises(ValueError, match="Could not evaluate"):
        get_args(["x='unterminated"], disp=said.append)
