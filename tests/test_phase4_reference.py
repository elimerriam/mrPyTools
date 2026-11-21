"""Compare the ROI code (mrpytools.roi) with MATLAB (validation/phase4_check.m): the same ROI
operations with the same recorded mouse input, ROI by ROI. Skipped until
validation/reference_phase4.mat exists.

Coordinates must match as sets of voxels (the order MATLAB returns them in is reported with
``pytest -s`` but not enforced). ROI files written by Python are put in validation/out/phase4
(py_*.mat); re-running phase4_check.m makes MATLAB load them and record what it sees, which
``test_matlab_reads_python_rois`` then checks.
"""

import copy
import os

import numpy as np
import pytest

from _phase1 import VALIDATION_DIR
from mrpytools.core.lastview import mr_open_window
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, as_list
from mrpytools.roi import draw, ops

REF = os.path.join(VALIDATION_DIR, "reference_phase4.mat")
OUT = os.path.join(VALIDATION_DIR, "out", "phase4")


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("validation/reference_phase4.mat not found (run validation/phase4_check.m in MATLAB)")
    return matfile.loadmat(REF)["ref"]


def _rowset(c):
    if c is None or np.size(c) == 0:
        return set()
    c = np.asarray(c, dtype=float)
    return {tuple(np.round(r, 6)) for r in c.T}


def _same(a, b):
    return _rowset(a) == _rowset(b)


def _polygon_close(a, b, tol=0.05):
    """Polygon cases: the voxel sets differ only along the edges (poly2mask quantises internally):
    symmetric difference within ``tol`` of the MATLAB voxel count."""
    ra, rb = _rowset(a), _rowset(b)
    return len(ra ^ rb) <= tol * max(len(rb), 1)


def _order_same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return np.shape(a) == np.shape(b) and np.allclose(a, b)


@pytest.fixture
def replay(ref, session_dir, monkeypatch):
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    from mrpytools.core import prefs
    saved = prefs.get_pref("interpMethod")
    if "interpMethod" in ref:
        prefs.set_pref("interpMethod", ref.interpMethod)
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    view_set(v, "curBase", int(ref.baseNum))
    view_set(v, "baseMultiAxis", 0)
    view_set(v, "curSlice", int(ref.slice))
    from mrpytools.render.display import refresh_display
    refresh_display(v)                               # sets cursliceBaseCoords, as refreshMLRDisplay
    view_set(v, "deleteROI", list(range(1, int(view_get(v, "numberofROIs") or 0) + 1)))
    yield v
    prefs.set_pref("interpMethod", saved)
    mlr.reset()


def test_slice_geometry_matches(ref, replay):
    v = replay
    assert view_get(v, "sliceOrientation") == ref.sliceOrientation
    np.testing.assert_allclose(view_get(v, "cursliceBaseCoords"), ref.cursliceBaseCoords, atol=1e-9)


def test_new_roi_struct(ref, replay):
    v = replay
    ops.new_roi(v, "rA", color="red")
    got, want = view_get(v, "roi"), ref.newROI
    assert list(got.keys()) == list(want.keys())
    for k in ("name", "viewType", "color", "sformCode", "notes", "createdOnBase", "displayOnBase",
              "createdFromSession"):
        assert got[k] == want[k], k
    for k in ("xform", "voxelSize", "vol2mag", "vol2tal"):
        a, b = got[k], want[k]
        if b is None or np.size(b) == 0:
            assert a is None or np.size(a) == 0, k
        else:
            np.testing.assert_allclose(a, b, atol=1e-12, err_msg=k)


def _step(v, c, seed_across):
    kind = c.kind
    inp = c.input
    sgn = int(c.sgn)
    if kind == "rectangle":
        r = np.atleast_2d(np.asarray(inp, dtype=float))
        assert draw.draw_roi(v, "rectangle", sgn, region=[(r[0, 1], r[0, 0]), (r[1, 1], r[1, 0])])
    elif kind in ("polygon", "line"):
        draw.draw_roi(v, kind, sgn, points=np.atleast_2d(np.asarray(inp, dtype=float)))
    elif kind == "single voxels":
        draw.draw_roi(v, kind, sgn, selected=np.atleast_2d(np.asarray(inp, dtype=float)))
    elif kind == "contiguous":
        i = np.ravel(np.asarray(inp, dtype=float))
        draw.draw_roi(v, "contiguous", 1, seed=(int(i[0]), int(i[1])), across_volume=bool(i[2]))
    elif kind == "undo":
        ops.undo_roi(v)
    else:
        raise AssertionError(kind)


def test_drawing_steps_match_matlab(ref, replay):
    v = replay
    ops.new_roi(v, "rA", color="red")
    fresh = {"polygon1": ("rP", "green"), "line": ("rL", "blue"), "single_add": ("rS", "cyan"),
             "contiguous": ("rC", "magenta"), "contiguous_across": ("rCa", "yellow")}
    bad, order_diff = [], []
    for c in as_list(ref.cases):
        if c.label in fresh:
            ops.new_roi(v, fresh[c.label][0], color=fresh[c.label][1])
        _step(v, c, None)
        got = view_get(v, "roiCoords")
        if c.kind == "polygon" and _polygon_close(got, c.coords):
            continue                                    # poly2mask differs from the scan conversion at a few edge pixels
        if not _same(got, c.coords):
            m, p = _rowset(c.coords), _rowset(got)
            bad.append(f"{c.label}: MATLAB {len(m)} voxels, Python {len(p)} (only MATLAB {len(m - p)}, "
                       f"only Python {len(p - m)})")
        elif not _order_same(got, c.coords):
            order_diff.append(c.label)
    print("\nPhase 4 drawing steps:", len(as_list(ref.cases)), "compared;",
          "voxel order differs in:", order_diff or "none")
    assert not bad, "\n".join(bad)


def test_primitives_match_matlab(ref):
    from mrpytools.roi.draw import find_line_points, poly_mask
    segs = np.atleast_2d(np.asarray(ref.lineSegs, dtype=float))
    xs, ys = as_list(ref.lineX), as_list(ref.lineY)
    bad = []
    for k, s in enumerate(segs):
        mx, my = xs[k], ys[k]
        px, py = find_line_points(s[:2], s[2:])
        if mx is None or np.size(mx) == 0:
            continue                                    # MATLAB bug cases (error / empty): fixed in Python
        if not (np.allclose(np.ravel(mx), px) and np.allclose(np.ravel(my), py)):
            bad.append(f"segment {k + 1} {s}: MATLAB {np.ravel(mx)},{np.ravel(my)} Python {px},{py}")
    assert not bad, "\n".join(bad)
    nr, nc = (int(x) for x in np.ravel(ref.sliceDims))
    diffs = []
    for k, (pts, mask) in enumerate(zip(as_list(ref.polyPoints), as_list(ref.polyMasks)), start=1):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        mine = poly_mask((nr, nc), pts[:, 0], pts[:, 1])
        n = int(np.sum(mine != np.asarray(mask, dtype=bool)))
        diffs.append((k, n, int(np.sum(mask))))
    print("\nroipoly vs poly_mask (polygon, pixels differing, pixels in MATLAB mask):", diffs)
    assert diffs[1][1] == 0, diffs                           # vertices on pixel centres: the boundary rule is exact
    assert all(n <= 0.05 * total for _, n, total in diffs), diffs


def test_combine_and_restrict_match_matlab(ref, replay):
    """rA and rP are created from the coordinates MATLAB had at that point (so that the poly2mask
    edge-pixel differences don't leak into this comparison), then combined as in phase4_check.m."""
    v = replay
    cases = {c.label: c for c in as_list(ref.cases)}
    ops.new_roi(v, "rA", color="red", coords=cases["undo2_redo"].coords)
    ops.new_roi(v, "rP", color="green", coords=cases["polygon3"].coords)
    bad = []
    for c in as_list(ref.combos):
        for name, src in (("cA", "rA"), ("cB", "rP")):
            roi = copy.deepcopy(view_get(v, "roi", ops._roi_index(v, src)))
            roi.name = name
            view_set(v, "newROI", roi)
        ops.combine_rois(v, "cA", "cB", c.action)
        got = view_get(v, "roiCoords", ops._roi_index(v, "cA"))
        if not _same(got, c.coords):
            bad.append(f"{c.label}: {len(_rowset(c.coords))} vs {len(_rowset(got))} voxels")
        ops.combine_rois(v, "cA", "cB", c.action, "cNew")
        if not _same(view_get(v, "roiCoords", ops._roi_index(v, "cNew")), c.newNameCoords):
            bad.append(f"{c.label} (new name)")
        view_set(v, "deleteROI", [ops._roi_index(v, n) for n in ("cA", "cB", "cNew")])
    # restrictROI with the overlay state of the saved view
    roi = copy.deepcopy(view_get(v, "roi", ops._roi_index(v, "rA")))
    roi.name = "cR"
    view_set(v, "newROI", roi)
    ops.restrict_roi(v, "cR", int(ref.curScan))
    if not _same(view_get(v, "roiCoords", ops._roi_index(v, "cR")), ref.restrictCoords):
        bad.append("restrictROI")
    assert not bad, "\n".join(bad)


def test_matlab_saved_roi_loads(ref, replay):
    path = str(ref.savedROIFile)
    if not os.path.isfile(path):
        pytest.skip("MATLAB-saved ROI file not found: " + path)
    roi = session_io.load_roi_file(path)
    assert roi.name == "rA"
    assert _same(roi.coords, [c for c in as_list(ref.cases) if c.label == "undo2_redo"][0].coords)
    ok, roi2 = __import__("mrpytools.core.validate", fromlist=["isroi"]).isroi(roi)
    assert ok


def test_write_python_rois_for_matlab(ref, replay):
    """Write ROIs from Python (py_*.mat in validation/out/phase4); phase4_check.m reads them."""
    v = replay
    os.makedirs(OUT, exist_ok=True)
    cases = {c.label: c for c in as_list(ref.cases)}
    ops.new_roi(v, "py_rect", color="red", notes="written by mrpytools")
    for label in ("rect_add1", "rect_add2", "rect_subtract"):
        _step(v, cases[label], None)
    ops.save_roi(v, "py_rect", confirm=False, path=OUT)
    ops.new_roi(v, "py_poly", color="green")
    _step(v, cases["polygon1"], None)
    ops.save_roi(v, "py_poly", confirm=False, path=OUT)
    assert os.path.isfile(os.path.join(OUT, "py_rect.mat")) and os.path.isfile(os.path.join(OUT, "py_poly.mat"))
    # what MATLAB recorded when it last read the py_ files (empty list until phase4_check is re-run)
    seen = {r.file: r for r in as_list(ref.pythonROIs)} if "pythonROIs" in ref and ref.pythonROIs is not None else {}
    mine = {"py_rect.mat": view_get(v, "roiCoords", ops._roi_index(v, "py_rect")),
            "py_poly.mat": view_get(v, "roiCoords", ops._roi_index(v, "py_poly"))}
    for f, coords in mine.items():
        if f in seen:
            assert seen[f].valid and not seen[f].error, (f, seen[f].error)
            assert _same(seen[f].coords, coords), f
    if not seen:
        pytest.skip("run phase4_check.m again so that MATLAB reads the py_*.mat files, then re-run this test")


def test_matlab_reads_python_rois(ref):
    seen = as_list(ref.pythonROIs) if "pythonROIs" in ref and ref.pythonROIs is not None else []
    if not seen:
        pytest.skip("no py_*.mat ROI files were present when phase4_check.m ran")
    for r in seen:
        assert r.valid and not r.error, (r.file, r.error)
