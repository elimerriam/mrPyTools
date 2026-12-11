"""render/surfcontours.py and render/multibase.py against MATLAB, using validation/reference_anatomy.mat
(suite 'anatomy': validation/anatomy_check.m, its sections B and C; sections A and D belong to
tests/test_anatomy_reference.py).

Run ``anatomy_check`` in MATLAB first; every test here skips while the reference file is absent.
The view is anatomy_check's, built in the same order: the session opened (nothing saved),
load_anat of Anatomy/anat01_mr_0050.nii, then mrLastView.mat's left and right white-matter
surfaces (*_left_WM, *_right_WM) and its tseries base (tseries-<date>-<time>) installed with
viewSet newBase -- named here from the files they were made from (tests/_example_data.py) --;
both surfaces get baseMultiDisplayContours.

B. ref.contours: displaySurfaceOnVolume's coordinate transform and computeIntersection (copied
   verbatim into anatomy_check.m) for the two surfaces on anat01_mr_0050, three slices per
   orientation at rotate 0 and five rotated cases. The port's geometry is compared within 1e-9;
   the chaining -- which depends on exact equality of doubles -- is compared exactly on MATLAB's
   own intersection points: MATLAB's segments are read back from its cells (each consecutive
   pair of a cell is one triangle's segment, in the orientation the chaining used), put in the
   port's triangle order, and chained by the port: the cells must be MATLAB's, point for point.
   Where the port's own arithmetic gives MATLAB's doubles exactly, its own cells must be
   MATLAB's too. (mldivide and numpy's solve may round the vertex transform differently in the
   last bit, which can change whether two triangles' crossings of their shared edge are the
   same double, and so where a contour breaks: see render/surfcontours.py.)
C. ref.altSurface: getBaseSurface of the left surface on anat01_mr_0050 (transformed) and on
   the right surface (the same anatomy: the vertices kept), within 1e-9.
"""

import os

import numpy as np
import pytest

import _example_data
from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import as_list, is_empty
from mrpytools.render import surfcontours as SC
from mrpytools.render.base import get_base_slice
from mrpytools.render.multibase import get_base_surface

pytestmark = pytest.mark.matlab_reference("anatomy")

ANAT = "anat01_mr_0050.nii"
TOL = 1e-9


@pytest.fixture(scope="module")
def ref():
    return reference("anatomy")


def _num(x):
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _cells(x) -> list:
    """MATLAB's contours: a cell of k x 2 arrays, or [] (none)."""
    if is_empty(x):
        return []
    if isinstance(x, np.ndarray) and x.dtype == object:
        return [np.asarray(c, dtype=float).reshape(-1, 2) for c in as_list(x)]
    return [np.asarray(x, dtype=float).reshape(-1, 2)]


def _surface_names(session_dir):
    """mrLastView.mat's left and right white-matter surfaces: their names, as the example session's
    Anatomy files they were made from are named (*_left_WM.hdr, *_right_WM.hdr: found by the part
    of the name that is not the subject's ID)."""
    anat = os.path.join(session_dir, "Anatomy")
    return tuple(os.path.splitext(_example_data.find_name(anat, f"*_{hemi}_WM.hdr"))[0]
                 for hemi in ("left", "right"))


def _tseries_name(session_dir):
    """mrLastView.mat's tseries base: its name, as the Averages scan's file is named
    (tseries-<date>-<time>.img), without the extension."""
    folder = os.path.join(session_dir, "Averages", "TSeries")
    return os.path.splitext(_example_data.find_name(folder, "tseries-*.img"))[0]


@pytest.fixture
def aview(ref, session_dir, monkeypatch):
    surfaces, tseries = _surface_names(session_dir), _tseries_name(session_dir)
    for name, value in ref.prefs.items():
        if not is_empty(value):
            prefs.set_pref(name, value)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    load_anat(v, ANAT, os.path.join(session_dir, "Anatomy"))
    nums = {view_get(v, "baseName"): int(view_get(v, "currentBase"))}
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    byname = {b.name: b for b in as_list(lv["view"].baseVolumes)}
    for name in surfaces + (tseries,):
        view_set(v, "newBase", byname[name])
        nums[name] = int(view_get(v, "currentBase"))
    for name in surfaces:
        view_set(v, "baseMultiDisplayContours", 1, nums[name])
    view_set(v, "curBase", nums["anat01_mr_0050"])
    yield v, nums
    close_session()


def test_the_view_is_matlabs(ref, aview):
    v, nums = aview
    assert [str(n) for n in as_list(ref.baseNames)] == view_get(v, "baseNames")
    assert [int(t) for t in np.ravel(ref.baseTypes)] == \
        [int(view_get(v, "baseType", b)) for b in range(1, 5)]
    vol = nums["anat01_mr_0050"]
    np.testing.assert_array_equal(np.ravel(view_get(v, "baseDims", vol)), np.ravel(ref.volumeDims))
    np.testing.assert_allclose(np.ravel(view_get(v, "baseVoxelSize", vol)),
                               np.ravel(ref.volumeVoxelSize), rtol=1e-12)
    np.testing.assert_allclose(view_get(v, "base2mag", vol), ref.base2mag, rtol=0, atol=1e-9)


# ----------------------------------------------------------------------------------------------
# B. contours
# ----------------------------------------------------------------------------------------------
def _matlab_segments(cells) -> list:
    """The segments of MATLAB's cells: each consecutive pair of points, in the orientation the
    chaining used (the cell's start is a segment's first and second intersection; each further
    point was appended from the next segment)."""
    return [(c[j], c[j + 1]) for c in cells for j in range(len(c) - 1)]


def _matlab_points_in_port_order(first, second, cells, what):
    """MATLAB's own first/second intersections, in the port's triangle order: each MATLAB segment
    matched to the port's segment within TOL (either orientation), and given the port's
    orientation. Also checks the geometry (every segment once, within TOL)."""
    segs = _matlab_segments(cells)
    assert len(segs) == len(first), f"{what}: MATLAB {len(segs)} segments, Python {len(first)}"
    h = 1e-3
    grid = {}
    mid = (first + second) / 2
    for t, m in enumerate(mid):
        grid.setdefault(tuple(np.floor(m / h).astype(np.int64)), []).append(t)
    used = np.zeros(len(first), dtype=bool)
    F = np.full(first.shape, np.nan)
    S = np.full(second.shape, np.nan)
    for a, b in segs:
        key = np.floor((a + b) / 2 / h).astype(np.int64)
        found = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for t in grid.get((int(key[0]) + dx, int(key[1]) + dy), ()):
                    if used[t]:
                        continue
                    if np.max(np.abs(a - first[t])) <= TOL and np.max(np.abs(b - second[t])) <= TOL:
                        found = (t, False)
                    elif np.max(np.abs(a - second[t])) <= TOL and \
                            np.max(np.abs(b - first[t])) <= TOL:
                        found = (t, True)
                    if found:
                        break
                if found:
                    break
            if found:
                break
        assert found is not None, f"{what}: MATLAB segment {a} -> {b} has no counterpart within {TOL}"
        t, reverse = found
        used[t] = True
        F[t], S[t] = (b, a) if reverse else (a, b)
    assert used.all(), f"{what}: {int((~used).sum())} Python segments not in MATLAB's contours"
    return F, S


def _same_cells(ours, theirs, what):
    assert len(ours) == len(theirs), f"{what}: {len(ours)} contours vs MATLAB's {len(theirs)}"
    for k, (a, b) in enumerate(zip(ours, theirs)):
        assert a.shape == b.shape and np.array_equal(a, b), \
            f"{what}: contour {k + 1} differs ({a.shape} vs MATLAB's {b.shape})"


def _cases(ref):
    cases = as_list(ref.contours)
    if not cases:
        pytest.skip("anatomy_check recorded no contours")
    return cases


def test_contour_cases_are_matlabs_slices(ref, aview):
    """The slice images MATLAB intersected: their size (getBaseSlice, rotation included) and
    base2base of each surface."""
    v, nums = aview
    vol = nums["anat01_mr_0050"]
    for C in _cases(ref):
        si, sl, rot = int(_num(C.sliceIndex)), _num(C.slice), _num(C.rotate)
        im, _, _ = get_base_slice(v, sl, si, rot, vol, 0)
        assert list(im.shape) == [int(x) for x in np.ravel(C.sliceDims)]
        np.testing.assert_allclose(view_get(v, "base2base", nums[str(C.surfaceName)]),
                                   C.base2surf, rtol=1e-12, atol=1e-12)
        assert int(_num(C.nWM)) == len(_cells(C.contoursWM))
        assert int(_num(C.nGM)) == len(_cells(C.contoursGM))


def test_contours_geometry_and_chaining(ref, aview):
    """computeIntersection on MATLAB's transform (C.base2surf): every segment within 1e-9 of
    MATLAB's, and the chaining of MATLAB's own points exactly MATLAB's cells."""
    v, nums = aview
    checked = exact = 0
    for C in _cases(ref):
        si, sl, rot = int(_num(C.sliceIndex)), _num(C.slice), _num(C.rotate)
        cm = view_get(v, "baseVolume", nums[str(C.surfaceName)]).coordMap
        dims = [int(x) for x in np.ravel(C.sliceDims)]
        for field, coords in (("contoursWM", cm.innerCoords), ("contoursGM", cm.outerCoords)):
            what = f"{C.surfaceName} {field} sliceIndex {si} slice {sl:g} rotate {rot:g}"
            theirs = _cells(C[field])
            verts = SC._to_base(np.asarray(C.base2surf, dtype=float), SC._surface_vertices(coords))
            first, second = SC.intersection_segments(cm.tris, verts, sl, si, rot, dims)
            F, S = _matlab_points_in_port_order(first, second, theirs, what)
            if len(first):
                assert np.max(np.abs(F - first)) <= TOL and np.max(np.abs(S - second)) <= TOL
            _same_cells(SC.chain_segments(F, S), theirs, what + " (MATLAB's points)")
            checked += 1
            if np.array_equal(F, first) and np.array_equal(S, second):
                # the arithmetic is reproduced: the port's own cells are MATLAB's
                _same_cells(SC.compute_intersection(cm.tris, verts, sl, si, rot, dims), theirs,
                            what)
                exact += 1
    print(f"\n(anatomy contours) {checked} contour sets compared; MATLAB's doubles reproduced "
          f"exactly in {exact}")


def test_surface_contours_pipeline_against_matlab(ref, aview, session_dir):
    """surface_contours on the view (its own base2base, the memo, the colours and MATLAB's
    :1073 quirk) against what MATLAB draws, read from MATLAB's cells alone: for each surface in
    base order its WM/GM lines in [.9 .4 .9], then -- only when it has WM/GM lines -- its GM/CSF
    lines in [.4 .7 .9]; each group the same segments as MATLAB's within 1e-9. (A group may
    have another number of lines than MATLAB's where the vertex transform rounds differently in
    the last bit -- render/surfcontours.py --, never other segments.) surface_slice's own
    contours are compared with MATLAB's first."""
    v, nums = aview
    vol = nums["anat01_mr_0050"]
    order = [n for n in view_get(v, "baseNames") if n in _surface_names(session_dir)]
    inner, outer = (0.9, 0.4, 0.9), (0.4, 0.7, 0.9)
    by_case = {}
    for C in _cases(ref):
        key = (int(_num(C.sliceIndex)), _num(C.slice), _num(C.rotate))
        by_case.setdefault(key, {})[str(C.surfaceName)] = C
    for (si, sl, rot), per_surface in by_case.items():
        case = f"sliceIndex {si} slice {sl:g} rotate {rot:g}"
        dims = [int(x) for x in np.ravel(next(iter(per_surface.values())).sliceDims)]
        lines = SC.surface_contours(v, vol, sl, si, rot, dims)
        groups = []                          # what MATLAB draws: (what, colour, its cells)
        for name in order:
            C = per_surface[name]
            wm, gm = _cells(C.contoursWM), _cells(C.contoursGM)
            s = SC.surface_slice(v, vol, sl, si, rot, dims, nums[name])
            for field, ours, theirs in (("WM", s.contoursWM, wm), ("GM", s.contoursGM, gm)):
                what = f"{name} {field} {case}"
                a = np.array([p for c in ours for p in zip(c[:-1], c[1:])]).reshape(-1, 2, 2)
                b = np.array([p for c in theirs for p in zip(c[:-1], c[1:])]).reshape(-1, 2, 2)
                assert len(a) == len(b), f"{what}: {len(a)} segments vs MATLAB's {len(b)}"
                if len(a):
                    _matlab_points_in_port_order(a[:, 0], a[:, 1], theirs, what)
            if wm:                                                       # (:1069-1076)
                groups += [(f"{name} WM {case}", inner, wm), (f"{name} GM {case}", outer, gm)]
        k = 0                                # the drawn lines, consumed group by group
        for what, rgb, theirs in groups:
            n_seg, mine, got = sum(len(c) - 1 for c in theirs), [], 0
            while got < n_seg and k < len(lines):
                c, c_rgb = lines[k]
                assert c_rgb == rgb, f"{what}: a line in {c_rgb}, MATLAB's are {rgb}"
                mine.append(c)
                got += len(c) - 1
                k += 1
            assert got == n_seg, f"{what}: {got} segments drawn, MATLAB draws {n_seg}"
            if n_seg:
                a = np.array([p for c in mine for p in zip(c[:-1], c[1:])]).reshape(-1, 2, 2)
                _matlab_points_in_port_order(a[:, 0], a[:, 1], theirs, what + " (drawn)")
        assert k == len(lines), f"{case}: {len(lines) - k} lines drawn beyond MATLAB's"


# ----------------------------------------------------------------------------------------------
# C. getBaseSurface
# ----------------------------------------------------------------------------------------------
def test_alt_surface_vertices(ref, aview):
    v, nums = aview
    alts = as_list(ref.altSurface)
    if not alts:
        pytest.skip("anatomy_check recorded no altSurface")
    for A in alts:
        cur, alt = nums[str(A.curBaseName)], nums[str(A.altBaseName)]
        view_set(v, "curBase", cur)
        np.testing.assert_allclose(view_get(v, "corticalDepth", alt), A.altCorticalDepth)
        np.testing.assert_allclose(view_get(v, "base2base", alt), A.base2base, rtol=1e-12,
                                   atol=1e-12)
        s = get_base_surface(v, alt)
        np.testing.assert_allclose(s.vtcs, np.asarray(A.vtcs, dtype=float), rtol=0, atol=TOL,
                                   err_msg=f"{A.altBaseName} on {A.curBaseName}")
        assert bool(_num(A.trisEqual))
        assert s.tris is view_get(v, "baseVolume", alt).coordMap.tris
