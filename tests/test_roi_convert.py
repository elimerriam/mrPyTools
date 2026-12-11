"""ROI > Convert (roi/convert.py: convertROICorticalDepth, convertROI) and ROI > Show > Set Group
(roi/groups.py), against literal transcriptions of the MATLAB code (convertROICorticalDepth.m:
77-180 below) on synthetic sessions, and on the example session (read only). The comparison with
MATLAB itself is tests/test_roimenu_reference.py (validation/roimenu_check.m)."""

import functools
import os

import numpy as np
import pytest

import _example_data
from _session_factory import make_session
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.paramsinfo import defaults_of, mr_params_default, parse_params_info
from mrpytools.core.prefs import set_pref
from mrpytools.core.roi_coords import get_roi_coordinates
from mrpytools.core.validate import isbase
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, is_empty
from mrpytools.mlab import mcolon, mround
from mrpytools.render.rois import mr_sub2ind
from mrpytools.roi import convert as C
from mrpytools.roi import groups as G
from mrpytools.roi import ops

#: the synthetic volume (x, y, z) the flats sample, its sform (1 mm voxels)
D = (8, 9, 7)
SFORM = np.array([[1.0, 0, 0, -4], [0, 1, 0, -5], [0, 0, 1, -3], [0, 0, 0, 1]])
PIXDIM = np.array([[1.0], [1.0], [1.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
PROJECT, RESTRICT = C.CONVERSION_TYPES


def _hdr(sform=SFORM, dims=D):
    """A NIfTI header of a ``dims`` volume (an anatomy's: a flat's or surface's base keeps its
    anatomy's header)."""
    dim = np.array([[3.0], [dims[0]], [dims[1]], [dims[2]], [1.0], [1.0], [1.0], [1.0]])
    return MatStruct(sform44=np.array(sform, float), qform44=np.array(sform, float),
                     sform_code=1.0, qform_code=1.0, pixdim=PIXDIM.copy(), dim=dim)


def _flat_coords(nr=5, nc=6):
    """The 'left' flat: pixel (r, c) (0-based) runs from voxel (r+2, c+2, 2) at depth 0 to
    (r+3, c+2, 6) at depth 1 -- at the reference depth 0.5 x is r+2.5, which MATLAB's round
    takes to r+3 --; pixels (0, 0) and (4, 5) are off the patch (coordinates 0)."""
    inner = np.zeros((nr, nc, 1, 3))
    outer = np.zeros((nr, nc, 1, 3))
    for r in range(nr):
        for c in range(nc):
            if (r, c) in ((0, 0), (nr - 1, nc - 1)):
                continue
            inner[r, c, 0] = [r + 2, c + 2, 2]
            outer[r, c, 0] = [r + 3, c + 2, 6]
    return inner, outer


def _flat(name, inner, outer, dims=D):
    cm = MatStruct(path="/nonexistent", flatFileName="f.off", innerCoordsFileName="i.off",
                   outerCoordsFileName="o.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=inner, outerCoords=outer, coords=inner,
                   dims=np.array([[float(d) for d in dims]]))
    return isbase(MatStruct(data=np.ones(inner.shape[:2]), hdr=_hdr(), name=name,
                            permutationMatrix=np.eye(3), coordMap=cm, type=1.0,
                            curCorticalDepth=np.array([[0.5, 0.5]])))[1]


def _surface(name, verts_inner, verts_outer, anat_dims):
    """A surface base over an anatomy of ``anat_dims`` (its header's): its coordMap.dims is
    hdr.dim([3 2 4]), the first two swapped, as importSurfaceOFF stores it."""
    n = verts_inner.shape[0]
    inner = verts_inner.reshape(1, n, 1, 3)
    outer = verts_outer.reshape(1, n, 1, 3)
    cm = MatStruct(path="/nonexistent", innerSurfaceFileName="s_WM.off",
                   innerCoordsFileName="s_WM.off", outerSurfaceFileName="s_GM.off",
                   outerCoordsFileName="s_GM.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=inner, outerCoords=outer, innerVtcs=verts_inner.copy(),
                   outerVtcs=verts_outer.copy(), tris=np.array([[1.0, 2, 3]]), coords=inner,
                   dims=np.array([[float(anat_dims[1]), float(anat_dims[0]),
                                   float(anat_dims[2])]]))
    return isbase(MatStruct(data=np.ones((1, n)), hdr=_hdr(dims=anat_dims), name=name,
                            permutationMatrix=np.eye(3), coordMap=cm, type=2.0,
                            curCorticalDepth=np.array([[0.5, 0.5]])))[1]


def _volume(name, sform=SFORM):
    return isbase(MatStruct(data=np.zeros(D), hdr=_hdr(sform), name=name,
                            permutationMatrix=np.eye(3), curCoords=np.array([[4.0, 4.0, 4.0]]),
                            sliceOrientation=3.0))[1]


#: the ROI rA: the reference voxels of pixels r, c = 1..3 of the left flat (x = r+3, y = c+2,
#: z = 4) and two voxels the flat never shows
RA = sorted({(r + 3, c + 2, 4) for r in range(1, 4) for c in range(1, 4)} | {(1, 1, 1), (8, 9, 7)})


def _ra_at(depth):
    """rA drawn at another reference depth: the voxels of pixels r, c = 1..3 at ``depth``, and
    the two voxels the flat never shows."""
    return sorted({(int(mround(r + 2 + depth)), c + 2, int(mround(2 + 4 * depth)))
                   for r in range(1, 4) for c in range(1, 4)} | {(1, 1, 1), (8, 9, 7)})


def _coords(voxels):
    c = np.array(sorted(voxels), float).T
    return np.vstack([c, np.ones((1, c.shape[1]))])


def _add_roi(v, name, voxels, created="left", xform=SFORM, voxel_size=(1.0, 1.0, 1.0)):
    """Add an ROI (as loadROI does: viewSet newROI) and make it the current ROI."""
    roi = MatStruct(name=name, coords=_coords(voxels), xform=np.array(xform, float),
                    voxelSize=np.array([list(voxel_size)], float), color="red", sformCode=1.0,
                    createdOnBase=created, displayOnBase=created)
    view_set(v, "newROI", roi)
    n = int(view_get(v, "nROIs"))
    view_set(v, "currentROI", n)
    return n


def _set(c):
    return set() if c is None or np.size(c) == 0 else {tuple(int(x) for x in col[:3])
                                                         for col in np.asarray(c).T}


@pytest.fixture
def sv(tmp_path, headless_ui, monkeypatch):
    """A session with one 8 x 9 x 7 scan (2 x 2 x 3 mm) and five bases: the flat 'left' (current),
    a flat 'right' elsewhere, the volume 'vol' (the flats' frame), a surface 'surf' over a
    6 x 10 x 5 anatomy and a volume 'tilted' in another frame. ROIs are added by each test."""
    monkeypatch.setattr(mlr, "warn", mlr.ui.warn)
    v = make_session(str(tmp_path / "s"), [np.ones((8, 9, 7, 3), dtype=np.float32)], junk=0)
    inner, outer = _flat_coords()
    right_inner = np.zeros((3, 3, 1, 3))
    right_outer = np.zeros((3, 3, 1, 3))
    for r in range(3):
        for c in range(3):
            right_inner[r, c, 0] = [1, c + 6, r + 1]
            right_outer[r, c, 0] = [2, c + 6, r + 1]
    grid = [(x, y) for x in range(1, 7) for y in range(1, 11)]
    vin = np.array([[x, y, 1.0] for x, y in grid])
    vout = np.array([[x, y, 4.0] for x, y in grid])
    tilted = SFORM.copy()
    tilted[0, 3] += 0.4
    bases = [_flat("left", inner, outer), _flat("right", right_inner, right_outer),
             _volume("vol"), _surface("surf", vin, vout, (6, 10, 5)), _volume("tilted", tilted)]
    v.s.baseVolumes = MatStructArray(bases, bases[0].fieldnames)
    v.s.curBase = 1.0
    headless_ui.calls.clear()
    yield v
    close_session()


# ==============================================================================================
# convertROICorticalDepth.m:77-180, transcribed line by line (on the port's viewGet/viewSet,
# getROICoordinates and modifyROI, which are validated elsewhere)
# ==============================================================================================
def _msub2ind(dims, x, y, z):
    out = []
    for a, b, c in zip(np.ravel(x), np.ravel(y), np.ravel(z)):
        if any(np.isnan(t) for t in (a, b, c)) or not (1 <= a <= dims[0] and 1 <= b <= dims[1]
                                                     and 1 <= c <= dims[2]):
            out.append(np.nan)
        else:
            out.append(a + (b - 1) * dims[0] + (c - 1) * dims[0] * dims[1])
    return np.array(out, float)


def _member(a, b):
    """[tf, loc] = ismember(a, b): the lowest index; NaN is never a member."""
    first = {}
    for i, x in enumerate(b):
        if not np.isnan(x) and x not in first:
            first[x] = i + 1
    loc = np.array([0 if np.isnan(x) else first.get(x, 0) for x in a], dtype=int)
    return loc > 0, loc


def matlab_convert(v, params, roinums, homogeneous_restrict=False, surface_dims=False):
    """The MATLAB loop for the ROIs ``roinums``; ``homogeneous_restrict`` passes the restricted
    ROI's coordinates with their row of ones (what the port's fix does for an ROI that the base
    shows completely), ``surface_dims`` takes a surface's dims from its anatomy, hdr.dim(2:4),
    and a plane base's as they are (the port's fix). Returns the ROIs skipped."""
    names = view_get(v, "roiNames")
    current = view_get(v, "currentROI")
    skipped = []
    for roinum in roinums:
        view_set(v, "curROI", roinum)
        created = view_get(v, "roiCreatedOnBase", names[roinum - 1])
        if not created:
            base = view_get(v, "curBase")
        else:
            base = view_get(v, "baseNum", created)
            if base is None:
                base = view_get(v, "curBase")
        base2roi = view_get(v, "base2roi", roinum, base)
        rbc, _ = get_roi_coordinates(v, roinum, None, None, base_num=base)
        if rbc is None:
            skipped.append(roinum)
            continue
        vox = view_get(v, "baseVoxelSize", base)
        cm = view_get(v, "baseCoordMap", base, params["referenceDepth"])
        dims = [int(d) for d in np.ravel(cm.dims)]
        if surface_dims and view_get(v, "baseType", base) == 2 and \
                is_empty(view_get(v, "baseVolume", base).get("plane")):
            dims = [int(d) for d in np.ravel(view_get(v, "baseHdr", base).dim)[1:4]]
        bcm = mround(cm.coords)
        ref = _msub2ind(dims, bcm[:, :, :, 0].ravel(order="F"), bcm[:, :, :, 1].ravel(order="F"),
                        bcm[:, :, :, 2].ravel(order="F"))
        lin = _msub2ind(dims, rbc[0], rbc[1], rbc[2])
        is_in, loc = _member(ref, lin)
        found = sorted(set(loc.tolist()) - {0})
        if len(found) / len(lin) < 0.1:
            skipped.append(roinum)
            continue
        ref_lin = lin[_member(lin, ref)[0]]
        if params["conversionType"] == PROJECT:
            if params["excludeOtherVoxels"]:
                ops.modify_roi(v, np.vstack([rbc, np.ones((1, rbc.shape[1]))]), base2roi, vox, 0)
            union = set()
            depths = mcolon(params["minDepth"], params["depthStep"], params["maxDepth"])
            cmd = view_get(v, "baseCoordMap", base, depths)
            co = np.asarray(cmd.coords)
            if co.ndim == 4:
                co = co[..., None]
            for d in range(co.shape[4]):
                bc = mround(co[:, :, :, :, d])
                l2 = _msub2ind(dims, bc[:, :, :, 0].ravel(order="F"),
                               bc[:, :, :, 1].ravel(order="F"), bc[:, :, :, 2].ravel(order="F"))
                union |= {x for x in l2[is_in] if not np.isnan(x)}
            new = np.array(sorted(union), dtype=np.int64) - 1
            x = new % dims[0] + 1
            y = (new // dims[0]) % dims[1] + 1
            z = new // (dims[0] * dims[1]) + 1
            ops.modify_roi(v, np.vstack([x, y, z, np.ones(x.size)]).astype(float), base2roi, vox, 1)
        else:
            cur = view_get(v, "roiCoords", roinum)
            remove = np.vstack([rbc, np.ones((1, rbc.shape[1]))]) if homogeneous_restrict else rbc
            ops.modify_roi(v, remove, base2roi, vox, 0)
            new = ref_lin.astype(np.int64) - 1
            x = new % dims[0] + 1
            y = (new // dims[0]) % dims[1] + 1
            z = new // (dims[0] * dims[1]) + 1
            ops.modify_roi(v, np.vstack([x, y, z, np.ones(x.size)]).astype(float), base2roi, vox, 1)
            view_set(v, "prevROIcoords", cur)
    view_set(v, "currentROI", current)
    return skipped


def _params(conversion=PROJECT, reference=0.5, lo=0.0, step=0.1, hi=1.0, exclude=1):
    return {"conversionType": conversion, "referenceDepth": reference, "minDepth": lo,
            "depthStep": step, "maxDepth": hi, "excludeOtherVoxels": exclude}


def _replay(v, roi, params, **kwargs):
    """The port (on a copy of the ROI's coordinates, the ROI put back after) and the MATLAB
    transcription: their results and undo states."""
    before = view_get(v, "roiCoords", roi)
    C.convert_roi_cortical_depth(v, params, roi_list=[roi], **kwargs)
    port = view_get(v, "roiCoords", roi), view_get(v, "prevROIcoords")
    view_set(v, "roiCoords", before, roi)
    matlab_convert(v, params, [roi], homogeneous_restrict=not kwargs.get("matlab"))
    ref = view_get(v, "roiCoords", roi), view_get(v, "prevROIcoords")
    view_set(v, "roiCoords", before, roi)
    return port, ref, before


# ==============================================================================================
# convertROICorticalDepth on the synthetic session
# ==============================================================================================
@pytest.mark.parametrize("params", [
    _params(), _params(exclude=0), _params(reference=0.3, lo=0.2, step=0.2, hi=0.8),
    _params(step=1 / 3), _params(reference=1.0, lo=0.5, step=0.25, hi=1.0, exclude=0),
    _params(reference=0.0, lo=0.0, step=0.5, hi=0.5)])
def test_projection_is_matlabs(sv, params):
    v = sv
    r = _add_roi(v, "rA", _ra_at(params["referenceDepth"]))
    for matlab in (True, False):
        (got, prev), (want, _), before = _replay(v, r, params, matlab=matlab)
        np.testing.assert_array_equal(got, want)
        assert got.shape[1] > before.shape[1] - 2 * params["excludeOtherVoxels"]
        if matlab and params["excludeOtherVoxels"]:
            assert np.size(prev) == 0          # MATLAB's undo state: the emptied ROI
        else:
            np.testing.assert_array_equal(prev, before)


def test_projection_keeps_matlabs_rounding_and_shared_voxels(sv):
    """Pixel r's voxel at depth 0.5 is x = r+2.5, which MATLAB's round takes to r+3 (numpy's
    round would take even r+2.5 down); the projection of rA through 0:0.1:1 is every depth's
    voxel of the nine pixels."""
    v = sv
    r = _add_roi(v, "rA", RA)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    want = set()
    for d in mcolon(0, 0.1, 1).ravel():
        for pr in range(1, 4):
            for pc in range(1, 4):
                want.add((int(mround(pr + 2 + d)), pc + 2, int(mround(2 + 4 * d))))
    assert _set(view_get(v, "roiCoords", r)) == want
    assert (5, 3, 4) in want and (4, 3, 4) in want   # pixel 1: depth 0.4 is x = 3.4 -> 3


def test_restrict_keeps_the_voxels_the_base_does_not_show(sv, headless_ui):
    """Restrict to reference depth removes the ROI's voxels the base shows -- those a pixel's
    segment from the inner to the outer surface passes through -- (keeping those that are also
    at the reference depth); the voxels the flat never shows stay -- the dialog's help. MATLAB
    removes them too."""
    v = sv
    r = _add_roi(v, "rA", RA)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])        # through every depth
    projected = view_get(v, "roiCoords", r)
    ops.modify_roi(v, _coords([(1, 1, 1), (8, 9, 7)]), np.eye(4), [1, 1, 1], 1)
    with_off = view_get(v, "roiCoords", r)
    C.convert_roi_cortical_depth(v, _params(RESTRICT), roi_list=[r])
    got = _set(view_get(v, "roiCoords", r))
    reference = {(x, y, z) for (x, y, z) in _set(projected) if z == 4 and
                 (x - 3, y - 2) in {(pr, pc) for pr in range(5) for pc in range(6)}}
    assert got == reference | {(1, 1, 1), (8, 9, 7)}
    np.testing.assert_array_equal(view_get(v, "prevROIcoords"), with_off)      # Undo
    view_set(v, "roiCoords", with_off, r)
    C.convert_roi_cortical_depth(v, _params(RESTRICT), roi_list=[r], matlab=True)
    assert _set(view_get(v, "roiCoords", r)) == reference


@pytest.mark.parametrize("bins", [3, 5, 11, 101])
def test_restrict_does_not_depend_on_the_cortical_depth_bins(sv, bins):
    """What Restrict counts as shown by the base -- the voxels a pixel's segment passes through
    -- does not depend on the corticalDepthBins preference, the depths the display draws
    (viewGet baseCoordMap's default 0:1/(bins-1):1): with 3 bins (depths 0, 0.5, 1) the voxels
    at z = 3 and 5 of the projected rA, between those depths, counted as off the base and
    stayed (30 voxels instead of 12)."""
    v = sv
    set_pref("corticalDepthBins", float(bins))
    assert np.asarray(view_get(v, "baseCoordMap", 1).coords).shape[4] == bins
    r = _add_roi(v, "rA", RA)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])        # through 0:0.1:1
    projected = _set(view_get(v, "roiCoords", r))
    assert {p[2] for p in projected} == {2, 3, 4, 5, 6}
    ops.modify_roi(v, _coords([(1, 1, 1), (8, 9, 7)]), np.eye(4), [1, 1, 1], 1)
    C.convert_roi_cortical_depth(v, _params(RESTRICT), roi_list=[r])
    reference = {p for p in projected if p[2] == 4}
    assert len(reference) == 12
    assert _set(view_get(v, "roiCoords", r)) == reference | {(1, 1, 1), (8, 9, 7)}


def _in_box(p0, d, voxel):
    """The segment p0 -> p0 + d meets the closed box of the voxel (its coordinates +- 0.5)."""
    lo, hi = np.asarray(voxel, float) - 0.5, np.asarray(voxel, float) + 0.5
    t0, t1 = 0.0, 1.0
    for a in range(3):
        if d[a] == 0:
            if not lo[a] <= p0[a] <= hi[a]:
                return False
            continue
        ta, tb = sorted(((lo[a] - p0[a]) / d[a], (hi[a] - p0[a]) / d[a]))
        t0, t1 = max(t0, ta), min(t1, tb)
    return t0 <= t1 + 1e-12


def test_the_voxels_a_segment_passes_through():
    """_crossed_voxels follows each segment exactly: it finds every voxel a fine sampling finds
    (MATLAB's round), and each voxel it finds is one the segment meets -- also for segments that
    begin or end outside the volume, or cross it."""
    rng = np.random.default_rng(7)
    dims = [30, 30, 30]
    segments = [(rng.uniform(4, 26, 3), rng.normal(0, 3, 3)) for _ in range(200)]
    for p0, d in segments[:40]:
        d[rng.integers(3)] = 0.0                           # (parallel to a face)
    segments += [(np.array([-50.0, 10.2, 20.7]), np.array([130.0, 3.1, -2.2])),
                 (np.array([29.4, -3.3, 5.5]), np.array([-1.7, 40.0, 30.1])),
                 (np.array([-9.0, -9.0, -9.0]), np.array([4.0, 2.0, 1.0]))]    # (all outside)
    for p0, d in segments:
        got = C._crossed_voxels(p0[None, :], d[None, :], dims)
        got = {tuple(int(t) for t in c[:3]) for c in C._ind2sub3(dims, got[~np.isnan(got)]).T}
        t = np.linspace(0, 1, 20001)[:, None]
        sampled = {tuple(int(x) for x in c) for c in mround(p0 + t * d)
                   if all(1 <= x <= n for x, n in zip(c, dims))}
        assert sampled <= got, sorted(sampled - got)
        assert all(_in_box(p0, d, c) for c in got), [c for c in got if not _in_box(p0, d, c)]
    assert len(got) == 0 and len(sampled) == 0
    # the ends: the voxels at depths 0 and 1 (MATLAB's round: 2.5 is 3); outside: none
    got = C._crossed_voxels(np.array([[2.5, 3.0, 4.0], [-5.0, 1.0, 1.0]]),
                            np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]), dims)
    assert got[0] == float(np.ravel(mr_sub2ind(dims, 3, 3, 4))[0]) and np.isnan(got[1])


def test_restrict_of_an_roi_in_another_frame(sv):
    """An ROI in another frame than the base (base2roi is not the identity): MATLAB passes the
    restricted coordinates with 3 rows and xformROIcoords' xform*coords fails -- the ROI is
    unchanged, its undo state set, the current ROI left on it; the port gives the coordinates
    their row of ones."""
    v = sv
    tilted = SFORM.copy()
    tilted[0, 3] += 0.4
    voxels = {(x, y, 4) for x in range(4, 7) for y in range(3, 6)}
    r1 = _add_roi(v, "first", {(1, 1, 1)})
    r = _add_roi(v, "rT", voxels, created="", xform=tilted)
    view_set(v, "currentROI", r1)
    assert not np.allclose(view_get(v, "base2roi", r, 1), np.eye(4))
    (got, prev), (want, _), before = _replay(v, r, _params(RESTRICT))
    np.testing.assert_array_equal(got, want)
    assert view_get(v, "currentROI") == r1
    with pytest.raises(ValueError):
        C.convert_roi_cortical_depth(v, _params(RESTRICT), roi_list=[r], matlab=True)
    np.testing.assert_array_equal(view_get(v, "roiCoords", r), before)
    assert view_get(v, "currentROI") == r                 # (MATLAB stops in its loop)
    # the projection works in both (MATLAB adds the row of ones there)
    for matlab in (True, False):
        (got, _), (want, _), _ = _replay(v, r, _params(), matlab=matlab)
        np.testing.assert_array_equal(got, want)


def test_the_base_the_roi_was_created_on(sv, headless_ui):
    """roiCreatedOnBase: a loaded flat is used even when another base is current; not set, or
    not loaded: the current base (with MATLAB's messages); a loaded volume base: the current
    base (MATLAB: baseCoordMap is [] and '.dims' fails)."""
    v = sv
    r = _add_roi(v, "rA", RA)
    view_set(v, "curBase", 2)                           # the right flat: rA is not on it
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    expected = view_get(v, "roiCoords", r)
    assert view_get(v, "roiCoords", r).shape[1] > 20
    view_set(v, "curBase", 1)
    for created, message in (("", "because roiCreatedOnBase has not been set."),
                             ("elsewhere", "because base:elsewhere which this roi was created on "
                                           "is not loaded"),
                             ("vol", "because base:vol which this roi was created on has no "
                                     "cortical depths (it is not a flat or a surface)")):
        n = _add_roi(v, f"r_{created or 'none'}", RA, created=created)
        headless_ui.calls.clear()
        C.convert_roi_cortical_depth(v, _params(), roi_list=[n])
        np.testing.assert_array_equal(view_get(v, "roiCoords", n), expected)
        assert any(m.endswith(message) and "based on base:left" in m
                   for m in headless_ui.messages), headless_ui.messages
    n = _add_roi(v, "r_vol2", RA, created="vol")
    with pytest.raises(AttributeError, match="Dot indexing"):
        C.convert_roi_cortical_depth(v, _params(), roi_list=[n], matlab=True)
    # no flat or surface to convert on: skipped with a warning
    view_set(v, "curBase", 3)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[n])
    assert "has no cortical depths (load a flat or a surface)" in headless_ui.warnings[-1]


def test_the_ten_percent_rule(sv, headless_ui):
    v = sv
    view_set(v, "curBase", 2)
    r = _add_roi(v, "rA", RA, created="")
    before = view_get(v, "roiCoords", r)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    assert headless_ui.warnings[-1] == (
        "(convertROICorticalDepth) !!! rA has less than 0% coordinates on surface right. Perhaps "
        "you need to load the base that it was orignally created on. !!!")
    np.testing.assert_array_equal(view_get(v, "roiCoords", r), before)
    # 9 of the ROI's voxels on the left flat: 9/91 is below 10% (ceil: 'less than 10%'), 9/90
    # is not
    view_set(v, "curBase", 1)
    far = {(x, y, z) for x in range(1, 9) for y in range(1, 10) for z in (1, 7)}
    far -= set(RA)
    on = [p for p in RA if p not in ((1, 1, 1), (8, 9, 7))]
    for extra, refused in ((82, True), (81, False)):
        n = _add_roi(v, f"r{extra}", set(on) | set(sorted(far)[:extra]), created="")
        headless_ui.calls.clear()
        C.convert_roi_cortical_depth(v, _params(exclude=0), roi_list=[n])
        assert any("less than 10% coordinates" in w for w in headless_ui.warnings) == refused
        if refused:
            assert headless_ui.warnings[-1].startswith(f"(convertROICorticalDepth) !!! r{extra} ")


def test_an_empty_depth_list(sv, headless_ui):
    """minDepth > maxDepth (or a step of 0): nothing is projected and nothing changes, with a
    warning; MATLAB first empties the ROI (excludeOtherVoxels) and then fails at ind2sub."""
    v = sv
    r = _add_roi(v, "rA", RA)
    before = view_get(v, "roiCoords", r)
    for p in (_params(lo=0.8, hi=0.2), _params(step=0)):
        assert C.convert_roi_cortical_depth(v, p, roi_list=[r]) is not None
        assert "is empty" in headless_ui.warnings[-1]
        np.testing.assert_array_equal(view_get(v, "roiCoords", r), before)
    with pytest.raises(IndexError):
        C.convert_roi_cortical_depth(v, _params(lo=0.8, hi=0.2), roi_list=[r], matlab=True)
    assert np.size(view_get(v, "roiCoords", r)) == 0


@pytest.mark.parametrize("exclude", [1, 0])
def test_a_projection_with_no_voxel_in_the_volume(sv, headless_ui, exclude):
    """Depths whose voxels are all off the volume (a script's 1.5: z = 8 > 7): the port changes
    nothing, with a warning. MATLAB fails only for an empty depth list (above): here its
    projection is 0 x 1 once the NaNs are dropped, which ind2sub's outputs fill rather than
    delete, and modifyROI adds nothing -- the ROI is emptied with excludeOtherVoxels (the undo
    state the emptied ROI, as for any projection that excludes), unchanged without."""
    v = sv
    r = _add_roi(v, "rA", RA)
    before = view_get(v, "roiCoords", r)
    p = _params(lo=1.5, hi=1.5, exclude=exclude)
    C.convert_roi_cortical_depth(v, p, roi_list=[r])
    assert headless_ui.warnings[-1] == ("(convertROICorticalDepth) rA: no voxel at the depths "
                                        "minDepth:depthStep:maxDepth: nothing changed")
    np.testing.assert_array_equal(view_get(v, "roiCoords", r), before)
    (got, prev), (want, want_prev), _ = _replay(v, r, p, matlab=True)
    np.testing.assert_array_equal(got, want)
    assert _set(prev) == _set(want_prev)
    if exclude:
        assert _set(got) == set() and _set(prev) == set()
    else:
        np.testing.assert_array_equal(got, before)
        np.testing.assert_array_equal(prev, before)


def test_a_one_character_roi_name(sv):
    """MATLAB reads the creation base by name, and viewGet roiNum takes 'a' for character code
    97: 'no roi a found'. The port reads it by number."""
    v = sv
    r = _add_roi(v, "a", RA)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    assert view_get(v, "roiCoords", r).shape[1] > 20
    with pytest.raises(AssertionError, match="no roi a found"):
        C.convert_roi_cortical_depth(v, _params(), roi_list=[r], matlab=True)


def test_a_surface_uses_the_anatomys_dimensions(sv):
    """A surface's coordMap.dims is the anatomy's with the first two swapped (here 10 x 6 x 5 for
    6 x 10 x 5): MATLAB indexes with it, so the vertices and ROI voxels with y > 6 are never
    found -- a projection drops them, a restriction removes them; the port swaps back."""
    v = sv
    view_set(v, "curBase", 4)
    voxels = {(x, y, int(mround(2.5))) for x in range(1, 7) for y in range(1, 11)}
    r = _add_roi(v, "rS", voxels, created="surf")
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    full = {(x, y, z) for x in range(1, 7) for y in range(1, 11) for z in range(1, 5)}
    assert _set(view_get(v, "roiCoords", r)) == full
    view_set(v, "roiCoords", _coords(voxels), r)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r], matlab=True)
    assert _set(view_get(v, "roiCoords", r)) == {p for p in full if p[1] <= 6}
    view_set(v, "roiCoords", _coords(full), r)
    C.convert_roi_cortical_depth(v, _params(RESTRICT), roi_list=[r])
    assert _set(view_get(v, "roiCoords", r)) == {p for p in full if p[2] == 3}
    view_set(v, "roiCoords", _coords(full), r)
    C.convert_roi_cortical_depth(v, _params(RESTRICT), roi_list=[r], matlab=True)
    assert _set(view_get(v, "roiCoords", r)) == {p for p in full if p[2] == 3 and p[1] <= 6}
    # the anatomy's dimensions are its header's, whatever coordMap.dims holds (here unswapped,
    # as no importSurfaceOFF stores them) ...
    base = view_get(v, "baseVolume", 4).copy(deep=False)
    cm = base.coordMap.copy(deep=False)
    cm.dims = np.array([[6.0, 10.0, 5.0]])
    base.coordMap = cm
    v.s.baseVolumes[3] = base
    view_set(v, "roiCoords", _coords(voxels), r)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    assert _set(view_get(v, "roiCoords", r)) == full
    # ... and without them coordMap.dims swapped back (viewGet 'baseSurfaceDims')
    hdr = base.hdr.copy(deep=False)
    hdr.rmfield("dim")
    base.hdr = hdr
    cm.dims = np.array([[10.0, 6.0, 5.0]])
    view_set(v, "roiCoords", _coords(voxels), r)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[r])
    assert _set(view_get(v, "roiCoords", r)) == full


def test_a_plane_base_keeps_its_dimensions(sv):
    """A plane base (mlrAnatomy's Make plane) is type 2 like a surface, but its coordMap.dims is
    the canonical volume's size, unswapped (mlrAnatomyPlugin.m:557), which its coordinates
    index: on the 8 x 9 x 7 volume its 8 voxels with y = 9 are found, with or without
    ``matlab`` (a surface's swap undone for it would make them NaN: 64 of 72 left)."""
    from mrpytools.plugins.mlrAnatomy import make_plane_base
    v = sv
    view_set(v, "newBase", make_plane_base(view_get(v, "baseVolume", 3)))
    b = int(view_get(v, "numberofBaseVolumes"))
    cm = view_get(v, "baseCoordMap", b, 0.5)
    assert view_get(v, "baseType", b) == 2 and np.ravel(cm.dims).tolist() == [8, 9, 7]
    voxels = {tuple(int(t) for t in p) for p in mround(np.asarray(cm.coords)).reshape(-1, 3)}
    assert len(voxels) == 72 and sum(p[1] == 9 for p in voxels) == 8
    view_set(v, "curBase", b)
    r = _add_roi(v, "onPlane", voxels, created=view_get(v, "baseName", b))
    for conversion in (PROJECT, RESTRICT):
        for matlab in (False, True):
            view_set(v, "roiCoords", _coords(voxels), r)
            C.convert_roi_cortical_depth(v, _params(conversion), roi_list=[r], matlab=matlab)
            assert _set(view_get(v, "roiCoords", r)) == voxels, (conversion, matlab)
    # the transcription with the port's dims (a plane's as they are) agrees
    view_set(v, "roiCoords", _coords(voxels), r)
    matlab_convert(v, _params(), [r], surface_dims=True)
    assert _set(view_get(v, "roiCoords", r)) == voxels


def test_dialogs_defaults_and_cancel(sv, headless_ui, monkeypatch):
    """The parameter dialog's defaults follow the current base's cortical depth and the
    corticalDepthBins preference; then the ROI list (a checkbox per ROI, 'all'); Cancel in the
    first ends the command (MATLAB still asks for the ROIs)."""
    v = sv
    r1 = _add_roi(v, "rA", RA)
    r2 = _add_roi(v, "lh.V1", RA)
    seen = []
    answers = {}

    def dialog(title, info, defaults=None, **kwargs):
        seen.append((title, info))
        if answers.get(title, "ok") is None:
            return None
        vals = defaults_of(parse_params_info(info))
        vals.update(answers.get(title) or {})
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    base = view_get(v, "baseVolume", 1).copy(deep=False)
    base.curCorticalDepth = np.array([[0.7, 0.3]])
    view_set(v, "curBase", 1)
    v.s.baseVolumes[0] = base
    info = C.cortical_depth_params_info(v)
    p = mr_params_default(info)
    assert (p.referenceDepth, p.minDepth, p.maxDepth, p.depthStep) == (0.5, 0.3, 0.7, 0.1)
    assert p.conversionType == PROJECT and p.excludeOtherVoxels == 1
    assert info[1][4] == "incdec=[-0.100000 0.100000]"
    before = [view_get(v, "roiCoords", n) for n in (r1, r2)]
    answers[C.DEPTH_ROIS_TITLE] = {"lh_period_V1": 1}
    out = C.convert_roi_cortical_depth(v)
    assert [t for t, _ in seen] == [C.DEPTH_TITLE, C.DEPTH_ROIS_TITLE]
    assert [row[0] for row in seen[1][1]] == ["rA", "lh_period_V1", "all"]
    assert seen[1][1][1][3] == "Convert cortical depth of ROI 2: lh.V1"
    assert out.minDepth == 0.3 and "paramInfo" in out
    np.testing.assert_array_equal(view_get(v, "roiCoords", r1), before[0])
    assert view_get(v, "roiCoords", r2).shape[1] != before[1].shape[1]
    seen.clear()
    answers[C.DEPTH_TITLE] = None
    assert C.convert_roi_cortical_depth(v) is None and [t for t, _ in seen] == [C.DEPTH_TITLE]
    seen.clear()
    assert C.convert_roi_cortical_depth(v, matlab=True) is None
    assert [t for t, _ in seen] == [C.DEPTH_TITLE, C.DEPTH_ROIS_TITLE]
    seen.clear()
    answers[C.DEPTH_TITLE] = {"conversionType": RESTRICT}
    assert C.convert_roi_cortical_depth(v, just_get_params=True).conversionType == RESTRICT
    assert [t for t, _ in seen] == [C.DEPTH_TITLE]
    seen.clear()
    assert C.convert_roi_cortical_depth(v, default_params=True, just_get_params=True) \
        .conversionType == PROJECT and seen == []


def test_script_mode_converts_every_roi(sv, headless_ui):
    v = sv
    r1 = _add_roi(v, "rA", RA)
    r2 = _add_roi(v, "rB", RA)
    view_set(v, "currentROI", r1)
    out = C.convert_roi_cortical_depth(v, {"conversionType": PROJECT})     # defaults for the rest
    assert out.referenceDepth == 0.5 and out.excludeOtherVoxels == 1
    assert headless_ui.messages[0] == "(convertROICorticalDepth) coverting all ROIs in the view"
    assert "(convertROICorticalDepth) Processing ROI 2:rB" in headless_ui.messages
    assert view_get(v, "roiCoords", r1).shape == view_get(v, "roiCoords", r2).shape
    assert view_get(v, "currentROI") == r1
    assert ("refresh_display", (view_get(v, "viewNum"),)) in \
        [(c.name, c.args) for c in headless_ui.calls]
    assert C.convert_roi_cortical_depth(v, {"conversionType": "project"}, matlab=True) is not None
    with pytest.raises(ValueError, match="unknown conversionType"):
        C.convert_roi_cortical_depth(v, {"conversionType": "project"})


def test_no_roi_and_the_menu_rule(sv, headless_ui):
    v = sv
    assert C.convert_roi_cortical_depth(v, _params()) is None
    assert headless_ui.warnings == ["(convertROICorticalDepth) No currently loaded ROIs"]
    enabled = []
    for b in (1, 2, 3, 4, 5):
        view_set(v, "curBase", b)
        enabled.append(C.cortical_depth_enabled(v))
    assert enabled == [True, True, False, True, False]
    assert not C.cortical_depth_enabled(None)


# ==============================================================================================
# convertROI
# ==============================================================================================
def test_convert_roi_dialog_rows(sv):
    """Each ROI's space as convertROI's dialog shows it: the current scan's, the current base's,
    the first base with the ROI's xform (with the voxel size row, which MATLAB adds whether a
    base is found or not), or 'Unknown/Not loaded'."""
    v = sv
    scan = view_get(v, "scanXform")
    _add_roi(v, "onBase", RA)
    _add_roi(v, "onScan", {(1, 2, 3)}, xform=scan, voxel_size=(2.0, 2.0, 3.0))
    other = SFORM.copy()
    other[1, 3] += 7
    _add_roi(v, "lost ROI", {(1, 2, 3)}, xform=other)
    view_set(v, "curBase", 5)                       # 'tilted': the first base with SFORM is 'left'
    info = C.convert_roi_params_info(v)
    rows = [(r[0], r[1]) for r in info[2:]]
    assert info[1][1] == ["left", "right", "vol", "surf", "tilted", "current scan"]
    assert [r[0] for r in rows] == ["onBase", "onBase_voxelSize", "onBase_space", "onScan",
                                    "onScan_space", "lost_ROI", "lost_ROI_voxelSize",
                                    "lost_ROI_space"]
    assert rows[2][1] == "left" and rows[4][1] == "Current Scan"
    assert rows[7][1] == "Unknown/Not loaded"
    view_set(v, "curBase", 1)
    info = C.convert_roi_params_info(v)
    assert info[3][0] == "onBase_space" and info[3][1] == "Current Base (left)"


def test_convert_roi_coordinates_and_adopt_xform(sv, headless_ui, monkeypatch):
    v = sv
    r = _add_roi(v, "rA", RA)
    names = iter(["rA_scan", "rA_tilted", "rA_adopt"])
    monkeypatch.setattr(mlr.ui, "ask_params",
                        lambda t, i, d: {"roiName": next(names), "replace": 0})
    C.convert_roi(v, {"conversionType": "Convert coordinates",
                      "destinationSpace": "current scan"}, roi_list=[r])
    want, _ = get_roi_coordinates(v, r, None)
    new = view_get(v, "roi", 2)
    assert new.name == "rA_scan"
    np.testing.assert_array_equal(new.coords[:3], want)
    np.testing.assert_array_equal(new.xform, view_get(v, "scanXform"))
    np.testing.assert_array_equal(np.ravel(new.voxelSize), [2, 2, 3])
    assert headless_ui.messages[0] == ("(convertROI) Converting ROI 1:rA to current scan "
                                       "coordinate space")
    C.convert_roi(v, {"conversionType": "Convert coordinates", "destinationSpace": "tilted",
                      "rA": 1})
    want, _ = get_roi_coordinates(v, r, 0, base_num=5)
    np.testing.assert_array_equal(view_get(v, "roiCoords", 3)[:3], want)
    np.testing.assert_array_equal(view_get(v, "roi", 3).xform, view_get(v, "baseXform", 5))
    C.convert_roi(v, {"conversionType": "Only adopt xform", "destinationSpace": "current scan"},
                  roi_list=[r])
    adopted = view_get(v, "roi", 4)
    np.testing.assert_array_equal(adopted.coords, view_get(v, "roiCoords", r))
    np.testing.assert_array_equal(adopted.xform, view_get(v, "scanXform"))
    assert headless_ui.messages[-1] == "(convertROI) Adopting current scan xform for ROI 1:rA"
    assert view_get(v, "currentROI") == r
    with pytest.raises(ValueError, match="neither a loaded base"):
        C.convert_roi(v, {"conversionType": "Convert coordinates", "destinationSpace": "x"},
                      roi_list=[r])


def test_convert_roi_dialog_and_cancel(sv, headless_ui, monkeypatch):
    v = sv
    _add_roi(v, "rA", RA)
    _add_roi(v, "rB", RA)
    titles = []

    def dialog(title, info, defaults=None, **kwargs):
        titles.append(title)
        vals = defaults_of(parse_params_info(info))
        vals.update({"destinationSpace": "current scan", "rB": 1})
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    monkeypatch.setattr(mlr.ui, "ask_params", lambda t, i, d: {"roiName": "rB2", "replace": 0})
    out = C.convert_roi(v)
    assert titles == [C.COORDINATES_TITLE] and out.rB == 1 and out.rA == 0
    assert view_get(v, "roiNames") == ["rA", "rB", "rB2"]
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert C.convert_roi(v) is None and view_get(v, "nROIs") == 3


def test_convert_roi_without_a_base_and_one_character_names(sv, monkeypatch):
    """No base loaded: MATLAB's baseName is undefined; the port converts to the current scan. A
    one-character name: MATLAB looks the ROI up by name, viewGet roiNum takes 'a' for a
    character code, and the current ROI is converted instead."""
    v = sv
    r = _add_roi(v, "rA", RA)
    a = _add_roi(v, "a", {(2, 2, 2)})
    view_set(v, "currentROI", r)
    monkeypatch.setattr(mlr.ui, "ask_params", lambda t, i, d: {"roiName": d["roiName"] + "_c",
                                                                "replace": 0})
    p = {"conversionType": "Only adopt xform", "destinationSpace": "current scan"}
    C.convert_roi(v, p, roi_list=[a])
    assert _set(view_get(v, "roiCoords", 3)) == {(2, 2, 2)}
    C.convert_roi(v, p, roi_list=[a], matlab=True)
    assert view_get(v, "roiName", 4) == "rA_c"
    assert _set(view_get(v, "roiCoords", 4)) == set(RA)
    v.s.baseVolumes = MatStructArray([])
    v.s.curBase = None
    with pytest.raises(NameError, match="baseName"):
        C.convert_roi(v, p, roi_list=[r], matlab=True)
    assert C.convert_roi_params_info(v)[1][1] == ["current scan"]
    C.convert_roi(v, p, roi_list=[r])
    # (rA converted to the scan, with the scan's xform; newROI's dialog asked twice -- 'rA', then
    # 'rA_c', were taken)
    assert view_get(v, "roiNames") == ["rA", "a", "a_c", "rA_c", "rA_c_c"]
    assert _set(view_get(v, "roiCoords", 5)) == set(RA)
    np.testing.assert_array_equal(view_get(v, "roi", 5).xform, view_get(v, "scanXform"))


# ==============================================================================================
# ROI > Show > Set Group
# ==============================================================================================
def test_set_group_dialog_rows_and_callbacks(sv, headless_ui):
    v = sv
    for name in ("lV1", "lV2", "rV1", "lh.V1_exvivo"):
        _add_roi(v, name, {(1, 1, 1)})
    view_set(v, "roiGroup", ["lV2", "lh.V1_exvivo"])
    info = G.set_group_params_info(v)
    assert [(r[0], r[1]) for r in info[:4]] == [("lV1", 0), ("lV2", 1), ("rV1", 0),
                                                 ("lh_period_V1_exvivo", 1)]
    params = {p.name: p for p in parse_params_info(info)}
    assert params["all"].kind == params["none"].kind == "pushbutton"
    assert params["all"].button_string == "all" and params["all"].pass_params
    assert params["begins"].kind == params["contains"].kind == "string"
    names = ["lV1", "lV2", "rV1", "lh.V1_exvivo"]
    values = defaults_of(parse_params_info(info))

    def last_set():
        return headless_ui.calls_to("params_set")[-1].args[0]
    assert params["all"].callback(params["all"].callback_arg, values) == 0
    assert last_set() == {"lV1": 1, "lV2": 1, "rV1": 1, "lh_period_V1_exvivo": 1}
    params["none"].callback(params["none"].callback_arg, values)
    assert set(last_set().values()) == {0}
    params["begins"].callback(names, dict(values, begins="lV"))
    assert last_set() == {"lV1": 1, "lV2": 1, "rV1": 0, "lh_period_V1_exvivo": 0}
    params["begins"].callback(names, dict(values, begins=""))           # strncmp(n,'',0): true
    assert set(last_set().values()) == {1}
    params["contains"].callback(names, dict(values, contains="V1"))
    assert last_set() == {"lV1": 1, "lV2": 0, "rV1": 1, "lh_period_V1_exvivo": 1}
    params["contains"].callback(names, dict(values, contains="v1"))     # case-sensitive
    assert set(last_set().values()) == {0}
    params["contains"].callback(names, dict(values, contains=""))       # strfind(n,''): []
    assert set(last_set().values()) == {0}
    # MATLAB's params.(roiName): an invalid field name for lh.V1_exvivo
    with pytest.raises(ValueError, match="Invalid field name: 'lh.V1_exvivo'"):
        G.set_special_group_all((names, 1), values, matlab=True)
    with pytest.raises(ValueError, match="Invalid field name"):
        G.set_special_group_contains(names, dict(values, contains="V"), matlab=True)
    G.set_special_group_all((names[:3], 1), values, matlab=True)
    assert last_set() == {"lV1": 1, "lV2": 1, "rV1": 1}
    assert G.group_from_values(names, dict(values, lV1=1, rV1=0)) == ["lV1", "lV2",
                                                                      "lh.V1_exvivo"]


@pytest.mark.parametrize("before, after", [("all perimeter", "group perimeter"),
                                            ("all", "group"), ("selected", "group"),
                                            ("selected perimeter", "group perimeter"),
                                            ("hide", "group"), ("group", "group"),
                                            ("group perimeter", "group perimeter")])
def test_set_group_ok_shows_the_group(sv, headless_ui, monkeypatch, before, after):
    v = sv
    for name in ("lV1", "lV2", "rV1"):
        _add_roi(v, name, {(1, 1, 1)})
    view_set(v, "showROIs", before)
    seen = []

    def dialog(title, info, defaults=None, **kwargs):
        seen.append(title)
        return dict(defaults_of(parse_params_info(info)), lV1=1, lV2=0, rV1=1)
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert G.set_roi_group_command(v) == ["lV1", "rV1"]
    assert seen == [G.TITLE]
    assert view_get(v, "roiGroupNames") == ["lV1", "rV1"]
    np.testing.assert_array_equal(np.ravel(view_get(v, "roiGroup")), [1, 3])
    assert view_get(v, "showROIs") == after
    assert ("refresh_display", (view_get(v, "viewNum"),)) in \
        [(c.name, c.args) for c in headless_ui.calls]


def test_set_group_cancel_script_and_no_roi(sv, headless_ui, monkeypatch):
    v = sv
    assert G.set_roi_group(v) is None and not headless_ui.calls_to("params_dialog")
    for name in ("lV1", "lV2", "rV1"):
        _add_roi(v, name, {(1, 1, 1)})
    view_set(v, "roiGroup", ["lV2"])
    view_set(v, "showROIs", "all")
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert G.set_roi_group(v) is None
    assert view_get(v, "roiGroupNames") == ["lV2"] and view_get(v, "showROIs") == "all"
    assert G.set_roi_group(v, [3, "lV1"]) == ["rV1", "lV1"]
    assert view_get(v, "roiGroupNames") == ["rV1", "lV1"] and view_get(v, "showROIs") == "group"
    assert G.set_roi_group(v, []) == [] and view_get(v, "roiGroup") is None
    with pytest.raises(ValueError, match="no ROI 9"):
        G.set_roi_group(v, [9])


def test_params_set_without_a_gui_records_the_values(headless_ui):
    mlr.ui.params_set({"a": 1})
    assert headless_ui.calls_to("params_set")[-1].args == ({"a": 1},)


# ==============================================================================================
# the example session (read only)
# ==============================================================================================
def _example_anatomy_name(session_dir, pattern):
    """The name of the example session's Anatomy file matching ``pattern`` (the part of the name
    that is not the subject's ID: tests/_example_data.py), without the extension -- the name of
    the base made from it: '*_left_WM.hdr' the left white-matter surface,
    '*_left_WM_Flat_77_44_114_Rad45.hdr' its Rad45 flat patch."""
    anat = os.path.join(session_dir, "Anatomy")
    return os.path.splitext(_example_data.find_name(anat, pattern))[0]


@pytest.fixture
def example(session_dir, headless_ui, monkeypatch):
    """The example session's view as mrLastView.mat leaves it: the two surfaces, the two flats
    (the left one current) and the tseries volume, lV1 (created on the left flat)."""
    from mrpytools.core.lastview import mr_open_window
    flat = _example_anatomy_name(session_dir, "*_left_WM_Flat_77_44_114_Rad45.hdr")
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = mr_open_window()
    assert view_get(v, "baseName") == flat
    assert view_get(v, "roiNames") == ["lV1"]
    yield v
    close_session()


@pytest.mark.session
@pytest.mark.parametrize("params", [
    _params(), _params(exclude=0), _params(reference=0.3, lo=0.2, step=0.2, hi=0.8),
    _params(step=1 / 3), _params(RESTRICT), _params(RESTRICT, reference=0.7)])
def test_example_lv1_on_the_left_flat(example, params):
    """lV1 is on the left flat: the port, with or without ``matlab``, is MATLAB's arithmetic
    (the restriction's fix changes nothing for an ROI the flat shows completely)."""
    v = example
    for matlab in (False, True):
        (got, prev), (want, _), before = _replay(v, 1, params, matlab=matlab)
        np.testing.assert_array_equal(got, want)
        if params["conversionType"] == RESTRICT or not matlab:
            np.testing.assert_array_equal(prev, before)
    if params == _params():
        assert before.shape[1] == 1379 and got.shape[1] == 3801


@pytest.mark.session
def test_example_surface_and_the_anatomy_dimensions(example, session_dir):
    """On the left surface (coordMap.dims 256 x 176 x 256 for the 176 x 256 x 256 anatomy) lV1
    (y <= 67) projects alike with or without ``matlab``; restricted, it keeps the voxels no
    vertex's segment from the inner to the outer surface passes through -- 23 of them, each next
    to one a segment passes through: the surface samples the cortex at its vertices, the flat
    lV1 was drawn on between them --, which MATLAB removes (963 voxels left). The voxels sampled
    at the corticalDepthBins preference's 11 depths miss 41 of lV1's, at 101 depths 24 (the
    port follows the segments exactly). An ROI of surface voxels across y = 176 loses its part
    beyond in MATLAB."""
    v = example
    surface = _example_anatomy_name(session_dir, "*_left_WM.hdr")       # base 1's name
    view_set(v, "roiCreatedOnBase", surface, 1)
    results = {}
    for params in (_params(), _params(RESTRICT)):
        for matlab in (False, True):
            before = view_get(v, "roiCoords", 1)
            C.convert_roi_cortical_depth(v, params, roi_list=[1], matlab=matlab)
            results[params["conversionType"], matlab] = _set(view_get(v, "roiCoords", 1))
            view_set(v, "roiCoords", before, 1)
    assert results[PROJECT, False] == results[PROJECT, True]
    lv1 = _set(view_get(v, "roiCoords", 1))
    # the voxels the vertices' segments reach when sampled at some depths (an independent count;
    # sampling finds only some of the voxels a segment passes through)
    cm = view_get(v, "baseCoordMap", 1, np.array([0.0, 1.0]))
    inner = np.asarray(cm.coords)[0, :, 0, :, 0]
    delta = np.asarray(cm.coords)[0, :, 0, :, 1] - inner
    dims = [int(d) for d in np.ravel(view_get(v, "baseHdr", 1).dim)[1:4]]

    def linear(voxels):
        a = np.array(sorted(voxels), float).T
        return mr_sub2ind(dims, a[0], a[1], a[2])

    def reached(depths):
        lin = np.concatenate([mr_sub2ind(dims, *mround(inner + d * delta).T) for d in depths])
        return np.unique(lin[~np.isnan(lin)])

    def missed(depths):
        lin = linear(lv1)
        return set(lin[~np.isin(lin, reached(depths))].tolist())
    fixed, matlab = results[RESTRICT, False], results[RESTRICT, True]
    kept = fixed - matlab
    assert matlab <= fixed and len(matlab) == 963 and len(kept) == 23 and kept <= lv1
    at_bins, finer = missed(mcolon(0, 0.1, 1).ravel()), missed(mcolon(0, 0.01, 1).ravel())
    assert len(at_bins) == 41 and len(finer) == 24
    assert set(linear(kept).tolist()) <= finer <= at_bins
    near = reached(mcolon(0, 0.01, 1).ravel())
    for x, y, z in kept:                  # (each next to a voxel a segment passes through)
        around = linear({(x + a, y + b, z + c) for a in (-1, 0, 1) for b in (-1, 0, 1)
                         for c in (-1, 0, 1)} - {(x, y, z)})
        assert np.isin(around, near).any(), (x, y, z)
    cm = view_get(v, "baseCoordMap", 1, 0.5)
    c = mround(np.asarray(cm.coords)[0, :, 0, :])
    voxels = {tuple(int(t) for t in p) for p in c if 170 <= p[1] <= 182 and 128 <= p[2] <= 140}
    assert any(p[1] > 176 for p in voxels) and any(p[1] <= 176 for p in voxels)
    roi = MatStruct(name="across", coords=_coords(voxels), xform=view_get(v, "baseXform", 1),
                    voxelSize=np.array([[1.0, 1.0, 1.0]]), color="red", sformCode=1.0,
                    createdOnBase=surface)
    view_set(v, "newROI", roi)
    view_set(v, "currentROI", 2)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[2])
    fixed = _set(view_get(v, "roiCoords", 2))
    view_set(v, "roiCoords", _coords(voxels), 2)
    matlab_convert(v, _params(), [2], surface_dims=True)
    assert _set(view_get(v, "roiCoords", 2)) == fixed
    view_set(v, "roiCoords", _coords(voxels), 2)
    C.convert_roi_cortical_depth(v, _params(), roi_list=[2], matlab=True)
    matlab = _set(view_get(v, "roiCoords", 2))
    view_set(v, "roiCoords", _coords(voxels), 2)
    matlab_convert(v, _params(), [2])
    assert _set(view_get(v, "roiCoords", 2)) == matlab
    # MATLAB finds no voxel beyond y = 176: the vertices there project nothing, and the ROI's
    # voxels there are removed (excludeOtherVoxels)
    assert matlab < fixed and not any(p[1] > 176 for p in matlab)
    assert {p for p in voxels if p[1] > 176} <= fixed


@pytest.mark.session
def test_example_convert_lv1_to_the_scan(example, session_dir, monkeypatch):
    v = example
    monkeypatch.setattr(mlr.ui, "ask_params", lambda t, i, d: {"roiName": "lV1_scan",
                                                                "replace": 0})
    info = C.convert_roi_params_info(v)
    flat = _example_anatomy_name(session_dir, "*_left_WM_Flat_77_44_114_Rad45.hdr")
    assert info[3][0] == "lV1_space" and info[3][1] == f"Current Base ({flat})"
    C.convert_roi(v, {"conversionType": "Convert coordinates",
                      "destinationSpace": "current scan"}, roi_list=[1])
    want, _ = get_roi_coordinates(v, 1, None)
    np.testing.assert_array_equal(view_get(v, "roiCoords", 2)[:3], want)
    np.testing.assert_array_equal(view_get(v, "roi", 2).xform, view_get(v, "scanXform"))
