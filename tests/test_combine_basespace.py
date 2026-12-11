"""Combine/Transform Overlays' baseSpace, baseSpaceInterp and exportToNewGroup (edit/combine.py,
edit/combinebase.py) on synthetic flat maps, each result recomputed with the pieces MATLAB's
code uses (getBaseSpaceOverlay, validated in test_export.py / test_export_reference.py; the
put-back of combineTransformOverlays.m:357-404 and 455-481 transcribed statement by statement
below), and on the example session's left flat (read only; the export on a minimal copy).
The comparison with MATLAB's own results is the last section (validation/combinebase_check.m,
suite 'combinebase' of tests/_reference.py: skipped while its reference file is missing).
"""

import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _reference import reference
from _session_factory import make_session
from mrpytools.combine import functions as CF
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.prefs import get_pref, set_pref
from mrpytools.core.validate import isanalysis, isbase, isoverlay
from mrpytools.core.view import new_view, to_cell, view_get, view_set
from mrpytools.edit import combine as C
from mrpytools.edit import combinebase as CB
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, loadmat
from mrpytools.mlab import mround
from mrpytools.render import basespace as B

# the commands' messages (mlr.warn: warnings.warn without a GUI) are asserted on where they matter
pytestmark = pytest.mark.filterwarnings(r"ignore:\(combineTransformOverlays\):UserWarning",
                                        r"ignore:\(feval\):UserWarning")

DIMS = (8, 9, 7)                         # scan voxels, 2 x 2 x 3 mm (make_session)
PIXDIM = np.array([[1.0], [1.0], [1.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
NR, NC = 5, 6                            # the flat's pixels
BINS = 3                                 # corticalDepthBins in these tests (11 is the default)


def _sform(origin_inside):
    """The 1 mm anatomy's sform. Its base2scan has the anatomy's voxel (0,0,0) -- where the
    flat's coordinates are 0 off the patch -- far outside the scan (False), or inside it, at
    scan voxel (3,3,2) (True)."""
    t = (5.0, 5.0, 4.0) if origin_inside else (-4.0, -5.0, -3.0)
    return np.array([[1.0, 0, 0, t[0]], [0, 1, 0, t[1]], [0, 0, 1, t[2]], [0, 0, 0, 1]])


def _flat_base(name="flat", origin_inside=False):
    """The flat: pixel (r, c) runs from voxel (2r+o, 2c+o, z0) at depth 0 to z0+4 at depth 1
    (o = 1 with the origin inside the scan, else 6, so that every pixel is inside the scan);
    pixels (0,0) and (NR-1,NC-1) are off the patch (coordinates 0)."""
    o, z0 = (1, 2) if origin_inside else (6, 8)
    inner = np.zeros((NR, NC, 1, 3))
    outer = np.zeros((NR, NC, 1, 3))
    for r in range(NR):
        for c in range(NC):
            if (r, c) in ((0, 0), (NR - 1, NC - 1)):
                continue
            inner[r, c, 0] = [2 * r + o, 2 * c + o, z0]
            outer[r, c, 0] = [2 * r + o, 2 * c + o, z0 + 4]
    sform = _sform(origin_inside)
    dim = np.array([[3.0], [20.0], [20.0], [20.0], [1.0], [1.0], [1.0], [1.0]])
    hdr = MatStruct(sform44=sform.copy(), qform44=sform.copy(), sform_code=1.0, qform_code=1.0,
                    pixdim=PIXDIM.copy(), dim=dim)
    cm = MatStruct(path="/nonexistent", flatFileName="f.off", innerCoordsFileName="i.off",
                   outerCoordsFileName="o.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=inner, outerCoords=outer, coords=inner,
                   dims=np.array([[20.0, 20.0, 20.0]]))
    image = np.linspace(0.1, 0.9, NR * NC).reshape(NR, NC)
    image[0, 0] = image[-1, -1] = np.nan                      # off the patch
    return isbase(MatStruct(data=image, hdr=hdr, name=name, permutationMatrix=np.eye(3),
                            coordMap=cm, type=1.0,
                            curCorticalDepth=np.array([[0.5, 0.5]])))[1]


def _volume_base(name="vol"):
    dim = np.array([[3.0], [8.0], [9.0], [7.0], [1.0], [1.0], [1.0], [1.0]])
    sform = np.diag([2.0, 2.0, 3.0, 1.0])
    hdr = MatStruct(sform44=sform, qform44=sform.copy(), sform_code=1.0, qform_code=1.0,
                    pixdim=PIXDIM.copy(), dim=dim)
    return isbase(MatStruct(data=np.zeros(DIMS), hdr=hdr, name=name,
                            permutationMatrix=np.eye(3), curCoords=np.array([[4.0, 4.0, 4.0]]),
                            sliceOrientation=3.0))[1]


def make_flat_session(root, n_scans=1, origin_inside=False, translations=None, bases=True):
    """A session of ``n_scans`` scans (8 x 9 x 7, 2 x 2 x 3 mm), the analysis 'test' with the
    overlays co, amp and ph (amp has co as its alpha overlay; clipAcrossOverlays 0) and the flat
    as the current base. Returns (view, {overlay name: [data per scan]})."""
    rng = np.random.default_rng(11)
    v = make_session(str(root), [np.ones(DIMS + (3,), dtype=np.float32) for _ in range(n_scans)],
                     junk=0, translations=translations)
    data = {"co": [rng.uniform(0, 1, DIMS) for _ in range(n_scans)],
            "amp": [rng.uniform(0, 10, DIMS) for _ in range(n_scans)],
            "ph": [rng.uniform(0, 6, DIMS) for _ in range(n_scans)]}
    clips = {"co": [0.2, 1.0], "amp": [2.0, 8.0], "ph": [0.0, 6.28]}
    alpha = {"co": None, "amp": "co", "ph": None}
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([clips[n]]),
        clip=np.array([clips[n]]), data=to_cell(data[n]), alphaOverlay=alpha[n]))[1]
        for n in ("co", "amp", "ph")])
    an = isanalysis(MatStruct(name="test", groupName="Raw", type="dummy", overlays=ovs,
                              curOverlay=1.0, params=MatStruct(), clipAcrossOverlays=0.0))[1]
    view_set(v, "newAnalysis", an)
    if bases:
        b = [_flat_base(origin_inside=origin_inside), _volume_base()]
        v.s.baseVolumes = MatStructArray(b, b[0].fieldnames)
        v.s.curBase = 1.0
    return v, data


@pytest.fixture
def fs(tmp_path, headless_ui):
    set_pref("corticalDepthBins", float(BINS))
    v, data = make_flat_session(tmp_path / "s")
    yield SimpleNamespace(v=v, data=data, root=tmp_path / "s")
    close_session()


def _params(v, **changes):
    _, p = C.combine_transform_overlays(v, None, just_get_params=True, default_params=True)
    for k, x in changes.items():
        p[k] = x
    return p


def _base_params(v, function="@(x)x*2", **changes):
    base = dict(combineFunction=function, overlayList=[1], baseSpace=1.0,
                baseSpaceInterp="Same as display")
    base.update(changes)
    return _params(v, **base)


def _new(v, n_before=3):
    return [view_get(v, "overlay", k) for k in range(n_before + 1,
                                                     view_get(v, "numberofOverlays") + 1)]


def _to_base(v, array, scan=1, interp=None):
    """getBaseSpaceOverlay as combineTransformOverlays calls it (scan given)."""
    new, vox, coords = B.get_base_space_overlay(v, array, scan, None, interp, BINS, None,
                                                return_coords=True)
    return np.asarray(new), vox, np.asarray(coords)


# ==============================================================================================
# combineTransformOverlays.m:357-404 and 455-481 as written (METHOD 2), on dense arrays
# ==============================================================================================
def matlab_put_back(base_coords, data, base2scan, scan_dims):
    """The put-back of one scan: coordinates of each base pixel in the scan (rounded, NaN
    outside), METHOD 2's loop of unique(), then the sums and counts."""
    n = base_coords.size // 3
    coords = np.reshape(base_coords, (n, 3), order="F")
    oc = (base2scan @ np.vstack([coords.T, np.ones((1, n))])).T[:, :3]
    oc[np.all(oc == 0, axis=1)] = np.nan                 # all(~overlayCoordsMap,2)
    oc = mround(oc)
    d = np.array(scan_dims, float)
    with np.errstate(invalid="ignore"):
        oc[np.any((oc > d) | (oc < 1), axis=1)] = np.nan
    index = oc[:, 0] + (oc[:, 1] - 1) * d[0] + (oc[:, 2] - 1) * d[0] * d[1]   # sub2ind
    nvox = int(np.prod(scan_dims))
    valid = ~np.isnan(index)
    sorted_idx = np.sort(index[valid])
    first = np.concatenate([[True], sorted_idx[:-1] != sorted_idx[1:]])
    bounds = np.concatenate([np.nonzero(first)[0], [sorted_idx.size]])
    max_instances = int(np.max(np.diff(bounds))) if sorted_idx.size else 0
    columns = []                           # baseCoordsOverlay's columns (a sparse matrix in MATLAB)
    for i in range(max_instances):
        ok = ~np.isnan(index)
        uniq, which = np.unique(index[ok], return_index=True)
        which = np.nonzero(ok)[0][which]
        columns.append((uniq.astype(np.int64) - 1, which))      # (voxels, their base indices)
        index[which] = np.nan
    vec = np.ravel(data, order="F")
    out = np.zeros(nvox)
    points = np.zeros(nvox)
    for voxels, which in columns:
        out[voxels] = out[voxels] + vec[which]
        points[voxels] = points[voxels] + 1
    with np.errstate(invalid="ignore"):
        return (out / points).reshape(scan_dims, order="F")


def _expected(v, array, function, scan=1, interp=None, matlab_zero=True):
    """What combineTransformOverlays should give for one overlay and a one-argument function:
    getBaseSpaceOverlay, the function on the whole base-space array, METHOD 2's put-back."""
    new, _, coords = _to_base(v, array, scan, interp)
    out = function(new)
    b2s = np.asarray(view_get(v, "base2scan", scan, None, 1))
    return matlab_put_back(coords, out, b2s, DIMS), out


def _same(a, b, rtol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    ok = ~np.isnan(b)
    np.testing.assert_allclose(a[ok], b[ok], rtol=rtol, atol=1e-13)


# ==============================================================================================
# the dialog
# ==============================================================================================
def test_dialog_enables_base_space_for_a_flat_only(fs, monkeypatch):
    seen = []

    def dialog(title, info, defaults=None, **kw):
        seen.append({e[0]: e for e in info})
        return None
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert C.combine_transform_overlays_command(fs.v) is None
    info = seen[-1]
    assert info["baseSpaceAvailable"][1] == 1                       # a flat map: enabled
    assert info["baseSpaceInterp"][1][:5] == C.BASE_SPACE_INTERP
    assert "contingent=baseSpace" in info["baseSpaceInterp"]
    assert "contingent=baseSpace" in info["exportToNewGroup"]
    view_set(fs.v, "curBase", 2)                                    # a volume: disabled
    assert C.combine_transform_overlays_command(fs.v) is None
    assert seen[-1]["baseSpaceAvailable"][1] == 0
    # the stored paramInfo has MATLAB's baseSpaceOption where the port has its contingent
    _, p = C.combine_transform_overlays(fs.v, None, just_get_params=True, default_params=True)
    row = [e for e in as_list(p.paramInfo) if e[0] == "baseSpace"][0]
    assert "enable=0" in row and "contingent=baseSpaceAvailable" not in row
    view_set(fs.v, "curBase", 1)
    _, p = C.combine_transform_overlays(fs.v, None, just_get_params=True, default_params=True)
    row = [e for e in as_list(p.paramInfo) if e[0] == "baseSpace"][0]
    assert "enable=1" in row


def test_dialog_flow_with_base_space_and_clip_check(fs, monkeypatch, headless_ui):
    answers = {"combineFunction": "User Defined", "customCombineFunction": "@(x)x*2",
               "inputOutputType": "3D Array", "combinationMode": C.COMBINATION_MODES[0],
               "nOutputOverlays": 1.0, "additionalArrayArgs": "", "additionalArgs": "",
               "passView": 0, "clip": 0, "alphaClip": 0, "baseSpaceAvailable": 1,
               "baseSpace": 1, "baseSpaceInterp": "linear", "exportToNewGroup": 0,
               "outputName": "", "printHelp": 0}
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: dict(answers))
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    names = C.combine_transform_overlays_command(fs.v)
    assert names == ["@(x)x*2(co)"]
    o = view_get(fs.v, "overlay", 4)
    assert o.params.baseSpace == 1 and o.params.baseSpaceInterp == "linear"
    want, _ = _expected(fs.v, fs.data["co"][0], lambda x: x * 2, interp="linear")
    _same(as_list(o.data)[0], want)


def test_base_space_refuses_other_bases(fs):
    view_set(fs.v, "curBase", 2)
    with pytest.raises(NotImplementedError, match="baseSpace.*flat maps only.*volume"):
        C.combine_transform_overlays(fs.v, _base_params(fs.v))
    assert view_get(fs.v, "numberofOverlays") == 3
    with pytest.raises(ValueError, match="exportToNewGroup needs baseSpace"):
        C.combine_transform_overlays(fs.v, _params(fs.v, combineFunction="max",
                                                   exportToNewGroup=1.0))


# ==============================================================================================
# baseSpace without export
# ==============================================================================================
@pytest.mark.parametrize("interp", [None, "nearest", "linear"])
def test_base_space_equals_matlabs_pipeline(fs, interp):
    """The new overlay is getBaseSpaceOverlay -> the function on the flat's array -> METHOD 2's
    put-back, for 'Same as display' (the interpMethod preference: nearest) and each method."""
    shown = "Same as display" if interp is None else interp
    C.combine_transform_overlays(fs.v, _base_params(fs.v, "@(x)x*2+1", baseSpaceInterp=shown))
    (o,) = _new(fs.v)
    want, base_out = _expected(fs.v, fs.data["co"][0], lambda x: x * 2 + 1, interp=interp)
    got = as_list(o.data)[0]
    _same(got, want)
    assert np.isfinite(got).sum() > 20 and np.isnan(got).sum() > 20      # some covered, some not
    assert o.name == "@(x)x*2+1(co)" and o.groupName == "Raw"
    assert o.params.baseSpace == 1
    # clip and range are those of the base-space values (MATLAB takes them before the put-back)
    lo, hi = np.nanmin(base_out), np.nanmax(base_out)
    np.testing.assert_allclose(o.clip, [[lo, hi]])
    np.testing.assert_allclose(o.range, [[lo, hi]])
    assert np.nanmin(got) >= lo - 1e-12 and np.nanmax(got) <= hi + 1e-12


def test_base_space_two_overlays_and_pairs(fs):
    """Two inputs: each is resampled with its own values; 'each overlay' makes two results."""
    C.combine_transform_overlays(fs.v, _base_params(fs.v, "@(x,y)x-y", overlayList=[2, 1]))
    C.combine_transform_overlays(fs.v, _base_params(
        fs.v, "@(x)x+100", overlayList=[1, 3], combinationMode=C.COMBINATION_MODES[1]))
    a, b, c = _new(fs.v)
    xs = [_to_base(fs.v, fs.data[n][0])[0] for n in ("amp", "co", "ph")]
    coords = _to_base(fs.v, fs.data["co"][0])[2]
    b2s = np.asarray(view_get(fs.v, "base2scan", 1, None, 1))
    _same(as_list(a.data)[0], matlab_put_back(coords, xs[0] - xs[1], b2s, DIMS))
    _same(as_list(b.data)[0], matlab_put_back(coords, xs[1] + 100, b2s, DIMS))
    _same(as_list(c.data)[0], matlab_put_back(coords, xs[2] + 100, b2s, DIMS))


def test_constant_overlay_comes_back_unchanged_where_covered(fs):
    """An overlay of 3 everywhere, the identity function: 3 in every voxel that a pixel falls in,
    NaN in the others (the voxels hit counted independently from the transform)."""
    cells = as_list(view_get(fs.v, "overlay", 1).data)
    cells[0] = np.full(DIMS, 3.0)
    fs.v.s.analyses[0].overlays[0].data = to_cell(cells)
    C.combine_transform_overlays(fs.v, _base_params(fs.v, "@(x)x", baseSpaceInterp="linear"))
    (r,) = _new(fs.v)
    got = as_list(r.data)[0]
    covered = ~np.isnan(got)
    assert covered.sum() > 20
    np.testing.assert_allclose(got[covered], 3.0)
    bs = CB.BaseSpace(fs.v, "linear")
    bs.coords = _to_base(fs.v, np.full(DIMS, 3.0), 1, "linear")[2]
    pix, vox, dims = bs._back_map(fs.v, 1)
    assert set(np.unique(vox)) == set(np.flatnonzero(covered.ravel(order="F")))
    patch = np.ones((NR, NC), bool)
    patch[0, 0] = patch[-1, -1] = False
    assert len(pix) == patch.sum() * BINS                  # every pixel of the patch, each depth


def test_origin_inside_the_scan_the_off_patch_pixels_are_left_out(tmp_path, headless_ui):
    """The pixels off the patch have coordinates 0, which base2scan puts at the anatomy origin --
    here inside the scan. MATLAB's test for them is made on the transformed coordinates (never
    zero then): their values land in that voxel. Fixed by default; matlab=True reproduces."""
    set_pref("corticalDepthBins", float(BINS))
    try:
        v, data = make_flat_session(tmp_path / "s", origin_inside=True)
        origin = (2, 2, 1)                                   # scan voxel (3,3,2), 0-based
        C.combine_transform_overlays(v, _base_params(v, "@(x)x", baseSpaceInterp="linear"))
        C.combine_transform_overlays(v, _base_params(v, "@(x)x+0", baseSpaceInterp="linear",
                                                     outputName="m"), matlab=True)
        fixed, matlab = (as_list(o.data)[0] for o in _new(v))
        assert np.isnan(fixed[origin])                       # no pixel of the patch is there
        assert np.isfinite(matlab[origin])                   # MATLAB: the off-patch pixels' mean
        other = np.ones(DIMS, bool)
        other[origin] = False
        _same(fixed[other], matlab[other])
        # and MATLAB's value is its own put-back's
        new, _, coords = _to_base(v, data["co"][0], 1, "linear")
        want = matlab_put_back(coords, new, np.asarray(view_get(v, "base2scan", 1, None, 1)),
                               DIMS)
        _same(matlab, want)
    finally:
        close_session()


def test_each_scan_uses_its_own_transform(tmp_path, headless_ui):
    """Scans with different positions: MATLAB resamples every scan with the current scan's
    base2scan (and puts them back with it); fixed by default, matlab=True reproduces."""
    set_pref("corticalDepthBins", float(BINS))
    try:
        v, data = make_flat_session(tmp_path / "s", n_scans=2,
                                    translations=[(0, 0, 0), (2.0, 0, 0)])
        assert not np.allclose(view_get(v, "base2scan", 1, None, 1),
                               view_get(v, "base2scan", 2, None, 1))
        view_set(v, "curScan", 1)
        C.combine_transform_overlays(v, _base_params(v, "@(x)x+1", baseSpaceInterp="linear"))
        C.combine_transform_overlays(v, _base_params(v, "@(x)x+1", baseSpaceInterp="linear",
                                                     outputName="m"), matlab=True)
        fixed, matlab = _new(v)
        for s in (1, 2):
            want, _ = _expected(v, data["co"][s - 1], lambda x: x + 1, scan=s, interp="linear")
            _same(as_list(fixed.data)[s - 1], want)
        _same(as_list(matlab.data)[0], as_list(fixed.data)[0])          # the current scan
        b2s1 = np.asarray(view_get(v, "base2scan", 1, None, 1))
        new2, _, coords = _to_base(v, data["co"][1], 1, "linear")       # scan 2's data, scan 1's map
        _same(as_list(matlab.data)[1], matlab_put_back(coords, new2 + 1, b2s1, DIMS))
        assert not np.allclose(np.nan_to_num(as_list(matlab.data)[1]),
                               np.nan_to_num(as_list(fixed.data)[1]))
    finally:
        close_session()


def test_scan_without_data_stays_empty(tmp_path, headless_ui):
    set_pref("corticalDepthBins", float(BINS))
    try:
        v, data = make_flat_session(tmp_path / "s", n_scans=2)
        a = v.s.analyses[0]
        cells = as_list(a.overlays[0].data)
        cells[1] = None
        a.overlays[0].data = to_cell(cells)
        C.combine_transform_overlays(v, _base_params(v, "@(x)x*3", baseSpaceInterp="linear"))
        (o,) = _new(v)
        d = as_list(o.data)
        assert d[1] is None
        want, _ = _expected(v, data["co"][0], lambda x: x * 3, interp="linear")
        _same(d[0], want)
    finally:
        close_session()


# ==============================================================================================
# clip and alphaClip in the flat's space (maskOverlay with the boxInfo)
# ==============================================================================================
def test_clip_masks_in_base_space(fs):
    """Base-space values outside the overlay's clip range [0.2 1] become NaN before the function
    (PtoZ-like: here the identity), and a voxel with a masked pixel is NaN after the put-back."""
    C.combine_transform_overlays(fs.v, _base_params(fs.v, "@(x)x", clip=1.0,
                                                    baseSpaceInterp="linear"))
    (o,) = _new(fs.v)
    new, _, coords = _to_base(fs.v, fs.data["co"][0], 1, "linear")
    masked = np.where((new >= 0.2) & (new <= 1.0), new, np.nan)
    assert np.isnan(masked).sum() > np.isnan(new).sum()                 # something was masked
    b2s = np.asarray(view_get(fs.v, "base2scan", 1, None, 1))
    _same(as_list(o.data)[0], matlab_put_back(coords, masked, b2s, DIMS))
    bs = CB.BaseSpace(fs.v, "linear")
    m = bs.masks(fs.v, [1], [1])[0]
    assert m.shape == new.shape + (1,)
    np.testing.assert_array_equal(m[..., 0], ~np.isnan(masked))


def test_alpha_clip_masks_with_the_alpha_overlay(fs):
    """amp (clip [2 8]) masked by its alpha overlay co (clip [0.2 1]); the overlay without an
    alpha overlay (co) is not masked."""
    C.combine_transform_overlays(fs.v, _base_params(
        fs.v, "@(x)x", overlayList=[2, 1], alphaClip=1.0, baseSpaceInterp="linear",
        combinationMode=C.COMBINATION_MODES[1]))
    amp, co = _new(fs.v)
    a, _, coords = _to_base(fs.v, fs.data["amp"][0], 1, "linear")
    c = _to_base(fs.v, fs.data["co"][0], 1, "linear")[0]
    b2s = np.asarray(view_get(fs.v, "base2scan", 1, None, 1))
    _same(as_list(amp.data)[0], matlab_put_back(coords, np.where((c >= 0.2) & (c <= 1), a,
                                                                np.nan), b2s, DIMS))
    _same(as_list(co.data)[0], matlab_put_back(coords, c, b2s, DIMS))


def test_clip_across_overlays_in_base_space(fs):
    """clipAcrossOverlays: a pixel is kept only where every overlay of the analysis is within
    its clip range."""
    view_set(fs.v, "clipAcrossOverlays", 1)
    C.combine_transform_overlays(fs.v, _base_params(fs.v, "@(x)x", clip=1.0,
                                                    baseSpaceInterp="linear"))
    (o,) = _new(fs.v)
    vals = {n: _to_base(fs.v, fs.data[n][0], 1, "linear") for n in ("co", "amp", "ph")}
    ok = np.ones(vals["co"][0].shape, bool)
    for n, (lo, hi) in (("co", (0.2, 1.0)), ("amp", (2.0, 8.0)), ("ph", (0.0, 6.28))):
        d = vals[n][0]
        ok &= ((d >= lo) & (d <= hi)) | np.isnan(d)
    new = vals["co"][0]
    b2s = np.asarray(view_get(fs.v, "base2scan", 1, None, 1))
    _same(as_list(o.data)[0], matlab_put_back(vals["co"][2], np.where(ok & ~np.isnan(new), new,
                                                                     np.nan), b2s, DIMS))


def test_clip_with_a_coranal_uses_the_complex_interpolation_for_the_mask(fs):
    """With overlayInterpFunction 'corAnalInterp' (amp and ph follow each other) the mask of amp
    and ph comes from the complex field, as maskOverlay's getOverlayBox does -- while the data
    that are masked are the plainly resampled ones."""
    a = fs.v.s.analyses[0]
    a["overlayInterpFunction"] = "corAnalInterp"
    ovs = as_list(a.overlays)
    ovs[1]["type"], ovs[2]["type"] = "amp", "ph"
    ovs[2]["alphaOverlay"] = None
    C.combine_transform_overlays(fs.v, _base_params(
        fs.v, "@(x)x", overlayList=[2], clip=1.0, baseSpaceInterp="linear"))
    (o,) = _new(fs.v)
    amp, _, coords = _to_base(fs.v, fs.data["amp"][0], 1, "linear")
    ph = _to_base(fs.v, fs.data["ph"][0], 1, "linear")[0]
    field = fs.data["amp"][0] * np.exp(1j * fs.data["ph"][0])
    z = B.get_base_space_overlay  # (the complex field is resampled by the renderer's code)
    del z
    from mrpytools.render.imgproc import interp3
    x, y, zc = coords[..., 0], coords[..., 1], coords[..., 2]
    b2s = np.asarray(view_get(fs.v, "base2scan", 1, None, 1))
    sc = np.einsum("ij,rcdj->rcdi", b2s[:3, :3], coords) + b2s[:3, 3]
    cplx = interp3(field, sc[..., 1], sc[..., 0], sc[..., 2], "linear", np.nan)
    mask_value = np.abs(cplx)
    keep = ((mask_value >= 2.0) & (mask_value <= 8.0)) | np.isnan(mask_value)
    keep &= ~np.isnan(mask_value)
    _same(as_list(o.data)[0], matlab_put_back(coords, np.where(keep, amp, np.nan), b2s, DIMS))


# ==============================================================================================
# the put-back, directly
# ==============================================================================================
def test_project_back_is_the_mean_of_the_pixels_with_nan_poisoning(fs):
    bs = CB.BaseSpace(fs.v, "linear")
    new, _, coords = _to_base(fs.v, fs.data["co"][0], 1, "linear")
    bs.coords = coords
    rng = np.random.default_rng(5)
    for trial in range(3):
        data = rng.normal(size=new.shape)
        if trial:
            data.ravel()[rng.integers(0, data.size, 6)] = np.nan
        if trial == 2:
            data.ravel()[rng.integers(0, data.size, 4)] = np.inf
        b2s = np.asarray(view_get(fs.v, "base2scan", 1, None, 1))
        with np.errstate(invalid="ignore"):
            want = matlab_put_back(coords, data, b2s, DIMS)
            got = bs.project_back(fs.v, 1, data)
        _same(got, want, rtol=1e-12)
    with pytest.raises(ValueError, match="cannot be put back"):
        bs.project_back(fs.v, 1, np.zeros((2, 2, 2)))


@pytest.mark.parametrize("method", ["cubic", "spline"])
def test_cubic_and_spline_are_passed_on_to_the_resampling(fs, method):
    """baseSpaceInterp 'cubic' / 'spline' go to interp3 as MATLAB passes them: the command's
    result is getBaseSpaceOverlay's (called directly with that method) put back."""
    C.combine_transform_overlays(fs.v, _base_params(fs.v, "@(x)x", baseSpaceInterp=method,
                                                    outputName=method))
    got = as_list(_new(fs.v)[0].data)[0]
    want, _ = _expected(fs.v, fs.data["co"][0], lambda x: x, interp=method)
    assert np.isfinite(got).sum() > 20
    _same(got, want)
    linear, _ = _expected(fs.v, fs.data["co"][0], lambda x: x, interp="linear")
    both = np.isfinite(got) & np.isfinite(linear)
    assert not np.allclose(got[both], linear[both])        # not silently another method


def test_one_cortical_depth_bin_can_be_put_back(tmp_path, headless_ui):
    """corticalDepthBins = 1: the resampling returns rows x cols without a depth axis."""
    set_pref("corticalDepthBins", 1.0)
    v, data = make_flat_session(tmp_path / "s")
    try:
        C.combine_transform_overlays(v, _base_params(v, "@(x)x*2", baseSpaceInterp="linear"))
        got = as_list(_new(v)[0].data)[0]
        assert got.shape == DIMS
        new, _, coords = B.get_base_space_overlay(v, data["co"][0], 1, None, "linear", 1, None,
                                                  return_coords=True)
        new = np.asarray(new, float).reshape(coords.shape[:3], order="F")
        b2s = np.asarray(view_get(v, "base2scan", 1, None, 1))
        _same(got, matlab_put_back(coords, new * 2, b2s, DIMS))
        assert np.isfinite(got).sum() > 20
        # two overlays at once (a 4th dimension) and the export, at one depth
        C.combine_transform_overlays(v, _base_params(
            v, "@(x)x", overlayList=[1, 2], baseSpaceInterp="linear", outputName="t",
            combinationMode=C.COMBINATION_MODES[1]))
        assert len(_new(v)) == 3
        _export(v, outputName="e")
        assert as_list(view_get(v, "overlay", 1).data)[0].shape == (NR, NC, 1)
    finally:
        close_session()


# ==============================================================================================
# exportToNewGroup
# ==============================================================================================
def _export(v, function="@(x)x*2", **changes):
    return C.combine_transform_overlays(v, _base_params(v, function, exportToNewGroup=1.0,
                                                        baseSpaceInterp="linear", **changes))


def _tree(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = (os.path.getsize(p), os.path.getmtime(p))
    dirs = sorted(os.path.relpath(os.path.join(d, x), root) for d, ds, _ in os.walk(root)
                  for x in ds)
    return out, dirs


def test_export_to_new_group(fs):
    v = fs.v
    new, vox, _ = _to_base(v, fs.data["co"][0], 1, "linear")           # (before the export)
    _export(v, outputName="dbl")
    assert view_get(v, "groupName") == "flatVolume"
    assert view_get(v, "groupNames") == ["Raw", "flatVolume"]
    assert view_get(v, "nScans") == 1
    assert view_get(v, "baseName") == "flatVolume" and view_get(v, "baseType") == 0
    assert view_get(v, "analysisName") == "combineTransformOverlays"
    assert view_get(v, "analysis").type == "dummy"
    assert view_get(v, "overlayNames") == ["dbl(co)"]
    assert not any("Unknown reconcile" in w for w in mlr.ui.warnings)
    # the scan: the flat's image repeated at every depth, float32, in an arbitrary space
    f = fs.root / "flatVolume" / "TSeries" / "flatVolume.img"
    vol, hdr = nifti.read_nifti(str(f))
    assert vol.shape == (NR, NC, BINS)
    image = _flat_base().data
    for k in range(BINS):
        np.testing.assert_allclose(vol[:, :, k], image.astype(np.float32), equal_nan=True)
    pix = np.ravel(hdr.pixdim)[1:4]
    assert pix[0] == pix[1] and np.all(pix > 0) and np.all(np.abs(pix - 1) > 1e-6)
    sf = np.asarray(hdr.sform44)
    np.testing.assert_allclose(sf, np.diag([*pix, 1.0]), atol=1e-6)            # no offset
    # the overlay: the function's result in the flat's space, not put back into a scan
    o = view_get(v, "overlay", 1)
    assert o.groupName == "flatVolume" and o.type == "combination"
    d = as_list(o.data)
    assert len(d) == 1 and d[0].shape == (NR, NC, BINS)
    _same(d[0], new * 2)
    np.testing.assert_allclose(o.clip, [[np.nanmin(new * 2), np.nanmax(new * 2)]])
    # the voxel size is MATLAB's estimate with the two in-plane sizes averaged
    np.testing.assert_allclose(pix, [np.mean(vox[:2]), np.mean(vox[:2]), vox[2]], rtol=1e-6)
    # the volume base is on disk in the Anatomy folder, with its sidecar
    for name in ("flatVolume.img", "flatVolume.hdr", "flatVolume.mat"):
        assert (fs.root / "Anatomy" / name).is_file(), name
    assert not (fs.root / "Anatomy" / "flatVolume.img.img").exists()
    # the session on disk lists the group; a fresh open finds it with its scan
    close_session()
    open_session(str(fs.root))
    v2 = new_view()
    assert view_get(v2, "groupNames") == ["Raw", "flatVolume"]
    assert view_get(v2, "nScans", 2) == 1
    assert np.ravel(view_get(v2, "dims", 1, 2)).tolist() == [NR, NC, BINS]


def test_export_as_matlab_names_the_anatomy_file_with_its_extension_twice(fs):
    """saveAnat(thisView, 'flatVolume.img') -- the scan's file name -- writes flatVolume.img.img
    and flatVolume.img.mat; fixed by default (the base's name), matlab=True reproduces."""
    C.combine_transform_overlays(fs.v, _base_params(fs.v, exportToNewGroup=1.0,
                                                    baseSpaceInterp="linear"), matlab=True)
    names = sorted(os.listdir(fs.root / "Anatomy"))
    assert names == ["flatVolume.img.hdr", "flatVolume.img.img", "flatVolume.img.mat"]
    assert view_get(fs.v, "groupName") == "flatVolume"


def test_export_base_is_the_flat_as_a_volume_and_a_second_export_reuses_the_group(fs):
    v = fs.v
    _export(v, outputName="a")
    assert list(np.ravel(view_get(v, "baseClip"))) == [0.0, 1.0]
    assert float(view_get(v, "rotate")) == 0.0
    # saveAnat ran before the clip [0 1] and rotate 0 (as MATLAB's order, recorded by
    # combinebase_check): the sidecar holds the base as loadAnat made it -- rotate 90, the clip
    # from the image
    side = loadmat(str(fs.root / "Anatomy" / "flatVolume.mat"))["base"]
    assert float(np.ravel(side["rotate"])[0]) == 90.0
    clip = np.ravel(side["clip"])
    assert not np.allclose(clip, [0.0, 1.0]) and 0.1 <= clip[0] < clip[1] <= 0.9
    view_set(v, "curGroup", "Raw")
    view_set(v, "curBase", 1)
    n_base = view_get(v, "numberofBaseVolumes")
    tree = _tree(fs.root / "flatVolume")
    _export(v, "@(x)x+1", outputName="b")
    assert view_get(v, "groupName") == "flatVolume" and view_get(v, "numberofBaseVolumes") == n_base
    assert view_get(v, "overlayNames") == ["a(co)", "b(co)"]
    assert _tree(fs.root / "flatVolume") == tree          # no second scan, nothing rewritten
    assert view_get(v, "nScans") == 1 and view_get(v, "baseName") == "flatVolume"


def test_export_into_a_group_whose_analysis_was_not_kept(fs):
    """The dummy analysis lives in memory until saved: a second session finds the group without
    it (MATLAB's newOverlay then fails on the missing analysis); the port makes it again."""
    v = fs.v
    _export(v, outputName="a")
    view_set(v, "deleteAnalysis", 1)
    assert view_get(v, "numberofAnalyses") in (0, None)
    view_set(v, "curGroup", "Raw")
    view_set(v, "curBase", 1)
    _export(v, "@(x)x-1", outputName="b")
    assert view_get(v, "groupName") == "flatVolume"
    assert view_get(v, "analysisName") == "combineTransformOverlays"
    assert view_get(v, "overlayNames") == ["b(co)"]


def test_export_through_the_dialog(fs, monkeypatch):
    answers = {"combineFunction": "User Defined", "customCombineFunction": "@(x)x*2",
               "inputOutputType": "3D Array", "combinationMode": C.COMBINATION_MODES[0],
               "nOutputOverlays": 1.0, "additionalArrayArgs": "", "additionalArgs": "",
               "passView": 0, "clip": 0, "alphaClip": 0, "baseSpaceAvailable": 1,
               "baseSpace": 1, "baseSpaceInterp": "Same as display", "exportToNewGroup": 1,
               "outputName": "", "printHelp": 0}
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: dict(answers))
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    assert C.combine_transform_overlays_command(fs.v) == ["@(x)x*2(co)"]
    assert view_get(fs.v, "groupName") == "flatVolume"
    o = view_get(fs.v, "overlay", 1)
    assert o.params.exportToNewGroup == 1 and o.params.baseSpaceInterp == "Same as display"


def test_export_refuses_before_writing_anything(tmp_path, headless_ui):
    set_pref("corticalDepthBins", float(BINS))
    v, data = make_flat_session(tmp_path / "s", n_scans=2)
    try:
        before = _tree(tmp_path / "s")
        with pytest.raises(ValueError, match="makes a group with one scan.*nothing was written"):
            _export(v)
        assert view_get(v, "groupNames") == ["Raw"] and _tree(tmp_path / "s") == before
    finally:
        close_session()
    v, data = make_flat_session(tmp_path / "t")
    try:
        d = tmp_path / "t" / "flatVolume" / "TSeries"
        d.mkdir(parents=True)
        (d / "flatVolume.img").write_bytes(b"not mine")
        before = _tree(tmp_path / "t")
        with pytest.raises(ValueError, match="exists already.*not overwritten"):
            _export(v)
        assert _tree(tmp_path / "t") == before and (d / "flatVolume.img").read_bytes() == b"not mine"
        (d / "flatVolume.img").unlink()
        d.rmdir()
        (tmp_path / "t" / "flatVolume").rmdir()
        b = _flat_base("flatVolume")                    # a base of that name is loaded
        v.s.baseVolumes = MatStructArray(list(as_list(v.s.baseVolumes)) + [b],
                                         v.s.baseVolumes.fieldnames)
        with pytest.raises(ValueError, match="a base named flatVolume is already loaded"):
            _export(v)
        assert not (tmp_path / "t" / "flatVolume").exists()
    finally:
        close_session()


def test_export_asks_before_overwriting_an_anatomy_file(fs, monkeypatch, headless_ui):
    (fs.root / "Anatomy").mkdir(exist_ok=True)
    (fs.root / "Anatomy" / "flatVolume.mat").write_bytes(b"x")
    asked = []
    monkeypatch.setattr(mlr, "ask", lambda q, *a, **k: asked.append(q) or "No")
    before = _tree(fs.root)
    _export(fs.v)                                         # declined: nothing written, no error
    assert "flatVolume.img already exists. Overwrite?" in asked[0]
    assert _tree(fs.root) == before and view_get(fs.v, "groupNames") == ["Raw"]
    assert "was not overwritten; nothing was written" in headless_ui.warnings[-1]
    assert view_get(fs.v, "numberofOverlays") == 3
    monkeypatch.setattr(mlr, "ask", lambda q, *a, **k: "Yes")
    _export(fs.v)
    assert view_get(fs.v, "groupName") == "flatVolume"
    assert (fs.root / "Anatomy" / "flatVolume.mat").read_bytes() != b"x"


@pytest.mark.parametrize("fail", ["newScan", "loadAnat", "saveBase", "newOverlay", "newAnalysis"])
def test_export_failure_leaves_no_half_made_group(fs, monkeypatch, fail, headless_ui):
    v = fs.v
    before_tree = _tree(fs.root)
    before_bytes = {f: (fs.root / f).read_bytes() for f in before_tree[0]}
    n_bases = view_get(v, "numberofBaseVolumes")
    real_view_set = CB.view_set

    def broken_view_set(view, param, *a, **k):
        if param.lower() == fail.lower():
            raise OSError(28, "No space left on device (simulated)")
        return real_view_set(view, param, *a, **k)
    if fail == "loadAnat":
        import mrpytools.io.anat as A
        monkeypatch.setattr(A, "load_anat", lambda *a, **k: (_ for _ in ()).throw(
            OSError(28, "No space left on device (simulated)")))
    elif fail == "saveBase":
        import mrpytools.edit.filesave as FS
        monkeypatch.setattr(FS, "save_base", lambda *a, **k: (_ for _ in ()).throw(
            OSError(28, "No space left on device (simulated)")))
    else:
        monkeypatch.setattr(CB, "view_set", broken_view_set)
    with pytest.raises(OSError, match="simulated"):
        _export(v)
    monkeypatch.undo()
    assert view_get(v, "groupNames") == ["Raw"]
    assert view_get(v, "groupName") == "Raw" and view_get(v, "baseName") == "flat"
    assert view_get(v, "numberofBaseVolumes") == n_bases
    assert view_get(v, "analysisName") == "test" and view_get(v, "numberofAnalyses") == 1
    after_tree = _tree(fs.root)
    # nothing is left but a refreshed mrSession.mat (and its backup)
    gone = set(after_tree[0]) - set(before_tree[0])
    assert gone <= {"mrSession.mat.bak"}, gone
    assert after_tree[1] == before_tree[1]
    assert set(before_tree[0]) <= set(after_tree[0])
    for f, content in before_bytes.items():
        if f == "mrSession.mat":
            continue                                   # (saved again without the group)
        assert (fs.root / f).read_bytes() == content, f
        assert after_tree[0][f] == before_tree[0][f], f      # size and mtime: not even touched
    sess = loadmat(str(fs.root / "mrSession.mat"))
    assert [str(g.name) for g in as_list(sess["groups"])] == ["Raw"]
    close_session()
    open_session(str(fs.root))
    assert view_get(new_view(), "groupNames") == ["Raw"]
    assert any("taken out again" in w for w in headless_ui.warnings)


def test_export_keeps_what_was_there_before_on_failure_in_an_existing_group(fs, monkeypatch):
    v = fs.v
    _export(v, outputName="a")
    view_set(v, "curGroup", "Raw")
    view_set(v, "curBase", 1)
    tree = _tree(fs.root)
    real = CB.view_set

    def broken(view, param, *a, **k):
        if param.lower() == "newoverlay":
            raise OSError("simulated")
        return real(view, param, *a, **k)
    monkeypatch.setattr(CB, "view_set", broken)
    with pytest.raises(OSError, match="simulated"):
        _export(v, "@(x)x-1", outputName="b")
    monkeypatch.undo()
    assert view_get(v, "groupNames") == ["Raw", "flatVolume"] and view_get(v, "groupName") == "Raw"
    assert _tree(fs.root) == tree
    view_set(v, "curGroup", "flatVolume")
    assert view_get(v, "overlayNames") == ["a(co)"]


def _fail_on(monkeypatch, param, after=None):
    """CB.view_set raises OSError on ``param`` (after the real call when ``after`` is given: it
    gets the view and the arguments, e.g. to install part of what was asked)."""
    real = CB.view_set

    def broken(view, p, *a, **k):
        if p.lower() == param.lower():
            if after is not None:
                after(real, view, *a, **k)
            raise OSError("simulated")
        return real(view, p, *a, **k)
    monkeypatch.setattr(CB, "view_set", broken)


def _back_to_raw(v):
    view_set(v, "curGroup", "Raw")
    view_set(v, "curBase", 1)


def test_a_partial_install_into_an_existing_group_is_taken_out_again(fs, monkeypatch):
    """newOverlay installs overlay by overlay: when it dies after the first, the group's analysis
    is what it was (the overlays above the number it had before go)."""
    v = fs.v
    _export(v, outputName="a")
    _back_to_raw(v)
    tree = _tree(fs.root)

    def install_first(real, view, overlays, *a, **k):
        real(view, "newOverlay", [as_list(overlays)[0]], *a, **k)
    _fail_on(monkeypatch, "newOverlay", install_first)
    with pytest.raises(OSError, match="simulated"):
        _export(v, "@(x)x-1", outputName="b", overlayList=[1, 2],
                combinationMode=C.COMBINATION_MODES[1])
    monkeypatch.undo()
    assert view_get(v, "groupName") == "Raw" and view_get(v, "baseName") == "flat"
    assert _tree(fs.root) == tree
    view_set(v, "curGroup", "flatVolume")
    assert view_get(v, "overlayNames") == ["a(co)"]
    assert view_get(v, "numberofOverlays") == 1


def test_an_incomplete_install_is_refused_and_taken_out(fs, monkeypatch):
    """The overlays the command installed are checked: when newOverlay installs fewer than asked
    (it warns and moves on), the ones it did install go again."""
    v = fs.v
    _export(v, outputName="a")
    _back_to_raw(v)
    real = CB.view_set

    def only_first(view, p, *a, **k):
        if p.lower() == "newoverlay":
            return real(view, p, [as_list(a[0])[0]], *a[1:], **k)
        return real(view, p, *a, **k)
    monkeypatch.setattr(CB, "view_set", only_first)
    with pytest.raises(RuntimeError, match="were not installed"):
        _export(v, "@(x)x-1", outputName="b", overlayList=[1, 2],
                combinationMode=C.COMBINATION_MODES[1])
    monkeypatch.undo()
    view_set(v, "curGroup", "flatVolume")
    assert view_get(v, "overlayNames") == ["a(co)"]


def test_a_same_name_overlay_in_the_existing_group_is_refused(fs):
    v = fs.v
    _export(v, outputName="a")
    _back_to_raw(v)
    view_set(v, "curGroup", "flatVolume")
    before = as_list(view_get(v, "overlay", 1).data)[0].copy()
    _back_to_raw(v)
    tree = _tree(fs.root)
    with pytest.raises(ValueError, match="has an overlay named a\\(co\\) already.*nothing was written"):
        _export(v, "@(x)x+5", outputName="a")                   # the same name, other values
    assert view_get(v, "groupName") == "Raw" and view_get(v, "baseName") == "flat"
    assert _tree(fs.root) == tree
    view_set(v, "curGroup", "flatVolume")
    assert view_get(v, "overlayNames") == ["a(co)"]
    np.testing.assert_array_equal(as_list(view_get(v, "overlay", 1).data)[0], before)
    # two outputs of one run with one name are refused too (before anything is written)
    _back_to_raw(v)
    with pytest.raises(ValueError, match="same name"):
        _export(v, "@(x)x+5", outputName="z", overlayList=[1, 1],
                combinationMode=C.COMBINATION_MODES[1])


def test_a_bad_overlay_is_refused_before_the_group_is_touched(fs):
    v = fs.v
    _export(v, outputName="a")
    _back_to_raw(v)
    bs = CB.prepare(v, _base_params(v))
    plan = CB.export_plan(v, bs, 1)
    assert plan["exists"]
    good = view_get(v, "overlay", 1)
    one = lambda **kw: _with(good, name="b", **kw)           # noqa: E731
    for bad, why in ((one(data=to_cell([np.zeros((2, 2, 2))])), "is \\[2, 2, 2\\]"),
                     (one(data=to_cell([None])), "no data in any scan"),
                     (one(data=to_cell([np.zeros((NR, NC, BINS))] * 2)), "has data for 2")):
        with pytest.raises(ValueError, match=why):
            CB.export_to_new_group(v, bs, [bad], 1, plan=plan)
        assert view_get(v, "groupName") == "Raw"
    with pytest.raises(ValueError, match="none of the selected overlays has data"):
        CB.export_plan(v, bs, 1, has_data=False)


def _with(overlay, **fields):
    o = overlay.copy(deep=False)
    for k, x in fields.items():
        o[k] = x
    return o


def test_export_refuses_when_no_input_overlay_has_data(fs):
    v = fs.v
    for o in as_list(view_get(v, "overlays")):
        o.data = to_cell([None])
    before = _tree(fs.root)
    with pytest.raises(ValueError, match="none of the selected overlays has data"):
        _export(v)
    assert view_get(v, "groupNames") == ["Raw"] and _tree(fs.root) == before


def _old_anatomy(root, extra=()):
    """The files of a volume 'flatVolume' in Anatomy, with contents of their own."""
    d = root / "Anatomy"
    d.mkdir(exist_ok=True)
    files = {n: b"old " + n.encode() for n in ("flatVolume.img", "flatVolume.hdr",
                                               "flatVolume.mat", *extra)}
    for n, b in files.items():
        (d / n).write_bytes(b)
    return files


def test_an_overwritten_anatomy_file_comes_back_when_the_export_fails(fs, monkeypatch):
    v = fs.v
    old = _old_anatomy(fs.root, extra=("flatVolume.img.mrpytools-backup",))   # a name the backup would take
    monkeypatch.setattr(mlr, "ask", lambda q, *a, **k: "Yes")
    before = _tree(fs.root)
    _fail_on(monkeypatch, "newOverlay")
    with pytest.raises(OSError, match="simulated"):
        _export(v)
    monkeypatch.undo()
    assert view_get(v, "groupNames") == ["Raw"]
    assert sorted(os.listdir(fs.root / "Anatomy")) == sorted(old)        # nothing else left
    for n, b in old.items():
        assert (fs.root / "Anatomy" / n).read_bytes() == b, n
    assert not (fs.root / "flatVolume").exists()
    assert set(before[0]) <= set(_tree(fs.root)[0])


def test_an_overwritten_anatomy_file_is_replaced_and_no_backup_is_left_on_success(fs, monkeypatch):
    old = _old_anatomy(fs.root, extra=("flatVolume.img.mrpytools-backup",))
    monkeypatch.setattr(mlr, "ask", lambda q, *a, **k: "Yes")
    _export(fs.v)
    assert view_get(fs.v, "groupName") == "flatVolume"
    names = sorted(os.listdir(fs.root / "Anatomy"))
    assert names == sorted(old)                  # the three files and the user's own, no more
    for n in ("flatVolume.img", "flatVolume.hdr", "flatVolume.mat"):
        assert (fs.root / "Anatomy" / n).read_bytes() != old[n], n
    assert (fs.root / "Anatomy" / "flatVolume.img.mrpytools-backup").read_bytes() == \
        old["flatVolume.img.mrpytools-backup"]


def test_the_loaded_base_goes_when_it_is_not_the_volume_asked_for(fs, monkeypatch):
    """load_anat adds a base but the view's current base is not named as the volume: the check
    raises, and the base load_anat added is dropped from memory with the rest."""
    import mrpytools.io.anat as A
    v = fs.v
    n_bases = view_get(v, "numberofBaseVolumes")
    real_load = A.load_anat

    def load_other(view, *a, **k):
        out = real_load(view, *a, **k)
        view_set(view, "baseName", "something else")
        return out
    monkeypatch.setattr(A, "load_anat", load_other)
    with pytest.raises(RuntimeError, match="was not loaded as a base anatomy"):
        _export(v)
    monkeypatch.undo()
    assert view_get(v, "numberofBaseVolumes") == n_bases
    assert "something else" not in (view_get(v, "baseNames") or [])
    assert view_get(v, "groupNames") == ["Raw"] and view_get(v, "baseName") == "flat"


def test_matlab_put_back_indexes_with_the_scans_dims_and_accumulates_in_the_last_ones(tmp_path,
                                                                                    headless_ui):
    """matlab=True: the voxel numbers come from each scan's own dimensions but the sums and the
    result have the last scan's (MATLAB's scanDims after its loop)."""
    set_pref("corticalDepthBins", float(BINS))
    v, data = make_flat_session(tmp_path / "s", n_scans=2)
    try:
        new, _, coords = _to_base(v, data["co"][0], 1, "linear")
        bs = CB.BaseSpace(v, "linear", matlab=True)
        bs.coords = coords
        out = np.random.default_rng(3).normal(size=new.shape)
        b2s = np.asarray(view_get(v, "base2scan", None, None, 1))     # the current scan's
        want = matlab_put_back(coords, out, b2s, DIMS)
        got = bs.project_back(v, 1, out)
        _same(got, want)                                    # equal dims: the same as ever
        taller = (DIMS[0], DIMS[1], DIMS[2] + 3)
        bs2 = CB.BaseSpace(v, "linear", matlab=True)
        bs2.coords = coords
        bs2.scan_dims = lambda view, scan: DIMS if scan == 1 else taller
        got = bs2.project_back(v, 1, out)
        assert got.shape == taller
        flat = np.full(int(np.prod(taller)), np.nan)
        flat[:want.size] = want.ravel(order="F")
        _same(got, flat.reshape(taller, order="F"))
        bs3 = CB.BaseSpace(v, "linear", matlab=True)
        bs3.coords = coords
        bs3.scan_dims = lambda view, scan: DIMS if scan == 1 else (DIMS[0], DIMS[1], 2)
        with pytest.raises(IndexError, match="last scan"):
            bs3.project_back(v, 1, out)
        # without matlab=True the scan's own dimensions are used for both
        bs4 = CB.BaseSpace(v, "linear")
        bs4.coords = coords
        bs4.scan_dims = lambda view, scan: DIMS if scan == 1 else taller
        assert bs4.project_back(v, 1, out).shape == DIMS
    finally:
        close_session()


# ==============================================================================================
# the example session's left flat (read only; the export on a minimal copy)
# ==============================================================================================
#: the example session's left Rad45 flat base, found in its Anatomy folder by this pattern
FLAT_PATTERN = "*_left_WM_Flat_77_44_114_Rad45.hdr"


def _flat_file(anatomy):
    """The left Rad45 flat's header in the Anatomy folder ``anatomy``: its file name."""
    return _example_data.find_name(anatomy, FLAT_PATTERN)


def _coranal(path, clip_across=0.0):
    """The stored corAnal as validation/combinebase_check.m sets it up: co's clip [0.05 1], amp's
    [0.05 5] (inside the left flat the coherence is 0.04 to 0.5 and the amplitude 0.05 to 0.9),
    co the alpha overlay of amp and ph."""
    from mrpytools.io.session import load_analysis_file
    a = load_analysis_file(path)
    ovs = as_list(a.overlays)
    ovs[0]["clip"] = np.array([[0.05, 1.0]])
    ovs[1]["clip"] = np.array([[0.05, 5.0]])
    for o, alpha in zip(ovs, ("", "co", "co")):
        o["alphaOverlay"] = alpha
    a["clipAcrossOverlays"] = clip_across
    return a


@pytest.fixture
def example(session_dir, monkeypatch):
    from mrpytools.io.anat import load_anat
    flat = _flat_file(os.path.join(session_dir, "Anatomy"))
    set_pref("corticalDepthBins", 11.0)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "newAnalysis", _coranal(os.path.join(session_dir, "Averages", "corAnal",
                                                     "corAnal.mat")))
    load_anat(v, flat, os.path.join(session_dir, "Anatomy"))
    yield v
    close_session()


@pytest.fixture
def example_copy(session_dir, tmp_path, monkeypatch):
    """What exportToNewGroup needs of the example session, copied (the session file, the flat's
    files, the corAnal): the view on the copy, on Averages with the corAnal and the flat."""
    from mrpytools.io.anat import load_anat
    flat = _flat_file(os.path.join(session_dir, "Anatomy"))
    copy = tmp_path / "copy"
    (copy / "Anatomy").mkdir(parents=True)
    (copy / "Averages" / "corAnal").mkdir(parents=True)
    shutil.copy(os.path.join(session_dir, "mrSession.mat"), copy / "mrSession.mat")
    for ext in (".hdr", ".img", ".mat"):
        shutil.copy(os.path.join(session_dir, "Anatomy", flat[:-4] + ext), copy / "Anatomy")
    shutil.copy(os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat"),
                copy / "Averages" / "corAnal")
    set_pref("corticalDepthBins", 11.0)
    open_session(str(copy))
    monkeypatch.chdir(copy)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "newAnalysis", _coranal(str(copy / "Averages" / "corAnal" / "corAnal.mat")))
    load_anat(v, flat, str(copy / "Anatomy"))
    yield v, copy
    close_session()


@pytest.mark.session
def test_example_flat_base_space_roundtrip(example):
    """The identity function through the flat's space on the Averages corAnal's coherence: the
    voxels of the cortex come back with values inside the coherence's range, close to the
    originals (linear interpolation and averaging only smooth them), the others NaN."""
    v = example
    n0 = view_get(v, "numberofOverlays")
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x", overlayList=[1],
                                            baseSpace=1.0, baseSpaceInterp="linear"))
    (o,) = _new(v, n0)
    got = as_list(o.data)[0]
    orig = np.asarray(view_get(v, "overlayData", 1, 1), float)
    assert got.shape == orig.shape
    covered = np.isfinite(got)
    assert 2000 < covered.sum() < 0.5 * got.size
    both = covered & np.isfinite(orig)
    assert np.nanmin(got) >= np.nanmin(orig) - 1e-9 and np.nanmax(got) <= np.nanmax(orig) + 1e-9
    assert np.corrcoef(got[both], orig[both])[0, 1] > 0.9
    assert o.params.baseSpace == 1 and o.groupName == "Averages"
    new, _ = B.get_base_space_overlay(v, orig, 1, None, "linear")
    np.testing.assert_allclose(np.ravel(o.clip), [np.nanmin(new), np.nanmax(new)])


@pytest.mark.session
def test_example_flat_clip_and_alpha_clip(example):
    """clip and alphaClip on the real flat (amp and ph are interpolated as a complex field for
    the mask, corAnal's way): each result is NaN wherever the unmasked result is, and in
    addition where a masked pixel falls in the voxel."""
    v = example
    n0 = view_get(v, "numberofOverlays")
    for kw in ({}, {"clip": 1.0}, {"alphaClip": 1.0}):
        C.combine_transform_overlays(v, _params(
            v, combineFunction="@(x)x", overlayList=[2], baseSpace=1.0,
            baseSpaceInterp="linear", outputName=str(len(kw)) + "".join(kw), **kw))
    plain, clipped, alpha = (as_list(o.data)[0] for o in _new(v, n0))
    for masked in (clipped, alpha):
        assert np.all(np.isnan(masked[np.isnan(plain)]))
        assert 0 < np.isfinite(masked).sum() < np.isfinite(plain).sum()
        both = np.isfinite(masked)
        np.testing.assert_array_equal(masked[both], plain[both])    # (the mean is unchanged
        # where no pixel was masked: the same pixels, the same values)


@pytest.mark.session
def test_example_flat_matches_matlabs_put_back(example):
    v = example
    n0 = view_get(v, "numberofOverlays")
    C.combine_transform_overlays(v, _params(v, combineFunction="@(x)x*0.5+1", overlayList=[1],
                                            baseSpace=1.0, baseSpaceInterp="linear"))
    (o,) = _new(v, n0)
    arr = np.asarray(view_get(v, "overlayData", 1, 1), float)
    new, _, coords = B.get_base_space_overlay(v, arr, 1, None, "linear", None, None,
                                              return_coords=True)
    b2s = np.asarray(view_get(v, "base2scan", 1, None, None))
    dims = tuple(int(x) for x in np.ravel(view_get(v, "dims", 1))[:3])
    want = matlab_put_back(np.asarray(coords), np.asarray(new) * 0.5 + 1, b2s, dims)
    _same(as_list(o.data)[0], want)


@pytest.mark.session
def test_example_flat_export_on_a_minimal_copy(example_copy):
    """exportToNewGroup on the real flat, on a copy of what it needs: the group, scan
    (361 x 361 x 11), base and overlay; the real session is not touched (tests/conftest.py
    checks it)."""
    v, copy = example_copy
    flat = view_get(v, "baseName")
    C.combine_transform_overlays(v, _params(
        v, combineFunction="@(x)x", overlayList=[1], baseSpace=1.0, exportToNewGroup=1.0,
        baseSpaceInterp="linear"))
    name = flat + "Volume"
    assert view_get(v, "groupName") == name and view_get(v, "nScans") == 1
    assert np.ravel(view_get(v, "dims", 1)).tolist() == [361, 361, 11]
    d = as_list(view_get(v, "overlay", 1).data)[0]
    assert d.shape == (361, 361, 11) and np.isfinite(d).sum() > 10000
    vol, hdr = nifti.read_nifti(str(copy / name / "TSeries" / f"{name}.img"))
    assert vol.shape == (361, 361, 11)
    assert (copy / "Anatomy" / f"{name}.img").is_file()
    pix = np.ravel(hdr.pixdim)[1:4]
    assert pix[0] == pix[1] and np.all(pix > 0.2) and np.all(np.abs(pix - 1) > 1e-6)


# ==============================================================================================
# the comparison with MATLAB's own results (validation/combinebase_check.m)
# ==============================================================================================
#: what a record made before parts A2 and B2 of combinebase_check.m (ref.scriptVersion < 2)
#: cannot be compared with
RERUN = ("validation/reference_combinebase.mat was made before parts A2 and B2 of "
         "validation/combinebase_check.m (2026-12-01): re-run combinebase_check"
         "('<example session>') in MATLAB to compare them")
#: MATLAB R2025b's error in every run with baseSpace (combinebase_check's part B, 2026-12-01):
#: its sub2ind refuses the NaN subscripts that the put-back gives the flat's pixels outside the
#: scan (combineTransformOverlays.m:443), before anything is installed
SUB2IND_CRASH = "Out of range subscript."


@pytest.fixture(scope="module")
def ref():
    try:
        return reference("combinebase")
    except KeyError as e:
        pytest.skip(f"{e}: add the Suite line of the report to tests/_reference.py")


def _cells(x):
    if x is None:
        return []
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _like_matlab(data, packed, what, rtol=1e-8):
    """An array against the script's packData: the voxels that are not NaN (their linear
    indices) and their values."""
    data = np.asarray(data, float)
    # (packed["size"], the field: packed.size is the MatStruct's own element count, 1)
    assert list(np.ravel(packed["size"])) == list(data.shape), what
    idx = np.flatnonzero(~np.isnan(data.ravel(order="F"))) + 1
    want = np.ravel(packed.idx).astype(int)
    if not np.array_equal(idx, want):
        only_py, only_ml = np.setdiff1d(idx, want), np.setdiff1d(want, idx)
        pytest.fail(f"{what}: the voxels that are not NaN differ -- {len(idx)} here, "
                    f"{len(want)} in MATLAB; {len(only_py)} only here, {len(only_ml)} only in "
                    "MATLAB")
    np.testing.assert_allclose(data.ravel(order="F")[idx - 1], np.ravel(packed.val), rtol=rtol,
                               atol=1e-10, err_msg=what)


def _skip_if_stopped(d, what="the MATLAB script"):
    if str(d.get("error") or ""):
        pytest.skip(f"{what} stopped: {d.error} ({d.get('errorStack')})")


@pytest.mark.matlab_reference("combinebase")
def test_reference_flat_and_forward_resampling(ref, example):
    """The flat map as the view reads it, and getBaseSpaceOverlay of co (linear): voxel size,
    coordinates, three depths of the resampled overlay."""
    d = ref.baseSpace
    _skip_if_stopped(d)
    v = example
    assert str(d.baseName) == view_get(v, "baseName") and int(d.baseType) == 1
    np.testing.assert_allclose(np.ravel(d.base2scan), np.ravel(view_get(v, "base2scan")),
                               rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(float(d.rotate), float(view_get(v, "rotate")))
    assert list(np.ravel(d.scanDims)) == list(np.ravel(view_get(v, "dims", 1)))
    f = d.forward
    co = np.asarray(view_get(v, "overlayData", 1, 1), float)
    new, vox, coords = B.get_base_space_overlay(v, co, 1, None, "linear", None, None,
                                                return_coords=True)
    new = np.asarray(new)
    assert list(np.ravel(f["size"])) == list(new.shape)      # (the field, not MatStruct.size)
    assert list(np.ravel(f.coordsSize)) == list(np.shape(coords))
    np.testing.assert_allclose(vox, np.ravel(f.voxelSize), rtol=1e-9)
    assert int(f.nNaN) == int(np.isnan(new).sum())
    for k, depth in enumerate(np.ravel(f.depths)):
        _same(new[:, :, int(depth) - 1], np.asarray(f.slices)[:, :, k], rtol=1e-8)
    np.testing.assert_allclose(np.asarray(coords)[179, 179], np.asarray(f.coordsFirst),
                               rtol=1e-9, atol=1e-9)
    # the dialog's baseSpace row, as getParams stored it: MATLAB's enable=1 for a flat map
    row = [str(x) if isinstance(x, str) else x for x in _cells(d.paramInfoBaseSpaceRow)]
    assert row[0] == "baseSpace" and "enable=1" in row
    _, p = C.combine_transform_overlays(v, None, just_get_params=True, default_params=True)
    mine = [e for e in as_list(p.paramInfo) if e[0] == "baseSpace"][0]
    assert [str(x) for x in mine if isinstance(x, str)] == [x for x in row if isinstance(x, str)]


@pytest.mark.matlab_reference("combinebase")
def test_reference_forward_resampling_other_methods(ref, example):
    """Part A2: getBaseSpaceOverlay of co with baseSpaceInterp's other methods (nearest, cubic,
    spline), three depths each. A difference here is in the resampling itself (render/
    basespace.py; for cubic and spline render/interpn.py's interp3, validated by interp_check),
    not in Combine/Transform's put-back."""
    d = ref.baseSpace
    _skip_if_stopped(d)
    if "forwardMethods" not in d:
        pytest.skip(RERUN)
    v = example
    co = np.asarray(view_get(v, "overlayData", 1, 1), float)
    depths = [int(x) - 1 for x in np.ravel(d.forward.depths)]
    for method in ("nearest", "cubic", "spline"):
        m = d.forwardMethods[method]
        if str(m.get("error") or ""):
            pytest.fail(f"{method}: MATLAB's getBaseSpaceOverlay failed: {m.error} "
                        f"({m.get('errorStack')})")
        new = np.asarray(B.get_base_space_overlay(v, co, 1, None, method, None, None)[0], float)
        assert list(np.ravel(m["size"])) == list(new.shape), method
        here = int(np.isnan(new).sum())
        assert here == int(m.nNaN), (f"{method}: {here} NaN here, {int(m.nNaN)} in MATLAB "
                                     "(the interpolation's NaN rules: render/interpn.py)")
        for k, depth in enumerate(depths):
            try:
                _same(new[:, :, depth], np.asarray(m.slices)[:, :, k], rtol=1e-8)
            except AssertionError as e:
                pytest.fail(f"{method}, depth {depth + 1} of the flat: {e}")


@pytest.mark.matlab_reference("combinebase")
def test_reference_scan_without_data(ref, example):
    """Part A2: getBaseSpaceOverlay of an empty array (a scan without data). MATLAB's
    getNewSpaceOverlay compares the coordinates' three rows with ``size([])``'s two elements and
    fails, so combineTransformOverlays with baseSpace fails on a group with a scan without data
    (line 161, before anything is installed): a crash the port fixes -- the scan stays empty
    (test_scan_without_data_stays_empty), docs/differences.md."""
    d = ref.baseSpace
    _skip_if_stopped(d)
    if "forwardMethods" not in d:
        pytest.skip(RERUN)
    e = d.forwardMethods.empty
    assert str(e.get("error") or ""), (
        "MATLAB resampled an empty array to an array of size "
        f"{np.ravel(e.get('size')).tolist()} ({e.get('nNaN')} NaN), where docs/differences.md "
        "(Combine/Transform Overlays: base space) says that it fails: correct that row -- MATLAB "
        "then gives such a scan an all-NaN result where the port leaves it empty")
    assert "getNewSpaceOverlay" in str(e.get("errorStack") or ""), e.get("errorStack")
    bs = CB.BaseSpace(example, "linear")
    assert bs.to_base_space(example, 1, [None]) == [None]


def _run_recorded(v, r, corpath, matlab):
    """Part B's (or B2's) run ``r`` through the port: the corAnal as the script sets it up and
    the run's params; returns the overlays it installed."""
    p = r.params
    view_set(v, "newAnalysis", _coranal(corpath, float(r.clipAcrossOverlays)))
    n0 = view_get(v, "numberofOverlays")
    params = _params(v)
    for k in C.PARAM_FIELDS:
        if k in p and k != "printHelp":
            params[k] = p[k]
    params["overlayList"] = p.overlayList
    C.combine_transform_overlays(v, params, matlab=matlab)
    return _new(v, n0)


def _compare_run(new, r, label, rtol=1e-8, values=True):
    """The overlays a run installed against the script's record: names, clip, range, the voxels
    that are not NaN and (``values``) their values."""
    names = [str(x) for x in _cells(r.names)]
    assert [o.name for o in new] == names, label
    for o, nm, clip, rng, data in zip(new, names, _cells(r.clip), _cells(r.range),
                                      _cells(r.data)):
        if values:
            np.testing.assert_allclose(np.ravel(o.clip), np.ravel(clip), rtol=1e-6,
                                       err_msg=label)
            np.testing.assert_allclose(np.ravel(o.range), np.ravel(rng), rtol=1e-6,
                                       err_msg=label)
            _like_matlab(as_list(o.data)[0], data, f"{label}: {nm}", rtol=rtol)
        else:
            got = np.asarray(as_list(o.data)[0], float)
            assert list(np.ravel(data["size"])) == list(got.shape), label
            idx = np.flatnonzero(~np.isnan(got.ravel(order="F"))) + 1
            assert np.array_equal(idx, np.ravel(data.idx).astype(int)), \
                f"{label}: {nm}: the voxels that are not NaN differ"


def _is_sub2ind_crash(r):
    stack = str(r.get("errorStack") or "")
    return str(r.error) == SUB2IND_CRASH and "sub2ind" in stack and \
        "combineTransformOverlays:443" in stack


@pytest.mark.matlab_reference("combinebase")
def test_reference_base_space_runs(ref, example, session_dir):
    """Part B: combineTransformOverlays on the left flat as MATLAB R2025b runs it. Every run with
    baseSpace fails there before anything is installed: the put-back's sub2ind
    (combineTransformOverlays.m:443) refuses the NaN subscripts that the flat's pixels outside the
    scan get -- 'Out of range subscript.' A crash the port fixes, without a switch
    (docs/differences.md): the port installs the overlay, with matlab=True too; its values are
    compared with what MATLAB's code computes past that point in part B2
    (test_reference_base_space_runs_put_back). A run that MATLAB completes (the one without
    baseSpace) is compared with the port's matlab=True and its default."""
    v = example
    d = ref.baseSpace
    _skip_if_stopped(d)
    assert str(get_pref("interpMethod")) == str(ref.prefs.interpMethod)     # ('Same as display')
    corpath = os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")
    crashed, compared = [], []
    for r in _cells(d.runs):
        label = str(r.label)
        if str(r.error or ""):
            if not (_is_sub2ind_crash(r) and float(r.params.baseSpace)):
                pytest.fail(f"{label}: MATLAB failed with an error that the port neither "
                            f"reproduces nor documents: {r.error} ({r.get('errorStack')})")
            for matlab in (True, False):
                new = _run_recorded(v, r, corpath, matlab)
                assert new, f"{label} (matlab={matlab}): nothing installed"
                for o in new:
                    got = np.asarray(as_list(o.data)[0], float)
                    assert got.shape == tuple(int(x) for x in np.ravel(d.scanDims)), label
                    assert np.isfinite(got).sum() > 1000, label
            crashed.append(label)
            continue
        for matlab in (True, False):
            _compare_run(_run_recorded(v, r, corpath, matlab), r, f"{label} (matlab={matlab})")
        compared.append(label)
    assert compared, "MATLAB completed no run"
    assert len(crashed) + len(compared) == len(_cells(d.runs))
    if crashed:
        # MATLAB's crash explained: with its put-back (matlab=True) some of the flat's pixels fall
        # outside the scan -- the NaN subscripts R2025b's sub2ind refuses
        bs = CB.BaseSpace(v, "linear", matlab=True)
        bs.to_base_space(v, 1, [np.asarray(view_get(v, "overlayData", 1, 1), float)])
        pix, _, _ = bs._back_map(v, 1)
        assert 0 < len(pix) < int(np.prod(bs.coords.shape[:3]))


@pytest.mark.matlab_reference("combinebase")
def test_reference_base_space_runs_put_back(ref, example, session_dir):
    """Part B2: the runs with baseSpace, MATLAB's sub2ind replaced by one that gives NaN
    subscripts a NaN index (the arithmetic of MATLAB's sub2ind, whose range checks once let NaN
    through), so that MATLAB's own code goes on to its put-back (METHOD 2): names, clip, range,
    the voxels the new overlay covers and their values, against the port's matlab=True and its
    default. The default's fixes change nothing on this session -- one scan, whose own transform
    is the current scan's, and the anatomy's origin, where MATLAB's test leaves the pixels off the
    patch, outside the scan --, except coherenceToP's p (fixed by default; only the voxels it
    covers are compared)."""
    v = example
    d = ref.baseSpace
    _skip_if_stopped(d)
    if "runsNanSub2ind" not in d:
        pytest.skip(RERUN)
    if str(d.get("runsNanSub2indError") or ""):
        pytest.fail(f"part B2 stopped: {d.runsNanSub2indError} ({d.get('runsNanSub2indStack')})")
    assert "sub2indnan" in str(d.get("whichSub2ind") or ""), \
        f"part B2 did not call the stand-in sub2ind but {d.get('whichSub2ind')}"
    probe = np.ravel(np.asarray(d.sub2indProbe, float))
    assert probe[0] == 19 and np.isnan(probe[1:]).all(), probe
    b2s = np.asarray(view_get(v, "base2scan"), float)
    origin = mround(b2s[:3, 3])
    assert np.any((origin < 1) | (origin > np.ravel(view_get(v, "dims", 1))[:3])), \
        "the anatomy's origin is inside the scan: the default differs from matlab=True there"
    # ('Same as display' is the interpMethod preference; corticalDepthBins the example's 11)
    assert str(get_pref("interpMethod")) == str(ref.prefs.interpMethod)
    assert float(np.ravel(get_pref("corticalDepthBins"))[0]) == float(ref.prefs.corticalDepthBins)
    corpath = os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")
    runs = _cells(d.runsNanSub2ind)
    assert len(runs) == sum(bool(float(r.params.baseSpace)) for r in _cells(d.runs))
    for r in runs:
        label = str(r.label)
        if str(r.error or ""):
            pytest.fail(f"{label}: MATLAB failed with the NaN sub2ind too: {r.error} "
                        f"({r.get('errorStack')})")
        smooth = str(r.params.baseSpaceInterp) in ("cubic", "spline")
        note = (" (cubic/spline: test_reference_forward_resampling_other_methods compares the "
                "resampling alone)") if smooth else ""
        for matlab in (True, False):
            new = _run_recorded(v, r, corpath, matlab)
            fixed = (not matlab) and any(
                str(o.params.get(CF.STATISTICS_FIELD) or "") == "corrected" for o in new)
            _compare_run(new, r, f"{label} (matlab={matlab}){note}",
                         rtol=1e-5 if smooth else 1e-8, values=not fixed)


def _export_state(v, copy, m, label, matlab, ext):
    """The view and the copy of the session after an export, against the script's recordExport
    ``m``. With the default (``matlab`` False) MATLAB's Anatomy file names are taken with the
    documented fix ('<name>.img.img' -> '<name>.img', '<name>.img.mat' -> '<name>.mat')."""
    name = str(m.groupName)

    def fix(s):
        return s if matlab else s.replace(name + ext + ".", name + ".")
    assert view_get(v, "groupNames") == [str(x) for x in _cells(m.groupNames)], label
    assert view_get(v, "groupName") == name, label
    assert int(view_get(v, "nScans")) == int(m.nScans), label
    assert list(np.ravel(view_get(v, "dims", 1))) == list(np.ravel(m.scanDims)), label
    assert view_get(v, "baseName") == str(m.baseName), label
    assert int(view_get(v, "baseType")) == int(m.baseType), label
    assert list(np.ravel(view_get(v, "baseDims"))) == list(np.ravel(m.baseDims)), label
    np.testing.assert_allclose(np.ravel(view_get(v, "baseClip")), np.ravel(m.baseClip),
                               err_msg=label)
    # viewSet 'rotate' 0 -- which MATLAB's comment says does not work -- takes effect: the base
    # in the view is not rotated (its saved sidecar keeps loadAnat's 90, below)
    assert float(view_get(v, "rotate")) == float(m.baseRotate), label
    assert int(view_get(v, "numberofBaseVolumes")) == int(m.numberofBases), label
    assert view_get(v, "analysisName") == str(m.analysisName), label
    assert view_get(v, "analysis").type == str(m.analysisType), label
    # and so does viewSet 'clipAcrossOverlays' 0 (isanalysis makes it 1 for a dummy analysis)
    assert float(view_get(v, "clipAcrossOverlays")) == float(m.clipAcrossOverlays), label
    assert view_get(v, "overlayNames") == [str(x) for x in _cells(m.overlayNames)], label
    assert int(view_get(v, "numberofOverlays")) == int(m.nOverlays), label
    for k, mo in enumerate(_cells(m.overlays), start=1):
        o = view_get(v, "overlay", k)
        assert o.name == str(mo.name), label
        assert o.groupName == str(mo.groupName) and o.type == str(mo.type), label
        assert len(as_list(o.data)) == int(mo.nData), label
        np.testing.assert_allclose(np.ravel(o.clip), np.ravel(mo.clip), rtol=1e-6, err_msg=label)
        np.testing.assert_allclose(np.ravel(o.range), np.ravel(mo.range), rtol=1e-6,
                                   err_msg=label)
        _like_matlab(as_list(o.data)[0], mo.data, f"{label}: overlay {k}")
    # the files: the scan's in the group's TSeries, the base's in Anatomy, mrSession.mat
    assert sorted(os.listdir(copy / name / "TSeries")) == sorted(
        str(x) for x in _cells(m.tseriesFiles)), label
    assert sorted(os.listdir(copy / "Anatomy")) == sorted(
        fix(str(x)) for x in _cells(m.anatomyFiles)), f"{label}: the Anatomy folder's files"
    sess = loadmat(str(copy / "mrSession.mat"))
    assert [str(g.name) for g in as_list(sess["groups"])] == [
        str(x) for x in _cells(m.sessionGroupNames)], label
    vol, hdr = nifti.read_nifti(str(copy / name / "TSeries" / str(m.scanFile)))
    assert list(vol.shape) == list(np.ravel(m.scanSize)), label
    h = m.scanHdr
    np.testing.assert_array_equal(np.ravel(hdr["dim"]), np.ravel(h["dim"]), err_msg=label)
    np.testing.assert_allclose(np.ravel(hdr["pixdim"]), np.ravel(h["pixdim"]), rtol=1e-7,
                               err_msg=f"{label}: pixdim")
    for f in ("qform44", "sform44"):            # the voxel size, no offset: an arbitrary space
        np.testing.assert_allclose(np.asarray(hdr[f], float), np.asarray(h[f], float), rtol=1e-7,
                                   atol=1e-12, err_msg=f"{label}: {f}")
    for f in ("datatype", "bitpix", "qform_code", "sform_code"):
        assert int(np.ravel(hdr[f])[0]) == int(np.ravel(h[f])[0]), f"{label}: {f}"
    _same(vol[:, :, 0], np.asarray(m.scanSlice1), rtol=1e-6)
    # (MATLAB: isequaln of every depth with the first -- NaN equal to NaN)
    assert bool(m.scanDepthsEqual) == all(
        np.array_equal(vol[:, :, k], vol[:, :, 0], equal_nan=True) for k in range(vol.shape[2]))
    # the base's sidecar: saveAnat runs before MATLAB sets the clip to [0 1] and rotate to 0,
    # so the file holds the base as loadAnat made it (the clip from the image, rotate 90)
    mats = sorted(f for f in os.listdir(copy / "Anatomy") if "Volume" in f and f.endswith(".mat"))
    assert mats == sorted(fix(str(x)) for x in _cells(m.baseSidecars)), label
    b = loadmat(str(copy / "Anatomy" / mats[0]))["base"]
    s = m.sidecar
    assert str(b["name"]) == str(s["name"]), label
    assert int(np.ravel(b["type"])[0]) == int(np.ravel(s["type"])[0]), label
    np.testing.assert_allclose(np.ravel(b["clip"]), np.ravel(s["clip"]), rtol=1e-12,
                               err_msg=f"{label}: the sidecar's clip")
    assert float(np.ravel(b["rotate"])[0]) == float(np.ravel(s["rotate"])[0]), \
        f"{label}: the sidecar's rotate"


@pytest.mark.matlab_reference("combinebase")
@pytest.mark.parametrize("matlab", [True, False], ids=["matlab", "default"])
def test_reference_export_to_new_group(ref, example_copy, matlab):
    """Part C: exportToNewGroup in MATLAB (on its copy of the session) and here: a first export
    (the group, its scan, the volume base, the dummy analysis, the overlay) and a second one into
    the group made. matlab=True writes MATLAB's files; the default differs only in the base's file
    names (docs/differences.md: '<name>.img' and '<name>.mat' where MATLAB's saveAnat, given the
    scan's file name, writes '<name>.img.img' and '<name>.img.mat')."""
    v, copy = example_copy
    d = ref.export
    _skip_if_stopped(d)
    ext = str(get_pref("niftiFileExtension") or ".img")
    assert ext == str(ref.prefs.niftiFileExtension)
    flat = view_get(v, "baseName")
    assert str(d.expectedGroup) == flat + "Volume" and str(d.flatBaseName) == flat
    assert view_get(v, "groupNames") == [str(x) for x in _cells(d.groupsBefore)]
    first = d.first
    _skip_if_stopped(first, "MATLAB's first export")
    p = _params(v, combineFunction="@(x)x*2", overlayList=[1], baseSpace=1.0,
                exportToNewGroup=1.0, baseSpaceInterp="linear")
    C.combine_transform_overlays(v, p, matlab=matlab)
    _export_state(v, copy, first, "first export", matlab, ext)
    # the second export, into the group made (the view back on the flat and its group)
    second = d.second
    _skip_if_stopped(second, "MATLAB's second export")
    view_set(v, "curGroup", str(d.sourceGroup))
    view_set(v, "curBase", view_get(v, "baseNum", flat))
    p2 = _params(v, combineFunction="@(x)x+1", overlayList=[1], baseSpace=1.0,
                 exportToNewGroup=1.0, baseSpaceInterp="linear")
    C.combine_transform_overlays(v, p2, matlab=matlab)
    _export_state(v, copy, second, "second export", matlab, ext)
