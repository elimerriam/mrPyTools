"""importFlatOFF (io/flat.py) and File > Base anatomy > Import flat (edit/surfaces.import_flat).

The strong test is test_reimport_reproduces_the_stored_flat_bases: the example session's
Anatomy/*_WM_Flat_*_Rad45 bases were made by MATLAB (makeFlat -> importFlatOFF, flatRes 4,
thresholded) from the flat patches of the same names in the example subject's surfRelax folder,
so re-importing those must reproduce them. Measured on 2026-11-24 with
blur_toolbox="matlabPyrTools" (the blur.m the MATLAB that made them used): the files saveAnat
writes (.hdr and .img) are byte-identical, i.e. data and NaN mask bit-identical, and the
interpolated coordMap.innerCoords/outerCoords agree to 8.6e-14 voxels (28% of their entries
differ at all), with identical zero masks. That blur.m is the default (the owner's choice); with
mrTools' own blur.m the data are exactly 4x larger. Those tests skip unless the session
(MRPY_TEST_SESSION) and a local copy of the example subject's surfRelax folder
(MRPY_TEST_SURFRELAX) are there; MRPY_TEST_FREESURFER (the 7T subject) adds a sub-millimetre
smoke test of the offset correction (tests/_example_data.py).

The synthetic tests always run: the Delaunay triangulation, griddata, blur, nanmedian, and the
import on a small synthetic surfRelax directory whose white matter is a known linear function of
the flat coordinates, so every grid pixel's 3-D coordinate is known exactly.
"""

import math
import os
import threading
import time
from fractions import Fraction

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _session_factory import make_session
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import UserInterface
from mrpytools.core.view import view_get
from mrpytools.edit import surfaces as SURF
from mrpytools.io import flat as F
from mrpytools.io import freesurfer as fs
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct
from mrpytools.io.surface import load_vff, world2array
from mrpytools.mlab import mcolon, mround

from test_freesurfer_import import _fs_subject
from test_surface_import import _surfrelax, _write_off

#: the example session's two flat bases (Anatomy/<name>.hdr/.img/.mat, made from the surfRelax
#: patches <name>.off), by the part of their names after the subject's: <name> = '*_' + this
FLATS = ["left_WM_Flat_77_44_114_Rad45", "right_WM_Flat_114_53_118_Rad45"]


# ----------------------------------------------------------------------------- helpers
def _exact_hull(px, py):
    """The convex hull, counterclockwise, by monotone chain in exact arithmetic."""
    pts = sorted(set(zip(map(Fraction, px), map(Fraction, py))))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1], cross


def _inside_hull(px, py, qx, qy):
    """Grid points (qx[j], qy[i]) inside or on the convex hull of the points, exactly."""
    hull, cross = _exact_hull(px, py)
    out = np.zeros((len(qy), len(qx)), dtype=bool)
    for i, y in enumerate(qy):
        for j, x in enumerate(qx):
            q = (Fraction(x), Fraction(y))
            out[i, j] = all(cross(hull[k], hull[(k + 1) % len(hull)], q) >= 0
                            for k in range(len(hull)))
    return out


def _write_patch(path, parent_path, n_parent, n_parent_tris, vtcs2d, tris, patch2parent):
    """A flat patch in makeFlat's writePatchOFF format: the #PATCH header with 0-based parent
    indexes, then OFF BINARY with z = 0."""
    with open(path, "wb") as f:
        f.write(b"#PATCH\n")
        f.write(f"#parent_surface={parent_path}\n".encode())
        f.write(f"#parent_dimensions={n_parent} {n_parent_tris} 1\n".encode())
        f.write(f"#patch_dimensions={len(vtcs2d)} {len(tris)} 1\n".encode())
        f.write(b"#parent_vertex_indexes:\n")
        for i, p in enumerate(patch2parent):
            f.write(f"#{i} {p}\n".encode())
        f.write(b"OFF BINARY\n")
        f.write(np.asarray([len(vtcs2d), len(tris), 0], dtype=">i4").tobytes())
        v = np.column_stack([vtcs2d, np.zeros(len(vtcs2d))])
        f.write(np.asarray(v, dtype=">f4").tobytes())
        faces = np.column_stack([np.full(len(tris), 3), tris, np.zeros(len(tris))])
        f.write(np.asarray(faces, dtype=">i4").tobytes())


# white matter world coordinates = M @ [fx, fy] + T: dyadic, so exact in the float32 files
_M = np.array([[0.5, 0.25], [-0.25, 0.5], [0.125, -0.375]])
_T = np.array([10.0, 12.0, 9.0])
_SHIFT = np.array([0.5, -0.25, 1.0])          # gray matter = white matter + this (world, mm)


def _flat_layout(tmp_path, d=1.0, inside_subject=False, n=6, extra=11, seed=3):
    """A surfRelax directory: s_left_WM/GM/Inf.off (parent surfaces), s_left_Curv.vff, a .vff of
    the wrong length, the anatomy s_mprage_pp.nii (d mm, with a .mat holding vol2mag) and the
    flat patch s_left_WM_Flat_5_6_7_Rad9.off: a jittered (2n+1)^2 grid of flat vertices (multiples
    of 1/64) cut from the parent, whose white matter is _M @ [fx, fy] + _T. In
    ``<subject>/surfRelax`` beside ``<subject>/surf`` if ``inside_subject``. Returns (params,
    info)."""
    rng = np.random.default_rng(seed)
    subj = tmp_path / "subj"
    sr = subj / "surfRelax" if inside_subject else tmp_path / "plain"
    sr.mkdir(parents=True)
    if inside_subject:
        (subj / "surf").mkdir()
    g = np.arange(-n, n + 1, dtype=float)
    fx, fy = (a.ravel() for a in np.meshgrid(g, g))
    fx = fx + np.round(rng.uniform(-0.3, 0.3, fx.size) * 64) / 64
    fy = fy + np.round(rng.uniform(-0.3, 0.3, fy.size) * 64) / 64
    npatch = fx.size
    nparent = npatch + extra
    which = rng.permutation(nparent)[:npatch]             # patch vertex i -> parent which[i]
    wm = rng.uniform(0, 20, (nparent, 3))
    wm[which] = (_M @ np.vstack([fx, fy])).T + _T
    tris, _ = F.delaunay(fx, fy)
    ptris = which[tris]
    _write_off(str(sr / "s_left_WM.off"), wm, ptris)
    _write_off(str(sr / "s_left_GM.off"), wm + _SHIFT, ptris)
    _write_off(str(sr / "s_left_Inf.off"), wm * 1.5, ptris)
    _write_off(str(sr / "s_left_small.off"), wm[:10], np.array([[0, 1, 2]]))
    curv = rng.uniform(-1.2, 1.2, nparent)
    fs.save_vff(str(sr / "s_left_Curv.vff"), curv)
    fs.save_vff(str(sr / "other_Curv.vff"), np.ones(7))
    flat_name = "s_left_WM_Flat_5_6_7_Rad9.off"
    _write_patch(str(sr / flat_name), "/somewhere/else/s_left_WM.off", nparent, len(ptris),
                 np.column_stack([fx, fy]), tris, which)
    nv = 32
    pd = np.ones((8, 1))
    pd[1:4, 0] = d
    q = np.diag([d, d, d, 1.0])
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(str(sr / "s_mprage_pp.nii"), np.zeros((nv, nv, nv), np.uint8), h, "uint8")
    vol2mag = np.eye(4)
    vol2mag[:3, 3] = [1, 2, 3]
    # the sidecar mrLoadRet's saveAnat writes: the base struct without data and hdr
    matfile.savemat(str(sr / "s_mprage_pp.mat"), {"base": MatStruct(
        data=None, hdr=None, name="s_mprage_pp", permutationMatrix=np.eye(3), type=0.0,
        vol2mag=vol2mag, vol2tal=None)})
    params = MatStruct(path=str(sr), flatFileName=flat_name,
                       innerCoordsFileName="s_left_WM.off", outerCoordsFileName="s_left_GM.off",
                       curvFileName="s_left_Curv.vff", anatFileName="s_mprage_pp.nii")
    loaded_curv, _ = load_vff(str(sr / "s_left_Curv.vff"))
    info = dict(fx=fx, fy=fy, which=which, curv=np.ravel(loaded_curv), vol2mag=vol2mag,
                path=str(sr))
    return params, info


def _grid(info, flat_res=2.0, flip=False):
    """importFlatOFF's grid for the layout: (x, y) of the vertices, xi, yi, and the flat
    coordinates (fx, fy) of each pixel (rows x cols)."""
    fx, fy = info["fx"], info["fy"]
    lx, ly = fy - fy.min() + 1, fx - fx.min() + 1            # the X-Y swap
    im = mround(np.array([lx.max(), ly.max()]))
    xi = mcolon(1, 1 / flat_res, im[0]).ravel()
    yi = mcolon(1, 1 / flat_res, im[1]).ravel()[::-1]
    if flip:
        x, y = ly, lx
        pfx = np.broadcast_to(xi[None, :] + fx.min() - 1, (len(yi), len(xi)))
        pfy = np.broadcast_to(yi[:, None] + fy.min() - 1, (len(yi), len(xi)))
    else:
        x, y = lx, ly
        pfy = np.broadcast_to(xi[None, :] + fy.min() - 1, (len(yi), len(xi)))
        pfx = np.broadcast_to(yi[:, None] + fx.min() - 1, (len(yi), len(xi)))
    return x, y, xi, yi, pfx, pfy


def _expected_coords(base, pfx, pfy, offset=0.0):
    w = np.einsum("ij,jrc->rci", _M, np.stack([pfx, pfy])) + _T
    xf = world2array(base.hdr)
    return np.einsum("ij,rcj->rci", xf[:3, :3], w) + xf[:3, 3] - offset


# ----------------------------------------------------------------------------- Delaunay
def _check_delaunay(px, py):
    tris, skipped = F.delaunay(px, py)
    assert skipped.size == 0
    a, b, c = (np.column_stack([px, py])[tris[:, k]] for k in range(3))
    for i in range(len(tris)):                            # clockwise, exactly
        assert F._orient_exact(*a[i], *b[i], *c[i]) == -1
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum()
    hull, _ = _exact_hull(px, py)
    hx = np.array([float(p[0]) for p in hull])
    hy = np.array([float(p[1]) for p in hull])
    hull_area = 0.5 * abs(np.dot(hx, np.roll(hy, -1)) - np.dot(hy, np.roll(hx, -1)))
    assert area == pytest.approx(hull_area, rel=1e-12)    # covers the convex hull
    assert len(np.unique(tris)) == len(px)                # every point is a vertex
    for i in range(len(tris)):                            # empty circumcircles
        for j in range(len(px)):
            if j not in tris[i]:
                assert F._incircle_exact(*a[i], *b[i], *c[i], px[j], py[j]) >= 0
    return tris


def test_delaunay_random_points():
    rng = np.random.default_rng(0)
    p = rng.random((100, 2)) * 90
    _check_delaunay(p[:, 0], p[:, 1])


def test_delaunay_degenerate_points():
    """A lattice (cocircular quadruples, collinear hull points) and points on a circle."""
    g = np.arange(9, dtype=float)
    lx, ly = (a.ravel() for a in np.meshgrid(g, g))
    _check_delaunay(lx * 0.25 + 1, ly * 0.25 + 1)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    _check_delaunay(np.cos(t), np.sin(t))


def test_delaunay_rejects_what_griddata_cannot_triangulate():
    with pytest.raises(ValueError, match="collinear"):
        F.delaunay([0.0, 1, 2, 3], [0.0, 1, 2, 3])
    with pytest.raises(ValueError):
        F.delaunay([0.0, 1], [0.0, 1])
    with pytest.raises(ValueError):
        F.delaunay([1.0, 1, 1], [2.0, 2, 2])
    tris, skipped = F.delaunay([0.0, 1, 0, 1, 1], [0.0, 0, 1, 1, 1])   # a duplicate is left out
    assert skipped.tolist() == [4] or skipped.tolist() == [3]
    assert len(tris) == 2


def test_delaunay_is_fast_enough():
    rng = np.random.default_rng(1)
    p = rng.random((30000, 2)) * 150
    t = time.time()
    tris, skipped = F.delaunay(p[:, 0], p[:, 1])
    assert time.time() - t < 30                           # ~0.5 s in the sandbox
    assert skipped.size == 0 and len(tris) > 59000


# ----------------------------------------------------------------------------- griddata
def test_griddata_reproduces_linear_functions_and_nan_outside():
    rng = np.random.default_rng(2)
    px = rng.random(300) * 20 + 1
    py = rng.random(300) * 15 + 1
    xi = mcolon(1, 0.5, 21).ravel()
    yi = mcolon(1, 0.5, 16).ravel()[::-1]
    g = F.GridInterpolator(px, py, xi, yi)
    v = np.column_stack([2 * px - 3 * py + 1, -px, py * 0.5])
    out = g(v)
    assert out.shape == (len(yi), len(xi), 3)
    inside = _inside_hull(px, py, xi, yi)
    assert np.array_equal(~np.isnan(out[..., 0]), inside)
    X, Y = np.meshgrid(xi, yi)
    np.testing.assert_allclose(out[..., 0][inside], (2 * X - 3 * Y + 1)[inside], atol=1e-12)
    np.testing.assert_allclose(out[..., 1][inside], -X[inside], atol=1e-12)
    np.testing.assert_allclose(F.griddata_linear(px, py, py * 0.5, xi, yi), out[..., 2])


def test_griddata_grid_points_on_vertices_edges_and_hull():
    """A lattice whose points are grid points: everything on the hull boundary is inside."""
    g = np.arange(5, dtype=float)
    lx, ly = (a.ravel() for a in np.meshgrid(g, g))
    xi = mcolon(-1, 0.5, 5).ravel()
    yi = mcolon(-1, 0.5, 5).ravel()
    out = F.griddata_linear(lx, ly, 3 * lx + ly, xi, yi)
    X, Y = np.meshgrid(xi, yi)
    inside = (X >= 0) & (X <= 4) & (Y >= 0) & (Y <= 4)
    assert np.array_equal(~np.isnan(out), inside)
    np.testing.assert_allclose(out[inside], (3 * X + Y)[inside], atol=1e-12)


def test_griddata_averages_duplicate_points():
    px = np.array([0.0, 4, 0, 4, 2, 2])
    py = np.array([0.0, 0, 4, 4, 2, 2])
    v = np.array([1.0, 1, 1, 1, 0, 4])                   # (2, 2) twice: values 0 and 4 -> 2
    out = F.griddata_linear(px, py, v, np.array([2.0, 1.0]), np.array([2.0]))
    np.testing.assert_allclose(out, [[2.0, 1.5]])


# ----------------------------------------------------------------------------- blur
def _reflect1_reference(x, axis, k):
    """x extended by k samples at each end of ``axis``, reflected about the edge samples."""
    idx = np.concatenate([np.arange(k, 0, -1), np.arange(x.shape[axis]),
                          x.shape[axis] - 2 - np.arange(k)])
    return np.take(x, idx, axis=axis)


def _corr_dn_reference(x, f, axis):
    e = _reflect1_reference(x, axis, 2)
    n = x.shape[axis]
    out = sum(np.take(e, np.arange(j, j + n), axis=axis) * f[j] for j in range(5))
    return np.take(out, np.arange(0, n, 2), axis=axis)


def _up_conv_reference(x, f, axis, r):
    u = np.zeros(x.shape[:axis] + (r,) + x.shape[axis + 1:])
    idx = [slice(None)] * x.ndim
    idx[axis] = slice(0, r, 2)
    u[tuple(idx)] = x
    e = _reflect1_reference(u, axis, 2)
    return sum(np.take(e, np.arange(j, j + r), axis=axis) * f[j] for j in range(5))


@pytest.mark.parametrize("shape", [(23, 30), (24, 31), (9, 12)])
def test_blur_is_reflect1_filtering(shape):
    """corrDn/upConv with 'reflect1' (the MEX's folded filters) = filtering the image reflected
    about its edge pixels; blur keeps the mean level, matlabPyrTools' quarters it."""
    rng = np.random.default_rng(4)
    im = rng.random(shape)
    f = F._named_filter("binom5")
    ref = _corr_dn_reference(_corr_dn_reference(im, f, 0), f, 1)
    np.testing.assert_allclose(F._corr_dn(F._corr_dn(im, f, 0, 2), f, 1, 2), ref, atol=1e-14)
    up = _up_conv_reference(_up_conv_reference(ref, f, 0, 2 * ref.shape[0]), f, 1,
                            2 * ref.shape[1])[:shape[0], :shape[1]]
    np.testing.assert_allclose(F.blur(im), up, atol=1e-14)
    fp = [c / sum(f) for c in f]
    dn = _corr_dn_reference(_corr_dn_reference(im, fp, 0), fp, 1)
    pup = _up_conv_reference(_up_conv_reference(dn, fp, 1, shape[1]), fp, 0, shape[0])
    np.testing.assert_allclose(F.blur_pyrtools(im), pup, atol=1e-14)
    np.testing.assert_allclose(F.blur(np.full(shape, 0.75)), 0.75, atol=1e-15)
    np.testing.assert_allclose(F.blur_pyrtools(np.full(shape, 0.75)), 0.1875, atol=1e-15)
    assert F.blur(im).shape == shape and F.blur_pyrtools(im).shape == shape


def test_blur_of_a_vector_and_binom5():
    np.testing.assert_allclose(F._named_filter("binom5"),
                               np.sqrt(2) * np.array([1, 4, 6, 4, 1]) / 16, rtol=0, atol=0)
    v = np.linspace(0, 1, 17).reshape(1, -1)
    np.testing.assert_allclose(F.blur(v).ravel(), F.blur(v.T).ravel(), atol=1e-15)
    with pytest.raises(ValueError):
        F.blur(np.ones((3, 3)))                           # smaller than the filter (as the MEX)


def test_nanmedian():
    assert F.nanmedian([3.0, np.nan, 1, 2]) == 2
    assert F.nanmedian([4.0, 1, np.nan, 2, 3]) == 2.5
    assert F.nanmedian([-1.0, 3]) == 1
    assert math.isnan(F.nanmedian([np.nan, np.nan]))


# ----------------------------------------------------------------------------- the import
def _import(params, **kw):
    msgs = []
    kw.setdefault("disp", msgs.append)
    kw.setdefault("warn", msgs.append)
    return F.import_flat_off(params, **kw), msgs


def test_import_synthetic_flat(tmp_path):
    params, info = _flat_layout(tmp_path)
    params.threshold, params.flatRes = 1.0, 2.0
    base, _ = _import(params, blur_toolbox="mrTools")
    x, y, xi, yi, pfx, pfy = _grid(info)
    assert list(base.keys()) == ["hdr", "name", "vol2mag", "vol2tal", "permutationMatrix",
                                 "coordMap", "data", "range", "clip", "type"]
    cm = base.coordMap
    assert list(cm.keys()) == ["path", "flatFileName", "innerCoordsFileName",
                               "outerCoordsFileName", "curvFileName", "anatFileName", "coords",
                               "innerCoords", "outerCoords", "dims"]
    assert base.name == "s_left_WM_Flat_5_6_7_Rad9" and float(base.type) == 1
    assert np.array_equal(base.vol2mag, info["vol2mag"]) and base.vol2tal is None
    assert np.array_equal(base.permutationMatrix, np.eye(3))
    assert np.array_equal(cm.dims, [[32, 32, 32]])
    assert np.asarray(base.data).shape == (len(yi), len(xi))
    assert cm.innerCoords.shape == cm.outerCoords.shape == (len(yi), len(xi), 1, 3)
    inside = _inside_hull(x, y, xi, yi)
    assert np.array_equal(~np.isnan(base.data), inside)
    want = _expected_coords(base, pfx, pfy)
    got = cm.innerCoords[:, :, 0, :]
    np.testing.assert_allclose(got[inside], want[inside], atol=1e-9)
    assert np.all(got[~inside] == 0) and np.all(cm.outerCoords[:, :, 0][~inside] == 0)
    xf = world2array(base.hdr)
    np.testing.assert_allclose(cm.outerCoords[:, :, 0][inside],
                               (want + xf[:3, :3] @ _SHIFT)[inside], atol=1e-9)
    assert cm.coords is cm.innerCoords
    # the two-tone image: the curvature map thresholded at its median, blurred, NaN outside
    fmap = F.griddata_linear(x, y, info["curv"][info["which"]], xi, yi)
    tm = F.blur((fmap > F.nanmedian(fmap)) * 0.5 + 0.25)
    tm[np.isnan(fmap)] = np.nan
    np.testing.assert_array_equal(base.data, tm)
    assert np.array_equal(base.range, [[0, 1]]) and np.array_equal(base.clip, [[0, 1]])
    # matlabPyrTools' blur: a quarter of the level (its last rows/columns are treated
    # differently: it upsamples to the image's size instead of cropping)
    pyr, _ = _import(params, blur_toolbox="matlabPyrTools")
    assert np.array_equal(_import(params)[0].data, pyr.data, equal_nan=True)   # the default
    core = inside.copy()
    core[-3:, :] = False
    core[:, -3:] = False
    np.testing.assert_allclose(pyr.data[core], base.data[core] / 4, atol=1e-15)
    assert np.array_equal(np.isnan(pyr.data), np.isnan(base.data))


def test_import_curvature_and_thickness_maps(tmp_path):
    params, info = _flat_layout(tmp_path)
    params.threshold, params.flatRes = 0.0, 2.0
    x, y, xi, yi, _, _ = _grid(info)
    fmap = F.griddata_linear(x, y, info["curv"][info["which"]], xi, yi)
    base, _ = _import(params)                             # baseValues curvature (default)
    want = 32 * (np.clip(fmap, -1, 1) + 1)
    np.testing.assert_array_equal(base.data, want)
    assert np.array_equal(base.range, [[np.nanmin(want), np.nanmax(want)]])
    assert np.array_equal(base.clip, base.range)
    params.baseValues = "thickness"
    thick, _ = _import(params)                            # |gray - white| in mm, everywhere
    inside = ~np.isnan(thick.data)
    np.testing.assert_allclose(thick.data[inside], np.linalg.norm(_SHIFT), atol=1e-12)


def test_flip_flag_and_flat_res(tmp_path):
    params, info = _flat_layout(tmp_path)
    params.threshold, params.flatRes, params.flipFlag = 1.0, 3.0, 1.0
    base, msgs = _import(params)
    x, y, xi, yi, pfx, pfy = _grid(info, flat_res=3.0, flip=True)
    assert np.asarray(base.data).shape == (len(yi), len(xi))
    inside = _inside_hull(x, y, xi, yi)
    assert np.array_equal(~np.isnan(base.data), inside)
    np.testing.assert_allclose(base.coordMap.innerCoords[:, :, 0][inside],
                               _expected_coords(base, pfx, pfy)[inside], atol=1e-9)
    assert any("flipFlag was set to 1" in m for m in msgs)


def test_freesurfer_offset_is_removed_by_default(tmp_path):
    """Surfaces in a FreeSurfer subject's surfRelax with a 0.5 mm anatomy: MATLAB puts them one
    voxel off on each axis; the default removes it (inside the patch only: outside stays 0)."""
    params, info = _flat_layout(tmp_path, d=0.5, inside_subject=True)
    params.threshold, params.flatRes = 1.0, 2.0
    fixed, msgs = _import(params)
    matlab, _ = _import(params, fix_freesurfer_offset=False)
    assert np.array_equal(fixed.coordMap.offsetCorrection, [[1.0, 1.0, 1.0]])
    assert "offsetCorrection" not in matlab.coordMap
    assert any("removing MATLAB's offset" in m for m in msgs)
    x, y, xi, yi, pfx, pfy = _grid(info)
    inside = ~np.isnan(fixed.data)
    for f in ("innerCoords", "outerCoords"):
        a, b = fixed.coordMap[f][:, :, 0], matlab.coordMap[f][:, :, 0]
        np.testing.assert_allclose((b - a)[inside], 1.0, atol=1e-9)
        assert np.all(a[~inside] == 0) and np.all(b[~inside] == 0)
    np.testing.assert_allclose(matlab.coordMap.innerCoords[:, :, 0][inside],
                               _expected_coords(matlab, pfx, pfy)[inside], atol=1e-9)
    np.testing.assert_array_equal(fixed.data, matlab.data)
    params.fixFreeSurferOffset = 0.0                      # params can carry the switch
    assert "offsetCorrection" not in _import(params)[0].coordMap
    assert "offsetCorrection" in _import(params, fix_freesurfer_offset=True)[0].coordMap


def test_outside_a_freesurfer_subject_nothing_is_corrected(tmp_path):
    params, _ = _flat_layout(tmp_path, d=0.5, inside_subject=False)
    params.threshold = 1.0
    assert "offsetCorrection" not in _import(params)[0].coordMap


def test_params_run_without_mlr_or_a_ui(tmp_path, monkeypatch):
    """makeFlat's call -- params holding threshold/flatRes -- can run in a background compute
    stage: no mlr, no mlr.ui, in a worker thread; messages go to the disp/warn given."""
    params, _ = _flat_layout(tmp_path, d=0.5, inside_subject=True)
    params.threshold, params.flatRes = 1.0, 2.0

    class Raising(UserInterface):
        def _record(self, name, *args, **kwargs):
            raise AssertionError(f"import_flat_off used mlr.ui.{name}")

    class Forbidden:
        def __getattr__(self, attr):
            raise AssertionError(f"import_flat_off used mlr.{attr}")

    want, _ = _import(params)
    box, msgs = {}, []

    def work():
        try:
            box["out"] = F.import_flat_off(params, disp=msgs.append, warn=msgs.append)
        except BaseException as e:  # noqa: BLE001
            box["error"] = e

    monkeypatch.setattr(F, "mlr", Forbidden())
    previous = mlr.install_ui(Raising())
    try:
        th = threading.Thread(target=work)
        th.start()
        th.join()
    finally:
        mlr.install_ui(previous)
    assert "error" not in box, f"import_flat_off failed in the worker thread: {box.get('error')!r}"
    np.testing.assert_array_equal(box["out"].data, want.data)
    assert any("removing MATLAB's offset" in m for m in msgs)


def test_flat_viewer_choices(tmp_path):
    params, info = _flat_layout(tmp_path)
    (tmp_path / "other.nii").write_bytes(
        open(os.path.join(info["path"], "s_mprage_pp.nii"), "rb").read())   # one directory up
    c = F.flat_viewer_choices(os.path.join(info["path"], params.flatFileName))
    assert c["innerCoordsFileName"] == ["s_left_WM.off", "s_left_Inf.off"]
    assert c["outerCoordsFileName"] == ["s_left_GM.off", "s_left_Inf.off"]
    assert c["curvFileName"] == ["s_left_Curv.vff"]                      # other_Curv: 7 values
    assert c["anatFileName"] == ["s_mprage_pp.nii", os.path.join("..", "other.nii")]
    assert c["nParent"] == len(info["curv"])
    p = F.flat_viewer_params(os.path.join(info["path"], "s_left_WM_Flat_5_6_7_Rad9"))
    for f in ("path", "flatFileName", "innerCoordsFileName", "outerCoordsFileName",
              "curvFileName", "anatFileName"):
        assert p[f] == params[f], f
    assert F.flat_viewer_choices(os.path.join(info["path"], "s_left_WM.off")) is None
    assert F.flat_base_name("12ab_left_Flat.off") == "x12ab_left_Flat"     # fixBadChars


def test_import_by_file_name_asks_for_the_flat_parameters(tmp_path, headless_ui):
    """A path: mrFlatViewer's defaults, then importFlatOFF's dialog (headless: its defaults --
    thresholded curvature at flatRes 2)."""
    params, info = _flat_layout(tmp_path)
    base = F.import_flat_off(os.path.join(info["path"], params.flatFileName))
    calls = headless_ui.calls_to("params_dialog")
    assert len(calls) == 1 and calls[0].args[0] == "Flat patch parameters"
    _, _, xi, yi, _, _ = _grid(info, flat_res=2.0)
    assert np.asarray(base.data).shape == (len(yi), len(xi))
    assert base.name == "s_left_WM_Flat_5_6_7_Rad9"
    assert F.import_flat_off(str(tmp_path / "missing.off")) is None
    assert F.import_flat_off() is None                    # headless file dialog: cancelled


def test_missing_or_mismatched_files_are_refused(tmp_path):
    params, info = _flat_layout(tmp_path)
    params.threshold = 1.0
    bad = params.copy(deep=False)
    bad.curvFileName = "nothere.vff"
    base, msgs = _import(bad)
    assert base is None and any("Could not find curvFileName" in m for m in msgs)
    bad = params.copy(deep=False)
    bad.innerCoordsFileName = "s_left_small.off"           # 10 vertices
    base, msgs = _import(bad)
    assert base is None and any("indexes vertices up to" in m for m in msgs)
    bad = params.copy(deep=False)
    bad.flatFileName = "nothere.off"
    with pytest.raises(FileNotFoundError):
        F.import_flat_off(bad)


# ----------------------------------------------------------------------------- the menu command
@pytest.fixture
def view(tmp_path, monkeypatch):
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    yield v
    mlr.reset()


def _nbases(v):
    return int(view_get(v, "numBase") or 0)


def test_import_flat_installs_the_base_as_current(view, tmp_path, headless_ui):
    params, info = _flat_layout(tmp_path, d=0.5, inside_subject=True)
    n0 = _nbases(view)
    base = SURF.import_flat(view, os.path.join(info["path"], params.flatFileName))
    assert base is not None and _nbases(view) == n0 + 1
    assert int(view_get(view, "curBase")) == n0 + 1 and int(view_get(view, "baseType")) == 1
    assert view_get(view, "baseName") == "s_left_WM_Flat_5_6_7_Rad9"
    assert np.array_equal(base.coordMap.offsetCorrection, [[1.0, 1.0, 1.0]])
    (call,) = headless_ui.calls_to("ask_params")
    seed = call.args[1]
    assert seed["innerCoordsFileName"] == "s_left_WM.off" and seed["flatRes"] == 2.0
    assert seed["fixFreeSurferOffset"] == 1.0 and seed["threshold"] == 1.0


def test_import_flat_dialog_answers(view, tmp_path):
    params, info = _flat_layout(tmp_path, d=0.5, inside_subject=True)
    flat = os.path.join(info["path"], params.flatFileName)
    mlr.ui.ask_params = lambda title, info_, default=None: {
        **default, "fixFreeSurferOffset": 0.0, "flatRes": 3.0, "flatBaseName": "myflat",
        "threshold": 0.0}
    base = SURF.import_flat(view, flat)
    assert base.name == "myflat" and "offsetCorrection" not in base.coordMap
    _, _, xi, yi, _, _ = _grid(info, flat_res=3.0)
    assert np.asarray(base.data).shape == (len(yi), len(xi))
    assert np.nanmax(base.data) > 1                       # 32*(curvature+1), not thresholded


def test_import_flat_cancelled_or_refused(view, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    n0 = _nbases(view)
    assert SURF.import_flat(view) is None                  # headless file dialog: cancelled
    params, info = _flat_layout(tmp_path)
    flat = os.path.join(info["path"], params.flatFileName)
    mlr.ui.ask_params = lambda title, info_, default=None: None
    assert SURF.import_flat(view, flat) is None
    mlr.ui.ask_params = lambda title, info_, default=None: {
        **default, "outerCoordsFileName": "s_left_small.off"}
    assert SURF.import_flat(view, flat) is None
    assert any("was cut from a surface with" in w for w in warned)
    assert SURF.import_flat(view, os.path.join(info["path"], "s_left_WM.off")) is None
    assert any("is not a flat patch" in w for w in warned)
    assert _nbases(view) == n0


def test_import_flat_find_file(view, tmp_path):
    params, info = _flat_layout(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "mycurv.vff").write_bytes(
        open(os.path.join(info["path"], "s_left_Curv.vff"), "rb").read())
    mlr.ui.ask_params = lambda title, info_, default=None: {**default, "curvFileName": "Find file"}
    mlr.ui.get_file = lambda title, start=None, spec=None, **k: str(other / "mycurv.vff")
    base = SURF.import_flat(view, os.path.join(info["path"], params.flatFileName))
    assert base is not None
    assert str(base.coordMap.curvFileName) == os.path.relpath(str(other / "mycurv.vff"),
                                                                info["path"])


# ------------------------------------------- MATLAB's File > Import flat: mrFlatViewer's header
def _store_origin(info, origin, d=1.0):
    """Rewrite the layout's anatomy with ``origin`` in its header's pixdim(6:8) (cbiReadNifti
    returns it as stored; mlrImageReadNiftiHeader makes it 1)."""
    nv = 32
    pd = np.ones((8, 1))
    pd[1:4, 0] = d
    pd[5:8, 0] = origin
    q = np.diag([d, d, d, 1.0])
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(os.path.join(info["path"], "s_mprage_pp.nii"),
                      np.zeros((nv, nv, nv), np.uint8), h, "uint8")


def test_header_origin_offset():
    """(1 - pixdim(6:8)) / pixdim(2:4); zeros for a header storing 1 or no usable header."""
    h = MatStruct(pixdim=np.array([[1.0], [1], [1], [1], [0], [0], [0], [0]]))
    np.testing.assert_array_equal(F.header_origin_offset(h), [1, 1, 1])
    h.pixdim = np.array([1.0, 0.5, 0.5, 2.0, 1.0, 0.0, 1.0, 3.0])
    np.testing.assert_allclose(F.header_origin_offset(h), [2.0, 0.0, -1.0])
    h.pixdim = np.ones(8)
    np.testing.assert_array_equal(F.header_origin_offset(h), [0, 0, 0])
    for bad in (None, MatStruct(), MatStruct(pixdim=np.ones(4)),
                MatStruct(pixdim=np.array([1.0, 0, 1, 1, 1, 0, 0, 0])), np.zeros((0, 0))):
        np.testing.assert_array_equal(F.header_origin_offset(bad), [0, 0, 0])


@pytest.mark.parametrize("d", [1.0, 0.5])
def test_menu_import_places_the_flat_with_the_stored_origin(tmp_path, d):
    """fix_menu_import=False is MATLAB's File > Import flat: the surfaces in array coordinates of
    the anatomy's header as cbiReadNifti reads it (pixdim(6:8) = 0 here: (1 - 0)/d voxels lower
    than makeFlat's placement on every axis, inside the patch; 0 outside), and that header the
    base's. The default places it as makeFlat does; correct_header_origin moves a menu-made base
    there exactly."""
    params, info = _flat_layout(tmp_path, d=d)
    _store_origin(info, 0.0, d)
    params.threshold, params.flatRes = 1.0, 2.0
    fixed, _ = _import(params)
    menu, msgs = _import(params, fix_menu_import=False)
    assert any("as MATLAB's File > Import flat does" in m for m in msgs)
    np.testing.assert_array_equal(np.ravel(fixed.hdr.pixdim)[5:8], [1, 1, 1])
    np.testing.assert_array_equal(np.ravel(menu.hdr.pixdim)[5:8], [0, 0, 0])
    assert "single_file" in menu.hdr and "magic" in menu.hdr          # cbiReadNiftiHeader's
    np.testing.assert_allclose(F.header_origin_offset(menu.hdr), [1 / d] * 3)
    np.testing.assert_array_equal(F.header_origin_offset(fixed.hdr), [0, 0, 0])
    inside = ~np.isnan(fixed.data)
    for f in ("innerCoords", "outerCoords"):
        a, b = fixed.coordMap[f][:, :, 0], menu.coordMap[f][:, :, 0]
        np.testing.assert_allclose((a - b)[inside], 1 / d, atol=1e-9)
        assert np.all(a[~inside] == 0) and np.all(b[~inside] == 0)
    np.testing.assert_array_equal(fixed.data, menu.data)
    # the default is makeFlat's placement: the layout's known coordinates
    x, y, xi, yi, pfx, pfy = _grid(info)
    np.testing.assert_allclose(fixed.coordMap.innerCoords[:, :, 0][inside],
                               _expected_coords(fixed, pfx, pfy)[inside], atol=1e-9)
    # a menu-made base moved to makeFlat's placement
    moved, offset = F.correct_header_origin(menu)
    np.testing.assert_allclose(offset, [1 / d] * 3)
    np.testing.assert_allclose(np.ravel(moved.coordMap.originCorrection), [1 / d] * 3)
    np.testing.assert_array_equal(np.ravel(moved.hdr.pixdim)[5:8], [1, 1, 1])
    for f in ("innerCoords", "outerCoords", "coords"):
        np.testing.assert_allclose(moved.coordMap[f], fixed.coordMap[f], atol=1e-9)
        assert np.array_equal(moved.coordMap[f] == 0, fixed.coordMap[f] == 0)
    assert moved.coordMap.coords is moved.coordMap.innerCoords
    np.testing.assert_array_equal(np.ravel(menu.hdr.pixdim)[5:8], [0, 0, 0])   # input untouched
    assert "originCorrection" not in menu.coordMap
    with pytest.raises(ValueError, match="already where makeFlat"):
        F.correct_header_origin(moved)
    with pytest.raises(ValueError, match="already where makeFlat"):
        F.correct_header_origin(fixed)
    with pytest.raises(ValueError, match="header is needed"):
        F.correct_header_origin(MatStruct(coordMap=menu.coordMap, type=1.0))
    # an anatomy storing 1 there: the menu's placement is makeFlat's
    _store_origin(info, 1.0, d)
    same, _ = _import(params, fix_menu_import=False)
    np.testing.assert_allclose(same.coordMap.innerCoords, fixed.coordMap.innerCoords, atol=1e-12)


def test_menu_import_header_survives_saving_and_loading(view, tmp_path, monkeypatch):
    """A menu-made flat base keeps its header's pixdim(6:8) through saveAnat and loadAnat
    (mlrImageGetNiftiHeader copies pixdim from the file): the viewer and check-session read the
    convention from it."""
    from mrpytools.edit.filesave import save_base
    from mrpytools.io.anat import load_anat
    from mrpytools.core.view import view_set
    params, info = _flat_layout(tmp_path)
    _store_origin(info, 0.0)
    params.threshold, params.flatRes = 1.0, 2.0
    menu, _ = _import(params, fix_menu_import=False)
    view_set(view, "newBase", menu)
    np.testing.assert_array_equal(np.ravel(view_get(view, "baseHdr").pixdim)[5:8], [0, 0, 0])
    path = save_base(view, confirm=False)
    np.testing.assert_array_equal(np.ravel(nifti.read_header(path).pixdim)[5:8], [0, 0, 0])
    load_anat(view, os.path.basename(path), os.path.dirname(path))
    hdr = view_get(view, "baseHdr")
    np.testing.assert_array_equal(np.ravel(hdr.pixdim)[5:8], [0, 0, 0])
    np.testing.assert_array_equal(F.header_origin_offset(hdr), [1, 1, 1])
    np.testing.assert_allclose(view_get(view, "baseCoordMap").innerCoords, menu.coordMap.innerCoords)


def test_import_flat_menu_says_where_matlab_would_put_it(view, tmp_path, monkeypatch):
    """File > Import flat over an anatomy storing pixdim(6:8) = 0: imported as makeFlat places it,
    with a note; ``fix_menu_import=False`` reproduces MATLAB's menu."""
    said = []
    monkeypatch.setattr(mlr, "disp", said.append)
    params, info = _flat_layout(tmp_path)
    _store_origin(info, 0.0)
    flat = os.path.join(info["path"], params.flatFileName)
    base = SURF.import_flat(view, flat)
    np.testing.assert_array_equal(F.header_origin_offset(base.hdr), [0, 0, 0])
    assert any("MATLAB's File > Import flat would put this flat [1 1 1] voxels lower" in m
               for m in said)
    menu = SURF.import_flat(view, flat, fix_menu_import=False)
    np.testing.assert_array_equal(F.header_origin_offset(menu.hdr), [1, 1, 1])
    inside = ~np.isnan(base.data)
    np.testing.assert_allclose((base.coordMap.innerCoords - menu.coordMap.innerCoords)[:, :, 0][inside],
                               1.0, atol=1e-9)


# ----------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    return p


def _flat_name(session_dir, flat):
    """The name of the example session's flat base '*_<flat>' (FLATS), as its Anatomy/.mat."""
    an = os.path.join(session_dir, "Anatomy")
    return os.path.splitext(_example_data.find_name(an, f"*_{flat}.mat"))[0]


def _stored(session_dir, name):
    an = os.path.join(session_dir, "Anatomy")
    if not os.path.isfile(os.path.join(an, name + ".mat")):
        pytest.skip(f"{name} not in the session")
    return matfile.loadmat(os.path.join(an, name + ".mat"))["base"], an


def _params_of(stored, surfrelax):
    scm = stored.coordMap
    return MatStruct(path=surfrelax, flatFileName=str(scm.flatFileName),
                     innerCoordsFileName=str(scm.innerCoordsFileName),
                     outerCoordsFileName=str(scm.outerCoordsFileName),
                     curvFileName=str(scm.curvFileName), anatFileName=str(scm.anatFileName),
                     threshold=1.0, flatRes=4.0)       # (361 x 361: 1:1/4:91)


@pytest.mark.session
@pytest.mark.parametrize("flat", FLATS)
def test_reimport_reproduces_the_stored_flat_bases(surfrelax, session_dir, flat, tmp_path):
    name = _flat_name(session_dir, flat)
    stored, an = _stored(session_dir, name)
    scm = stored.coordMap
    base, _ = _import(_params_of(stored, surfrelax), blur_toolbox="matlabPyrTools")
    # what saveAnat writes: the NIfTI pair, byte for byte (data, NaN mask and hdr)
    out = str(tmp_path / (name + ".img"))
    nifti.write_nifti(out, np.asarray(base.data), base.hdr, "float32")
    for ext in (".hdr", ".img"):
        with open(str(tmp_path / (name + ext)), "rb") as a, \
                open(os.path.join(an, name + ext), "rb") as b:
            assert a.read() == b.read(), f"{name}{ext} differs from MATLAB's"
    # the fields importFlatOFF sets; the stored struct has view fields on top (isbase, saveAnat)
    for f in ("name", "type"):
        assert base[f] == stored[f], f
    for f in ("range", "clip", "vol2mag", "permutationMatrix"):
        assert np.array_equal(base[f], stored[f]), f
    assert base.vol2tal is None and stored.vol2tal is None
    assert list(base.coordMap.keys()) == list(scm.keys())
    for f in ("flatFileName", "innerCoordsFileName", "outerCoordsFileName", "curvFileName",
              "anatFileName"):
        assert base.coordMap[f] == scm[f], f
    assert np.array_equal(base.coordMap.dims, scm.dims)
    for f in ("innerCoords", "outerCoords", "coords"):
        a, b = np.asarray(base.coordMap[f]), np.asarray(scm[f], dtype=float)
        assert a.shape == b.shape
        assert np.array_equal(a == 0, b == 0), f
        assert np.abs(a - b).max() < 1e-9, f"{f}: {np.abs(a - b).max():.3g} voxels"
    data, _ = nifti.read_nifti(os.path.join(an, name + ".img"))
    sd = np.squeeze(np.asarray(data, dtype=float))
    inside = ~np.isnan(sd)
    default, _ = _import(_params_of(stored, surfrelax))   # matlabPyrTools: as dark as MATLAB's
    assert np.array_equal(np.isnan(default.data), ~inside)
    assert np.abs(default.data[inside] - sd[inside]).max() < 1e-12
    bright, _ = _import(_params_of(stored, surfrelax), blur_toolbox="mrTools")   # 4x the level
    assert np.abs(bright.data[inside] / 4 - sd[inside]).max() < 1e-12


@pytest.mark.session
def test_mrflatviewer_finds_the_files_matlab_used(surfrelax, session_dir):
    for flat in FLATS:
        stored, _ = _stored(session_dir, _flat_name(session_dir, flat))
        p = F.flat_viewer_params(os.path.join(surfrelax, str(stored.coordMap.flatFileName)))
        for f in ("flatFileName", "innerCoordsFileName", "outerCoordsFileName", "curvFileName",
                  "anatFileName"):
            assert p[f] == stored.coordMap[f], f


@pytest.mark.session
def test_import_flat_menu_on_real_data(view, surfrelax):
    flat = _example_data.find_one(surfrelax, f"*_{FLATS[0]}.off")    # the left Rad45 patch
    base = SURF.import_flat(view, flat)
    assert base is not None                                   # named as the patch's file
    assert view_get(view, "baseName") == os.path.splitext(os.path.basename(flat))[0]
    assert np.asarray(base.data).shape == (181, 181)        # flatRes 2
    assert "offsetCorrection" not in base.coordMap         # 1 mm: nothing to correct


@pytest.mark.session
def test_freesurfer_flat_offset_matches_the_surface_import():
    """The 7T subject (0.7 mm): the corrected flat's coordinates are the corrected surface
    import's vertex coordinates interpolated on the flat grid, exactly; MATLAB's are 1/0.7 - 1
    voxels further on every axis inside the patch, and 0 outside in both."""
    subj = _fs_subject()
    sr = os.path.join(subj, "surfRelax") if subj else None
    flats = sorted(f for f in os.listdir(sr) if "_left_WM_Flat_" in f) if sr else []
    if not flats:
        pytest.skip("FreeSurfer subject with flat patches not available (MRPY_TEST_FREESURFER)")
    from mrpytools.io.surface import import_surface_off, load_surf_off, surf_viewer_params
    p = F.flat_viewer_params(os.path.join(sr, flats[0]))
    p.threshold, p.flatRes = 1.0, 2.0
    t = time.time()
    fixed, _ = _import(p)
    assert time.time() - t < 60                           # 41k vertices: ~1 s in the sandbox
    matlab, _ = _import(p, fix_freesurfer_offset=False)
    off = np.ravel(fixed.coordMap.offsetCorrection)
    np.testing.assert_allclose(off, 1 / 0.7 - 1, atol=1e-6)
    inside = ~np.isnan(fixed.data)
    a, b = fixed.coordMap.innerCoords[:, :, 0], matlab.coordMap.innerCoords[:, :, 0]
    assert np.array_equal(a == 0, b == 0) and np.all(a[~inside] == 0)
    np.testing.assert_allclose((b - a)[inside], np.broadcast_to(off, a[inside].shape), atol=1e-9)
    surf = import_surface_off(None, params=surf_viewer_params(os.path.join(
        sr, str(p.innerCoordsFileName))))
    flat = load_surf_off(os.path.join(sr, flats[0]))
    which = np.asarray(flat.patch2parent)[:, 1].astype(int) - 1
    v = np.asarray(flat.vtcs)
    lx, ly = v[:, 1] - v[:, 1].min() + 1, v[:, 0] - v[:, 0].min() + 1
    im = mround(np.array([lx.max(), ly.max()]))
    g = F.GridInterpolator(lx, ly, mcolon(1, 0.5, im[0]).ravel(),
                           mcolon(1, 0.5, im[1]).ravel()[::-1])
    ref = g(np.asarray(surf.coordMap.innerCoords).reshape(-1, 3)[which])
    ref[~np.isfinite(ref)] = 0
    np.testing.assert_array_equal(ref, a)


@pytest.mark.session
def test_matlabs_menu_import_of_the_example_flat_is_a_voxel_low(surfrelax, session_dir):
    """The example subject's anatomy header stores pixdim(6:8) = 0. MATLAB's File > Import flat
    of the example session's patch (fix_menu_import=False) puts every coordinate exactly one voxel
    below the stored base, which makeFlat made (with mlrImageReadNiftiHeader's header), and stores
    the raw header; the default reproduces the stored base, and correct_header_origin moves the
    menu's base onto it."""
    name = _flat_name(session_dir, FLATS[0])
    stored, _ = _stored(session_dir, name)
    hdr = nifti.read_header(os.path.join(surfrelax, str(stored.coordMap.anatFileName)))
    np.testing.assert_array_equal(np.ravel(hdr.pixdim)[5:8], [0, 0, 0])
    p = _params_of(stored, surfrelax)
    menu, _ = _import(p, fix_menu_import=False)
    np.testing.assert_array_equal(np.ravel(menu.hdr.pixdim), np.ravel(hdr.pixdim))
    for f in ("innerCoords", "outerCoords"):
        a, b = np.asarray(stored.coordMap[f], dtype=float), np.asarray(menu.coordMap[f])
        inside = a != 0
        assert np.array_equal(inside, b != 0)
        assert np.abs((a - b)[inside] - 1).max() < 1e-9, f
    moved, offset = F.correct_header_origin(menu)
    np.testing.assert_array_equal(offset, [1, 1, 1])
    assert np.abs(np.asarray(moved.coordMap.innerCoords)
                  - np.asarray(stored.coordMap.innerCoords, dtype=float)).max() < 1e-9
