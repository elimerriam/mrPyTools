"""Tests for Edit > Scan > View in mlrVol (plot/mlrvol.py, mrUtilities/File/mlrImage/mlrVol.m) and
the mlrImage functions it brings (io/mlrimage.py: mlrImageXform frame by frame, mlrImageOrient as
a plan, mlrImageSave, mlrImageHeaderDisp / Edit, mlrnum2str, makeRotMatrix3D).

The numbers are checked against literal transcriptions of the MATLAB code written here
(updateVolAxisInfo, prepareImageForDisplay, clipImage, getMouseCoord, mlrImageXform on whole
arrays, getVol2vol, adjustAlignment's matrices, setTetheredCoord), and by consistency: every pixel
of every view maps back (getMouseCoord) to the voxel whose value it shows; a transformed header
still puts each voxel where it was. The menu command runs on the example sessions read-only (the
time series read one frame at a time). The MATLAB comparison is tests/test_mlrvol_reference.py
(validation/mlrvol_check.m)."""

import math
import os
import shutil

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.core.mlr import mlr, open_session, close_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.core.xforms import shift_origin_xform
from mrpytools.io import mlrimage as mi
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import mlrvol as M
from mrpytools.plugins import registry as R
from mrpytools.render.imgproc import interp3


# ==============================================================================================
# helpers
# ==============================================================================================
def _header(dim, qform=None, sform=None, pixdim=None, **extra):
    h = MatStruct()
    h.dim = np.array([dim], dtype=float)
    h.nDim = float(len(dim))
    if pixdim is not None:
        h.pixdim = np.array([pixdim], dtype=float)
    h.qform = None if qform is None else np.asarray(qform, dtype=float)
    h.sform = None if sform is None else np.asarray(sform, dtype=float)
    for k, v in extra.items():
        h[k] = v
    _, h = mi.is_header(h)
    return h


#: qforms of each kind: axial radiological (LPI-ish, x right->left), RAS, sagittal, coronal,
#: oblique (two axes mixed), and one whose axes run every way
QFORMS = {
    "axial": np.array([[-2., 0, 0, 10], [0, 2, 0, -20], [0, 0, 3, -30], [0, 0, 0, 1]]),
    "ras": np.array([[2., 0, 0, 10], [0, 2, 0, -20], [0, 0, 3, -30], [0, 0, 0, 1]]),
    "sagittal": np.array([[0, 0, -3., 10], [2., 0, 0, -20], [0, -2, 0, -30], [0, 0, 0, 1]]),
    "coronal": np.array([[-2., 0, 0, 10], [0, 0, 3, -20], [0, 2, 0, -30], [0, 0, 0, 1]]),
    "oblique": np.array([[-1.7, 0.9, 0, 10], [1.0, 1.7, 0.2, -20], [0, -0.3, 3.0, -30],
                         [0, 0, 0, 1]]),
    "reversed": np.array([[0, 2., 0, 10], [0, 0, -3, -20], [-2., 0, 0, -30], [0, 0, 0, 1]]),
}


def _volume(shape=(10, 12, 6, 4), seed=1, ints=True):
    rng = np.random.default_rng(seed)
    d = rng.normal(500, 60, shape)
    return np.round(d) if ints else d


@pytest.fixture(autouse=True)
def _fresh_warnings():
    M._ONE_TIME_WARNINGS.clear()
    yield
    for d in M.open_displays():
        d.close()


def _open(data, h, **kw):
    kw.setdefault("verbose", 0)
    d = M.mlr_vol(data, h, **kw)
    assert d is not None
    return d


# ==============================================================================================
# literal transcriptions of the MATLAB code
# ==============================================================================================
def _t_axis_info(qform, image_orientation=0):
    """updateVolAxisInfo (mlrVol.m:2052-2114)."""
    if qform is not None and not image_orientation:
        lab = mi.get_axis_labels(qform)
        dir_labels = lab.dirLabels
        mapping = [int(x) for x in np.ravel(lab.mapping)]
        direction = [int(x) for x in np.ravel(lab.dir)]
        view_dim = [int(x) for x in np.ravel(lab.reverseMapping)]
    else:
        dir_labels, mapping, direction, view_dim = None, [1, 2, 3], [1, 1, 1], [1, 2, 3]
    desired = {1: [2, 3], 2: [1, 3], 3: [1, 2]}
    x_dim, y_dim, transpose = {}, {}, {}
    for iv in (1, 2, 3):
        other = sorted(set([1, 2, 3]) - {view_dim[iv - 1]})
        x_dim[iv], y_dim[iv] = other[0], other[1]
        transpose[iv] = 1 if mapping[other[0] - 1] == desired[iv][0] else 0
    labels = {}
    for a in (1, 2, 3):
        name = "XYZ"[a - 1]
        if dir_labels is None:
            labels[a] = name
        elif direction[a - 1] == -1:
            labels[a] = f"{dir_labels[a - 1][1]} <- {name} -> {dir_labels[a - 1][0]}"
        else:
            labels[a] = f"{dir_labels[a - 1][0]} <- {name} -> {dir_labels[a - 1][1]}"
    return dict(mapping=mapping, dir=direction, view_dim=view_dim, x_dim=x_dim, y_dim=y_dim,
                transpose=transpose, labels=labels)


def _t_hist(y, n):
    """hist(y, n) by comparisons (tests/test_epi.py's): bin k holds (xx(k), xx(k+1)], the first
    bin also the minimum; linspace's edges, ``lo + ((0:n)*(hi - lo))/n`` (MATLAB R2025b's hist:
    mlab.hist_edges)."""
    y = np.ravel(y)
    y = y[~np.isnan(y)]
    lo, hi = y.min(), y.max()
    if lo == hi:
        lo, hi = lo - math.floor(n / 2) - 0.5, hi + math.ceil(n / 2) - 0.5
    w = (hi - lo) / n
    xx = np.array([lo + (k * (hi - lo)) / n for k in range(n + 1)])
    xx[0], xx[-1] = lo, hi
    cnt = np.zeros(n, dtype=int)
    k = np.searchsorted(xx[1:-1], y, side="left")      # values on an edge in the bin below
    for b in k:
        cnt[b] += 1
    return cnt, xx[:-1] + w / 2


def _t_clip(img, pct):
    """clipImage (mlrVol.m:694-714)."""
    img = np.array(img, dtype=float)
    thresh = img.size * (pct / 100)
    cnt, val = _t_hist(img, 1000)
    num = np.cumsum(cnt)
    idx = np.flatnonzero(num < thresh)
    clip_min = val[idx[-1]] if idx.size else np.nanmin(img)
    num = np.cumsum(cnt[::-1])
    rv = val[::-1]
    idx = np.flatnonzero(num < thresh)
    clip_max = rv[idx[-1]] if idx.size else np.nanmax(img)
    if clip_max > clip_min:
        img[img < clip_min] = clip_min
        img[img > clip_max] = clip_max
    return img


def _t_prepare(s, pct, info, iv):
    """prepareImageForDisplay (mlrVol.m:650-689); iv 1-based."""
    s = np.array(s, dtype=float)
    if pct:
        s = _t_clip(s, pct)
    mn, mx = np.nanmin(s), np.nanmax(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.ceil(256 * (s - mn) / (mx - mn))
    if mn == mx and mn != 0:
        k[:] = 256
    xd, yd = info["x_dim"][iv], info["y_dim"][iv]
    if info["transpose"][iv]:
        k = k.T
        xl, yl = info["labels"][xd], info["labels"][yd]
        if info["dir"][xd - 1] == -1:
            k = np.fliplr(k)
        if info["dir"][yd - 1] == 1:
            k = np.flipud(k)
    else:
        xl, yl = info["labels"][yd], info["labels"][xd]
        if info["dir"][xd - 1] == 1:
            k = np.flipud(k)
        if info["dir"][yd - 1] == -1:
            k = np.fliplr(k)
    return k, xl, yl


def _t_slice(data, coord, view_dim, iv):
    """squeeze(vol.data(viewIndexes{iv,:}, coord(4), coord(5))) with MATLAB's size rules."""
    d = data.reshape(data.shape + (1,) * (5 - data.ndim)) if data.ndim < 5 else data
    f = d[:, :, :, int(coord[3]) - 1, int(coord[4]) - 1]
    vd = view_dim[iv - 1]
    idx = [slice(None)] * 3
    idx[vd - 1] = slice(int(coord[vd - 1]) - 1, int(coord[vd - 1]))
    return M.matlab_squeeze(f[tuple(idx)])


def _t_xform(d, h, swapXY=0, swapXZ=0, swapYZ=0, flipX=0, flipY=0, flipZ=0, shiftX=0,  # noqa: N803
             shiftY=0, shiftZ=0, rotateXY=0, rotateXZ=0, rotateYZ=0, xMin=1, xMax=np.inf,
             yMin=1, yMax=np.inf, zMin=1, zMax=np.inf, applyToHeader=1, interp="nearest"):
    """mlrImageXform (mlrImageXform.m:55-184) on a whole 3-D array, as MATLAB runs it."""
    d = np.array(d, dtype=float)
    qform = None if h.qform is None else np.asarray(h.qform, dtype=float)
    sform = None if h.sform is None else np.asarray(h.sform, dtype=float)
    dim = [float(x) for x in np.ravel(h.dim)]
    pix = [float(x) for x in np.ravel(h.pixdim)]
    total = np.eye(4)

    def apply(x):
        nonlocal total, qform, sform, dim
        if not applyToHeader:
            return
        total = total @ x
        if qform is not None:
            qform = qform @ x
        if sform is not None:
            sform = sform @ x
        s = list(d.shape)
        while len(s) > 2 and s[-1] == 1:
            s.pop()
        dim[:len(s)] = [float(v) for v in s]
    if swapXY:
        d = np.transpose(d, (1, 0, 2))
        apply(np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]))
    if swapXZ:
        d = np.transpose(d, (2, 1, 0))
        apply(np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.]]))
    if swapYZ:
        d = np.transpose(d, (0, 2, 1))
        apply(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]))
    if flipX:
        d = d[::-1]
        apply(np.array([[-1, 0, 0, dim[0] - 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]))
    if flipY:
        d = d[:, ::-1]
        apply(np.array([[1, 0, 0, 0], [0, -1, 0, dim[1] - 1], [0, 0, 1, 0], [0, 0, 0, 1.]]))
    if flipZ:
        d = d[:, :, ::-1]
        apply(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, dim[2] - 1], [0, 0, 0, 1.]]))
    if shiftX or shiftY or shiftZ:
        x = np.arange(1, dim[0] + 1) + shiftX
        y = np.arange(1, dim[1] + 1) + shiftY
        z = np.arange(1, dim[2] + 1) + shiftZ
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        d = interp3(d, Y, X, Z, interp, np.nan)             # interpn(d, X, Y, Z)
        apply(np.array([[1, 0, 0, shiftX], [0, 1, 0, shiftY], [0, 0, 1, shiftZ], [0, 0, 0, 1.]]))
    if rotateXY or rotateXZ or rotateYZ:
        x = np.arange(1, dim[0] + 1) - dim[0] / 2
        y = np.arange(1, dim[1] + 1) - dim[1] / 2
        z = np.arange(1, dim[2] + 1) - dim[2] / 2
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        coords = np.vstack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F"),
                            np.ones(X.size)])
        rot = mi.make_rot_matrix_3d(np.pi * rotateXZ / 180, np.pi * rotateYZ / 180,
                                    np.pi * rotateXY / 180, [0, 0, 0])
        coords = rot @ coords
        c1 = coords[0] + dim[0] / 2
        c2 = coords[1] + dim[1] / 2
        c3 = coords[2] + dim[2] / 2
        d = interp3(d, c2, c1, c3, interp, np.nan).reshape(
            (int(dim[0]), int(dim[1]), int(dim[2])), order="F")
        s = np.array([[1, 0, 0, dim[0] / 2], [0, 1, 0, dim[1] / 2], [0, 0, 1, dim[2] / 2],
                      [0, 0, 0, 1.]])
        apply(s @ rot @ np.linalg.inv(s))
    if not (xMin == 1 and xMax == np.inf and yMin == 1 and yMax == np.inf and zMin == 1
            and zMax == np.inf):
        dims = d.shape
        lo = [int(mlab.mround(max(1, v))) for v in (xMin, yMin, zMin)]
        hi = [int(mlab.mround(min(v, dims[i]))) for i, v in enumerate((xMax, yMax, zMax))]
        d = d[lo[0] - 1:hi[0], lo[1] - 1:hi[1], lo[2] - 1:hi[2]]
        t = qform @ np.array(lo + [1.0]) - qform @ np.ones(4)
        tt = np.zeros((4, 4))
        tt[:3, 3] = t[:3]
        if applyToHeader:
            qform = tt + qform
        total = total + tt
        dim = [float(v) for v in d.shape]
    dim = [float(v) for v in d.shape] if d.ndim >= 3 else dim
    if applyToHeader:
        pix[:3] = list(np.abs(total[:3, :3] @ np.array(pix[:3])))
    return d, qform, sform, dim, pix, total


# ==============================================================================================
# mlrnum2str, makeRotMatrix3D
# ==============================================================================================
def test_mlrnum2str():
    # the help's example (mlrnum2str.m)
    assert mi.mlrnum2str(np.array([[12.1, -0.001, 10.1], [-1.3, -12.4, 30.01]]), sigfigs=-1,
                         compact=False) == " 12.100  -0.001  10.100\n -1.300 -12.400  30.010"
    assert mi.mlrnum2str([168, 204, 54, 160], sigfigs=0) == "168 204 54 160"
    assert mi.mlrnum2str([0.94117647, 0.98999995, 1.5]) == "0.94 0.99 1.5"
    assert mi.mlrnum2str([1, 2, 3]) == "1.0 2.0 3.0"       # getSigFigs starts at one decimal
    assert mi.mlrnum2str(2.5) == "2.5"
    assert mi.mlrnum2str(np.array([[1, np.nan], [-np.inf, 2.5]]), sigfigs=-1, compact=False) == \
        "    1.0    NaN \n  -Inf      2.5"
    assert mi.mlrnum2str([]) == "" and mi.mlrnum2str(None) == ""
    assert mi.mlrnum2str([1.25, 3], tabs=True) == "1.25\t3.0"
    assert mi.mlrnum2str(0.125) == "0.13"          # rounded half away first (C's %.2f: 0.12)
    assert mi.mlrnum2str([-3.4e-08], sigfigs=-1) == "-0.000000"       # (MATLAB's sprintf: -0)


def test_make_rot_matrix_3d():
    a, b, g = 0.3, -0.7, 1.1
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    r = (np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]]) @ np.array([[1, 0, 0], [0, cb, -sb],
                                                                         [0, sb, cb]])
         @ np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]]))
    assert np.array_equal(mi.make_rot_matrix_3d(a, b, g), r)
    m = mi.make_rot_matrix_3d(a, b, g, [1, 2, 3])
    assert m.shape == (4, 4) and np.array_equal(m[:3, :3], r) and list(m[:3, 3]) == [1, 2, 3]
    assert np.allclose(mi.make_rot_matrix_3d(30, 0, 0, deg=True),
                       mi.make_rot_matrix_3d(np.pi / 6, 0, 0))


# ==============================================================================================
# mlrImageXform, mlrImageOrient
# ==============================================================================================
@pytest.mark.parametrize("cmd", [dict(swapXY=1), dict(swapXZ=1), dict(swapYZ=1), dict(flipX=1),
                                 dict(flipY=1), dict(flipZ=1), dict(shiftX=2), dict(shiftY=-1.5),
                                 dict(shiftZ=1, shiftX=-1), dict(rotateXY=30),
                                 dict(rotateXZ=-20, rotateYZ=10), dict(xMin=3, zMax=4),
                                 dict(yMin=2.6, yMax=9.4), dict(swapXY=1, flipZ=1, xMin=2),
                                 dict(swapXY=1, applyToHeader=0)])
@pytest.mark.parametrize("interp", ["nearest", "linear"])
def test_image_xform_matches_matlab(cmd, interp):
    """image_xform with matlab=True is mlrImageXform: data, qform, sform, dim, pixdim, xform."""
    d = _volume((9, 8, 6), seed=3, ints=False)
    q = QFORMS["oblique"]
    h = _header([9, 8, 6], q, q @ np.diag([1, 1, 1.1, 1]), pixdim=[2.0, 2.1, 3.0])
    out, h2, xform = mi.image_xform(d, h, matlab=True, interpMethod=interp, verbose=0, **cmd)
    td, tq, ts, tdim, tpix, ttotal = _t_xform(d, h, interp=interp, **cmd)
    assert out.shape == td.shape
    assert np.array_equal(np.isnan(out), np.isnan(td))
    np.testing.assert_allclose(out[~np.isnan(out)], td[~np.isnan(td)], rtol=0, atol=1e-10)
    np.testing.assert_allclose(h2.qform, tq, atol=1e-12)
    np.testing.assert_allclose(h2.sform, ts, atol=1e-12)
    assert [float(x) for x in np.ravel(h2.dim)] == tdim
    np.testing.assert_allclose(np.ravel(h2.pixdim), tpix, atol=1e-12)
    np.testing.assert_allclose(xform, ttotal, atol=1e-12)


def _world(h_q, ijk):
    """The magnet coordinates the 4 x 4 ``h_q`` gives the 1-based voxel ``ijk``."""
    return (np.asarray(h_q, dtype=float) @ np.array([ijk[0] - 1, ijk[1] - 1, ijk[2] - 1, 1.0]))[:3]


def test_rotation_header_turns_about_the_datas_centre():
    """The rotation's header fix: after rotateXY=90 ('nearest': whole voxels), each new voxel's
    value is an old voxel's and the new qform/sform put it where the old ones put that voxel;
    MATLAB's header is (I-R)*[1 1 1]' voxels off."""
    d = np.arange(8 * 8 * 3, dtype=float).reshape((8, 8, 3), order="F")
    q = QFORMS["axial"]
    h = _header([8, 8, 3], q, q, pixdim=[2, 2, 3])
    for matlab in (False, True):
        out, h2, _ = mi.image_xform(d, h, rotateXY=90, interpMethod="nearest", verbose=0,
                                    matlab=matlab)
        bad = 0
        for ijk in [(3, 4, 2), (5, 2, 1), (4, 4, 3)]:
            v = out[ijk[0] - 1, ijk[1] - 1, ijk[2] - 1]
            if np.isnan(v):
                continue
            old = np.argwhere(d == v)[0] + 1
            same = np.allclose(_world(h2.qform, ijk), _world(h.qform, old)) and \
                np.allclose(_world(h2.sform, ijk), _world(h.sform, old))
            bad += not same
        assert (bad == 0) != matlab


def test_crop_moves_the_sform_too():
    """adjustDims' fix: the sform moves with the qform (MATLAB moves only the qform); a crop
    without a qform leaves it empty (MATLAB errors)."""
    d = _volume((9, 8, 6))
    q, s = QFORMS["axial"], QFORMS["oblique"]
    h = _header([9, 8, 6], q, s, pixdim=[2, 2, 3])
    out, h2, _ = mi.image_xform(d, h, xMin=3, yMin=2, verbose=0)
    for ijk in [(1, 1, 1), (4, 5, 6)]:
        old = (ijk[0] + 2, ijk[1] + 1, ijk[2])
        assert out[ijk[0] - 1, ijk[1] - 1, ijk[2] - 1] == d[old[0] - 1, old[1] - 1, old[2] - 1]
        assert np.allclose(_world(h2.qform, ijk), _world(h.qform, old))
        assert np.allclose(_world(h2.sform, ijk), _world(h.sform, old))
    _, h3, _ = mi.image_xform(d, h, xMin=3, yMin=2, verbose=0, matlab=True)
    assert np.array_equal(h3.sform, h.sform)                      # MATLAB's
    h0 = _header([9, 8, 6], None, None, pixdim=[2, 2, 3])
    out, h4, _ = mi.image_xform(d, h0, xMin=3, verbose=0)
    assert out.shape == (7, 8, 6) and h4.qform is None
    from mrpytools.core.viewget_analysis import MatlabError
    with pytest.raises(MatlabError):
        mi.image_xform(d, h0, xMin=3, verbose=0, matlab=True)


def test_image_xform_4d_frame_by_frame():
    """A 4-D image: swaps, flips and crops as MATLAB's (on the whole array); a shift or rotation
    frame by frame (MATLAB's interpn errors on four dimensions: matlab=True raises)."""
    d = _volume((7, 6, 5, 3), seed=5)
    h = _header([7, 6, 5, 3], QFORMS["axial"], None, pixdim=[2, 2, 3, 1.5])
    out, h2, _ = mi.image_xform(d, h, swapXZ=1, flipY=1, zMin=2, verbose=0)
    ref = np.transpose(d, (2, 1, 0, 3))[:, ::-1][:, :, 1:]
    assert np.array_equal(out, ref) and list(np.ravel(h2.dim)) == [5, 6, 6, 3]
    out, h3, _ = mi.image_xform(d, h, shiftX=1, rotateXY=15, interpMethod="linear", verbose=0)
    h3d = _header([7, 6, 5], QFORMS["axial"], None, pixdim=[2, 2, 3])
    for t in range(3):
        f, _, _ = mi.image_xform(d[..., t], h3d, shiftX=1, rotateXY=15, interpMethod="linear",
                                 verbose=0)
        assert np.array_equal(np.nan_to_num(out[..., t], nan=-1), np.nan_to_num(f, nan=-1))
    from mrpytools.core.viewget_analysis import MatlabError
    with pytest.raises(MatlabError):
        mi.image_xform(d, h, shiftX=1, verbose=0, matlab=True)
    with pytest.raises(MatlabError):
        mi.image_xform(d[:, :, :1, 0], _header([7, 6, 1], QFORMS["axial"]), rotateXY=5,
                       verbose=0, matlab=True)


def test_xform_plan_messages_and_bad_crop():
    h = _header([9, 8, 6], QFORMS["axial"], pixdim=[2, 2, 3])
    p = mi.xform_plan(h, [9, 8, 6], swapXY=1, shiftX=2, interpMethod="linear")
    assert p.messages == ["(mlrImageXform) Swapping XY",
                          "(mlrImageXform) Using linear to shift by: [2.0 0.0 0.0]"]
    p = mi.xform_plan(h, [9, 8, 6], xMin=7, xMax=3, verbose=0)
    assert p.ops == [] and p.messages == [
        "(mlrImageXform:adjustDims) Could not adjust dims to [7:3,1:8,1:6]"]


@pytest.mark.parametrize("kind", sorted(QFORMS))
@pytest.mark.parametrize("orient", ["LPI", "RAS", "ASL"])
def test_orient_plan_is_image_orient(kind, orient):
    """orient_plan frame by frame gives what image_orient (mlrImageOrient on data in memory)
    gives: the data, qform, sform, pixdim and dims."""
    d = _volume((7, 6, 5, 2), seed=7)
    q = QFORMS[kind]
    h = _header([7, 6, 5, 2], q, q, pixdim=[2, 2.5, 3, 1.5])
    ref, hr, xr = mi.image_orient(orient, d, h)
    ops, h2, x2 = mi.orient_plan(orient, h, [7, 6, 5, 2])
    out = np.stack([mi.apply_frame_ops(d[..., t], ops) for t in range(2)], axis=3)
    assert np.array_equal(out, ref)
    for f in ("qform", "sform", "pixdim", "dim"):
        np.testing.assert_allclose(np.asarray(h2[f], float), np.asarray(hr[f], float), atol=1e-12)
    np.testing.assert_array_equal(x2, xr)
    assert mi.orient_plan("LPX", h, [7, 6, 5, 2])[0] == []


# ==============================================================================================
# mlrImageHeaderDisp / Edit, mlrImageSave
# ==============================================================================================
def test_header_disp_text():
    h = _header([10, 12, 6, 4], QFORMS["axial"], QFORMS["oblique"], pixdim=[2, 2, 3, 1.5],
                vol2mag=np.eye(4))
    h.filename, h.ext, h.type = "/x/y/img.nii", "nii", "nifti"
    text = mi.header_disp_text(h)
    lines = text.split("\n")
    assert lines[0] == "=" * 23 + " /x/y/img.nii " + "=" * 23
    assert "type: nifti (nii)" in lines and "dim: [10 12 6 4]" in lines
    assert "pixdim: [2.0 2.0 3.0 1.5]" in lines
    i = lines.index("qform:")
    assert lines[i + 1] == " -2.0   0.0   0.0  10.0"         # getSigFigs: at least 1 decimal
    assert "vol2mag:" in lines and "Volume orientation is: RPI" in lines   # 'from' sides
    empty = mi.header_disp_text(_header([2, 2, 2])).split("\n")
    assert empty[0] == "=" * 60 and empty[1] == "type: unknown"        # no file name: a line
    h.filename = "/" + "x" * 69
    long = mi.header_disp_text(h).split("\n")
    assert long[:3] == ["=" * 60, h.filename, "=" * 60]                # too long: three lines
    assert "Axis X goes from right to left" in lines and lines[-1] == "=" * 60
    assert mi.disp_header("abc", 10) == "== abc ===" and mi.disp_header() == "=" * 60


def test_header_edit_and_set_xform(monkeypatch, headless_ui):
    h = _header([10, 12, 6], QFORMS["axial"], None, pixdim=[2, 2, 3])
    seen = {}

    def dialog(title, info, defaults=None, **kw):
        seen["title"] = title
        vals = {r[0]: r[1] for r in info}
        assert np.all(np.isnan(vals["sform"]))                    # empty: NaN in the dialog
        vals["pixdim"] = np.array([[2.5, 2.5, 3.0]])
        vals["sform"] = np.eye(4) * 2
        vals["qform"] = np.full((4, 4), np.nan)                    # 'clear'
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    h2 = mi.header_edit(h)
    assert seen["title"] == "Edit mlrImage header"
    assert h2.qform is None and np.array_equal(h2.sform, np.eye(4) * 2)
    assert list(np.ravel(h2.pixdim)) == [2.5, 2.5, 3.0]
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert mi.header_edit(h) is not None                           # cancelled: unchanged
    vals = mi.set_xform("qform", {"qformSet": "Identity", "pixdim": np.array([[2.0, 2, 3]])})
    assert np.array_equal(vals["qform"], np.diag([2.0, 2, 3, 1])) and vals["qformSet"] == "Set qform"
    assert headless_ui.calls_to("params_set")
    vals = mi.set_xform("sform", {"sformSet": "clear"})
    assert np.all(np.isnan(vals["sform"]))
    assert mi.set_xform("sform", {"sformSet": "Set sform"}) is None


def test_image_save_whole_and_frame_by_frame(tmp_path):
    d = _volume((7, 6, 5, 3), ints=False).astype(np.float32).astype(float)
    h = _header([7, 6, 5, 3], QFORMS["axial"], QFORMS["oblique"], pixdim=[2, 2, 3, 1.5])
    base = MatStruct()
    base.name = "x"
    h.base = base
    h.vol2mag = np.eye(4)
    a = mi.image_save(str(tmp_path / "whole.nii"), d, h)
    b = mi.image_save(str(tmp_path / "frames.hdr"), None, h, shape=[7, 6, 5, 3],
                      frames=lambda k: d[..., k - 1])
    for f in (a, b):
        data, hdr = nifti.read_nifti(f)
        assert np.array_equal(data, d)
        np.testing.assert_allclose(hdr.qform44, QFORMS["axial"], atol=1e-5)
        np.testing.assert_allclose(hdr.sform44, QFORMS["oblique"], atol=1e-5)
        assert os.path.isfile(mi.setext(f, "mat"))                # the base, as mlrImageHeaderSave
    c = mi.image_save(str(tmp_path / "comp.nii.gz"), d[..., 0], h)
    assert c.endswith(".nii.gz") and not os.path.exists(str(tmp_path / "comp.nii"))
    with pytest.raises(NotImplementedError):
        mi.image_save(str(tmp_path / "x.sdt"), d, h)


# ==============================================================================================
# the display: axes, views, readout
# ==============================================================================================
@pytest.mark.parametrize("kind", sorted(QFORMS) + ["none", "imageOrientation"])
def test_views_match_matlab(kind):
    """Each view: updateVolAxisInfo's transposes and flips, prepareImageForDisplay's image, the
    labels and the title, for every kind of qform; then every pixel of every view maps back
    (getMouseCoord) to the voxel whose value it shows (distinct values, no clip)."""
    shape = (9, 8, 6, 3)
    d = np.arange(int(np.prod(shape)), dtype=float).reshape(shape, order="F") * 3 + 7
    q = None if kind == "none" else QFORMS.get(kind, QFORMS["oblique"])
    io = 1 if kind == "imageOrientation" else 0
    h = _header(list(shape), q, None, pixdim=[2, 2, 3, 1])
    disp = _open(d, h, imageOrientation=io)
    vol = disp.vol
    info = _t_axis_info(q, io)
    assert vol.view_dim == info["view_dim"] and vol.axis_dir == info["dir"]
    assert vol.x_dim == [info["x_dim"][i] for i in (1, 2, 3)]
    assert vol.y_dim == [info["y_dim"][i] for i in (1, 2, 3)]
    assert vol.transpose == [info["transpose"][i] for i in (1, 2, 3)]
    assert vol.coord == [5.0, 4.0, 3.0, 2.0, 1.0]                 # round(dim/2)
    for clip in (M.CLIP_PERCENT, 0.0):
        disp.set_clip_percent({"clipPercent": clip})
        for iv in (1, 2, 3):
            p = disp.handle.spec.panels[iv - 1]
            k, xl, yl = _t_prepare(_t_slice(d, vol.coord, info["view_dim"], iv), clip, info, iv)
            assert np.array_equal(p.image.data, k) and p.image.direct and p.image.cmap == "gray"
            assert (p.xlabel, p.ylabel) == (xl, yl)
            assert p.title == ": %s (%ix%i)" % (M.VIEW_LABELS[iv - 1], k.shape[1], k.shape[0])
    # every displayed pixel maps back to its voxel
    for iv in (1, 2, 3):
        s = _t_slice(d, vol.coord, info["view_dim"], iv)
        k, _, _ = _t_prepare(s, 0, info, iv)
        # the displayed pixel's value: the slice's pixel moved by the same transpose and flips
        vals = _t_prepare_values(s, info, iv)
        for r in range(k.shape[0]):
            for c in range(k.shape[1]):
                coord = disp.get_mouse_coord(iv, c + 1, r + 1)
                v = d[int(coord[0]) - 1, int(coord[1]) - 1, int(coord[2]) - 1,
                      int(coord[3]) - 1]
                assert v == vals[r, c]
        assert disp.get_mouse_coord(iv, 0.4, 1) is None
        assert disp.get_mouse_coord(iv, 1, k.shape[0] + 0.6) is None


def _t_prepare_values(s, info, iv):
    """The slice's values moved as prepareImageForDisplay moves its pixels (no scaling)."""
    s = np.array(s, dtype=float)
    xd, yd = info["x_dim"][iv], info["y_dim"][iv]
    if info["transpose"][iv]:
        s = s.T
        if info["dir"][xd - 1] == -1:
            s = np.fliplr(s)
        if info["dir"][yd - 1] == 1:
            s = np.flipud(s)
    else:
        if info["dir"][xd - 1] == 1:
            s = np.flipud(s)
        if info["dir"][yd - 1] == -1:
            s = np.fliplr(s)
    return s


def test_index_image_and_clip():
    rng = np.random.default_rng(4)
    img = np.round(rng.normal(100, 15, (12, 10)))
    img[0, 0], img[3, 4] = 9999.0, -500.0                         # outliers the clip removes
    img[5, 5] = np.nan
    for pct in (0.2, 2.0, 10.0):
        assert np.array_equal(M.clip_image(img, pct), _t_clip(img, pct), equal_nan=True)
    k = M.index_image(img, 2.0)
    assert np.isnan(k[5, 5]) and np.nanmin(k) == 0 and np.nanmax(k) == 256
    assert np.all(M.index_image(np.full((3, 4), 7.0), 0.2) == 256)       # constant, not 0
    assert np.all(np.isnan(M.index_image(np.zeros((3, 4)), 0.2)))       # constant 0: NaN
    # what subimage shows: row floor(k) of gray(256), clamped; NaN as the first row
    from mrpytools.plot.figure import Image, image_rgb8
    rgb = image_rgb8(Image(np.array([[0.0, 1, 128, 256, np.nan]]), cmap="gray", direct=True))
    assert list(rgb[0, :, 0]) == [0, 0, 127, 255, 0]


def test_single_slice_views_follow_matlabs_squeeze():
    """A one-slice image: the sagittal slice data(x,:,:) is 1 x ny in MATLAB (its trailing
    singleton dropped before squeeze), shown so; the coronal one nx x 1."""
    d = _volume((6, 5, 1), seed=2)
    h = _header([6, 5, 1], None, None, pixdim=[2, 2, 3])
    disp = _open(d, h)
    p = disp.handle.spec.panels
    info = _t_axis_info(None)
    for iv in (1, 2, 3):
        s = _t_slice(d, disp.vol.coord, info["view_dim"], iv)
        k, _, _ = _t_prepare(s, M.CLIP_PERCENT, info, iv)
        assert np.array_equal(p[iv - 1].image.data, k, equal_nan=True)
    assert _t_slice(d, disp.vol.coord, [1, 2, 3], 1).shape == (1, 5)    # a row, as MATLAB's
    assert _t_slice(d, disp.vol.coord, [1, 2, 3], 2).shape == (6, 1)


def test_readout_click_type_and_out_of_range(headless_ui):
    d = _volume((10, 12, 6, 4))
    h = _header([10, 12, 6, 4], QFORMS["coronal"], None, pixdim=[2, 2, 3, 1])
    disp = _open(d, h)
    vol = disp.vol
    # the mouse over the axial view (view 3) shows the voxel under it, not moving the cursor
    coord = disp.get_mouse_coord(3, 4, 2)
    shown, text = disp.move(2, 4, 2)
    assert shown == coord and vol.coord == [5.0, 6.0, 3.0, 2.0, 1.0]
    assert text == M._number_text(d[int(coord[0]) - 1, int(coord[1]) - 1, int(coord[2]) - 1, 1])
    assert disp._coord_shown["Value"] == text
    shown, _ = disp.move(2, 0, 0)                                 # off the image: the cursor's
    assert shown == vol.coord
    disp.click(2, 4, 2)
    assert vol.coord == coord
    disp.click(3, 4, 2)                                           # (a second row: none here)
    assert vol.coord == coord
    disp.set_coordinate(4, 3.4)                                   # the frame, rounded
    assert vol.coord[3] == 3.0 and disp._coord_shown["Volume"] == 3.0
    disp.set_coordinate(1, 11)                                    # out of range: restored
    assert vol.coord[0] == coord[0] and disp._coord_shown["X"] == coord[0]
    m = _open(d, h, matlab=True)
    m.set_coordinate(2, 99)                                       # MATLAB: X gets coord(nDim)
    assert m._coord_shown["X"] == m.vol.coord[3]


def test_extra_coordinates_and_canonical_magnet():
    """loadVolume's spaces: Talairach (vol2tal*inv(vol2mag)*sform), Canonical magnet (the
    sform's -- MATLAB: vol2mag's), Qform; the extra fields show the coordinate in the first and
    set it (the nearest voxel)."""
    q, s = QFORMS["axial"], QFORMS["oblique"]
    v2m = np.array([[1, 0, 0, -88.], [0, 1, 0, -100], [0, 0, 1, -150], [0, 0, 0, 1]])
    v2t = np.array([[1.1, 0, 0, 1.], [0, 0.9, 0, 2], [0, 0, 1.05, 3], [0, 0, 0, 1]])
    h = _header([10, 12, 6], q, s, pixdim=[2, 2, 3], vol2mag=v2m, vol2tal=v2t)
    d = _volume((10, 12, 6))
    S = shift_origin_xform()
    disp = _open(d, h)
    alt = disp.vol.alt
    assert alt.names == ["Talairach", "Canonical magnet", "Qform"]
    assert alt.short_names == ["Tal", "Mag", "Mag"]
    np.testing.assert_allclose(alt.xforms[0], v2t @ np.linalg.inv(v2m) @ s @ S)
    np.testing.assert_allclose(alt.xforms[1], s @ S)
    np.testing.assert_allclose(alt.xforms[2], q @ S)
    assert _open(d, h, matlab=True).vol.alt.xforms[1].tolist() == (v2m @ S).tolist()
    c = disp.vol.coord
    want = alt.xforms[0] @ np.array(c[:3] + [1.0])
    assert [disp._coord_shown[f"Tal {a}"] for a in "XYZ"] == \
        [float("%0.1f" % x) for x in want[:3]]
    # type a talairach coordinate: the nearest voxel
    target = (alt.xforms[0] @ np.array([3.0, 9.0, 2.0, 1.0]))[:3]
    disp.set_extra_coordinate(1, float("%0.1f" % target[0]))
    disp.set_extra_coordinate(2, float("%0.1f" % target[1]))
    disp.set_extra_coordinate(3, float("%0.1f" % target[2]))
    assert disp.vol.coord[:3] == [3.0, 9.0, 2.0]
    # change the space shown: the coordinate dialog's rows are named after it
    disp.change_alt_coord({"altCoord": "Qform"})
    assert "Mag X" in disp._coord_shown and alt.current == 3


def test_animation_steps_and_direction():
    d = _volume((10, 12, 6, 4))
    h = _header([10, 12, 6, 4], QFORMS["axial"], None, pixdim=[2, 2, 3, 1])  # X runs -1
    disp = _open(d, h)
    disp.max_animation_steps = 3
    x0 = disp.vol.coord[0]
    disp.animate(1)                                               # backwards along X
    assert disp.vol.coord[0] == x0 - 3 and disp.animating == 0
    disp.max_animation_steps = 5
    disp.animate(4)                                               # frames 2 -> 3, 4, 1, 2, 3
    assert disp.vol.coord[3] == 3.0
    seen = []
    disp.max_animation_steps = None
    disp.pause = lambda: (seen.append(disp.vol.coord[1]),
                          disp.animate(2) if len(seen) == 4 else None)  # pressed again: stops
    disp.animate(2)
    assert len(seen) == 4 and disp.animating == 0


# ==============================================================================================
# the Controls
# ==============================================================================================
def test_controls_rows():
    d = _volume((10, 12, 6))
    h = _header([10, 12, 6], QFORMS["axial"], None, pixdim=[2, 2, 3])
    disp = _open(d, h)
    names = [r[0] for r in disp.controls_params_info()]
    assert names == ["save", "orient", "clipPercent", "applyToHeader", "swapXY", "swapXZ",
                     "swapYZ", "flipX", "flipY", "flipZ", "shiftX", "shiftY", "shiftZ",
                     "rotateXY", "rotateXZ", "rotateYZ", "xMin", "xMax", "yMin", "yMax",
                     "zMin", "zMax", "dispVolHeader", "editVolHeader", "altCoord"]
    rows = {r[0]: r for r in disp.controls_params_info()}
    assert "minmax=[1 12]" in rows["yMax"] and rows["xMax"][1] == np.inf
    disp.display_controls()
    assert disp.controls_up


def test_adjust_vol_buttons_and_fields(headless_ui):
    """adjustVol: a swap transforms data and header (the axis labels follow); the first press
    acts (MATLAB's reads the button's 0: matlab=True does nothing until the second); shiftY
    shifts Y (MATLAB's calls shiftX); the extra coordinates stay on the same point (MATLAB's
    keep the old xform)."""
    d = _volume((10, 12, 6))
    q = QFORMS["coronal"]
    h = _header([10, 12, 6], q, None, pixdim=[2, 2, 3])
    disp = _open(d, h)
    vol = disp.vol
    world = vol.alt.xforms[0] @ np.array(vol.coord[:3] + [1.0])
    labels = list(vol.disp_axis_labels)
    disp.adjust_vol("swapXY", {})
    t = _t_axis_info(vol.h.qform)
    assert vol.data.shape == [12, 10, 6] and vol.disp_axis_labels == [t["labels"][a]
                                                                     for a in (1, 2, 3)]
    assert vol.disp_axis_labels[0].split(" <- ")[0] == labels[1].split(" <- ")[0]
    np.testing.assert_allclose(vol.alt.xforms[0] @ np.array(vol.coord[:3] + [1.0]), world)
    note = [m for m in headless_ui.messages if m.startswith("(mlrVol:adjustDims) Note")]
    assert len(note) == 1                        # oneTimeWarning: printed (verbose 'No'), once
    disp.adjust_vol("flipZ", {})
    assert len([m for m in headless_ui.messages if m.startswith("(mlrVol:adjustDims)")]) == 1
    f = vol.data.frame(1, 1)
    assert np.array_equal(f, np.transpose(d, (1, 0, 2))[:, :, ::-1])
    # one chain on the source: only the source and the result keep frames
    assert isinstance(vol.data, M.OpFrames) and isinstance(vol.data.base, M.ArrayFrames)
    assert len(vol.data.ops) == 2
    m = _open(d, h, matlab=True)
    m.adjust_vol("swapXY", {})
    assert m.vol.data.shape == [10, 12, 6]                        # MATLAB: nothing yet
    m.adjust_vol("swapXY", {})
    assert m.vol.data.shape == [12, 10, 6]
    # shiftY (fixed) against MATLAB's 'shiftX' call
    disp2 = _open(d, h)
    disp2._controls_shown = {"shiftY": 0.0}
    disp2._controls_generation = 1
    disp2._controls_callback(1, {"shiftY": 1.0})
    np.testing.assert_array_equal(disp2.vol.data.frame(1, 1)[:, :-1], d[:, 1:])
    m2 = _open(d, h, matlab=True)
    m2._controls_shown = {"shiftY": 0.0}
    m2._controls_generation = 1
    m2._controls_callback(1, {"shiftY": 1.0, "shiftX": 0.0})
    assert np.array_equal(m2.vol.data.frame(1, 1), d)             # nothing moved
    # applyToHeader off: the data move, the header stays
    disp3 = _open(d, h)
    disp3.apply_to_header = 0
    disp3.adjust_vol("flipX", {})
    assert np.array_equal(disp3.vol.h.qform, h.qform)
    assert any("Only applying flipX" in m for m in headless_ui.messages)


def test_crop_field_resets_and_stale_xforms_matlab():
    d = _volume((10, 12, 6))
    q = QFORMS["axial"]
    h = _header([10, 12, 6], q, q, pixdim=[2, 2, 3])
    m = _open(d, h, matlab=True)
    world = m.vol.alt.xforms[0] @ np.array([4.0, 5, 3, 1])
    m.adjust_vol("flipX", {})
    m.adjust_vol("flipX", {})                                     # (the second press acts)
    assert np.allclose(m.vol.alt.xforms[0] @ np.array([4.0, 5, 3, 1]), world)  # stale (MATLAB)
    disp = _open(d, h)
    disp._controls_shown = {"xMax": np.inf}
    disp.adjust_vol("xMax", {"xMax": 7})
    assert disp.vol.data.shape == [7, 12, 6] and disp._controls_shown["xMax"] == np.inf


def test_orient_vol(monkeypatch):
    d = _volume((10, 12, 6, 2))
    q = QFORMS["sagittal"]
    h = _header([10, 12, 6, 2], q, None, pixdim=[2, 2, 3, 1])
    disp = _open(d, h)
    seen = {}

    def dialog(title, info, defaults=None, **kw):
        seen[title] = {r[0]: r[1] for r in info}
        return {"currentOrientation": "x", "desiredOrientation": "LPI"}
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    disp.orient_vol()
    assert seen["Choose desired orientation"]["currentOrientation"] == mi.get_axis_labels(q).orient
    ref, hr, _ = mi.image_orient("LPI", d, h)
    assert np.array_equal(disp.vol.data.frame(2, 1), ref[..., 1])
    assert mi.get_axis_labels(disp.vol.h.qform).orient == "LPI"
    t = _t_axis_info(disp.vol.h.qform)
    assert disp.vol.disp_axis_labels == [t["labels"][a] for a in (1, 2, 3)]
    assert disp.vol.view_dim == [1, 2, 3]                         # LPI: each axis its own view


def test_save_vol_and_refusing_the_file_shown(tmp_path, headless_ui):
    src = tmp_path / "src.nii"
    d = _volume((8, 7, 5, 3), ints=False).astype(np.float32)
    hdr = nifti.create_header(None, d)
    nifti.set_qform(hdr, QFORMS["axial"])
    hdr.qform_code = 1.0
    nifti.write_nifti(str(src), d, hdr)
    disp = M.mlr_vol(str(src), verbose=0)
    assert isinstance(disp.vol.data, M.NiftiFrames)
    disp.adjust_vol("flipY", {})
    out = disp.save_vol(path=str(tmp_path / "out.nii"))
    data, h2 = nifti.read_nifti(out)
    assert np.array_equal(data, d.astype(float)[:, ::-1])
    np.testing.assert_allclose(h2.qform44, disp.vol.h.qform, atol=1e-5)
    assert disp.save_vol(path=str(src)) is None                   # the file shown
    assert any("is the file shown" in w for w in headless_ui.warnings)
    assert disp.save_vol() is None                                # no GUI: put_file cancels


def test_disp_and_edit_header(monkeypatch, headless_ui):
    d = _volume((8, 7, 5))
    h = _header([8, 7, 5], QFORMS["axial"], None, pixdim=[2, 2, 3])
    disp = _open(d, h)
    text = disp.disp_vol_header(1)
    assert "Volume orientation is: RPI" in text and headless_ui.calls_to("text_window")

    def dialog(title, info, defaults=None, **kw):
        vals = {r[0]: r[1] for r in info}
        vals["qform"] = QFORMS["ras"]
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    disp.edit_vol_header(1)
    assert np.array_equal(disp.vol.h.qform, QFORMS["ras"])
    assert disp.vol.axis_dir == _t_axis_info(QFORMS["ras"])["dir"]
    np.testing.assert_allclose(disp.vol.alt.xforms[0], QFORMS["ras"] @ shift_origin_xform())


def test_complex_data_modes():
    rng = np.random.default_rng(9)
    c = rng.normal(size=(6, 5, 4, 2)) + 1j * rng.normal(size=(6, 5, 4, 2))
    h = _header([6, 5, 4, 2], None, None, pixdim=[1, 1, 1, 1])
    disp = _open(c, h)
    assert np.array_equal(disp.vol.data.frame(2, 1), np.abs(c[..., 1]))
    assert disp.controls_params_info()[-1][0] == "dispComplex"
    for mode, ref in (("phase", np.angle(c[..., 1])),
                      ("fft3 magnitude", np.abs(np.fft.fftshift(np.fft.fftn(c[..., 1]))))):
        disp.disp_complex({"dispComplex": mode})
        np.testing.assert_allclose(disp.vol.data.frame(2, 1), ref, atol=1e-12)
    disp.disp_complex({"dispComplex": "fft2 phase"})
    np.testing.assert_allclose(disp.vol.data.frame(1, 1)[:, :, 2],
                               np.angle(np.fft.fftshift(np.fft.fft2(c[:, :, 2, 0]))), atol=1e-12)


def test_close_saves_preferences_and_closes_everything():
    from mrpytools.core.prefs import get_pref, reload_prefs
    d = _volume((8, 7, 5))
    h = _header([8, 7, 5], QFORMS["axial"], None, pixdim=[2, 2, 3])
    disp = _open(d, h)
    disp.display_controls()
    disp.overlay_alpha = 0.6
    handle = disp.handle
    disp.close()
    assert disp.closed and handle.closed and disp not in M.open_displays()
    reload_prefs()
    assert get_pref("mlrVolDisplayControls") is True and get_pref("mlrVolOverlayAlpha") == 0.6
    disp = _open(d, h)                                            # the controls come up again
    assert disp.display_controls_at_start
    disp._controls_ok(disp._controls_generation)                  # OK: controlsCallback
    disp.handle.window_closed()                                   # the window closed by the user
    assert disp.closed
    reload_prefs()
    assert get_pref("mlrVolDisplayControls") is False


# ==============================================================================================
# two volumes: the alignment
# ==============================================================================================
def _two(matlab=False, **kw):
    rng = np.random.default_rng(11)
    d1 = np.round(rng.normal(300, 40, (12, 11, 7)))
    d2 = np.round(rng.normal(200, 30, (10, 9, 6)))
    q1 = QFORMS["axial"]
    q2 = np.array([[-2.2, 0, 0, 12], [0, 2.1, 0, -19], [0, 0, 3.2, -31], [0, 0, 0, 1]])
    h1 = _header([12, 11, 7], q1, q1, pixdim=[2, 2, 3])
    h2 = _header([10, 9, 6], q2, q2, pixdim=[2.2, 2.1, 3.2])
    disp = M.mlr_vol(d1, h1, d2, h2, verbose=0, matlab=matlab, **kw)
    return disp, d1, d2, h1, h2


def test_two_volumes_tethered_slices_and_overlay():
    disp, d1, d2, h1, h2 = _two()
    v1, v2 = disp.vols
    assert disp.n == 2 and v2.tethered == 1 and v1.tethered == 0
    np.testing.assert_allclose(v2.xform, np.linalg.inv(h1.sform) @ h2.sform)  # getVol2vol
    assert v1.alt.names[-1] == "Aligned volume" and v1.alt.current == len(v1.alt.names)
    spec = disp.handle.spec
    assert spec.nrows == 2 and len(spec.panels) == 6
    m = M.apply_origin_xform(np.linalg.inv(v2.xform))
    for iv in range(3):
        # setTetheredCoord: interp3 on the first volume's slice grid
        grids = [np.arange(1, n + 1, dtype=float) for n in v1.dim[:3]]
        vd = v1.view_dim[iv]
        grids[vd - 1] = np.array([v1.coord[vd - 1]])
        x, y, z = np.meshgrid(*grids, indexing="ij")
        pts = np.vstack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F"),
                         np.ones(x.size)])
        qq = m @ pts
        want = M.matlab_squeeze(interp3(d2, qq[1].reshape(x.shape, order="F"),
                                        qq[0].reshape(x.shape, order="F"),
                                        qq[2].reshape(x.shape, order="F"), "nearest", np.nan))
        assert np.array_equal(v2.disp_slice[iv], want, equal_nan=True)
        over, a = spec.panels[iv].overlay
        assert np.array_equal(~np.isnan(over), a > 0)
        assert np.all(a[~np.isnan(over)] == disp.overlay_alpha)
    disp.toggle_overlay()
    assert disp.overlay_toggle_state == 0 and np.all(disp.handle.spec.panels[0].overlay[1] == 0)
    disp.set_overlay_alpha({"overlayAlpha": 0.4})
    assert np.any(disp.handle.spec.panels[0].overlay[1] == 0.4)   # on again at once (MATLAB)
    disp.set_display_interpolated({"displayInterpolated": 1})
    p = disp.handle.spec.panels[3]
    k, _, _ = disp.prepare_image(v2.disp_slice[0], v1, 0)
    assert np.array_equal(p.image.data, k, equal_nan=True)


def test_overlay_cache_is_keyed_by_the_first_volumes_coordinate():
    """MATLAB stores the interpolated slices under the second volume's coordinate at the time
    (the voxel matched at the previous redraw) and looks them up under the first volume's: after
    a move from R0 to R1, going to the first-volume voxel numbered as R0's match shows R1's
    slices (matlab=True); and its 'already updated' test compares the same two coordinates, so
    going straight from R0 to that voxel keeps R0's slices. The fix keys both by the first
    volume's coordinate."""
    for matlab in (False, True):
        disp, d1, d2, h1, h2 = _two(matlab=matlab)
        v1, v2 = disp.vols
        m0 = [float(x) for x in v2.coord[:3]]                      # R0's match
        assert m0 != v1.coord[:3]
        disp.set_coordinate(1, v1.coord[0] - 2)                    # R1
        r1 = [s.copy() for s in v2.disp_slice]
        disp.set_vol_coord(1, m0 + [1.0, 1.0])                     # the voxel numbered m0
        disp.refresh_display()
        got = [s.copy() for s in v2.disp_slice]
        fresh = _two()[0]
        fresh.set_vol_coord(1, m0 + [1.0, 1.0])
        fresh.refresh_display()
        right = fresh.vols[1].disp_slice
        same_as_r1 = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, r1))
        correct = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, right))
        assert (correct and not same_as_r1) if not matlab else (same_as_r1 and not correct)
        # straight from R0 to the voxel numbered as R0's match: MATLAB skips the interpolation
        disp = _two(matlab=matlab)[0]
        r0 = [s.copy() for s in disp.vols[1].disp_slice]
        disp.set_vol_coord(1, [float(x) for x in disp.vols[1].coord[:3]] + [1.0, 1.0])
        disp.refresh_display()
        kept = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(r0, disp.vols[1].disp_slice))
        assert kept == matlab


def test_adjust_alignment_matrices():
    disp, d1, d2, h1, h2 = _two()
    v1, v2 = disp.vols
    x0 = v2.xform.copy()
    disp.adjust_alignment("swapXY", {})
    np.testing.assert_allclose(v2.xform, np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0],
                                                   [0, 0, 0, 1.]]) @ x0)
    x0 = v2.xform.copy()
    disp.adjust_alignment("flipZ", {})
    left = np.diag([1.0, 1, -1, 1])
    left[2, 3] = v1.dim[2]                                        # dim, not dim-1 (MATLAB's)
    np.testing.assert_allclose(v2.xform, left @ x0)
    x0 = v2.xform.copy()
    p = {"shiftX": 1.0, "shiftY": 0.0, "shiftZ": -2.0, "rotateXY": 10.0, "rotateXZ": 0.0,
         "rotateYZ": 5.0}
    disp.adjust_alignment("rotateXY", p)
    vox = np.diag([2.2, 2.1, 3.2, 1])
    s = mi.make_rot_matrix_3d(0, 0, 0, [-4.5, -4.0, -2.5])
    right = np.linalg.inv(s) @ np.linalg.inv(vox) @ mi.make_rot_matrix_3d(
        0, -5, -10, [1, 0, -2], True) @ vox @ s
    np.testing.assert_allclose(v2.xform, x0 @ right)
    x0 = v2.xform.copy()
    disp.adjust_alignment("shiftSlice", {"shiftSlice": 2.0})
    np.testing.assert_allclose(v2.xform, x0 @ np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                                                        [0, 0, 1, 2], [0, 0, 0, 1.]]))
    disp.adjust_alignment("setToIdentity", {})
    c1, c2 = np.eye(4), np.eye(4)
    c1[:3, 3] = -(np.array(v1.dim[:3]) / 2 - 0.5)
    c2[:3, 3] = -(np.array(v2.dim[:3]) / 2 - 0.5)
    np.testing.assert_allclose(v2.xform, np.linalg.inv(np.diag([2, 2, 3, 1.]) @ c1)
                               @ (vox @ c2))
    disp.adjust_alignment("initFromHeader", {})
    np.testing.assert_allclose(v2.xform, np.linalg.inv(h1.sform) @ h2.sform)
    disp.adjust_alignment("vol2vol", {"vol2vol": np.eye(4)})
    assert np.array_equal(v2.xform, np.eye(4))
    np.testing.assert_allclose(v1.alt.xforms[v1.alt.index("Aligned volume") - 1],
                               M.apply_origin_xform(np.eye(4)))
    lines = disp.disp_alignment()                                 # the summary from vol2vol
    assert lines == [mi.disp_header("Displaying summary of alignment steps"), "vol2vol", ""]
    disp.disp_all_steps = 1
    lines = disp.disp_alignment()
    assert lines[:5] == [mi.disp_header("Displaying all alignment steps"), "1: swapXY",
                         "2: flipZ", "3: rotateXY 10.0", "4: shiftSlice 2.0"]
    assert lines[5:8] == [mi.disp_header("setToIdentity"), mi.disp_header("initFromHeader"),
                          mi.disp_header("Set vol2vol")]
    assert lines[8].startswith("7: vol2vol\n")
    # MATLAB's alignmentSteps(end+1).name = ... on the cell {} loadVolume makes works (the empty
    # field takes the struct: mlrvol_check section G, R2025b): matlab=True aligns too
    m = _two(matlab=True)[0]
    x0 = m.vols[1].xform.copy()
    m.adjust_alignment("swapXY", {})
    np.testing.assert_allclose(m.vols[1].xform, np.array([[0, 1, 0, 0], [1, 0, 0, 0],
                                                          [0, 0, 1, 0], [0, 0, 0, 1.]]) @ x0)
    assert m.alignment_steps == [("swapXY", 0)]


def test_alignment_summary_text():
    steps = [("swapXY", 0), ("swapXY", 0), ("shiftX", 1), ("shiftY", 2), ("shiftX", 0.5),
             ("rotateXY", 10), ("rotateXY", 5), ("flipX", 0)]
    lines = M.alignment_text(steps)
    # swapXY twice undoes itself; the shifts and the rotations add up (mlrnum2str's compact
    # text: '15.0'); a command's text is printed when the next kind starts
    assert lines == [mi.disp_header("Displaying summary of alignment steps"), "initFromHeader",
                     "", "", "shift 1.5 2.0 0.0", "rotateXY 15.0", "flipX"]
    lines = M.alignment_text(steps, all_steps=True)
    assert lines[0] == mi.disp_header("Displaying all alignment steps")
    assert lines[1:4] == ["1: swapXY", "2: swapXY", "3: shiftX 1.0"]


def test_correlation_figure_and_save_alignment(tmp_path):
    disp, d1, d2, h1, h2 = _two()
    spec = disp.disp_correlation()
    v1, v2 = disp.vols
    parts = spec.matlab_title.split(" m=")[1:]
    assert len(parts) == 3
    s1 = np.asarray(disp._slice(v1, 0), float).ravel(order="F")
    s2 = np.asarray(v2.disp_slice[0], float).ravel(order="F")
    ok = ~np.isnan(s1) & ~np.isnan(s2)
    slope = np.dot(s1[ok], s2[ok]) / np.dot(s1[ok], s1[ok])
    r2 = np.corrcoef(s1[ok], s2[ok])[0, 1] ** 2
    assert parts[0] == "%0.2f r^2:%0.3f" % (slope, r2)
    assert [t.color for t in spec.panels[0].traces[:3]] == [(0.0, 0.0, 0.0), (1 / 3, 1 / 3, 1 / 3),
                                                           (2 / 3, 2 / 3, 2 / 3)]
    out = disp.save_alignment(path=str(tmp_path / "aligned.nii"),
                              params={"saveAsQform": 0, "saveAsSform": 1,
                                      "sform": h1.qform @ v2.xform})
    data, hdr = nifti.read_nifti(out)
    assert np.array_equal(data, d2)
    np.testing.assert_allclose(hdr.sform44, h1.qform @ v2.xform, atol=1e-5)


# ==============================================================================================
# the arguments, the menu command, the sessions
# ==============================================================================================
def test_parse_image_args(tmp_path, monkeypatch):
    f = tmp_path / "a.nii"
    d = _volume((5, 4, 3)).astype(np.float32)
    nifti.write_nifti(str(f), d, nifti.create_header(None, d))
    images, opts = M.parse_image_args([str(f), "orient=LPI", "swapXY=1", "imageOrientation=1",
                                       "verbose=0"])
    assert images == [{"filename": str(f), "altArgs": {"orient": "LPI", "swapXY": 1.0},
                       "loadArgs": {}}]
    assert opts == {"imageOrientation": 1.0, "verbose": 0.0}
    nifti.write_nifti(str(tmp_path / "b.hdr"), d, nifti.create_header(None, d))
    images, _ = M.parse_image_args([str(tmp_path / "b")])          # no extension: the pref's
    assert images == [str(tmp_path / "b.img")]
    images, opts = M.parse_image_args([str(tmp_path / "a"), "x=1"])  # nothing: options from it
    assert images == [] and opts == {str(tmp_path / "a"): "x=1"}       # (getArgs' pairs)
    arr = np.ones((3, 3, 3))
    hh = _header([3, 3, 3])
    images, _ = M.parse_image_args([arr, hh, arr])
    assert len(images) == 2 and images[0]["h"] is hh and "h" not in images[1]
    asked = []
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: asked.append(a) or None)
    assert M.parse_image_args(["canonical"]) == ([], {}) and asked


def test_menu_registration():
    e = R.menu_entry("scanViewInMlrVolMenuItem")
    assert e.label == "View in mlrVol" and e.menu == "/Edit/Scan" and e.separator
    assert e.concurrent and e.enable_if is None
    assert R.resolve(e.run) is M.view_in_mlrvol_command
    assert e.done("(mlrImageParseArgs) Could not find tSeries in view").startswith("(mlrImage")
    assert e.done(object()) is None


@pytest.mark.session
def test_view_in_mlrvol_on_the_example_session(session_dir, headless_ui):
    """The menu command on the restored Averages scan: the header MATLAB prints, the three views
    of the middle voxel of frame 80, the spaces (the scan's base .mat gives vol2mag), reading one
    frame at a time; a frame typed reads that frame."""
    open_session(session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", "Averages")
        view_set(v, "curScan", 1)
        disp = M.view_in_mlrvol_command(v)
        assert isinstance(disp, M.MlrVol) and isinstance(disp.vol.data, M.NiftiFrames)
        assert disp.vol.data.shape == [168, 204, 54, 160]
        assert disp.vol.coord == [84.0, 102.0, 27.0, 80.0, 1.0]
        assert disp.vol.alt.names == ["Canonical magnet", "Qform"]
        assert any("Loading image:" in m for m in headless_ui.messages)
        path = view_get(v, "tseriesPathStr")
        frame, _ = nifti.read_nifti(path, [None, None, None, 80])
        for iv in range(3):
            info = _t_axis_info(disp.vol.h.qform)
            k, xl, yl = _t_prepare(_t_slice(frame[..., None], [84, 102, 27, 1, 1],
                                            info["view_dim"], iv + 1), M.CLIP_PERCENT, info,
                                   iv + 1)
            p = disp.handle.spec.panels[iv]
            assert np.array_equal(p.image.data, k, equal_nan=True) and p.xlabel == xl
        disp.set_coordinate(4, 5)
        assert disp._coord_shown["Value"] == M._number_text(
            nifti.read_nifti(path, [84, 102, 27, 5])[0])
        assert len(disp.vol.data._kept) <= M.FRAMES_KEPT
        disp.close()
    finally:
        close_session()


@pytest.mark.session
def test_view_in_mlrvol_on_the_7t_concatenation(er_session_dir):
    """The 7T session's Concatenation (120 x 120 x 52 x 1680, 5 GB): opened, a frame read, never
    the whole series."""
    open_session(er_session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        view_set(v, "curScan", 1)
        disp = M.view_in_mlrvol_command(v)
        assert disp.vol.data.shape == [120, 120, 52, 1680]
        disp.set_coordinate(4, 1000)
        path = view_get(v, "tseriesPathStr")
        want = nifti.read_nifti(path, [60, 60, 26, 1000])[0]
        assert disp._coord_shown["Value"] == M._number_text(want)
        assert all(f.shape == (120, 120, 52) for f in disp.vol.data._kept.values())
        disp.close()
    finally:
        close_session()


def test_menu_command_on_a_synthetic_session(tmp_path, monkeypatch):
    """The command on a session of its own: scan 2's file (every frame, junk ones too, as
    MATLAB's mlrImageLoad reads the file); a missing file and an empty group show MATLAB's
    message and open nothing."""
    from _session_factory import make_session
    rng = np.random.default_rng(13)
    datas = [np.round(rng.normal(100, 5, (6, 5, 4, 7))).astype(np.float32) for _ in range(2)]
    v = make_session(str(tmp_path), datas, monkeypatch=monkeypatch)
    view_set(v, "curScan", 2)
    disp = M.view_in_mlrvol_command(v)
    assert disp.vol.data.shape == [6, 5, 4, 7] and disp.vol.coord == [3.0, 3.0, 2.0, 4.0, 1.0]
    np.testing.assert_array_equal(disp.vol.data.frame(4, 1), datas[1][..., 3])
    disp.close()
    path = view_get(v, "tseriesPathStr")
    os.remove(path)
    assert M.view_in_mlrvol_command(v).startswith("(mlrVol) Could not load")
    assert not M.open_displays()
    view_set(v, "newGroup", "Empty")
    view_set(v, "curGroup", "Empty")
    assert M.view_in_mlrvol_command(v) == "(mlrImageParseArgs) Could not find tSeries in view"
    close_session()


# ==============================================================================================
# review fixes (2026-11-29): the save guard and atomic saves, a transformation during an
# animation, matlab=True's cache hit, button values and arrows, Canonical magnet, the load-time
# interpolation, unported interpolation methods, the dialogs' titles; checks of mlrImageXform
# and of the alignment that use neither interp3 nor makeRotMatrix3D
# ==============================================================================================
def _nifti_file(path, d, q=None, base=None):
    """A NIfTI file (pair or .nii) of ``d`` as float32 with qform ``q``; with ``base`` its
    associated <name>.mat (an mlrImage base struct, as mlrImageHeaderSave writes it)."""
    d = np.asarray(d, dtype=np.float32)
    hdr = nifti.create_header(None, d)
    if q is not None:
        nifti.set_qform(hdr, q)
        hdr.qform_code = 1.0
    nifti.write_nifti(str(path), d, hdr)
    if base is not None:
        from mrpytools.io import matfile
        matfile.savemat(mi.setext(str(path), "mat"), {"base": base})
    return str(path)


def _base(name="scan"):
    b = MatStruct()
    b.name, b.data, b.hdr, b.permutationMatrix = name, None, None, np.eye(3)
    b.vol2mag, b.vol2tal = np.eye(4), None
    return b


def _snapshot(folder):
    """Every entry under ``folder``: a file's bytes and modification time (a folder: None)."""
    out = {}
    for root, dirs, files in os.walk(folder):
        for f in dirs:
            out[os.path.relpath(os.path.join(root, f), folder)] = None
        for f in files:
            p = os.path.join(root, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, folder)] = (fh.read(), os.lstat(p).st_mtime_ns)
    return out


def test_save_guard_compares_files_not_names(tmp_path, headless_ui, monkeypatch):
    """Save volume never writes over a file an open display reads, whatever name it is given: a
    hard link of the shown pair, a symbolic link, a case variant of its name (a case-insensitive
    disk -- the Mac's -- simulated: a name's identity is that of the file whose name matches it
    without regard to case); nor the .mat beside it holding the image's header (saving scan.hdr
    as scan.nii would rewrite scan.mat); nor a file another display shows. Each is refused with a
    warning and nothing in the folders changes. (Before: the realpath strings were compared, the
    writer opened the shown pair for writing -- emptying it -- and its clean-up deleted it.)"""
    d = _volume((8, 7, 5, 3), ints=False)
    src = _nifti_file(tmp_path / "scan.hdr", d, QFORMS["axial"], base=_base())
    os.link(tmp_path / "scan.hdr", tmp_path / "link.hdr")
    os.link(tmp_path / "scan.img", tmp_path / "link.img")
    os.symlink(tmp_path / "scan.hdr", tmp_path / "sym.hdr")
    os.symlink(tmp_path / "scan.img", tmp_path / "sym.img")
    other = tmp_path / "other"
    other.mkdir()
    shown2 = _nifti_file(other / "b.nii", d[..., 0], QFORMS["ras"])
    disp = M.mlr_vol(src, verbose=0)
    assert disp.vol.h.base is not None and isinstance(disp.vol.data, M.NiftiFrames)
    disp.adjust_vol("flipY", {})
    second = M.mlr_vol(shown2, verbose=0)
    before = _snapshot(tmp_path)
    targets = [tmp_path / "link.hdr", tmp_path / "link.img", tmp_path / "sym.img",
               tmp_path / "scan.nii", other / "b.nii", tmp_path / "scan.hdr"]
    for target in targets:
        n = len(headless_ui.warnings)
        assert disp.save_vol(path=str(target)) is None, target
        assert len(headless_ui.warnings) == n + 1 and "Not saved" in headless_ui.warnings[-1]
    assert "header file" in headless_ui.warnings[-3]                   # scan.nii: scan.mat
    assert "another mlrVol display" in headless_ui.warnings[-2]        # b.nii
    real_key = M._file_key

    def case_insensitive(path):
        folder, name = os.path.split(os.fspath(path))
        try:
            same = [f for f in os.listdir(folder) if f.lower() == name.lower()]
        except OSError:
            same = []
        return real_key(os.path.join(folder, same[0])) if same else None
    monkeypatch.setattr(M, "_file_key", case_insensitive)
    assert disp.save_vol(path=str(tmp_path / "SCAN.hdr")) is None
    assert second.save_vol(path=str(tmp_path / "Scan.img")) is None   # (another display's)
    monkeypatch.setattr(M, "_file_key", real_key)
    assert _snapshot(tmp_path) == before
    # a name of its own is written, with the .mat (the header has a base) beside it
    out = disp.save_vol(path=str(other / "flipped.nii"))
    data, _ = nifti.read_nifti(out)
    assert np.array_equal(data, d.astype(np.float32).astype(float)[:, ::-1])
    assert os.path.isfile(other / "flipped.mat")
    disp.close()
    assert second.save_vol(path=str(tmp_path / "scan.nii")) == str(tmp_path / "scan.nii")


def test_a_failed_save_leaves_the_target_as_it_was(tmp_path, headless_ui):
    """A save that fails midway -- a frame that cannot be read -- leaves an existing target and
    the folder as they were, no temporary file behind: every file is written into a temporary
    folder beside the target and moved onto it once complete (io/mlrimage.py image_save). MATLAB
    writes in place (and deletes an old .gz first, mlrImageSave.m:30)."""
    d = _volume((8, 7, 5, 3), ints=False)
    disp = _open(d, _header([8, 7, 5, 3], QFORMS["axial"], None, pixdim=[2, 2, 3, 1]))
    frames = disp.vol.data.frame_by_number

    def broken(k):
        if k == 2:
            raise OSError("(test) frame 2 could not be read")
        return frames(k)
    for name in ("out.nii", "out.hdr", "out.nii.gz"):
        target = tmp_path / name
        assert disp.save_vol(path=str(target)) == str(target)
        before = _snapshot(tmp_path)
        disp.vol.data.frame_by_number = broken
        try:
            with pytest.raises(OSError, match="frame 2"):
                disp.save_vol(path=str(target))
        finally:
            del disp.vol.data.frame_by_number
        assert _snapshot(tmp_path) == before, name


def test_gz_save_names_and_files_beside(tmp_path):
    """A '.gz' name is a compressed .nii (mlrImageSave.m:27-40: 'x.img.gz', 'x.gz' too); an
    unrelated x.nii beside x.nii.gz is left alone (MATLAB writes x.nii there and gzips it, which
    removes it). save_targets names the files a save writes."""
    d = _volume((6, 5, 4), ints=False).astype(np.float32).astype(float)
    h = _header([6, 5, 4], QFORMS["axial"], None, pixdim=[2, 2, 3])
    beside = _nifti_file(tmp_path / "x.nii", np.zeros((3, 3, 3)))
    with open(beside, "rb") as fh:
        kept = fh.read()
    assert mi.image_save(str(tmp_path / "x.nii.gz"), d, h) == str(tmp_path / "x.nii.gz")
    with open(beside, "rb") as fh:
        assert fh.read() == kept
    assert mi.image_save(str(tmp_path / "y.img.gz"), d, h) == str(tmp_path / "y.nii.gz")
    data, _ = mi.image_load(str(tmp_path / "y.nii.gz"))
    assert np.array_equal(data, d)
    assert sorted(os.listdir(tmp_path)) == ["x.nii", "x.nii.gz", "y.nii.gz"]
    p = str(tmp_path / "a")
    assert mi.save_targets(p + ".hdr") == [p + ".img", p + ".hdr"]
    assert mi.save_targets(p + ".nii", with_mat=True) == [p + ".nii", p + ".mat"]
    assert mi.save_targets(p + ".nii.gz", with_mat=True) == [p + ".nii.gz", p + ".mat"]
    assert mi.save_targets(p + ".img.gz") == [p + ".nii.gz"]
    assert mi.save_targets("/x.y/a.gz") == ["/x.y/a.nii.gz"]           # (a dot in a folder)
    assert mi.save_targets(p + ".sdt") is None and mi.save_targets(p + ".txt") is None


def test_save_alignment_into_the_second_volumes_own_file(tmp_path, headless_ui):
    """Save alignment's dialog starts at the second volume's file (as MATLAB's): the port writes
    over it when the frames are read straight from it -- replaced once complete, then read again
    (the overlay the same) -- but not over the first volume's file, nor over a second volume read
    through a load-time transformation (its frames are the transformed file's)."""
    d1 = _volume((12, 11, 7), seed=21, ints=False)
    d2 = _volume((10, 9, 6), seed=22, ints=False)
    f1 = _nifti_file(tmp_path / "a.nii", d1, QFORMS["axial"])
    q2 = np.array([[-2.2, 0, 0, 12], [0, 2.1, 0, -19], [0, 0, 3.2, -31], [0, 0, 0, 1]])
    f2 = _nifti_file(tmp_path / "b.hdr", d2, q2)
    disp = M.mlr_vol(f1, f2, verbose=0)
    v1, v2 = disp.vols
    sform = v1.h.qform @ v2.xform
    reader = v2.data
    shown = [np.array(s, copy=True) for s in v2.disp_slice]
    params = {"saveAsQform": 0, "saveAsSform": 1, "sform": sform}
    assert disp.save_alignment(path=f2, params=params) == f2
    data, hdr = nifti.read_nifti(f2)
    assert np.array_equal(data, d2.astype(np.float32).astype(float))
    np.testing.assert_allclose(hdr.sform44, sform, atol=1e-4)
    assert v2.data is not reader and isinstance(v2.data, M.NiftiFrames)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(shown, v2.disp_slice))
    n = len(headless_ui.warnings)
    assert disp.save_alignment(path=f1, params=params) is None         # the first volume's
    assert len(headless_ui.warnings) == n + 1
    flipped = M.mlr_vol(f1, f2, "flipX=1", verbose=0)
    assert isinstance(flipped.vols[1].data, M.OpFrames)
    assert flipped.save_alignment(path=f2, params=params) is None
    assert len(headless_ui.warnings) == n + 2


def test_a_transformation_stops_an_animation(monkeypatch):
    """A Controls edit, Convert to LPI or Edit header while an animation runs: the animation
    stops, the coordinate the transformed one, within the volume. MATLAB's loop goes on with its
    own copy of the coordinate and of the volume (mlrVol.m:248-275): after a crop that copy lay
    outside the volume (an IndexError here before), after Swap XZ the cursor jumped back."""
    d = _volume((10, 12, 6, 4))
    h = _header([10, 12, 6, 4], QFORMS["sagittal"], None, pixdim=[2, 2, 3, 1])

    def modal(title, info, *a, **k):      # (the modeless coordinate dialog: none, no GUI)
        if k.get("callback") is not None:
            return None
        if title == "Choose desired orientation":
            return {"desiredOrientation": "LPI"}
        return {r[0]: r[1] for r in info}
    monkeypatch.setattr(mlr.ui, "params_dialog", modal)
    actions = [lambda disp: disp.adjust_vol("zMax", {"zMax": 2}),
               lambda disp: disp.adjust_vol("swapXZ", {}),
               lambda disp: disp.adjust_vol("shiftX", {"shiftX": 1.0}),
               lambda disp: disp.orient_vol(),
               lambda disp: disp.edit_vol_header(1)]
    for i, act in enumerate(actions):
        for axis in (4, 3):
            disp = _open(d, h)
            disp.max_animation_steps = 40
            seen = []

            def pause(disp=disp, seen=seen, act=act):
                seen.append(list(disp.vol.coord))
                if len(seen) == 2:
                    act(disp)
                    seen.append(list(disp.vol.coord))
            disp.pause = pause
            disp.animate(axis)
            assert disp.animating == 0 and len(seen) == 3, (i, axis)
            assert disp.vol.coord == seen[-1], (i, axis)
            dim = disp.vol.dim
            assert all(1 <= c <= dim[k] for k, c in enumerate(disp.vol.coord[:len(dim)]))
            disp.max_animation_steps = 3                  # and a new animation runs
            disp.pause = None
            disp.animate(axis)


def test_matlab_cache_hit_takes_the_first_volumes_coordinate():
    """setTetheredCoord after a cache hit, matlab=True: MATLAB assigns ``coord`` -- the first
    volume's coordinate, which only the interpolation branch replaces by the second volume's own
    (mlrVol.m:752-788) -- to the second volume, frame included, and the next redraw at that
    coordinate skips the interpolation; the default keeps the second volume's own. (With
    displayInterpolated, getMatchingSlice does not set it again.) The hit: the first redraw
    cached the slices under the second volume's own [5 5 3 1 1]; the first volume moves there."""
    for matlab in (False, True):
        disp = _two(matlab=matlab)[0]
        v1, v2 = disp.vols
        disp.set_display_interpolated({"displayInterpolated": 1})
        assert all(math.isnan(c) for c in v2.coord[:3])
        disp.set_vol_coord(1, [5.0, 5.0, 3.0, 1.0, 1.0])
        disp.refresh_display()
        if matlab:
            assert v2.coord == v1.coord == [5.0, 5.0, 3.0, 1.0, 1.0]
            assert v2.cur_coord == v1.coord               # (the next redraw skips)
        else:
            assert all(math.isnan(c) for c in v2.coord[:3]) and v2.coord[3:] == [1.0, 1.0]


def test_matlab_button_values_start_at_zero_in_each_controls_dialog(headless_ui):
    """mrParamsDialog keeps a push button's value in its own varinfo (mrParamsDialog.m:527-548):
    with matlab=True the first press of Swap XY after the Controls open does nothing -- again
    after they are opened anew (the values were kept across dialogs before)."""
    d = _volume((10, 12, 6))
    m = _open(d, _header([10, 12, 6], QFORMS["coronal"], None, pixdim=[2, 2, 3]), matlab=True)
    for _ in range(2):
        m.display_controls()
        shape = list(m.vol.data.shape)
        m.adjust_vol("swapXY", {})
        assert m.vol.data.shape == shape                 # the button's 0: nothing
        m.adjust_vol("swapXY", {})
        assert m.vol.data.shape == [shape[1], shape[0], shape[2]]


def test_arrows_check_the_range_as_incdec_handler(headless_ui):
    """incdecHandler (mlrVol.m:189-218): an arrow that would leave the volume does nothing -- the
    field keeps its number -- also with matlab=True (the arrows went through textHandler before,
    which with matlab=True writes the last coordinate into the X field); in range, an arrow moves
    the coordinate as a typed number. The coordinate dialog's arrow buttons reach incdec (the
    dialog's ``stepping``, gui/paramsdialog.py), typing reaches textHandler."""
    d = _volume((10, 12, 6, 4))
    h = _header([10, 12, 6, 4], QFORMS["axial"], None, pixdim=[2, 2, 3, 1])

    class Dialog:                         # what the Qt dialog tells while an arrow runs
        stepping = None

        def set_values(self, values):
            pass

        def close(self):
            pass
    for matlab in (False, True):
        m = _open(d, h, matlab=matlab)
        m.set_coordinate(1, 10)
        m.incdec(1, 1)                                     # beyond X = 10: nothing
        assert m.vol.coord[0] == 10.0 and m._coord_shown["X"] == 10.0
        m.incdec(1, -1)
        assert m.vol.coord[0] == 9.0 and m._coord_shown["X"] == 9.0
        m.incdec(4, -5)                                    # frame 2 - 5: nothing
        assert m.vol.coord[3] == 2.0 and m._coord_shown["Volume"] == 2.0
        m.incdec(4, 2)
        assert m.vol.coord[3] == 4.0
        dlg = m.coord_dialog = Dialog()
        g = m._coord_generation
        m.set_coordinate(1, 10)
        dlg.stepping = ("X", 1.0)                          # the arrow: the dialog shows 11
        m._coord_callback(g, {**m._coord_shown, "X": 11.0})
        assert m.vol.coord[0] == 10.0 and m._coord_shown["X"] == 10.0
        dlg.stepping = None                                # typed 11: textHandler
        m._coord_callback(g, {**m._coord_shown, "X": 11.0})
        assert m.vol.coord[0] == 10.0
        assert m._coord_shown["X"] == (m.vol.coord[3] if matlab else 10.0)
        # the extra fields' arrows: setCoordToExtra, as typing (no range check)
        m.set_coordinate(1, 5)
        x0 = m._coord_shown["Mag X"]
        dlg.stepping = ("Mag X", -2.0)
        m._coord_callback(g, {**m._coord_shown, "Mag X": x0 - 2.0})
        assert m.vol.coord[0] == 6.0                     # 2 mm along -x: one voxel (axisDir -1)


def test_canonical_magnet_needs_an_sform(monkeypatch):
    """'Canonical magnet' needs an sform (the image's canonical coordinates); without one there is
    no such entry -- MATLAB's vol2mag*shiftOriginXform (mlrVol.m:1941-1946) is the canonical
    volume's own xform applied to this image's voxels (matlab=True keeps it). An sform set in Edit
    header brings the entry."""
    v2m = np.array([[1, 0, 0, -88.], [0, 1, 0, -100], [0, 0, 1, -150], [0, 0, 0, 1]])
    d = _volume((10, 12, 6))
    h = _header([10, 12, 6], QFORMS["axial"], None, pixdim=[2, 2, 3], vol2mag=v2m)
    disp = _open(d, h)
    assert disp.vol.alt.names == ["Qform"]
    m = _open(d, h, matlab=True)
    assert m.vol.alt.names == ["Canonical magnet", "Qform"]
    np.testing.assert_array_equal(m.vol.alt.xforms[0], v2m @ shift_origin_xform())
    h0 = _header([10, 12, 6], None, None, pixdim=[2, 2, 3], vol2mag=v2m)
    bare = _open(d, h0)
    assert bare.vol.alt.n == 0 and not any(r[0].endswith(" X") for r in bare.coord_params_info())

    def dialog(title, info, defaults=None, **kw):
        if kw.get("callback") is not None:
            return None                   # (the modeless coordinate dialog rebuilt: no GUI)
        vals = {r[0]: r[1] for r in info}
        vals["sform"] = QFORMS["oblique"]
        return vals
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    disp.edit_vol_header(1)
    assert disp.vol.alt.names == ["Canonical magnet", "Qform"]
    np.testing.assert_allclose(disp.vol.alt.xforms[0], QFORMS["oblique"] @ shift_origin_xform())


def test_load_time_shift_interpolates_linearly(tmp_path):
    """A shift given with the file name (mlrVol('x.nii', 'shiftX=0.5')) uses mlrImageLoad's own
    interpMethod 'linear' (mlrImageLoad.m:39, :195), whatever the interpMethod preference (here
    'nearest'): each voxel the mean of two neighbours, the last NaN."""
    from mrpytools.core.prefs import get_pref, set_pref
    d = _volume((6, 5, 4), ints=False)
    f = _nifti_file(tmp_path / "x.nii", d, QFORMS["ras"])
    old = get_pref("interpMethod")
    set_pref("interpMethod", "nearest")
    try:
        disp = M.mlr_vol(f, "shiftX=0.5", verbose=0)
    finally:
        set_pref("interpMethod", old)
    out = disp.vol.data.frame(1, 1)
    d32 = d.astype(np.float32).astype(float)
    np.testing.assert_allclose(out[:-1], (d32[:-1] + d32[1:]) / 2, rtol=0, atol=1e-9)
    assert np.all(np.isnan(out[-1]))


def test_unported_interp_method_falls_back_to_linear(headless_ui):
    """The interpMethod preference: 'cubic' and 'spline' are ported (interp3, render/interpn.py);
    a preference file edited to 'pchip' or 'makima' (MATLAB's interp3 has them; not ported) gives
    'linear' with a message -- the two-volume display opens (it raised NotImplementedError while
    loading), the shifts and the alignment interpolate."""
    from mrpytools.core.prefs import get_pref, set_pref
    old = get_pref("interpMethod")
    try:
        for method, ported in (("cubic", True), ("spline", True), ("pchip", False), ("makima", False)):
            set_pref("interpMethod", method)
            headless_ui.messages.clear()
            disp, d1, d2, h1, h2 = _two()
            assert disp.interp_method == (method if ported else "linear") and disp.handle is not None
            assert any("%r is not ported" % method in t for t in headless_ui.messages) != ported
            disp.adjust_alignment("shiftX", {"shiftX": 1.0, "shiftY": 0.0, "shiftZ": 0.0,
                                             "rotateXY": 0.0, "rotateXZ": 0.0, "rotateYZ": 0.0})
            one = _open(d1, h1)
            one.adjust_vol("shiftX", {"shiftX": 0.5})
            assert np.isnan(one.vol.data.frame(1, 1)[-1]).all()
    finally:
        set_pref("interpMethod", old)


def test_dialog_titles_name_the_file(tmp_path, headless_ui):
    """The coordinate dialog and the Controls are titled with the image's file name, so that two
    displays' dialogs can be told apart (MATLAB has one parameter dialog at a time); data passed
    in keep the plain titles."""
    f = _nifti_file(tmp_path / "scan.nii", _volume((6, 5, 4), ints=False), QFORMS["ras"])
    disp = M.mlr_vol(f, verbose=0)
    disp.display_controls()
    titles = [c.args[0] for c in headless_ui.calls_to("params_dialog")]
    assert titles[-2:] == ["mlrVol coordinates: scan.nii", "mlrVol Controls: scan.nii"]
    plain = _open(np.ones((3, 3, 3)), _header([3, 3, 3]))
    assert plain.dialog_title("mlrVol Controls") == "mlrVol Controls"


def test_image_xform_ties_and_quarter_turn_by_index():
    """mlrImageXform checked by indexing alone (neither interp3 nor makeRotMatrix3D):
    shiftY = -1.5 samples y - 1.5, a tie for 'nearest' at every voxel -- MATLAB's interp3 rounds
    ties up (HANDOFF, phase 2's primitives), so out(:, j) = d(:, j-1) -- and 'linear' averages
    the two neighbours; the first two columns fall outside (NaN). rotateXY = 90 on an n x n slice
    turns about voxel n/2 (1-based): out(x, y) = d(n - y, x), the last column outside."""
    d = _volume((7, 8, 3), seed=12, ints=False)
    h = _header([7, 8, 3], QFORMS["ras"], None, pixdim=[2, 2, 3])
    out, _, _ = mi.image_xform(d, h, shiftY=-1.5, interpMethod="nearest", verbose=0)
    assert np.all(np.isnan(out[:, :2]))
    np.testing.assert_array_equal(out[:, 2:], d[:, 1:-1])
    out, _, _ = mi.image_xform(d, h, shiftY=-1.5, interpMethod="linear", verbose=0)
    assert np.all(np.isnan(out[:, :2]))
    np.testing.assert_allclose(out[:, 2:], (d[:, :-2] + d[:, 1:-1]) / 2, rtol=0, atol=1e-12)
    n = 8
    sq = _volume((n, n, 3), seed=13, ints=False)
    hq = _header([n, n, 3], QFORMS["ras"], None, pixdim=[2, 2, 3])
    out, _, _ = mi.image_xform(sq, hq, rotateXY=90, interpMethod="nearest", verbose=0)
    want = np.full(sq.shape, np.nan)
    for i in range(n):
        for j in range(n - 1):
            want[i, j] = sq[n - 2 - j, i]
    np.testing.assert_array_equal(out, want)


def test_alignment_shift_and_quarter_turn_by_index():
    """adjustAlignment checked by indexing alone: two volumes on one grid (the same sform: the
    identity alignment). shiftX of one voxel size (mm) moves the overlay one voxel -- xformRight
    is a translation by shiftX/voxelSize voxels (mlrVol.m:1534-1541) -- the axial slice is the
    second volume's one voxel over; rotateXY = 90 about the second volume's centre turns it a
    quarter, np.rot90(slice, -1): xformRight = c + R(-90)(q - c), so the slice is sampled at
    c + R(90)(p - c). (Samples on the volume's edge may fall outside by a rounding error of the
    composed matrix -- NaN, as MATLAB's interp3 gives them.)"""
    n, nz = 8, 5
    rng = np.random.default_rng(31)
    d1 = np.round(rng.normal(300, 40, (n, n, nz)))
    d2 = np.round(rng.normal(200, 30, (n, n, nz)))
    s = np.array([[2., 0, 0, -8], [0, 2, 0, -8], [0, 0, 3, -6], [0, 0, 0, 1]])
    h = _header([n, n, nz], s, s, pixdim=[2, 2, 3])
    disp = M.mlr_vol(d1, h, d2, h, verbose=0)
    v1, v2 = disp.vols
    np.testing.assert_allclose(v2.xform, np.eye(4), atol=1e-12)
    k = v1.view_dim.index(3)                                 # the view of an x-y plane
    z = int(v1.coord[2])
    np.testing.assert_allclose(v2.disp_slice[k], d2[:, :, z - 1], rtol=0, atol=1e-9)
    zero = {"shiftX": 0.0, "shiftY": 0.0, "shiftZ": 0.0, "rotateXY": 0.0, "rotateXZ": 0.0,
            "rotateYZ": 0.0}
    disp.adjust_alignment("shiftX", {**zero, "shiftX": 2.0})
    a = np.asarray(v2.disp_slice[k])
    assert np.all(np.isnan(a[0]))
    np.testing.assert_allclose(a[1:], d2[:-1, :, z - 1], rtol=0, atol=1e-9)
    disp.adjust_alignment("vol2vol", {"vol2vol": np.eye(4)})
    disp.adjust_alignment("rotateXY", {**zero, "rotateXY": 90.0})
    a = np.asarray(v2.disp_slice[k])
    want = np.rot90(d2[:, :, z - 1], -1)
    inside = ~np.isnan(a)
    assert inside[1:-1, 1:-1].all() and inside.sum() > 0.75 * a.size
    np.testing.assert_allclose(a[inside], want[inside], rtol=0, atol=1e-9)
