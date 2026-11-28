"""plugins/mlrAnatomy.py's Make plane and roi/fslabel.py's label import against MATLAB, using
validation/reference_anatomy.mat (suite 'anatomy': validation/anatomy_check.m, its sections A and
D; sections B and C belong to tests/test_multibase_reference.py).

Run ``anatomy_check`` in MATLAB first; every test here skips while the reference file is absent.
The view is anatomy_check's, built in the same order: the session opened read-only, load_anat of
Anatomy/anat01_mr_0050.nii, then mrLastView.mat's 0017b_left_WM, 0017b_right_WM and
tseries-180216-092303 installed with viewSet newBase (bases 1-4).

A. ref.plane: the plane base made from anat01_mr_0050 (320 x 320 x 224) at its default placement
   and three others, and from the 168 x 54 x 204 tseries base at two -- the vertices
   (coordMap.innerVtcs) within 1e-9 (exactly at the default placement), the triangles exactly,
   the resliced data (interp3 'linear', 0 outside) within 1e-9 -- and what viewSet newBase
   installs: the base's fields, coordMap and plane fields and sizes, the canonical kept as the
   volume's data. Also the order of Make plane's dialog list (the volume with most voxels first).
D. ref.label: mlrGetSurfaceNames('surfPath', <surfRelax>/0017b_left_GM.off), and
   mlrImportFreesurferLabel of the two label files anatomy_check writes (the left GM vertices
   within 10 mm of a vertex): the ROI's coordinates exactly, in MATLAB's order, its voxelSize,
   xform, name, createdBy, colour and field names. anatomy_check expects MATLAB to fail on region
   B (mlrMakeROIFromSurfaceVertices' sub2ind on coordMap.dims([2 1 3])); when the reference
   records an error the port must reproduce it with ``fix_out_of_range=False`` and give the
   intended voxels -- every distinct rounded blend, in the order MATLAB's index sorts them --
   by default. (importSurfaceOFF stores coordMap.dims = hdr.dim([3 2 4]) = [256 176 256] for
   this anatomy, so the swap gives the anatomy's own [176 256 256]: the port's own reading of
   the code expects no error for either region; the test follows what the file says.)
"""

import os

import numpy as np
import pytest

from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.io.surface import import_surface_off, load_surf_off
from mrpytools.mlab import mcolon, mround

pytestmark = pytest.mark.matlab_reference("anatomy")

ANAT = "anat01_mr_0050.nii"
TOL = 1e-9
DEFAULT_SURFRELAX = os.path.expanduser("~/dataLocal/freesurfer/s0017b/surfRelax")


@pytest.fixture(scope="module")
def ref():
    return reference("anatomy")


@pytest.fixture
def anat():
    import mrpytools.plugins.mlrAnatomy as A
    A.register()
    return A


def _num(x):
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _row(x):
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _cellstr(x) -> list:
    """A MATLAB cell of strings (any shape, linear order) as a list; a lone string as one."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(s) for s in np.ravel(np.asarray(x, dtype=object), order="F")]


def _cells(x) -> list:
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(np.ravel(x, order="F"))
    return [x]


def _matlab_class(a) -> str:
    return {np.dtype(np.float64): "double", np.dtype(np.float32): "single"}.get(
        np.asarray(a).dtype, str(np.asarray(a).dtype))


def _matlab_size(a) -> list:
    shape = list(np.shape(a))
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    return shape if len(shape) >= 2 else shape + [1] * (2 - len(shape))


@pytest.fixture
def aview(ref, session_dir, monkeypatch):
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
    del lv
    for name in ("0017b_left_WM", "0017b_right_WM", "tseries-180216-092303"):
        view_set(v, "newBase", byname[name])
        nums[name] = int(view_get(v, "currentBase"))
    del byname
    yield v, nums
    close_session()


# ----------------------------------------------------------------------------------------------
# A. Make plane
# ----------------------------------------------------------------------------------------------
def test_the_view_and_the_dialog_list(ref, aview, anat):
    v, nums = aview
    assert _cellstr(ref.baseNames) == view_get(v, "baseNames")
    assert [int(t) for t in _row(ref.baseTypes)] == \
        [int(_num(view_get(v, "baseType", b))) for b in range(1, 5)]
    assert anat.plane_dialog_list(v) == _cellstr(ref.planeDialogList)


def test_plane_coordinates_and_data(ref, aview, anat):
    v, nums = aview
    for P in as_list(ref.plane):
        name = str(P.canonicalName)
        num = nums[name]
        np.testing.assert_array_equal(_row(view_get(v, "baseDims", num)), _row(P.canonicalDims))
        view_set(v, "curBase", num)
        b = anat.make_plane_base(view_get(v, "base", num))
        assert (b.plane.width, b.plane.height) == (_num(P.width), _num(P.height)), name
        tris = np.asarray(P.tris, dtype=float)
        np.testing.assert_array_equal(b.coordMap.tris, tris, err_msg=name)
        placements = np.atleast_2d(np.asarray(P.placements, dtype=float))
        vtcs, data = _cells(P.vtcs), _cells(P.data)
        assert np.all(_row(P.trisSame)) and np.all(_row(P.coordsSame))
        for p, q in enumerate(placements):
            b2 = b.copy(deep=False)
            b2.plane = b.plane.copy(deep=False)
            for f, val in zip(("x", "y", "z", "xRot", "yRot", "zRot"), q):
                b2.plane[f] = float(val)
            out = anat.calc_plane_coords(b2)
            what = f"{name} placement {q.tolist()}"
            mvt = np.asarray(vtcs[p], dtype=float)
            assert out.coordMap.innerVtcs.shape == mvt.shape, what
            if not np.any(q[3:]):                     # no rotation: the arithmetic is exact
                np.testing.assert_array_equal(out.coordMap.innerVtcs, mvt, err_msg=what)
            np.testing.assert_allclose(out.coordMap.innerVtcs, mvt, rtol=0, atol=TOL,
                                       err_msg=what)
            md = np.asarray(data[p], dtype=float)
            assert out.data.shape == md.shape, what
            np.testing.assert_allclose(out.data, md, rtol=0, atol=TOL, err_msg=what)
            np.testing.assert_array_equal(out.coordMap.tris, tris, err_msg=what)
            for f in ("coords", "innerCoords", "outerCoords"):
                np.testing.assert_array_equal(out.coordMap[f].reshape(-1, 3),
                                              out.coordMap.innerVtcs)


def test_the_installed_plane_base(ref, aview, anat):
    v, nums = aview
    for P in as_list(ref.plane):
        I = P.installed
        name = str(P.canonicalName)
        num = nums[name]
        view_set(v, "curBase", num)
        canonical = view_get(v, "base", num)
        b = anat.make_plane_base(canonical)
        view_set(v, "newBase", b)
        plane_num = int(view_get(v, "currentBase"))
        inst = view_get(v, "base", plane_num)
        # (I["fieldnames"]: a MatStruct's .fieldnames is its own list of fields)
        assert list(inst.keys()) == _cellstr(I["fieldnames"]), name
        assert inst.name == str(I.name) and _num(inst.type) == _num(I.type)
        assert list(inst.coordMap.keys()) == _cellstr(I.coordMapFieldnames), name
        np.testing.assert_array_equal(_row(inst.coordMap.dims), _row(I.coordMapDims))
        assert inst.coordMap.anatFileName == str(I.anatFileName)
        assert inst.coordMap.path == ("" if is_empty(I.path) else str(I.path))
        files = [inst.coordMap[f] for f in ("innerSurfaceFileName", "innerCoordsFileName",
                                             "outerSurfaceFileName", "outerCoordsFileName",
                                             "curvFileName")]
        assert files == ["" if is_empty(f) else str(f) for f in _cells(I.fileNames)]
        assert list(inst.plane.keys()) == _cellstr(I.planeFieldnames), name
        assert _matlab_size(inst.plane.canonical) == [int(x) for x in _row(I.planeCanonicalSize)]
        assert _matlab_class(inst.plane.canonical) == str(I.planeCanonicalClass)
        assert bool(_num(I.planeCanonicalEqual))
        assert inst.plane.canonical is view_get(v, "baseVolume", num).data   # not a copy
        assert _matlab_size(inst.data) == [int(x) for x in _row(I.dataSize)]
        assert _matlab_class(inst.data) == str(I.dataClass)
        assert bool(_num(I.dataEqual)) and np.array_equal(inst.data, b.data)
        for f in ("clip", "range", "gamma"):
            np.testing.assert_array_equal(_row(inst[f]), _row(I[f]), err_msg=f)
        np.testing.assert_array_equal(_row(view_get(v, "baseDims", plane_num)), _row(I.baseDims))
        assert _num(view_get(v, "baseType", plane_num)) == _num(I.baseType)
        assert plane_num == int(_num(I.baseNum))
        view_set(v, "deleteBase", plane_num)


# ----------------------------------------------------------------------------------------------
# D. FreeSurfer label import
# ----------------------------------------------------------------------------------------------
def _surfrelax(ref):
    p = os.environ.get("MRPY_TEST_SURFRELAX") or DEFAULT_SURFRELAX
    if not os.path.isdir(p):
        p = str(ref.surfRelaxDir)
    if not os.path.isdir(p):
        pytest.skip("s0017b/surfRelax not available (set MRPY_TEST_SURFRELAX)")
    return p


def _same_names(ours, matlabs, what):
    m = dict(matlabs)
    mpath = str(m.pop("path"))
    o = dict(ours)
    opath = str(o.pop("path"))
    assert {k: str(x) for k, x in o.items()} == {k: str(x) for k, x in m.items()}, what
    assert os.path.basename(os.path.normpath(opath)) == \
        os.path.basename(os.path.normpath(mpath)), what
    if os.path.isdir(mpath):
        assert os.path.realpath(opath) == os.path.realpath(mpath), what


def _write_label(path, vno, xyz):
    """validation/anatomy_check.m's writeLabel."""
    with open(path, "w") as f:
        f.write("#!ascii label  , from subject s0017b vox2ras=TkReg\n")
        f.write(f"{len(vno)}\n")
        for n, p in zip(vno, xyz):
            f.write(f"{int(n)}  {p[0]:.3f}  {p[1]:.3f}  {p[2]:.3f} {0:.10f}\n")


def test_label_import(ref, tmp_path):
    from mrpytools.roi import fslabel as F
    L = ref.label
    sr = _surfrelax(ref)
    gm_file = os.path.join(sr, "0017b_left_GM.off")
    left, right = F.mlr_get_surface_names(surf_path=gm_file)
    _same_names(left, L.leftNames, "leftNames")
    _same_names(right, L.rightNames, "rightNames")
    gm = load_surf_off(gm_file)
    assert gm.vtcs.shape[0] == int(_num(L.gmNvtcs))
    base = import_surface_off(None, params=left)
    np.testing.assert_array_equal(_row(base.coordMap.dims), _row(L.coordMapDims))
    inner = np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)
    outer = np.asarray(base.coordMap.outerCoords, dtype=float).reshape(-1, 3)
    c2 = np.maximum(inner[:, 1], outer[:, 1])
    centres = [int(np.argmin(np.abs(c2 - 100))) + 1, int(np.argmax(c2)) + 1]     # 1-based
    assert centres == [int(x) for x in _row(L.centreVertex)]
    for k, R in enumerate(as_list(L.region)):
        centre = gm.vtcs[centres[k] - 1]
        d = np.sqrt(((gm.vtcs - centre) ** 2).sum(axis=1))
        vno = np.flatnonzero(d <= 10)
        np.testing.assert_array_equal(vno, _row(R.vno).astype(int))
        label = os.path.join(str(tmp_path), str(R.fileName))
        _write_label(label, vno, gm.vtcs[vno])
        roi = F.mlr_import_freesurfer_label(label, left_surface_names=left,
                                            right_surface_names=right)
        intended = np.vstack([mround(dd * inner[vno] + (1 - dd) * outer[vno])
                              for dd in mcolon(0, 0.1, 1).ravel()])
        intended = np.unique(intended, axis=0)
        intended = intended[np.lexsort((intended[:, 0], intended[:, 1], intended[:, 2]))]
        np.testing.assert_array_equal(roi.coords.T, intended)
        if not is_empty(R.error):
            # MATLAB failed (sub2ind): the port fails the same way when asked to
            assert "subscript" in str(R.error).lower(), str(R.error)
            with pytest.raises(MatlabError, match="Out of range subscript"):
                F.mlr_import_freesurfer_label(label, left_surface_names=left,
                                              right_surface_names=right,
                                              fix_out_of_range=False)
            continue
        S = R.roi
        assert isinstance(S, MatStruct), f"region {k + 1}: no ROI recorded"
        assert list(roi.keys()) == _cellstr(S["fieldnames"])
        assert roi.name == str(S.name) == str(R.fileName)
        np.testing.assert_array_equal(np.asarray(roi.coords, dtype=float),
                                      np.asarray(S.coords, dtype=float))        # order too
        np.testing.assert_array_equal(_row(roi.voxelSize), _row(S.voxelSize))
        np.testing.assert_array_equal(np.asarray(roi.xform, dtype=float),
                                      np.asarray(S.xform, dtype=float))
        assert roi.createdBy == str(S.createdBy)
        assert roi.color == str(S.color)
        assert is_empty(S.vertexNums) and "surface" not in roi     # isroi removed roi.surface
