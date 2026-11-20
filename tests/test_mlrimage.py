"""Tests for io/mlrimage.py (mlrImageHeaderLoad/Load/IsHeader/GetAxisLabels/Orient/GetNiftiHeader)."""

import itertools
import os

import numpy as np
import pytest

from mrpytools.core.mlrutil import getext, setext, stripext
from mrpytools.io import mlrimage, nifti
from mrpytools.io.matfile import MatStruct, savemat


# ---------------------------------------------------------------------------- helpers
def _write(path, data, qform, sform=None, pixdim=None, prec="float32", xyzt=10.0):
    pd = np.ones((8, 1))
    if pixdim is not None:
        pd[1:1 + len(pixdim), 0] = pixdim
    h = MatStruct(pixdim=pd, xyzt_units=xyzt, qform44=np.asarray(qform, float), qform_code=1.0)
    if sform is not None:
        h.sform44 = np.asarray(sform, float)
        h.sform_code = 1.0
    nifti.write_nifti(str(path), data, h, prec)
    return str(path)


def _signed_perm(perm, signs, pix=(2.0, 3.0, 4.0), shift=(10.0, -20.0, 30.0)):
    """qform whose image axis k points along magnet axis perm[k] with sign signs[k]."""
    q = np.zeros((4, 4))
    for k in range(3):
        q[perm[k], k] = signs[k] * pix[k]
    q[:3, 3] = shift
    q[3, 3] = 1
    return q


# ---------------------------------------------------------------------------- string helpers
def test_getext_setext():
    assert getext("a/b/c.nii") == "nii"
    assert getext("c.nii.gz") == "gz"
    assert getext("noext") == ""
    assert getext("trailing.") == ""
    assert getext("dir.v2/file") == "v2/file"          # MATLAB quirk kept
    assert setext("a/b.img", "mat") == "a/b.mat"
    assert setext("a/b.img", ".hdr") == "a/b.hdr"
    assert setext("a/b", "img", False) == "a/b.img"
    assert setext("a/b.img", "img", False) == "a/b.img"
    assert stripext("x.nii.gz") == "x.nii"


# ---------------------------------------------------------------------------- is_header
def test_is_header_defaults_and_order():
    tf, h = mlrimage.is_header(MatStruct(dim=np.array([[4.0, 5.0]])))
    assert tf
    assert list(h.keys()) == sorted(["base", "dim", "ext", "filename", "hdr", "nDim", "pixdim",
                                     "qform", "sform", "talInfo", "type", "vol2mag", "vol2tal"])
    assert h.nDim == 3 and h.dim.tolist() == [[4, 5, 1]]          # 2-D -> 3-D
    assert h.pixdim.shape == (1, 3) and np.isnan(h.pixdim).all()
    assert h.type == "unknown" and h.ext == "" and h.qform is None
    assert mlrimage.is_header(h, fill=False) is True
    assert mlrimage.is_header(MatStruct(dim=np.array([[1.0]])), fill=False) is False
    assert mlrimage.is_header(None) == (False, None)


def test_is_header_pixdim_resized():
    _, h = mlrimage.is_header(MatStruct(dim=np.array([[2.0, 3, 4, 5]]), pixdim=np.array([[1.0, 2]])))
    assert h.nDim == 4
    np.testing.assert_array_equal(h.pixdim[0, :2], [1, 2])
    assert np.isnan(h.pixdim[0, 2:]).all()
    _, h = mlrimage.is_header(MatStruct(dim=np.array([[2.0, 3, 4]]), pixdim=np.array([[1.0, 2, 3, 4, 5]])))
    assert h.pixdim.tolist() == [[1, 2, 3]]


def test_is_header_from_nifti_header(tmp_path):
    p = _write(tmp_path / "a.nii", np.zeros((3, 4, 5, 6), np.float32), np.diag([1.0, 2, 3, 1]),
               pixdim=(1, 2, 3, 1.5))
    tf, h = mlrimage.is_header(nifti.read_header(p))
    assert tf and h.nDim == 4 and h.dim.tolist() == [[3, 4, 5, 6]]
    assert h.pixdim.tolist() == [[1, 2, 3, 1.5]]
    assert h.hdr.hdr_name == p


# ---------------------------------------------------------------------------- axis labels
def test_axis_labels_identity_and_flips():
    a = mlrimage.get_axis_labels(np.eye(4))
    assert a.orient == "LPI"
    assert a.labels[0] == "left <- X -> right"
    assert a.mapping.ravel().tolist() == [1, 2, 3] and a.dir.ravel().tolist() == [1, 1, 1]
    assert mlrimage.get_axis_labels(np.diag([-1.0, 1, -1, 1])).orient == "RPS"
    assert mlrimage.get_axis_labels(None) is None


@pytest.mark.parametrize("perm", list(itertools.permutations(range(3))))
def test_axis_labels_permutations(perm):
    q = _signed_perm(perm, (1, -1, 1))
    a = mlrimage.get_axis_labels(q)
    assert a.mapping.ravel().astype(int).tolist() == [p + 1 for p in perm]
    assert a.dir.ravel().tolist() == [1, -1, 1]
    # reverseMapping is the inverse permutation
    rm = a.reverseMapping.ravel().astype(int)
    assert [rm[p] for p in perm] == [1, 2, 3]


def test_axis_labels_oblique():
    th = np.radians(20)
    r = np.array([[np.cos(th), -np.sin(th), 0, 0], [np.sin(th), np.cos(th), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    a = mlrimage.get_axis_labels(r)
    assert a.orient == "LPI"
    assert a.dirLabels[0] == ["left/posterior", "right/anterior"]


# ---------------------------------------------------------------------------- orient
@pytest.mark.parametrize("perm,signs", [((0, 1, 2), (1, 1, 1)), ((0, 2, 1), (-1, -1, 1)),
                                        ((2, 0, 1), (1, -1, -1)), ((1, 2, 0), (-1, 1, -1))])
def test_orient_lpi_preserves_world_coordinates(perm, signs):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((5, 6, 7))
    q = _signed_perm(perm, signs)
    s = q.copy()
    s[:3, 3] += 1.5
    _, h = mlrimage.is_header(MatStruct(dim=np.array([[5.0, 6, 7]]), pixdim=np.array([[2.0, 3, 4]]),
                                        qform=q, sform=s))
    d2, h2, xf = mlrimage.image_orient("LPI", data, h)
    assert mlrimage.get_axis_labels(h2.qform).orient == "LPI"
    np.testing.assert_allclose(h2.qform, q @ xf)
    np.testing.assert_allclose(h2.sform, s @ xf)
    # every new voxel holds the value of the original voxel at the same world position
    for idx in itertools.product(*[range(n) for n in d2.shape]):
        src = (xf @ np.array([*idx, 1.0]))[:3]
        src_i = tuple(int(round(c)) for c in src)
        assert d2[idx] == data[src_i]
        np.testing.assert_allclose(h2.qform @ [*idx, 1], q @ [*src_i, 1])
    assert h2.dim.tolist() == [list(d2.shape)]
    np.testing.assert_allclose(sorted(h2.pixdim.ravel()), [2, 3, 4])
    assert d2.dtype == np.float64


def test_orient_invalid_and_missing_qform():
    _, h = mlrimage.is_header(MatStruct(dim=np.array([[2.0, 2, 2]])))
    d, h2, xf = mlrimage.image_orient("LPI", np.zeros((2, 2, 2)), h)
    assert xf is None                                     # no qform
    h.qform = np.eye(4)
    assert mlrimage.image_orient("LLI", np.zeros((2, 2, 2)), h)[2] is None


# ---------------------------------------------------------------------------- header_load / image_load
def test_header_load_nifti(tmp_path):
    q = _signed_perm((0, 1, 2), (1, 1, 1))
    p = _write(tmp_path / "v.hdr", np.arange(60, dtype=np.float32).reshape(3, 4, 5), q, sform=q,
               pixdim=(2, 3, 4))
    h = mlrimage.header_load(p)
    assert h.type == "nifti" and h.ext == "hdr" and h.filename == p
    assert h.nDim == 3 and h.dim.tolist() == [[3, 4, 5]] and h.pixdim.tolist() == [[2, 3, 4]]
    np.testing.assert_allclose(h.qform, q, atol=1e-5)
    assert h.base is None and h.vol2mag is None
    assert mlrimage.header_load(str(tmp_path / "missing.nii")) is None
    assert mlrimage.header_load(_touch(tmp_path / "x.xyz")) is None


def _touch(p):
    open(p, "w").close()
    return str(p)


def test_header_load_no_sform_and_sidecar(tmp_path):
    p = _write(tmp_path / "v.nii", np.zeros((3, 4, 5), np.float32), np.eye(4))
    vol2mag = np.diag([1.0, 2, 3, 1])
    base = MatStruct(data=None, hdr=None, name="v", permutationMatrix=np.eye(3), vol2mag=vol2mag,
                     type=0.0)
    savemat(str(tmp_path / "v.mat"), {"base": base})
    h = mlrimage.header_load(p)
    assert h.sform is None
    np.testing.assert_array_equal(h.vol2mag, vol2mag)
    assert h.base.name == "v"


def test_image_load_3d_4d_volnum(tmp_path):
    d = np.arange(3 * 4 * 5 * 6, dtype=np.float32).reshape((3, 4, 5, 6), order="F")
    p = _write(tmp_path / "t.nii", d, np.diag([1.0, 2, 3, 1]), pixdim=(1, 2, 3, 1.5))
    data, h = mlrimage.image_load(p)
    assert data.dtype == np.float64 and data.shape == (3, 4, 5, 6)
    np.testing.assert_array_equal(data, d)
    assert h.nDim == 4 and h.dim.tolist() == [[3, 4, 5, 6]] and h.pixdim.tolist() == [[1, 2, 3, 1.5]]
    data, h = mlrimage.image_load(p, vol_num=2)
    np.testing.assert_array_equal(data, d[:, :, :, 1])
    assert h.nDim == 3 and h.dim.tolist() == [[3, 4, 5]]
    data, h = mlrimage.image_load(p, vol_num=[5, 2])               # sorted, inclusive range
    np.testing.assert_array_equal(data, d[:, :, :, 1:5])
    data, _ = mlrimage.image_load(p, vol_num=99)                   # clamped to the last frame
    np.testing.assert_array_equal(data, d[:, :, :, 5])


def test_image_load_2d_flat_and_orient(tmp_path):
    p = _write(tmp_path / "f.hdr", np.ones((7, 8), np.float32), np.eye(4))
    data, h = mlrimage.image_load(p)
    assert data.shape == (7, 8) and h.nDim == 3 and h.dim.tolist() == [[7, 8, 1]]
    q = _signed_perm((2, 0, 1), (-1, 1, 1))
    v = np.random.default_rng(1).standard_normal((4, 5, 6)).astype(np.float32)
    p = _write(tmp_path / "o.nii", v, q)
    d1, h1 = mlrimage.image_load(p, orient="LPI")
    d0, h0 = mlrimage.image_load(p)
    d2, h2, _ = mlrimage.image_orient("LPI", d0, h0)
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_allclose(h1.qform, h2.qform)


def test_image_load_gz_and_mat(tmp_path):
    import gzip
    import shutil
    d = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    p = _write(tmp_path / "z.nii", d, np.eye(4))
    with open(p, "rb") as fi, gzip.open(p + ".gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    os.remove(p)
    data, h = mlrimage.image_load(p + ".gz")
    np.testing.assert_array_equal(data, d)
    assert h.ext == "gz" and not os.path.exists(p)                # nothing left next to the file
    savemat(str(tmp_path / "m.mat"), {"img": np.arange(6.0).reshape(2, 3)})
    data, h = mlrimage.image_load(str(tmp_path / "m.mat"))
    assert data.shape == (2, 3) and h.dim.tolist() == [[2, 3, 1]]


# ---------------------------------------------------------------------------- nifti header
def test_get_nifti_header_pixdim_not_permuted(tmp_path):
    q = _signed_perm((2, 0, 1), (1, 1, 1), pix=(2.0, 3.0, 4.0))
    p = _write(tmp_path / "t.nii", np.zeros((4, 5, 6, 3), np.float32), q, sform=q, pixdim=(2, 3, 4, 1.5))
    vol, h = mlrimage.image_load(p, vol_num=1)
    vol, h, _ = mlrimage.image_orient("LPI", vol, h)
    nh = mlrimage.get_nifti_header(h)
    assert nh.dim.ravel().tolist() == [3, 5, 6, 4, 0, 0, 0, 0]
    # MATLAB quirk: pixdim copied from the file header (TR kept, spatial order not permuted)
    np.testing.assert_allclose(nh.pixdim.ravel()[:5], [1, 2, 3, 4, 1.5])
    np.testing.assert_allclose(nh.qform44, h.qform, atol=1e-5)
    np.testing.assert_allclose(nh.sform44, h.sform, atol=1e-5)
    assert nh.qform_code == 1 and nh.sform_code == 1
    assert nh.matlab_datatype == "float32" and nh.datatype == 16


def test_get_nifti_header_new():
    nh = mlrimage.get_nifti_header(MatStruct(dim=np.array([[64.0, 64, 3]])))
    assert nh.dim.ravel().tolist() == [3, 64, 64, 3, 0, 0, 0, 0]
    assert np.isnan(nh.pixdim.ravel()[1:4]).all() and nh.pixdim.ravel()[4] == 3
    assert mlrimage.get_nifti_header(None) is None


def test_read_nifti_header_names(tmp_path):
    p = _write(tmp_path / "t.img", np.zeros((2, 3, 4), np.float32), np.eye(4))
    h = mlrimage.read_nifti_header(p)
    # MATLAB quirk: only a '.hdr' file name gives hdr/img names; '.img' gives '.nii'
    assert h.single_file == 1 and h.hdr_name.endswith("t.nii")
    h = mlrimage.read_nifti_header(str(tmp_path / "t.hdr"))
    assert h.single_file == 0 and h.img_name.endswith("t.img")
    assert h.dim.ravel().tolist() == [3, 2, 3, 4, 1, 1, 1, 1]


# ---------------------------------------------------------------------------- review regressions
def test_matlab_size_scalars_and_empty():
    assert mlrimage.matlab_size(None) == [0, 0]
    assert mlrimage.matlab_size(3.0) == [1, 1]
    assert mlrimage.matlab_size(np.zeros(5)) == [1, 5]
    assert mlrimage.matlab_size("abc") == [1, 3]
    assert mlrimage.matlab_size(np.zeros((2, 3, 1, 1))) == [2, 3]


def test_mat_image_empty_and_scalar(tmp_path):
    savemat(str(tmp_path / "e.mat"), {"img": None})
    data, h = mlrimage.image_load(str(tmp_path / "e.mat"))
    assert data is None and h.dim.tolist() == [[0, 0, 1]]
    savemat(str(tmp_path / "s.mat"), {"img": 5.0})
    data, h = mlrimage.image_load(str(tmp_path / "s.mat"))
    assert h.dim.tolist() == [[1, 1, 1]] and float(data) == 5.0


def test_xform_noop_pixdim_nan_spreads():
    # abs((eye(3)*pixdim(1:3)')'): a NaN in the first three makes all three NaN
    _, h = mlrimage.image_load(np.zeros((2, 3)), h=MatStruct(dim=np.array([[2.0, 3]]),
                                                             pixdim=np.array([[2.0, 3.0]])))
    assert np.isnan(h.pixdim).all()


def test_orient_rejects_unknown_letters():
    _, h = mlrimage.is_header(MatStruct(dim=np.array([[2.0, 2, 2]]), qform=np.eye(4)))
    assert mlrimage.image_orient("LPX", np.zeros((2, 2, 2)), h)[2] is None
