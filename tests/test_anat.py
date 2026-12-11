"""Tests for io/anat.py (loadAnat)."""

import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get
from mrpytools.io import mlrimage, nifti
from mrpytools.io import session as session_io
from mrpytools.io.anat import load_anat, _load_nanmean_frames
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, savemat


# ---------------------------------------------------------------------------- helpers
def _ria_qform(pix=(2.0, 3.0, 4.0)):
    """'RIA' (letters = where each axis comes *from*): image x -> magnet -x, y -> +z, z -> -y."""
    q = np.zeros((4, 4))
    q[0, 0] = -pix[0]
    q[2, 1] = pix[1]
    q[1, 2] = -pix[2]
    q[:3, 3] = [50.0, -20.0, 30.0]
    q[3, 3] = 1
    return q


def _write(path, data, qform, sform="same", pixdim=None, xyzt=10.0):
    pd = np.ones((8, 1))
    if pixdim is not None:
        pd[1:1 + len(pixdim), 0] = pixdim
    h = MatStruct(pixdim=pd, xyzt_units=xyzt, qform44=np.asarray(qform, float), qform_code=1.0)
    if sform is not None:
        h.sform44 = np.asarray(qform if isinstance(sform, str) else sform, float)
        h.sform_code = 1.0
    nifti.write_nifti(str(path), data, h, "float32")
    return str(path)


@pytest.fixture
def view(tmp_path):
    mlr.reset()
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(mrLoadRetVersion=4.7, subject="s", description="d", operator="o",
                            magnet="m", coil="c", protocol="p")
    mlr.groups = MatStructArray([MatStruct(auxParams=None, name="Raw", scanParams=None)],
                                ["auxParams", "name", "scanParams"], (1, 1))
    os.makedirs(tmp_path / "Anatomy")
    v = new_view()
    yield v
    mlr.reset()


@pytest.fixture
def warnings_log(monkeypatch):
    log = []
    monkeypatch.setattr(mlr, "warn", log.append)
    return log


def _cur(v):
    return v.s.baseVolumes[view_get(v, "curBase") - 1]


# ---------------------------------------------------------------------------- volumes
def test_volume_reoriented_to_lpi(view, tmp_path):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 5, 6)).astype(np.float32)
    q = _ria_qform()
    _write(tmp_path / "Anatomy" / "vol.nii", data, q, pixdim=(2, 3, 4))
    v, path = load_anat(view, "vol.nii")
    assert path == str(tmp_path / "Anatomy")
    b = _cur(v)
    assert b.name == "vol" and b.type == 0
    assert b.originalOrient == "RIA"
    assert b.data.dtype == np.float64 and b.data.shape == (4, 6, 5)
    assert b.rotate == 90 and b.curCoords.tolist() == [[2, 3, 3]]
    np.testing.assert_array_equal(b.permutationMatrix, np.eye(3))
    assert mlrimage.get_axis_labels(b.hdr.qform44).orient == "LPI"
    xf = b.xformFromOriginal
    # (compare with the qform as stored: for this 180-degree rotation the float32 quaternion
    # gives a ~3e-4 relative error w.r.t. the matrix we asked for)
    q_file = nifti.read_header(str(tmp_path / "Anatomy" / "vol.nii")).qform44
    # each LPI voxel carries the value of the original voxel at the same world position
    for idx in np.ndindex(*b.data.shape):
        src = tuple(int(round(c)) for c in (xf @ [*idx, 1.0])[:3])
        assert b.data[idx] == data[src]
        np.testing.assert_allclose(b.hdr.qform44 @ [*idx, 1], q_file @ [*src, 1], atol=1e-4)
    # MATLAB quirk: hdr.pixdim copied from the file (not permuted)
    np.testing.assert_allclose(b.hdr.pixdim.ravel()[1:4], [2, 3, 4], rtol=1e-6)
    assert b.hdr.dim.ravel().tolist() == [3, 4, 6, 5, 0, 0, 0, 0]
    assert b.hdr.sform_code == 1


def test_volume_sidecar_rotate_curcoords_kept(view, tmp_path):
    _write(tmp_path / "Anatomy" / "vol.nii", np.zeros((4, 5, 6), np.float32), np.diag([1.0, 1, 1, 1]))
    sidecar = MatStruct(data=None, hdr=None, name="vol.nii", permutationMatrix=np.eye(3), type=False,
                        rotate=12.0, curCoords=np.array([[1.0, 2, 3]]), clip=np.array([[1.0, 2]]))
    savemat(str(tmp_path / "Anatomy" / "vol.mat"), {"base": sidecar})
    b = _cur(load_anat(view, "vol.nii")[0])
    assert b.name == "vol" and b.rotate == 12 and b.curCoords.tolist() == [[1, 2, 3]]
    assert b.clip.tolist() == [[1, 2]] and b.originalOrient == "LPI"
    np.testing.assert_array_equal(b.xformFromOriginal, np.eye(4))


def test_default_extension_and_errors(view, tmp_path, warnings_log):
    _write(tmp_path / "Anatomy" / "a.img", np.zeros((3, 3, 3), np.float32), np.eye(4))
    v, _ = load_anat(view, "a")                       # niftiFileExtension default '.img'
    assert view_get(v, "baseNames") == ["a"]
    load_anat(view, "a.txt")
    assert "File type .txt is not a valid" in warnings_log[-1]
    load_anat(view, "missing.nii")
    assert "not found" in warnings_log[-1]
    v, p = load_anat(view)                            # dialog -> cancel (no GUI)
    assert view_get(v, "baseNames") == ["a"] and p == ""


def test_no_sform_and_no_qform_warnings(view, tmp_path, warnings_log):
    _write(tmp_path / "Anatomy" / "n.nii", np.zeros((3, 3, 3), np.float32), np.eye(4), sform=None)
    load_anat(view, "n.nii")
    assert any("No base coordinate frame" in w for w in warnings_log)
    p = tmp_path / "Anatomy" / "z.nii"
    h = nifti.write_nifti(str(p), np.zeros((3, 3, 3), np.float32), None, "float32")
    hdr = nifti.read_header(str(p))
    assert hdr.qform_code == 0
    b = _cur(load_anat(view, "z.nii")[0])
    assert any("Missing qform" in w for w in warnings_log)
    assert b.name == "z" and b.data.shape == (3, 3, 3)


def test_list_of_files_and_explicit_path(view, tmp_path):
    d = tmp_path / "elsewhere"
    d.mkdir()
    for n in ("b1", "b2"):
        _write(d / f"{n}.nii", np.zeros((2, 3, 4), np.float32), np.eye(4))
    v, p = load_anat(view, ["b1.nii", "b2.nii"], str(d))
    assert view_get(v, "baseNames") == ["b1", "b2"] and view_get(v, "curBase") == 2 and p == str(d)


# ---------------------------------------------------------------------------- 4-D
def _write_4d(tmp_path):
    rng = np.random.default_rng(3)
    d = rng.standard_normal((4, 5, 3, 6)).astype(np.float32)
    d[0, 0, 0, :2] = np.nan
    d[1, 1, 1, :] = np.nan
    return _write(tmp_path / "Anatomy" / "ts.nii", d, np.diag([2.0, 2, 3, 1]), pixdim=(2, 2, 3, 1.5)), d


def test_nanmean_frames_matches_full_load(tmp_path):
    os.makedirs(tmp_path / "Anatomy")
    p, d = _write_4d(tmp_path)
    vol, hdr = _load_nanmean_frames(p)
    full, fhdr = mlrimage.image_load(p)
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        ref = np.nanmean(full, axis=3)
    np.testing.assert_allclose(vol, ref, rtol=1e-14, equal_nan=True)
    assert np.isnan(vol[1, 1, 1]) and not np.isnan(vol[0, 0, 0])
    assert list(hdr.keys()) == list(fhdr.keys())
    for k in ("dim", "nDim", "pixdim", "qform", "sform", "type", "ext"):
        np.testing.assert_array_equal(np.asarray(hdr[k]), np.asarray(fhdr[k]), err_msg=k)


@pytest.mark.parametrize("frame", [0, 2])
def test_4d_mean_or_frame(view, tmp_path, monkeypatch, frame):
    p, d = _write_4d(tmp_path)
    asked = []

    def ask(q, choices=None, default=None):
        asked.append(default)
        return {"frameNum": frame} if isinstance(default, dict) and "frameNum" in default else default
    monkeypatch.setattr(mlr, "ask", ask)
    b = _cur(load_anat(view, "ts.nii")[0])
    assert {"frameNum": 0} in asked                   # MATLAB's preselected answer: the mean
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning) if frame == 0 else _nullctx():
        ref = np.nanmean(d.astype(float), axis=3) if frame == 0 else d[:, :, :, frame - 1].astype(float)
    np.testing.assert_allclose(b.data, ref, rtol=1e-12, equal_nan=True)
    assert b.hdr.dim.ravel().tolist() == [3, 4, 5, 3, 0, 0, 0, 0]
    assert b.hdr.pixdim.ravel()[4] == pytest.approx(1.5)       # TR kept (MATLAB quirk)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_4d_cancel(view, tmp_path, monkeypatch):
    _write_4d(tmp_path)
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: None)
    v, _ = load_anat(view, "ts.nii")
    assert view_get(v, "numberofBaseVolumes") == 0


# ---------------------------------------------------------------------------- flats
def test_flat_uses_permutation_matrix_not_orient(view, tmp_path):
    q = _ria_qform((1.0, 1.0, 1.0))
    _write(tmp_path / "Anatomy" / "flat.hdr", np.arange(42, dtype=np.float32).reshape(6, 7), q)
    sidecar = MatStruct(data=None, hdr=None, name="flat", permutationMatrix=np.eye(3), type=1.0,
                        rotate=33.0, coordMap=None)
    savemat(str(tmp_path / "Anatomy" / "flat.mat"), {"base": sidecar})
    b = _cur(load_anat(view, "flat.hdr")[0])
    assert b.type == 1 and b.data.shape == (6, 7) and b.rotate == 33
    assert b.originalOrient is None and b.xformFromOriginal is None
    from mrpytools.core.xforms import get_permutation_matrix
    np.testing.assert_allclose(b.permutationMatrix, get_permutation_matrix(b.hdr)[0])
    assert b.hdr.dim.ravel().tolist() == [3, 6, 7, 1, 0, 0, 0, 0]


# ---------------------------------------------------------------------------- example session
@pytest.fixture(scope="module")
def stored_bases(session_dir):
    lv, _ = session_io.load_last_view(session_dir)
    return {b.name: b for b in as_list(lv.baseVolumes)}


@pytest.fixture
def session_view(session_dir):
    open_session(session_dir)
    v = new_view()
    yield v
    mlr.reset()


def _assert_struct_close(a, b, skip=()):
    assert list(a.keys()) == list(b.keys())
    for k in b.keys():
        if k in skip:
            continue
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), rtol=0,
                                       atol=1e-10, equal_nan=True, err_msg=k)
        elif isinstance(x, float) or isinstance(y, float):
            assert x == pytest.approx(y, abs=1e-10), k
        else:
            assert x == y, k


@pytest.mark.session
def test_session_tseries_mean_matches_matlab_base(session_view, session_dir, stored_bases, monkeypatch):
    """The 'tseries-<date>-<time>' base in mrLastView.mat (the file of that name in the Averages
    group's TSeries) was made by MATLAB loadAnat (4-D, frameNum = 0 -> mean). Python must give
    the same data, orientation and header."""
    tseries = os.path.join(session_dir, "Averages", "TSeries")
    name = os.path.splitext(_example_data.find_name(tseries, "tseries-*.hdr"))[0]
    ref = stored_bases[name]
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: d)        # accept the defaults
    v, _ = load_anat(session_view, name + ".hdr", tseries)
    b = _cur(v)
    assert b.data.shape == ref.data.shape == (168, 54, 204)
    np.testing.assert_allclose(b.data, ref.data, rtol=1e-12, atol=0)
    assert b.originalOrient == ref.originalOrient == "RIA"
    np.testing.assert_array_equal(b.xformFromOriginal, ref.xformFromOriginal)
    np.testing.assert_array_equal(b.curCoords, ref.curCoords)
    np.testing.assert_array_equal(b.permutationMatrix, ref.permutationMatrix)
    assert b.rotate == ref.rotate                       # from the sidecar .mat
    np.testing.assert_array_equal(b.clip, ref.clip)
    _assert_struct_close(b.hdr, ref.hdr)


@pytest.mark.session
def test_session_flat_and_surface(session_view, session_dir, stored_bases):
    # the left Rad45 flat and the right white-matter surface, named as their files in Anatomy
    anatomy = os.path.join(session_dir, "Anatomy")
    for pattern, btype in (("*_left_WM_Flat_77_44_114_Rad45.hdr", 1), ("*_right_WM.hdr", 2)):
        name, ext = os.path.splitext(_example_data.find_name(anatomy, pattern))
        b = _cur(load_anat(session_view, name + ext)[0])
        ref = stored_bases[name]
        assert b.name == name and b.type == btype
        # the stored surface curvature is the double from the import; the file holds float32
        np.testing.assert_allclose(b.data, ref.data, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(b.permutationMatrix, np.eye(3))
        assert b.rotate == ref.rotate
        for k in ("coords", "innerCoords", "outerCoords"):
            np.testing.assert_array_equal(b.coordMap[k], ref.coordMap[k], err_msg=k)
        # header comes from the file itself (MATLAB's stored one is the canonical volume's)
        assert b.hdr.dim.ravel()[0] == 3 and b.hdr.sform_code == 1


@pytest.mark.session
def test_session_volume_anatomy(session_view, session_dir):
    path = os.path.join(session_dir, "Anatomy", "anat01_mr_0050.nii")
    raw, rh = nifti.read_nifti(path)
    b = _cur(load_anat(session_view, "anat01_mr_0050.nii")[0])
    assert b.name == "anat01_mr_0050" and b.originalOrient == "AIL"
    assert b.data.shape == (224, 320, 320)
    assert b.curCoords.tolist() == [[112, 160, 160]] and b.rotate == 0     # sidecar rotate kept
    xf = b.xformFromOriginal
    rng = np.random.default_rng(0)
    for idx in zip(*(rng.integers(0, n, 50) for n in b.data.shape)):
        src = tuple(int(round(c)) for c in (xf @ [*idx, 1.0])[:3])
        assert b.data[idx] == raw[src]
        np.testing.assert_allclose(b.hdr.qform44 @ [*idx, 1], rh.qform44 @ [*src, 1], atol=1e-3)
        np.testing.assert_allclose(b.hdr.sform44 @ [*idx, 1], rh.sform44 @ [*src, 1], atol=1e-3)
    np.testing.assert_array_equal(b.hdr.pixdim, rh.pixdim)                 # MATLAB quirk


def test_absolute_name_joined_like_fullfile(view, tmp_path, warnings_log):
    p = _write(tmp_path / "abs.nii", np.zeros((2, 3, 4), np.float32), np.eye(4))
    v, _ = load_anat(view, p)          # MATLAB fullfile(anatomyDir, '/abs/...') -> not found
    assert view_get(v, "numberofBaseVolumes") == 0 and "not found" in warnings_log[-1]
