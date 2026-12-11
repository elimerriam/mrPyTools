"""The FreeSurfer import: readers, freeSurfer2off, saveVFF, writeOFF, mri_convert, the driver.

Two kinds of test:

* synthetic ones, with the files written by the small writers below (FreeSurfer surfaces and
  curvature, MGH/MGZ volumes, and the bytes MATLAB's freeSurfer2off and saveVFF produce). They
  check the ports against the MATLAB source -- and only that: everything about mri_convert is
  checked against *this module's reading* of FreeSurfer's conventions, which is unverified;
* real-data ones (marked ``session``), which compare with the files MATLAB's
  mlrImportFreeSurfer wrote into the 7T subject's surfRelax folder. They skip unless a local copy
  of the subject (surf/, mri/T1.mgz, surfRelax/) is at ``MRPY_TEST_FREESURFER``
  (tests/_example_data.py). Never point that at the NFS original (HANDOFF.md).
  On a mismatch they say what kind it is (a constant vertex shift and the volumeSize it implies,
  a voxel shift of the volume, edge slices only, header fields), which is what settles the
  conventions marked UNVERIFIED in src/mrpytools/io/freesurfer.py.
"""

import glob
import gzip
import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools.io import freesurfer as fs
from mrpytools.io import nifti as nifti_io
from mrpytools.io.matfile import MatStruct
from mrpytools.io.mlrimage import read_nifti_header
from mrpytools.io.surface import load_surf_off, load_vff, world2array, xform_surface_world2array

LIA = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])   # columns: i, j, k axes


# ----------------------------------------------------------------------- synthetic writers
def _write_fs_surf(path, vtcs, faces0, stamp=b"created by test on Tue Nov 24 2026",
                   volume_info=True):
    """A FreeSurfer triangle file as FreeSurfer writes it (big endian, 0-based faces), with the
    volume-geometry block recent versions append (readers must ignore it)."""
    with open(path, "wb") as f:
        f.write(bytes([0xFF, 0xFF, 0xFE]))
        f.write(stamp + b"\n\n")
        f.write(np.asarray([len(vtcs), len(faces0)], dtype=">i4").tobytes())
        f.write(np.asarray(vtcs, dtype=">f4").tobytes())
        f.write(np.asarray(faces0, dtype=">i4").tobytes())
        if volume_info:
            f.write(np.asarray([2, 0, 20], dtype=">i4").tobytes())
            f.write(b"valid = 1  # volume info valid\nfilename = ../mri/filled.mgz\n"
                    b"volume = 256 256 256\nvoxelsize = 1 1 1\n")


def _int3(values):
    v = np.asarray(values, dtype=np.int64).ravel()
    return np.column_stack([(v >> 16) & 255, (v >> 8) & 255, v & 255]).astype(np.uint8).tobytes()


def _write_fs_quad(path, vtcs, quads0):
    with open(path, "wb") as f:
        f.write(bytes([0xFF, 0xFF, 0xFF]))
        f.write(_int3([len(vtcs), len(quads0)]))
        f.write(np.round(np.asarray(vtcs) * 100).astype(">i2").tobytes())
        f.write(_int3(quads0))


def _write_fs_curv(path, values, fnum, old=False):
    with open(path, "wb") as f:
        if old:
            f.write(_int3([len(values), fnum]))
            f.write(np.round(np.asarray(values) * 100).astype(">i2").tobytes())
        else:
            f.write(bytes([0xFF, 0xFF, 0xFF]))
            f.write(np.asarray([len(values), fnum, 1], dtype=">i4").tobytes())
            f.write(np.asarray(values, dtype=">f4").tobytes())


def _write_mgh(path, data, delta, mdc, c_ras, mtype=0, mr_parms=(2300.0, 0.15, 3.0, 900.0),
               ras_good=1, compress=True):
    """An MGH volume (gzip-compressed for .mgz): 284-byte big-endian header, column-major data,
    then the optional [tr flip te ti fov] block. ``mdc`` has the axis direction cosines as
    columns; the file stores them as x_r x_a x_s y_r ..."""
    data = np.asarray(data)
    dims = list(data.shape) + [1] * (4 - data.ndim)
    dt = {0: ">u1", 1: ">i4", 3: ">f4", 4: ">i2", 10: ">u2"}[mtype]
    hdr = np.asarray([1] + dims + [mtype, 0], dtype=">i4").tobytes()
    hdr += np.asarray([ras_good], dtype=">i2").tobytes()
    hdr += np.asarray(delta, dtype=">f4").tobytes()
    hdr += np.asarray(mdc, dtype=float).T.astype(">f4").tobytes()
    hdr += np.asarray(c_ras, dtype=">f4").tobytes()
    hdr += b"\x00" * (284 - len(hdr))
    body = hdr + data.astype(dt).tobytes(order="F")
    if mr_parms is not None:
        body += np.asarray(list(mr_parms) + [256.0], dtype=">f4").tobytes()
    with (gzip.open if compress else open)(path, "wb") as f:
        f.write(body)


def _off_bytes(vtcs, tris0):
    """What MATLAB's freeSurfer2off/writeOFF fwrite: 'OFF BINARY\\n', int32 [Nv Nt 0], float32
    vertices, int32 [3 i j k 0] per face, big endian."""
    tris0 = np.asarray(tris0)
    faces = np.column_stack([np.full(len(tris0), 3), tris0, np.zeros(len(tris0))])
    return (b"OFF BINARY\n" + np.asarray([len(vtcs), len(tris0), 0], dtype=">i4").tobytes()
            + np.asarray(vtcs, dtype=">f4").tobytes() + faces.astype(">i4").tobytes())


def _vox2ras(n, delta, mdc, c_ras):
    """FreeSurfer's vox2ras for an n^3 volume: the centre voxel n/2 sits at c_ras."""
    m = np.eye(4)
    m[:3, :3] = np.asarray(mdc) * delta
    m[:3, 3] = np.asarray(c_ras) - m[:3, :3] @ np.full(3, n / 2)
    return m


def _f32(x):
    return np.asarray(x, dtype=np.float32).astype(float)


def _lia_as_ras_from_1(data):
    """An LIA volume's voxels in RAS order, without each flipped axis' first slice: what the
    RAS volume holds at [1:, :, 1:] under the centre-at-n/2 rule (x flipped, y <- k, z <- j
    flipped; input slices 0 of i and j are the ones dropped)."""
    return data[::-1][:-1].transpose(0, 2, 1)[:, :, ::-1][:, :, :-1]


# ------------------------------------------------------------------------------- readers
def test_fread3(tmp_path):
    p = tmp_path / "b"
    p.write_bytes(bytes([0x01, 0x02, 0x03, 0xFF, 0xFF, 0xFE]))
    with open(p, "rb") as f:
        assert fs.freesurfer_fread3(f) == 0x010203
        assert fs.freesurfer_fread3(f) == fs.TRIANGLE_FILE_MAGIC_NUMBER
        with pytest.raises(ValueError):
            fs.freesurfer_fread3(f)


def test_read_surf_triangle_file(tmp_path):
    rng = np.random.default_rng(1)
    vtcs = _f32(rng.normal(0, 40, (30, 3)))
    faces0 = rng.integers(0, 30, (50, 3))
    p = str(tmp_path / "lh.white")
    _write_fs_surf(p, vtcs, faces0)
    v, f = fs.freesurfer_read_surf(p)
    assert v.dtype == float and f.dtype == float
    assert np.array_equal(v, vtcs)
    assert np.array_equal(f, faces0 + 1)                    # 1-based, as in MATLAB


def test_read_surf_quad_file(tmp_path):
    vtcs = np.array([[1.25, -2.5, 3.0], [10.0, 20.0, -30.01], [0.0, 0.5, 1.0], [7.0, 8.0, 9.0]])
    quads0 = np.array([[0, 1, 2, 3], [3, 2, 1, 70000]])      # a 3-byte index above 2^16
    p = str(tmp_path / "lh.orig.quad")
    _write_fs_quad(p, vtcs, quads0)
    v, f = fs.freesurfer_read_surf(p)
    assert np.allclose(v, np.round(vtcs * 100) / 100)       # int16 hundredths of a mm
    assert np.array_equal(f, quads0 + 1)


def test_read_surf_rejects_other_magic_numbers(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(bytes([0xFF, 0xFF, 0xFD]) + b"\x00" * 20)  # FreeSurfer's newer float quads
    with pytest.raises(ValueError, match="unknown magic number"):
        fs.freesurfer_read_surf(str(p))


@pytest.mark.parametrize("old", [False, True])
def test_read_curv(tmp_path, old):
    values = np.array([0.125, -0.5, 1.75, -2.0, 0.0])
    p = str(tmp_path / "lh.curv")
    _write_fs_curv(p, values, fnum=7, old=old)
    curv, fnum = fs.freesurfer_read_curv(p)
    assert fnum == 7 and curv.shape == (5,)
    assert np.allclose(curv, np.round(values * 100) / 100 if old else values, atol=0, rtol=0)


@pytest.mark.parametrize("compress", [True, False])
def test_load_mgh(tmp_path, compress):
    rng = np.random.default_rng(2)
    data = rng.integers(0, 255, (6, 8, 10)).astype(np.uint8)
    delta = _f32([0.7, 0.7, 0.7])
    c_ras = _f32([2.2, 27.5, 13.9])
    p = str(tmp_path / ("T1.mgz" if compress else "T1.mgh"))
    _write_mgh(p, data, delta, LIA, c_ras, compress=compress)
    mgh = fs.load_mgh(p)
    assert mgh.vol.dtype == np.uint8 and np.array_equal(mgh.vol, data)
    assert np.array_equal(mgh.volsz, [6, 8, 10, 1])
    assert np.array_equal(mgh.delta, delta) and np.array_equal(mgh.Pxyz_c, c_ras)
    assert np.array_equal(mgh.Mdc, LIA)
    # load_mgh.m: M = [Mdc*D, Pxyz_c - Mdc*D*[ndim1/2 ndim2/2 ndim3/2]']
    want = np.eye(4)
    want[:3, :3] = LIA * delta
    want[:3, 3] = c_ras - want[:3, :3] @ np.array([3.0, 4.0, 5.0])
    assert np.allclose(mgh.M, want, atol=1e-12)
    assert np.allclose(mgh.mr_parms, _f32([2300.0, 0.15, 3.0, 900.0, 256.0]))
    head = fs.load_mgh(p, header_only=True)
    assert head.vol is None and np.allclose(head.M, mgh.M)


def test_load_mgh_other_types_frames_and_no_ras(tmp_path):
    data = np.arange(2 * 3 * 4 * 2, dtype=np.int16).reshape(2, 3, 4, 2) - 20
    p = str(tmp_path / "f.mgz")
    _write_mgh(p, data, [2, 3, 4], np.eye(3), [0, 0, 0], mtype=4, ras_good=0, mr_parms=None)
    mgh = fs.load_mgh(p)
    assert mgh.vol.shape == (2, 3, 4, 2) and np.array_equal(mgh.vol, data)
    assert mgh.mr_parms is None
    # no RAS information: FreeSurfer's default coronal (LIA) geometry, 1 mm, centred at 0
    assert np.array_equal(mgh.delta, [1, 1, 1]) and np.array_equal(mgh.Mdc, LIA)
    assert np.allclose(mgh.M @ [1.0, 1.5, 2.0, 1.0], [0, 0, 0, 1])   # voxel dims/2 at 0
    p2 = str(tmp_path / "g.mgz")
    _write_mgh(p2, np.ones((2, 2, 2), np.float32) * 1.5, [1, 1, 1], LIA, [0, 0, 0], mtype=3)
    assert fs.load_mgh(p2).vol.dtype == np.float32


# ------------------------------------------------------------------ freeSurfer2off / writeOFF
def _surf_files(tmp_path, n=40, seed=3):
    rng = np.random.default_rng(seed)
    vtcs = _f32(rng.normal(0, 50, (n, 3)))
    faces0 = rng.integers(0, n, (2 * n, 3))
    p = str(tmp_path / "lh.smoothwm")
    _write_fs_surf(p, vtcs, faces0)
    return p, vtcs, faces0


def test_freesurfer2off_writes_matlabs_bytes(tmp_path):
    p, vtcs, faces0 = _surf_files(tmp_path)
    volume_size, pixel_size = [256.0, 256.0, 256.0], [float(np.float32(0.7))] * 3
    out = str(tmp_path / "x_left_WM.off")
    fs.freesurfer2off(p, out, volume_size, pixel_size)
    # MATLAB: vertices' - 1, then + pixelSize(k)*volumeSize(k)/2, in double; fwrite float32
    world = vtcs - 1
    for k in range(3):
        world[:, k] = world[:, k] + pixel_size[k] * volume_size[k] / 2
    with open(out, "rb") as f:
        assert f.read() == _off_bytes(world, faces0)
    surf = load_surf_off(out)
    assert np.array_equal(surf.tris, faces0 + 1)


def test_freesurfer2off_defaults(tmp_path):
    p, vtcs, faces0 = _surf_files(tmp_path)
    out = str(tmp_path / "d.off")
    fs.freesurfer2off(p, out)                               # [176 256 256], [1 1 1]
    surf = load_surf_off(out)
    assert np.array_equal(surf.vtcs, _f32(vtcs - 1 + np.array([88.0, 128.0, 128.0])))


def test_load_surf_freesurfer_is_the_off_file_without_the_file(tmp_path):
    p, _, _ = _surf_files(tmp_path)
    out = str(tmp_path / "s.off")
    fs.freesurfer2off(p, out, [176, 256, 256], [0.8, 0.8, 0.8])
    direct = fs.load_surf_freesurfer(p, [176, 256, 256], [0.8, 0.8, 0.8])
    via_file = load_surf_off(out)
    for field in ("Nvtcs", "Ntris", "Nedges", "vtcs", "tris"):
        assert np.array_equal(direct[field], via_file[field]), field


def test_freesurfer2off_refuses_quadrangle_surfaces(tmp_path):
    p = str(tmp_path / "lh.quad")
    _write_fs_quad(p, np.zeros((4, 3)), np.array([[0, 1, 2, 3]]))
    with pytest.raises(ValueError, match="quadrangle"):
        fs.freesurfer2off(p, str(tmp_path / "q.off"))


def test_write_off_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    vtcs = _f32(rng.uniform(0, 200, (10, 3)))
    tris0 = rng.integers(0, 10, (12, 3))
    src = tmp_path / "a.off"
    src.write_bytes(_off_bytes(vtcs, tris0))
    surf = load_surf_off(str(src))
    fs.write_off(surf, str(tmp_path / "b.surface"))         # extension forced to .off
    assert (tmp_path / "b.off").read_bytes() == src.read_bytes()
    # after xformSurfaceWorld2Array the original (world) vertices are what is written
    hdr = MatStruct(pixdim=np.array([[1.0, 0.7, 0.7, 0.7, 0.0, 1.0, 1.0, 1.0]]))
    xform_surface_world2array(surf, hdr)
    fs.write_off(surf, str(tmp_path / "c.off"))
    assert (tmp_path / "c.off").read_bytes() == src.read_bytes()


# ----------------------------------------------------------------------------------- saveVFF
def test_save_vff_matches_saveVFF(tmp_path):
    data = np.array([0.5, -1.2345, 0.0, 1.0, -0.25, 1e-3])
    p = str(tmp_path / "x_left_Curv.vff")
    fs.save_vff(p, data)
    scale = 1.2345 / 32767
    header = ("ncaa\nrank=3;\ntype=raster;\nformat=slice;\nsize=1 1 6;\n"
              "origin=-1.000000 -1.000000 -0.000000;\nextent=0 0 5;\n"
              "aspect=1.000000 1.000000 1.000000;\nbands=1;\nbits=16;\n"
              "value=32767 0.000038;\nbyte_order=big_endian;\n"
              "data_origin=left_anterior_superior;\ndata_order=yzx;\n\x0c\n")
    stored = np.floor(data / scale + 32767 + 0.5)            # no exact halves in this data
    with open(p, "rb") as f:
        assert f.read() == header.encode() + stored.astype(">u2").tobytes()
    # loadVFF decodes (v - (65535 - 32767)) * 0.000038: MATLAB's six-decimal scale and its
    # off-by-one offset, both kept so the files are MATLAB's
    back, hdr = load_vff(p)
    assert np.allclose(back, (stored - 32768) * 0.000038, atol=1e-12)
    assert np.array_equal(np.ravel(hdr["size"]), [1, 1, 6])


def test_save_vff_all_zero(tmp_path):
    p = str(tmp_path / "z.vff")
    fs.save_vff(p, np.zeros(3))                              # scale 0: NaNs, written as 0
    raw = open(p, "rb").read()
    assert b"value=32767 0.000000;\n" in raw
    assert raw.endswith(b"\x0c\n" + b"\x00" * 6)


# ------------------------------------------------------------------------------ mri_convert
def _lia_volume(tmp_path, n=8, delta=0.7, c_ras=(2.2, 27.5, 13.9), seed=5, name="T1.mgz"):
    rng = np.random.default_rng(seed)
    data = rng.integers(1, 255, (n, n, n)).astype(np.uint8)  # no zeros: empty slices show
    delta, c_ras = _f32([delta] * 3), _f32(c_ras)
    p = str(tmp_path / name)
    _write_mgh(p, data, delta, LIA, c_ras)
    return p, data, delta, c_ras


def test_reorient_to_ras_keeps_dims_sizes_and_centre(tmp_path):
    p, data, delta, c_ras = _lia_volume(tmp_path)
    n = data.shape[0]
    ras = fs.mri_reorient_ras(fs.load_mgh(p))
    assert ras.vol.shape == (n, n, n) and ras.vol.dtype == np.uint8
    # the template: RAS direction cosines, same voxel sizes, voxel n/2 at the same c_ras
    assert np.allclose(ras.M, _vox2ras(n, delta[0], np.eye(3), c_ras), atol=1e-12)
    # every output voxel holds the input voxel at the same scanner position ...
    src_m = _vox2ras(n, delta[0], LIA, c_ras)
    ijk = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    src = np.linalg.solve(src_m, ras.M @ np.c_[ijk, np.ones(len(ijk))].T)[:3].T
    src = np.rint(src).astype(int)
    inside = np.all((src >= 0) & (src < n), axis=1)
    got = ras.vol[tuple(ijk.T)]
    assert np.array_equal(got[inside], data[tuple(src[inside].T)])
    # ... and voxels that fall outside the input are 0: with the centre at n/2 an axis that
    # is flipped (x: L->R, z: I->S) loses one slice -- output slice 0, input slice 0
    assert np.all(got[~inside] == 0)
    assert not ras.vol[0].any() and not ras.vol[:, :, 0].any()
    assert ras.vol[1:, :, 1:].all() and ras.vol[:, 0, :][1:, 1:].all()
    assert np.array_equal(ras.vol[1:, :, 1:], _lia_as_ras_from_1(data))


def test_reorient_ras_input_is_unchanged(tmp_path):
    data = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)
    p = str(tmp_path / "r.mgz")
    _write_mgh(p, data, [1, 1, 1], np.eye(3), [1, 2, 3])
    ras = fs.mri_reorient_ras(fs.load_mgh(p))
    assert np.array_equal(ras.vol, data) and np.allclose(ras.M, fs.load_mgh(p).M)


def test_reorient_odd_dims(tmp_path):
    p, data, delta, c_ras = _lia_volume(tmp_path, n=7)
    ras = fs.mri_reorient_ras(fs.load_mgh(p))
    # centre 3.5: a flipped axis maps output i to input 7 - i, an integer again
    assert np.allclose(ras.M, _vox2ras(7, delta[0], np.eye(3), c_ras), atol=1e-12)
    assert np.array_equal(ras.vol[1:, :, 1:], _lia_as_ras_from_1(data))


def test_reorient_refuses_oblique_or_anisotropic_volumes(tmp_path):
    c, s = np.cos(0.1), np.sin(0.1)
    oblique = LIA @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p = str(tmp_path / "o.mgz")
    _write_mgh(p, np.ones((4, 4, 4), np.uint8), [1, 1, 1], oblique, [0, 0, 0])
    with pytest.raises(NotImplementedError):
        fs.mri_reorient_ras(fs.load_mgh(p))
    p2 = str(tmp_path / "a.mgz")
    _write_mgh(p2, np.ones((4, 4, 4), np.uint8), [1, 1, 1.5], LIA, [0, 0, 0])
    with pytest.raises(NotImplementedError):
        fs.mri_reorient_ras(fs.load_mgh(p2))


def test_mri_extract_and_the_crop_options(tmp_path):
    p, data, delta, c_ras = _lia_volume(tmp_path, n=8)
    ras = fs.mri_reorient_ras(fs.load_mgh(p))
    sub = fs.mri_extract(ras, 2, 1, 0, 4, 6, 8)
    assert np.array_equal(sub.vol, ras.vol[2:6, 1:7, 0:8])
    # every voxel keeps its scanner coordinate
    assert np.allclose(sub.M @ [0, 0, 0, 1], ras.M @ [2, 1, 0, 1])
    assert np.allclose(sub.M[:3, :3], ras.M[:3, :3])
    assert np.allclose(sub.M @ [2, 3, 4, 1], np.r_[sub.Pxyz_c, 1])   # c_ras at dims/2
    # --cropsize 4 6 8 --crop 4 4 4: start at crop - cropsize/2 (C integer division)
    out = str(tmp_path / "c.nii")
    hdr = fs.mri_convert(p, out, cropsize=[4, 6, 8], crop=[4, 4, 4])
    vol, _ = nifti_io.read_nifti(out, prec="native")
    assert np.array_equal(vol, ras.vol[2:6, 1:7, 0:8])
    assert np.allclose(hdr.sform44, sub.M, atol=1e-5)
    # odd sizes: 5/2 and 7/2 are 2 and 3 in C, so --cropsize 5 6 7 --crop 4 4 4 starts at 2 1 1
    out2 = str(tmp_path / "c2.nii")
    fs.mri_convert(p, out2, cropsize=[5, 6, 7], crop=[4, 4, 4])
    vol2, _ = nifti_io.read_nifti(out2, prec="native")
    assert np.array_equal(vol2, ras.vol[2:7, 1:7, 1:8])
    # a window past the edge is clipped (never padded) and the geometry follows the clip
    big = fs.mri_extract(ras, -2, 3, 0, 12, 12, 3)
    assert big.vol.shape == (8, 5, 3) and np.array_equal(big.volsz, [8, 5, 3, 1])
    assert np.allclose(big.M @ [0, 0, 0, 1], ras.M @ [0, 3, 0, 1])
    assert np.allclose(np.r_[big.Pxyz_c, 1], big.M @ [4, 2.5, 1.5, 1])
    with pytest.raises(ValueError):
        fs.mri_extract(ras, 8, 0, 0, 2, 2, 2)


@pytest.mark.parametrize("ext", [".nii", ".img"])
def test_mri_write_nifti(tmp_path, ext):
    p, data, delta, c_ras = _lia_volume(tmp_path, n=8)
    ras = fs.mri_reorient_ras(fs.load_mgh(p))
    out = str(tmp_path / ("v" + ext))
    fs.mri_write_nifti(ras, out)
    if ext == ".img":
        assert os.path.isfile(str(tmp_path / "v.hdr"))
    h = nifti_io.read_header(out)
    assert h.endian == "l" and h.datatype == 2 and h.bitpix == 8
    assert np.array_equal(np.ravel(h.dim), [3, 8, 8, 8, 0, 0, 0, 0])    # as MATLAB's file
    assert h.dim_info == 32 and h.scl_slope == 1
    assert np.array_equal(np.ravel(h.pixdim), _f32([1.0, delta[0], delta[0], delta[0],
                                                    2.3, 1.0, 1.0, 1.0]))     # TR 2300 ms
    assert h.qform_code == 1 and h.sform_code == 1 and h.xyzt_units == 10
    assert h.vox_offset == (352 if ext == ".nii" else 0)
    assert h.magic == ("n+1\x00" if ext == ".nii" else "ni1\x00")
    assert np.allclose(h.sform44, ras.M, atol=1e-5) and np.allclose(h.qform44, ras.M, atol=1e-5)
    vol, _ = nifti_io.read_nifti(out, prec="native")
    assert vol.dtype == np.uint8 and np.array_equal(vol, ras.vol)
    if ext == ".nii":                                       # 4 zero extension bytes
        assert open(out, "rb").read()[348:352] == b"\x00" * 4


# ---------------------------------------------------------------------- mlrImportFreeSurfer
def _make_subject(root, n=16, delta=1.0, c_ras=(3.0, -5.0, 7.0), name="ab12", vertices=None):
    """A FreeSurfer subject directory: surf/{lh,rh}.{smoothwm,pial,inflated,curv}, mri/T1.mgz."""
    subj = root / name
    (subj / "surf").mkdir(parents=True)
    (subj / "mri").mkdir()
    rng = np.random.default_rng(6)
    data = rng.integers(1, 200, (n, n, n)).astype(np.uint8)
    _write_mgh(str(subj / "mri" / "T1.mgz"), data, _f32([delta] * 3), LIA, _f32(c_ras))
    surfaces = {}
    for k, (hemi, sname) in enumerate((h, s) for h in ("lh", "rh")
                                      for s in ("smoothwm", "pial", "inflated")):
        v = _f32(rng.normal(0, 20, (12, 3))) if vertices is None else _f32(vertices)
        f0 = rng.integers(0, len(v), (20, 3))
        _write_fs_surf(str(subj / "surf" / f"{hemi}.{sname}"), v, f0)
        surfaces[hemi, sname] = (v, f0)
    curvs = {}
    for hemi in ("lh", "rh"):
        c = rng.normal(0, 0.3, len(surfaces[hemi, "smoothwm"][0]))
        _write_fs_curv(str(subj / "surf" / f"{hemi}.curv"), c, fnum=20)
        curvs[hemi] = _f32(c)
    return subj, data, surfaces, curvs


def test_import_writes_the_matlab_file_set(tmp_path):
    subj, data, surfaces, curvs = _make_subject(tmp_path, n=16, delta=0.7)
    out = tmp_path / "out"
    params = fs.mlr_import_freesurfer(str(subj), out_dir=str(out), volume_crop_size=[8, 12, 12],
                                      default_params=True)
    assert params.baseName == "ab12" and params.freeSurferDir == str(subj)
    assert np.array_equal(params.volumeCropSize, [[8, 12, 12]])
    names = sorted(os.listdir(out))
    assert names == sorted(["ab12_mprage_pp.hdr", "ab12_mprage_pp.img"] +
                           [f"ab12_{h}_{s}.off" for h in ("left", "right")
                            for s in ("WM", "GM", "Inf")] +
                           ["ab12_left_Curv.vff", "ab12_right_Curv.vff"])
    # the volume: reoriented, then cropped around voxel 8 (round(16/2)) to 8 x 12 x 12
    ras = fs.mri_reorient_ras(fs.load_mgh(str(subj / "mri" / "T1.mgz")))
    vol, hdr = nifti_io.read_nifti(str(out / "ab12_mprage_pp.img"), prec="native")
    assert np.array_equal(vol, ras.vol[4:12, 2:14, 2:14])
    assert np.allclose(hdr.sform44, fs.mri_extract(ras, 4, 2, 2, 8, 12, 12).M, atol=1e-5)
    # the surfaces: freeSurfer2off with volumeCropSize and the anatomy's voxel size (float32)
    pix = float(np.float32(0.7))
    for (hemi, sname), suffix in zip([(h, s) for h in ("lh", "rh")
                                      for s in ("smoothwm", "pial", "inflated")],
                                     ["WM", "GM", "Inf"] * 2):
        v, f0 = surfaces[hemi, sname]
        world = v - 1 + pix * np.array([8.0, 12.0, 12.0]) / 2
        hemi_name = "left" if hemi == "lh" else "right"
        assert (out / f"ab12_{hemi_name}_{suffix}.off").read_bytes() == _off_bytes(world, f0)
    # the curvature, negated
    for hemi, hemi_name in (("lh", "left"), ("rh", "right")):
        fs.save_vff(str(tmp_path / "want.vff"), -curvs[hemi])
        assert (out / f"ab12_{hemi_name}_Curv.vff").read_bytes() == \
            (tmp_path / "want.vff").read_bytes()


def test_import_does_not_crop_an_odd_volume(tmp_path):
    subj, data, surfaces, _ = _make_subject(tmp_path, n=15)
    out = tmp_path / "out"
    params = fs.mlr_import_freesurfer(str(subj), out_dir=str(out), nifti_ext=".nii",
                                      default_params=True)
    assert np.array_equal(params.volumeCropSize, [[15, 15, 15]])
    vol, _ = nifti_io.read_nifti(str(out / "ab12_mprage_pp.nii"), prec="native")
    assert vol.shape == (15, 15, 15)
    v, _ = surfaces["lh", "smoothwm"]
    assert np.array_equal(load_surf_off(str(out / "ab12_left_WM.off")).vtcs, _f32(v - 1 + 7.5))


def test_import_needs_surf_and_mri(tmp_path):
    (tmp_path / "s" / "surf").mkdir(parents=True)
    assert fs.mlr_import_freesurfer(str(tmp_path / "s"), default_params=True) is None
    assert not (tmp_path / "s" / "surfRelax").exists()


def test_import_without_anatomy_assumes_1mm(tmp_path):
    subj, _, surfaces, _ = _make_subject(tmp_path)
    os.remove(subj / "mri" / "T1.mgz")
    fs.mlr_import_freesurfer(str(subj), default_params=True)          # default outDir
    v, _ = surfaces["lh", "pial"]
    off = load_surf_off(str(subj / "surfRelax" / "ab12_left_GM.off"))
    assert np.array_equal(off.vtcs, _f32(v - 1 + np.array([88.0, 128.0, 128.0])))


@pytest.mark.parametrize("delta", [1.0, float(np.float32(0.7))])
def test_where_surfaces_land_in_the_volume(tmp_path, delta):
    """The whole MATLAB chain, mlrImportFreeSurfer -> importSurfaceOFF's world2array (with the
    header from mlrImageReadNiftiHeader, which sets pixdim(6:8) = 1): a vertex at the centre of
    a T1 voxel lands on that voxel of the converted volume for 1 mm voxels, and (1/d - 1) voxels
    beyond it, along +x, +y and +z, otherwise -- 0.43 voxel (0.3 mm) for 0.7 mm. freeSurfer2off
    subtracts 1 mm and world2array adds 2 mm back, where one of the two should be one voxel.
    Reproduced because the .off files must be MATLAB's; it rests on the unverified mri_convert
    centre convention, and test_real_surface_offset_in_the_volume measures it on MATLAB's files."""
    n = 16
    markers = {250: (5, 6, 7), 251: (9, 4, 10), 252: (8, 8, 8)}       # 0-based LIA voxels
    tkr = _vox2ras(n, delta, LIA, [0, 0, 0])                          # FreeSurfer's tkr vox2ras
    vertices = [(tkr @ np.r_[ijk, 1])[:3] for ijk in markers.values()]
    subj, data, _, _ = _make_subject(tmp_path, n=n, delta=delta, vertices=vertices)
    for value, ijk in markers.items():
        data[ijk] = value
    _write_mgh(str(subj / "mri" / "T1.mgz"), data, _f32([delta] * 3), LIA, _f32([3, -5, 7]))
    out = tmp_path / "out"
    fs.mlr_import_freesurfer(str(subj), out_dir=str(out), volume_crop_size=[8, 12, 12],
                             default_params=True)
    vol, _ = nifti_io.read_nifti(str(out / "ab12_mprage_pp.img"), prec="native")
    hdr = read_nifti_header(str(out / "ab12_mprage_pp.img"))
    assert np.array_equal(np.ravel(hdr.pixdim)[5:8], [1, 1, 1])
    surf = load_surf_off(str(out / "ab12_left_WM.off"))
    array = (world2array(hdr) @ np.c_[surf.vtcs, np.ones(len(surf.vtcs))].T)[:3].T
    for row, value in enumerate(markers):
        where = np.argwhere(vol == value)
        assert len(where) == 1, f"marker {value} should survive the crop exactly once"
        true_voxel = where[0] + 1                                     # 1-based
        offset = array[row] - true_voxel
        assert np.allclose(offset, 1 / np.float32(delta) - 1, atol=1e-4), offset


# ----------------------------------------------------- against what MATLAB's import produced
def _fs_subject():
    """The 7T subject's FreeSurfer folder (MRPY_TEST_FREESURFER: tests/_example_data.py) if it
    holds surf/ and surfRelax/, else None. A local copy only (HANDOFF.md: listing the NFS
    original hung the sandbox's file share)."""
    p = _example_data.data_path("MRPY_TEST_FREESURFER")
    if p and os.path.isdir(os.path.join(p, "surf")) and \
            os.path.isdir(os.path.join(p, "surfRelax")):
        return p
    return None


@pytest.fixture(scope="module")
def fs_subject():
    p = _fs_subject()
    if p is None:
        pytest.skip("FreeSurfer subject not available: set MRPY_TEST_FREESURFER to a local copy "
                    "of the 7T subject's FreeSurfer folder with surf/, mri/T1.mgz and surfRelax/ "
                    "(tests/_example_data.py)")
    return p


@pytest.fixture(scope="module")
def matlab(fs_subject):
    """What MATLAB's mlrImportFreeSurfer wrote into surfRelax/: the base name (from the file
    names, since the local copy's directory name may differ), the volume and its header, and
    the voxel size and crop size it used."""
    surfrelax = os.path.join(fs_subject, "surfRelax")
    wm = sorted(glob.glob(os.path.join(surfrelax, "*_left_WM.off")))
    if not wm:
        pytest.skip(f"no *_left_WM.off in {surfrelax}")
    base = os.path.basename(wm[0])[:-len("_left_WM.off")]
    volume = next((os.path.join(surfrelax, f"{base}_mprage_pp{e}") for e in (".nii", ".hdr")
                   if os.path.isfile(os.path.join(surfrelax, f"{base}_mprage_pp{e}"))), None)
    m = MatStruct(dir=surfrelax, base=base, volume=volume, hdr=None, ext=None,
                  pixel_size=None, crop_size=None)
    if volume is not None:
        m.hdr = nifti_io.read_header(volume)
        m.ext = ".nii" if volume.endswith(".nii") else ".img"
        m.pixel_size = [float(x) for x in np.ravel(m.hdr.pixdim)[1:4]]
        m.crop_size = [int(x) for x in np.ravel(m.hdr.dim)[1:4]]
    return m


def _need_volume(matlab):
    if matlab.volume is None:
        pytest.skip(f"no {matlab.base}_mprage_pp.nii/.hdr in surfRelax")


SURFACES = [(h, s, suffix) for h in ("lh", "rh")
            for s, suffix in (("smoothwm", "WM"), ("pial", "GM"), ("inflated", "Inf"))]


@pytest.mark.session
@pytest.mark.parametrize("hemi,fs_name,suffix", SURFACES)
def test_real_surfaces_match_matlab(fs_subject, matlab, tmp_path, hemi, fs_name, suffix):
    """freeSurfer2off of surf/<hemi>.<surface> is MATLAB's .off, byte for byte."""
    _need_volume(matlab)
    hemi_name = "left" if hemi == "lh" else "right"
    theirs = os.path.join(matlab.dir, f"{matlab.base}_{hemi_name}_{suffix}.off")
    src = os.path.join(fs_subject, "surf", f"{hemi}.{fs_name}")
    if not (os.path.isfile(theirs) and os.path.isfile(src)):
        pytest.skip(f"{src} or {theirs} missing")
    ours = fs.load_surf_freesurfer(src, matlab.crop_size, matlab.pixel_size)
    want = load_surf_off(theirs)
    assert np.array_equal(ours.tris, want.tris), "triangles differ"
    if not np.array_equal(ours.vtcs, want.vtcs):
        vertices, _ = fs.freesurfer_read_surf(src)
        d = want.vtcs - ours.vtcs
        implied = 2 * (want.vtcs - (vertices - 1)).mean(axis=0) / np.array(matlab.pixel_size)
        pytest.fail(f"vertices differ: max |diff| {np.abs(d).max():.3g}, mean diff "
                    f"{d.mean(axis=0)}; MATLAB's shift implies volumeSize {implied} "
                    f"(the volume is {matlab.crop_size}, voxel size {matlab.pixel_size})")
    out = str(tmp_path / "x.off")
    fs.freesurfer2off(src, out, matlab.crop_size, matlab.pixel_size)
    assert open(out, "rb").read() == open(theirs, "rb").read(), "same values, different bytes"


@pytest.mark.session
@pytest.mark.parametrize("hemi", ["lh", "rh"])
def test_real_curvature_matches_matlab(fs_subject, matlab, tmp_path, hemi):
    """saveVFF of the negated surf/<hemi>.curv is MATLAB's _Curv.vff, byte for byte."""
    hemi_name = "left" if hemi == "lh" else "right"
    theirs = os.path.join(matlab.dir, f"{matlab.base}_{hemi_name}_Curv.vff")
    src = os.path.join(fs_subject, "surf", f"{hemi}.curv")
    if not (os.path.isfile(theirs) and os.path.isfile(src)):
        pytest.skip(f"{src} or {theirs} missing")
    curv, _ = fs.freesurfer_read_curv(src)
    out = str(tmp_path / "c.vff")
    fs.save_vff(out, -curv)
    a, b = open(out, "rb").read(), open(theirs, "rb").read()
    if a != b:
        ha, hb = a.split(b"\x0c\n")[0], b.split(b"\x0c\n")[0]
        da = np.frombuffer(a[len(ha) + 2:], ">u2").astype(int)
        db = np.frombuffer(b[len(hb) + 2:], ">u2").astype(int)
        detail = (f"max data difference {np.abs(da - db).max()}" if da.shape == db.shape
                  else f"{da.size} values against MATLAB's {db.size}")
        pytest.fail(f"curvature file differs; headers equal: {ha == hb}; {detail}\n"
                    f"ours:   {ha!r}\nMATLAB: {hb!r}")


def _converted_like_matlab(fs_subject, matlab, tmp_path):
    """Our conversion of mri/T1.mgz with the parameters mlrImportFreeSurfer passes."""
    _need_volume(matlab)
    t1 = os.path.join(fs_subject, "mri", "T1.mgz")
    if not os.path.isfile(t1):
        pytest.skip(f"{t1} missing")
    dims = [int(x) for x in fs.load_mgh(t1, header_only=True).volsz[:3]]
    out = str(tmp_path / f"ours{matlab.ext}")
    if all(n % 2 == 0 for n in dims):
        hdr = fs.mri_convert(t1, out, cropsize=matlab.crop_size, crop=[n // 2 for n in dims])
    else:
        hdr = fs.mri_convert(t1, out)
    return out, hdr


def _best_shift(a, b, r=2, step=4):
    """The integer voxel shift s (|s| <= r) that makes b[x + s] agree best with a[x] on a
    subsampled interior, and the fraction of agreeing voxels."""
    best = (None, -1.0)
    core = tuple(slice(r, n - r, step) for n in a.shape)
    for sx in range(-r, r + 1):
        for sy in range(-r, r + 1):
            for sz in range(-r, r + 1):
                moved = tuple(slice(c.start + s, c.stop + s, step)
                              for c, s in zip(core, (sx, sy, sz)))
                frac = float(np.mean(a[core] == b[moved]))
                if frac > best[1]:
                    best = ((sx, sy, sz), frac)
    return best


@pytest.mark.session
def test_real_volume_matches_matlab(fs_subject, matlab, tmp_path):
    """The converted T1 has MATLAB's (mri_convert's) voxels and geometry."""
    out, hdr = _converted_like_matlab(fs_subject, matlab, tmp_path)
    ours, _ = nifti_io.read_nifti(out, prec="native")
    theirs, _ = nifti_io.read_nifti(matlab.volume, prec="native")
    geometry = (f"\nours sform:\n{np.round(hdr.sform44, 4)}\nMATLAB's sform:\n"
                f"{np.round(matlab.hdr.sform44, 4)}")
    assert ours.shape == theirs.shape, f"shape {ours.shape} vs MATLAB's {theirs.shape}" + geometry
    if not np.array_equal(ours, theirs):
        diff = ours.astype(int) != theirs.astype(int)
        edges = [f"{ax}{k}" for ax, n in zip("xyz", ours.shape) for k in (0, 1, n - 2, n - 1)
                 if np.take(diff, k, axis="xyz".index(ax)).any()]
        interior = diff[2:-2, 2:-2, 2:-2].sum()
        shift, frac = _best_shift(ours, theirs)
        pytest.fail(f"{diff.sum()} voxels differ (max |diff| "
                    f"{np.abs(ours.astype(int) - theirs.astype(int)).max()}), {interior} of them "
                    f"away from the edges; edge slices with differences: {edges}; best match "
                    f"with MATLAB's volume shifted by {shift} voxels ({frac:.4f} agree)" + geometry)
    assert np.abs(hdr.sform44 - matlab.hdr.sform44).max() < 1e-4, "sform differs" + geometry
    assert np.abs(hdr.qform44 - matlab.hdr.qform44).max() < 1e-4, "qform differs" + geometry


@pytest.mark.session
def test_real_volume_header_matches_matlab(fs_subject, matlab, tmp_path):
    """The other header fields mri_convert writes (descrip, its build date, cannot match).
    Lists every differing field: this is what settles the UNVERIFIED header conventions."""
    _, ours = _converted_like_matlab(fs_subject, matlab, tmp_path)
    theirs = matlab.hdr
    exact = ["sizeof_hdr", "dim_info", "dim", "intent_ps", "intent_code", "datatype", "bitpix",
             "slice_start", "vox_offset", "scl_slope", "scl_inter", "slice_end", "slice_code",
             "xyzt_units", "cal_max", "cal_min", "slice_duration", "toffset", "qform_code",
             "sform_code", "intent_name", "magic", "endian"]
    close = {"pixdim": 1e-6, "quatern_b": 1e-6, "quatern_c": 1e-6, "quatern_d": 1e-6,
             "qoffset_x": 1e-4, "qoffset_y": 1e-4, "qoffset_z": 1e-4, "srow_x": 1e-4,
             "srow_y": 1e-4, "srow_z": 1e-4}
    bad = []
    for k in exact:
        a, b = ours[k], theirs[k]
        same = a == b if isinstance(a, str) else np.array_equal(np.ravel(a), np.ravel(b))
        if not same:
            bad.append(f"{k}: ours {np.ravel(a) if not isinstance(a, str) else repr(a)} "
                       f"MATLAB {np.ravel(b) if not isinstance(b, str) else repr(b)}")
    for k, tol in close.items():
        a, b = np.ravel(ours[k]), np.ravel(theirs[k])
        if a.shape != b.shape or np.abs(a - b).max() > tol:
            bad.append(f"{k}: ours {a} MATLAB {b}")
    assert not bad, "header fields differ (MATLAB's descrip: %r)\n" % theirs.descrip.rstrip(
        "\x00") + "\n".join(bad)


@pytest.mark.session
def test_real_import_reproduces_surfrelax(fs_subject, matlab, tmp_path):
    """mlrImportFreeSurfer end to end, with MATLAB's base name, crop size and file type."""
    _need_volume(matlab)
    if not os.path.isfile(os.path.join(fs_subject, "mri", "T1.mgz")):
        pytest.skip("mri/T1.mgz missing")
    out = tmp_path / "surfRelax"
    params = fs.mlr_import_freesurfer(fs_subject, out_dir=str(out), base_name=matlab.base,
                                      volume_crop_size=matlab.crop_size, nifti_ext=matlab.ext,
                                      default_params=True)
    assert params is not None
    differing = []
    for name in sorted(os.listdir(out)):
        theirs = os.path.join(matlab.dir, name)
        if name.endswith((".off", ".vff")) and os.path.isfile(theirs):
            if (out / name).read_bytes() != open(theirs, "rb").read():
                differing.append(name)
    assert not differing, f"files differ from MATLAB's: {differing}"
    ours, _ = nifti_io.read_nifti(str(out / os.path.basename(matlab.volume)), prec="native")
    theirs, _ = nifti_io.read_nifti(matlab.volume, prec="native")
    assert ours.shape == theirs.shape and np.array_equal(ours, theirs), \
        "volume differs (see test_real_volume_matches_matlab)"


@pytest.mark.session
def test_real_surface_offset_in_the_volume(fs_subject, matlab):
    """Measured on MATLAB's own files: where importSurfaceOFF puts a white-matter vertex in the
    volume (MATLAB's .off -> world2array with mlrImageReadNiftiHeader's header) against where it
    really is (FreeSurfer's surface RAS + T1.mgz's c_ras -> MATLAB's volume sform). Predicted:
    (1/d - 1) voxels along +x, +y, +z for voxel size d -- 0.43 voxel (0.3 mm) at 0.7 mm, nothing
    at 1 mm (see test_where_surfaces_land_in_the_volume). A failure prints what it really is."""
    _need_volume(matlab)
    t1 = os.path.join(fs_subject, "mri", "T1.mgz")
    src = os.path.join(fs_subject, "surf", "lh.smoothwm")
    off = os.path.join(matlab.dir, f"{matlab.base}_left_WM.off")
    if not all(os.path.isfile(p) for p in (t1, src, off)):
        pytest.skip("T1.mgz, lh.smoothwm or the MATLAB .off missing")
    mgh = fs.load_mgh(t1, header_only=True)
    vertices, _ = fs.freesurfer_read_surf(src)
    pick = vertices[:: max(1, len(vertices) // 1000)]
    # surface RAS (tkregister) + c_ras = scanner RAS for a conformed volume
    scanner = np.c_[pick + mgh.Pxyz_c, np.ones(len(pick))]
    true_voxel = np.linalg.solve(matlab.hdr.sform44, scanner.T)[:3].T + 1          # 1-based
    surf = load_surf_off(off)
    world = surf.vtcs[:: max(1, len(vertices) // 1000)]
    hdr = read_nifti_header(matlab.volume)
    shown = (world2array(hdr) @ np.c_[world, np.ones(len(world))].T)[:3].T
    offset = shown - true_voxel
    assert np.ptp(offset, axis=0).max() < 1e-3, f"offset is not constant: {np.ptp(offset, axis=0)}"
    predicted = 1 / np.array(matlab.pixel_size) - 1
    assert np.allclose(offset.mean(axis=0), predicted, atol=1e-3), \
        f"measured offset {offset.mean(axis=0)} voxels, predicted {predicted}"


@pytest.mark.session
def test_real_import_puts_surfaces_where_freesurfer_has_them(fs_subject, matlab):
    """mrPyTools' import removes MATLAB's offset: the white-matter coordinates it stores are the
    voxels FreeSurfer's vertices really occupy (surface RAS + c_ras -> the volume's sform), and
    fix_freesurfer_offset=False gives MATLAB's, (1/d - 1) voxels further on each axis."""
    from mrpytools.io.surface import import_surface_off, surf_viewer_params
    _need_volume(matlab)
    wm = os.path.join(matlab.dir, f"{matlab.base}_left_WM.off")
    src = os.path.join(fs_subject, "surf", "lh.smoothwm")
    t1 = os.path.join(fs_subject, "mri", "T1.mgz")
    if not all(os.path.isfile(p) for p in (wm, src, t1)):
        pytest.skip("lh.smoothwm, T1.mgz or the MATLAB .off missing")
    params = surf_viewer_params(wm)
    mgh = fs.load_mgh(t1, header_only=True)
    v = np.asarray(fs.freesurfer_read_surf(src)[0], dtype=float)
    scanner = np.c_[v + np.ravel(mgh.Pxyz_c), np.ones(len(v))]
    true = np.linalg.solve(np.asarray(matlab.hdr.sform44, dtype=float), scanner.T)[:3].T + 1
    base = import_surface_off(None, params=params)
    got = np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)
    assert got.shape == true.shape
    assert np.abs(got - true).max() < 1e-3, f"max {np.abs(got - true).max():.2e} voxel"
    old = import_surface_off(None, params=params, fix_freesurfer_offset=False)
    diff = (np.asarray(old.coordMap.innerCoords, dtype=float).reshape(-1, 3) - true).mean(axis=0)
    np.testing.assert_allclose(diff, 1 / np.asarray(matlab.pixel_size, dtype=float) - 1, atol=1e-3)
