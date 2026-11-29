"""Tests for mrpytools.io.nifti (cbiReadNifti / cbiWriteNifti semantics)."""

import errno
import os
import struct

import numpy as np
import pytest

from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct


def make_hdr(qform=None, sform=None, sform_code=1.0):
    h = MatStruct()
    q = np.array([[0, 0, -2.0, 90], [-2.0, 0, 0, 100], [0, 2.5, 0, -50], [0, 0, 0, 1]]) if qform is None else qform
    h.qform44 = q
    h.sform44 = q.copy() if sform is None else sform
    h.sform_code = sform_code
    h.pixdim = np.array([[1, 2, 2, 2.5, 1.5, 0, 0, 0]], float).T
    return h


@pytest.mark.parametrize("ext", [".img", ".nii"])
def test_write_read_float32(tmp_path, ext):
    data = np.random.default_rng(0).normal(size=(5, 6, 7, 3))
    data[1, 2, 3, 0] = np.nan
    h = nifti.write_nifti(tmp_path / f"a{ext}", data, make_hdr())
    d2, h2 = nifti.read_nifti(tmp_path / f"a{ext}")
    assert d2.shape == data.shape
    assert np.allclose(d2, data.astype(np.float32), equal_nan=True)
    assert np.allclose(h2.qform44, make_hdr().qform44, atol=1e-5)
    assert np.allclose(h2.sform44, make_hdr().sform44, atol=1e-5)
    assert h2.sform_code == 1 and h2.qform_code == 1
    assert h2.dim.shape == (8, 1) and h2.dim[:5, 0].tolist() == [4, 5, 6, 7, 3]
    assert h2.vox_offset == (352 if ext == ".nii" else 0)
    assert h2.magic.startswith("n+1" if ext == ".nii" else "ni1")
    assert len(h2.descrip) == 80 and len(h2.aux_file) == 24 and len(h2.intent_name) == 16


def test_subsets(tmp_path):
    data = np.arange(4 * 5 * 6 * 7, dtype=float).reshape(4, 5, 6, 7, order="F")
    nifti.write_nifti(tmp_path / "s.img", data, make_hdr())
    d, _ = nifti.read_nifti(tmp_path / "s.img", subset=[None, None, 3, None])
    assert d.shape == (4, 5, 1, 7) and np.array_equal(d[:, :, 0, :], data[:, :, 2, :])
    d, _ = nifti.read_nifti(tmp_path / "s.img", subset=[[2, 3], 4, [5, 6], [1, 2]])
    assert np.array_equal(d, data[1:3, 3:4, 4:6, 0:2])
    d, _ = nifti.read_nifti(tmp_path / "s.img", subset=[None, None, None, 4])
    assert d.shape == (4, 5, 6) and np.array_equal(d, data[:, :, :, 3])
    with pytest.raises(ValueError):
        nifti.read_nifti(tmp_path / "s.img", subset=[None, None, 99, None])


def test_int16_nan_and_scaling(tmp_path):
    data = np.array([[[0.0, 100.0], [np.nan, -50.0]]])
    h = nifti.write_nifti(tmp_path / "i.nii", data, make_hdr(), prec="int16")
    assert h.datatype == 4
    # cbiWriteNifti sets scl_slope = max/32767 for integer types
    assert np.isclose(h.scl_slope, 100.0 / 32767)
    d, h2 = nifti.read_nifti(tmp_path / "i.nii")
    assert np.allclose(d[~np.isnan(data)], data[~np.isnan(data)], atol=h.scl_slope)
    # NaN is written as 0: convertData's first case lists 'int16' (cbiWriteNifti.m:286), so its
    # short_nan case (-32768) is never reached for int16 -- MATLAB's file reads back 0 there
    raw, _ = nifti.read_nifti(tmp_path / "i.nii", prec="native")
    assert raw.dtype == np.int16 and raw[0, 1, 0] == 0
    assert d[0, 1, 0] == 0 and not np.isnan(d).any()
    # ... a header read from an int16 file (datatype 4: matlab_datatype 'int16') too
    h3 = nifti.write_nifti(tmp_path / "j.nii", data, h2)
    assert h3.datatype == 4 and nifti.read_nifti(tmp_path / "j.nii", prec="native")[0][0, 1, 0] == 0


def test_int16_nan_only_for_prec_short(tmp_path):
    """cbiWriteNifti(f, data, hdr, 'short'): cbiCreateNiftiHeader keeps matlab_datatype 'short',
    which only the second case lists: NaN -> -32768 (short_nan, default 1), or 0 without it."""
    data = np.array([[[0.0, 100.0], [np.nan, -50.0]]])
    h = nifti.write_nifti(tmp_path / "s.nii", data, make_hdr(), prec="short")
    assert h.datatype == 4
    raw, _ = nifti.read_nifti(tmp_path / "s.nii", prec="native")
    assert raw[0, 1, 0] == -32768
    d, _ = nifti.read_nifti(tmp_path / "s.nii")
    assert np.isnan(d[0, 1, 0])                     # cbiReadNifti: -32768 -> NaN for int16
    nifti.write_nifti(tmp_path / "s0.nii", data, make_hdr(), prec="short", short_nan=False)
    assert nifti.read_nifti(tmp_path / "s0.nii", prec="native")[0][0, 1, 0] == 0


@pytest.mark.parametrize("prec", ["uint8", "int8", "uint16", "int32", "uint32", "int64",
                                  "uint64", "int"])
def test_nan_is_zero_for_every_integer_type(tmp_path, prec):
    data = np.array([[np.nan, 2.0, 5.0]])
    nifti.write_nifti(tmp_path / "n.nii", data, make_hdr(), prec=prec)
    raw, h = nifti.read_nifti(tmp_path / "n.nii", prec="native")
    assert raw.dtype.kind in "iu" and raw[0, 0] == 0


@pytest.mark.parametrize("dt", ["uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64",
                                "int64"])
def test_integer_conversion_rounds_and_saturates_exactly(dt):
    """MATLAB's double -> integer conversion (round half away from zero, saturate, NaN -> 0),
    against exact integer arithmetic, at the limits too: float(max) of int64/uint64 rounds up to
    2^63/2^64, a float beyond an integer type casts differently on different CPUs, and numpy
    2.5 refuses the Python int 2^64-1 next to an int64 array (the Mac's first run failed on
    uint64 here)."""
    import math
    import warnings
    from fractions import Fraction
    info = np.iinfo(dt)
    vals = [np.nan, -np.inf, np.inf, -1e30, 1e30, 2.0**63, 2.0**64, -2.0**63, 2.0**63 - 1024,
            2.0**64 - 2048, 1.5, -1.5, 2.5, -2.5, 0.49999999999999994, -0.4, 127.5, -128.5,
            255.5, 65535.4, 4294967295.5, 0.0]

    def exact(v):
        if math.isnan(v):
            return 0
        if math.isinf(v):
            return info.max if v > 0 else info.min
        q = math.floor(abs(Fraction(v)) + Fraction(1, 2))
        return min(max(q if v >= 0 else -q, info.min), info.max)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # no overflowing cast, no wrapped int
        got = nifti._to_int(np.array(vals), dt)
        scalar = nifti._to_int(3.7, dt)                # (the scl_slope path: 0-d in and out)
    assert got.dtype == np.dtype(dt) and got.tolist() == [exact(v) for v in vals]
    assert scalar.shape == () and int(scalar) == 4


def test_surface_width_hack(tmp_path):
    n = 70000
    curv = np.linspace(-1, 1, n).reshape(1, n)
    h = nifti.write_nifti(tmp_path / "surf.img", curv, make_hdr())
    assert h.dim[1, 0] == 3 and h.dim[2, 0] == 32767 and h.descrip.startswith("70000:")
    d, h2 = nifti.read_nifti(tmp_path / "surf.img")
    assert d.shape == (1, n) and np.allclose(d, curv.astype(np.float32))
    assert h2.dim[2, 0] == n and not h2.descrip.startswith("70000:")


def test_matlab_nan_bit_pattern(tmp_path):
    nifti.write_nifti(tmp_path / "n.img", np.array([[np.nan, 1.0]]), make_hdr())
    raw = (tmp_path / "n.img").read_bytes()
    assert struct.unpack("<I", raw[:4])[0] == 0xFFC00000


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        M = np.eye(4)
        M[:3, :3] = q @ np.diag(rng.uniform(0.5, 3, 3))
        M[:3, 3] = rng.normal(size=3) * 50
        quat, qfac, pixdim = nifti.homogeneous_to_quaternion(M)
        M2 = nifti.quaternion_to_homogeneous(quatern=quat, pixdim=pixdim, qfac=qfac, qoffset=M[:3, 3])
        assert np.allclose(M, M2, atol=1e-9)


def test_header_byte_roundtrip(tmp_path):
    data = np.ones((3, 4, 5), dtype=float)
    nifti.write_nifti(tmp_path / "b.hdr", data, make_hdr())
    raw = (tmp_path / "b.hdr").read_bytes()
    h = nifti.read_header(tmp_path / "b.hdr")
    nifti.write_header(h, tmp_path / "c.hdr")
    assert (tmp_path / "c.hdr").read_bytes() == raw


def test_header_fields_match_cbiReadNiftiHeader(tmp_path):
    nifti.write_nifti(tmp_path / "f.img", np.zeros((2, 2, 2)), make_hdr())
    h = nifti.read_header(tmp_path / "f.img")
    assert h.fieldnames[:4] == ["single_file", "hdr_name", "img_name", "endian"]
    assert h.fieldnames[-4:] == ["matlab_datatype", "is_analyze", "qform44", "sform44"]
    assert h.srow_x.shape == (1, 4) and h.pixdim.shape == (8, 1) and h.intent_ps.shape == (3, 1)
    assert h.matlab_datatype == "float32" and h.endian in ("l", "b")


def test_analyze_quirk(tmp_path):
    """A hdr/img pair without 'ni1' magic: is_analyze is [] and qform/sform are still computed."""
    nifti.write_nifti(tmp_path / "an.img", np.zeros((2, 2, 2)), make_hdr())
    raw = bytearray((tmp_path / "an.hdr").read_bytes())
    raw[344:348] = b"\x00\x00\x00\x00"
    (tmp_path / "an.hdr").write_bytes(bytes(raw))
    h = nifti.read_header(tmp_path / "an.hdr")
    assert h.is_analyze.size == 0
    assert h.qform44.shape == (4, 4) and h.sform44.shape == (4, 4)


# ---------------------------------------------------------------- review follow-ups
def _write_read_native(tmp_path, data, prec):
    nifti.write_nifti(tmp_path / "x.nii", data, make_hdr(), prec=prec)
    raw, h = nifti.read_nifti(tmp_path / "x.nii", prec="native")
    return raw, h


def test_integer_output_saturates_like_matlab(tmp_path):
    raw, h = _write_read_native(tmp_path, np.array([[-2000.0, 1000.0]]), "int16")
    assert raw.tolist() == [[-32768, 32767]]  # clamped, not wrapped
    raw, h = _write_read_native(tmp_path, np.array([[-10.0, 100.0]]), "uint8")
    assert raw.tolist() == [[0, 255]]


def test_integer_rounding_half_away_from_zero(tmp_path):
    raw, h = _write_read_native(tmp_path, np.array([[0.0, 1.0, 6.0]]), "uint8")
    # slope = 6/255; 1/slope = 42.5 -> MATLAB rounds to 43 (numpy's round-half-even gives 42)
    assert raw.tolist() == [[0, 43, 255]]


def test_integer_input_written_unchanged(tmp_path):
    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    raw, h = _write_read_native(tmp_path, ramp, "uint8")
    assert h.scl_slope == 1 and np.array_equal(raw, ramp)
    d16 = np.array([[-5, 0, 1000]], dtype=np.int16)
    raw, h = _write_read_native(tmp_path, d16, "int16")
    # max/32767 rounds to 0 in int16 arithmetic -> slope 0 -> data stored as is
    assert h.scl_slope == 0 and raw.tolist() == [[-5, 0, 1000]]


def test_default_prec_keeps_header_type(tmp_path):
    nifti.write_nifti(tmp_path / "a.nii", np.array([[[1.0, 2.0]]]), make_hdr(), prec="int16")
    d, h = nifti.read_nifti(tmp_path / "a.nii")
    h2 = nifti.write_nifti(tmp_path / "b.nii", d, h)
    assert h2.datatype == 4


def test_1d_surface_input(tmp_path):
    curv = np.linspace(0, 1, 40000)
    nifti.write_nifti(tmp_path / "s.img", curv, make_hdr())
    d, _ = nifti.read_nifti(tmp_path / "s.img")
    assert d.shape == (1, 40000)


def test_is_analyze_nii_is_empty(tmp_path):
    nifti.write_nifti(tmp_path / "z.nii", np.zeros((2, 2, 2)), make_hdr())
    assert nifti.read_header(tmp_path / "z.nii").is_analyze.size == 0
    nifti.write_nifti(tmp_path / "z.img", np.zeros((2, 2, 2)), make_hdr())
    assert nifti.read_header(tmp_path / "z.img").is_analyze is False


# ----------------------------------------------------------------------------------------------
# NiftiFrameWriter: write_nifti's file, one frame at a time
# ----------------------------------------------------------------------------------------------
def _files(path):
    stem, ext = str(path)[:-4], str(path)[-4:]
    exts = [".nii"] if ext == ".nii" else [".hdr", ".img"]
    return [open(stem + e, "rb").read() for e in exts]


@pytest.mark.parametrize("ext", [".nii", ".img"])
@pytest.mark.parametrize("case", ["float32", "double", "scaled", "big-endian", "one frame",
                                  "3-D"])
def test_frame_writer_is_write_nifti(tmp_path, ext, case):
    """Byte for byte write_nifti's file -- header, NaN as MATLAB's, the header's scl_slope /
    scl_inter applied (as cbiWriteNifti's convertData does for floating-point output) -- given
    one frame or a few frames at a time."""
    rng = np.random.default_rng(len(case))
    shape = {"one frame": (5, 6, 7, 1), "3-D": (5, 6, 7)}.get(case, (5, 6, 7, 4))
    data = (rng.normal(size=shape) * 100).astype(np.float32)
    data[1, 2, 3, ...] = np.nan
    h = make_hdr()
    prec = "double" if case == "double" else "float32"
    if case == "scaled":
        h.scl_slope, h.scl_inter = 2.5, -10.0
    if case == "big-endian":
        h.endian = "b"
    want = tmp_path / f"want{ext}"
    nifti.write_nifti(want, data, h, prec)
    got = tmp_path / f"got{ext}"
    with nifti.NiftiFrameWriter(got, shape, h, prec) as w:
        if len(shape) == 3:
            w.write(data)
        else:
            w.write(data[..., 0])
            if shape[3] > 1:
                w.write(data[..., 1:3])
                w.write(data[..., 3])
    assert _files(got) == _files(want)
    assert w.frames_written == (shape[3] if len(shape) == 4 else 1)
    assert "hdr_name" not in h                             # (the header given is not changed)
    assert nifti.read_header(got).dim[0, 0] == (4 if len(shape) == 4 and shape[3] > 1 else 3)


def test_frame_writer_refusals_and_clean_up(tmp_path):
    h = make_hdr()
    with pytest.raises(ValueError, match="float32 or double"):
        nifti.NiftiFrameWriter(tmp_path / "i.img", (2, 2, 2, 2), h, "int16")
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="3-D or 4-D"):
        nifti.NiftiFrameWriter(tmp_path / "x.nii", (2, 2), h)
    w = nifti.NiftiFrameWriter(tmp_path / "a.img", (2, 3, 4, 2), h)
    with pytest.raises(ValueError, match="frames of"):
        w.write(np.zeros((3, 2, 4)))
    w.write(np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="3 frames written to a file of 2"):
        w.write(np.zeros((2, 3, 4, 2)))
    with pytest.raises(ValueError, match="1 of 2 frames were not written"):
        w.close()
    assert not list(tmp_path.iterdir())                  # (an incomplete file is removed)
    # an error inside the with block removes what was written
    with pytest.raises(RuntimeError):
        with nifti.NiftiFrameWriter(tmp_path / "b.nii", (2, 3, 4, 2), h) as w:
            w.write(np.ones((2, 3, 4)))
            raise RuntimeError("stop")
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="closed"):
        w.write(np.ones((2, 3, 4)))


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs Linux's /dev/full")
def test_frame_writer_on_a_full_disk(tmp_path):
    """A full disk is an ordinary OSError (ENOSPC) of the write -- with a memory-mapped sparse
    file it is a SIGBUS that kills the process -- and the writer cleans up."""
    target = tmp_path / "full.nii"
    os.symlink("/dev/full", target)
    with pytest.raises(OSError) as e:
        with nifti.NiftiFrameWriter(target, (64, 64, 32, 4), make_hdr()) as w:
            for _ in range(4):
                w.write(np.ones((64, 64, 32), np.float32))
    assert e.value.errno == errno.ENOSPC
    assert not os.path.lexists(target)
