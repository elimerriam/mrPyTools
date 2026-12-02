"""NIfTI-1 / Analyze I/O with the exact semantics of mrTools' cbiReadNifti family.

Ports of ``mrUtilities/File/Nifti``:

* :func:`read_header`  <- ``cbiReadNiftiHeader.m``  (returns a :class:`MatStruct` with the same
  fields, field order and value types MATLAB produces, so it can be stored in session files)
* :func:`read_nifti`   <- ``cbiReadNifti.m``   (subsets, scaling, int16 -32768 -> NaN, the
  32767-wide "1-D surface" un-reshape)
* :func:`write_nifti`  <- ``cbiWriteNifti.m`` + ``cbiCreateNiftiHeader.m`` + ``cbiWriteNiftiHeader.m``
  (:class:`NiftiFrameWriter`: the same file written one frame at a time)
* :func:`quaternion_to_homogeneous` / :func:`homogeneous_to_quaternion`
  <- ``cbiQuaternionToHomogeneous.m`` / ``cbiHomogeneousToQuaternion.m``

Array index order is MATLAB's (= NIfTI i, j, k, t): ``data[i, j, k, t]`` with 0-based numpy
indices corresponds to MATLAB ``data(i+1, j+1, k+1, t+1)``. Subsets passed to
:func:`read_nifti` use MATLAB's 1-based inclusive ``[first, last]`` ranges, like cbiReadNifti.

Compressed ``.nii.gz`` files are not supported (as in cbiReadNifti).
"""

from __future__ import annotations

import os
import struct as _struct
import warnings

import numpy as np

from .matfile import MatStruct
from .writeguard import check_write
from ..mlab import drop_trailing_singletons, mround

__all__ = [
    "read_header",
    "read_nifti",
    "write_nifti",
    "NiftiFrameWriter",
    "write_header",
    "create_header",
    "quaternion_to_homogeneous",
    "homogeneous_to_quaternion",
    "set_qform",
    "set_sform",
    "nifti_paths",
    "NIFTI_TO_MATLAB",
    "MATLAB_TO_NIFTI",
]

MAX_WIDTH = 2**15 - 1  # 32767, the int16 dim limit exploited by the surface "1-D" hack

NIFTI_TO_MATLAB = {
    1: "binary", 2: "uint8", 4: "int16", 8: "int32", 16: "float32", 32: "complex64",
    64: "double", 128: "RGB", 256: "int8", 512: "uint16", 768: "uint32", 1024: "int64",
    1280: "uint64", 1536: "float128", 1792: "complex128", 2048: "complex256",
}
MATLAB_TO_NIFTI = {
    "binary": 1, "uint8": 2, "int16": 4, "short": 4, "int32": 8, "int": 8, "float32": 16,
    "single": 16, "complex64": 32, "double": 64, "float64": 64, "RGB": 128, "int8": 256,
    "uint16": 512, "ushort": 512, "uint32": 768, "uint": 768, "int64": 1024, "uint64": 1280,
    "float128": 1536, "complex128": 1792, "complex256": 2048,
}
_NUMPY_OF = {
    "uint8": "u1", "int8": "i1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4",
    "int64": "i8", "uint64": "u8", "float32": "f4", "double": "f8", "complex64": "c8",
    "complex128": "c16",
}
_SIZEOF = {  # cbiSizeofNifti (bytes per element as MATLAB counts them)
    "uint8": 1, "int8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4, "float32": 4,
    "int64": 8, "uint64": 8, "double": 8, "complex64": 8, "complex128": 16, "float128": 16,
    "complex256": 32,
}


# ----------------------------------------------------------------------------------------------
# file names
# ----------------------------------------------------------------------------------------------
def nifti_paths(fname):
    """Return (single_file, hdr_name, img_name) following cbiReadNiftiHeader's rules."""
    fname = os.fspath(fname)
    stem, ext = os.path.splitext(fname)
    if ext == ".nii":
        return 1, fname, fname
    if ext in (".hdr", ".img"):
        return 0, stem + ".hdr", stem + ".img"
    if ext in (".gz", ".Z"):
        raise ValueError("No support for zipped NIFTI-1 format (as in cbiReadNiftiHeader)")
    if ext == "":
        return 0, fname + ".hdr", fname + ".img"
    raise ValueError(f"{fname} is not a valid NIFTI-1 file name extension (.nii, .hdr, .img)")


# ----------------------------------------------------------------------------------------------
# quaternions
# ----------------------------------------------------------------------------------------------
def quaternion_to_homogeneous(hdr=None, *, quatern=None, pixdim=None, qfac=None, qoffset=None):
    """cbiQuaternionToHomogeneous: qform44 from a header (or from explicit parts)."""
    if hdr is not None:
        pd = np.asarray(hdr["pixdim"], dtype=float).ravel()
        qfac = float(pd[0])
        b, c, d = float(hdr["quatern_b"]), float(hdr["quatern_c"]), float(hdr["quatern_d"])
        pixdim = pd[1:4]
        qoffset = np.array([float(hdr["qoffset_x"]), float(hdr["qoffset_y"]), float(hdr["qoffset_z"])])
    else:
        b, c, d = (float(x) for x in np.ravel(quatern)[:3])
        pixdim = np.ravel(pixdim).astype(float)
        qoffset = np.ravel(qoffset).astype(float)
        qfac = float(qfac)
    if abs(qfac) < 1e-10:
        qfac = 1.0
    t = 1.0 - (b * b + c * c + d * d)
    a = np.sqrt(t) if t >= 0 else 0.0  # MATLAB: imaginary sqrt -> a = 0
    R = np.array([
        [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
        [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
        [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b],
    ])
    M = np.eye(4)
    M[:3, :3] = R @ np.diag([pixdim[0], pixdim[1], qfac * pixdim[2]])
    M[:3, 3] = qoffset
    return M


def _polar_decomp33(M):
    X = np.array(M, dtype=float)
    gam = np.linalg.det(X)
    while gam == 0.0:
        gam = 0.00001 * (0.001 + np.linalg.norm(X, np.inf))
        X[0, 0] += gam
        X[1, 1] += gam
        X[2, 2] += gam
        gam = np.linalg.det(X)
    dif = 1.0
    k = 0
    while True:
        Y = np.linalg.inv(X)
        if dif > 0.3:
            alp = np.sqrt(np.linalg.norm(X, np.inf) * np.linalg.norm(X.T, np.inf))
            bet = np.sqrt(np.linalg.norm(Y, np.inf) * np.linalg.norm(Y.T, np.inf))
            gam = np.sqrt(bet / alp)
            gmi = 1.0 / gam
        else:
            gam = gmi = 1.0
        Z = 0.5 * (gam * X + gmi * Y.T)
        dif = np.abs(Z - X).sum()
        k += 1
        if k > 100 or dif < 3.0e-6:
            break
        X = Z
    return Z


def homogeneous_to_quaternion(R44):
    """cbiHomogeneousToQuaternion: returns (quatern[b,c,d], qfac, pixdim[3])."""
    R = np.array(R44, dtype=float)[:3, :3].copy()
    xd, yd, zd = (np.sqrt((R[:, i] ** 2).sum()) for i in range(3))
    if xd == 0:
        R[:, 0] = [1, 0, 0]
        xd = 1.0
    if yd == 0:
        R[:, 1] = [0, 1, 0]
        yd = 1.0
    if zd == 0:
        R[:, 2] = [0, 0, 1]
        zd = 1.0
    pixdim = np.array([xd, yd, zd])
    R[:, 0] /= xd
    R[:, 1] /= yd
    R[:, 2] /= zd
    R = _polar_decomp33(R)
    if np.linalg.det(R) > 0:
        qfac = 1.0
    else:
        qfac = -1.0
        R[:, 2] = -R[:, 2]
    a = R[0, 0] + R[1, 1] + R[2, 2] + 1
    if a > 0.5:
        a = 0.5 * np.sqrt(a)
        b = 0.25 * (R[2, 1] - R[1, 2]) / a
        c = 0.25 * (R[0, 2] - R[2, 0]) / a
        d = 0.25 * (R[1, 0] - R[0, 1]) / a
    else:
        xd = 1.0 + R[0, 0] - (R[1, 1] + R[2, 2])
        yd = 1.0 + R[1, 1] - (R[0, 0] + R[2, 2])
        zd = 1.0 + R[2, 2] - (R[0, 0] + R[1, 1])
        if xd > 1.0:
            b = 0.5 * np.sqrt(xd)
            c = 0.25 * (R[0, 1] + R[1, 0]) / b
            d = 0.25 * (R[0, 2] + R[2, 0]) / b
            a = 0.25 * (R[2, 1] - R[1, 2]) / b
        elif yd > 1.0:
            c = 0.5 * np.sqrt(yd)
            b = 0.25 * (R[0, 1] + R[1, 0]) / c
            d = 0.25 * (R[1, 2] + R[2, 1]) / c
            a = 0.25 * (R[0, 2] - R[2, 0]) / c
        else:
            d = 0.5 * np.sqrt(zd)
            b = 0.25 * (R[0, 2] + R[2, 0]) / d
            c = 0.25 * (R[1, 2] + R[2, 1]) / d
            a = 0.25 * (R[1, 0] - R[0, 1]) / d
        if a < 0.0:
            b, c, d = -b, -c, -d
    return np.array([b, c, d]), qfac, pixdim


def set_qform(hdr: MatStruct, mtx44) -> MatStruct:
    """cbiSetNiftiQform (modifies and returns ``hdr``)."""
    m = np.array(mtx44, dtype=float)
    hdr["qform44"] = m
    quat, qfac, pixdim = homogeneous_to_quaternion(m)
    hdr["quatern_b"], hdr["quatern_c"], hdr["quatern_d"] = (float(x) for x in quat)
    pd = np.array(hdr["pixdim"], dtype=float).reshape(-1, 1).copy()
    pd[0, 0] = qfac
    pd[1:4, 0] = pixdim
    hdr["pixdim"] = pd
    hdr["qoffset_x"], hdr["qoffset_y"], hdr["qoffset_z"] = (float(x) for x in m[:3, 3])
    hdr["qform_code"] = 1.0
    return hdr


def set_sform(hdr: MatStruct, mtx44) -> MatStruct:
    """cbiSetNiftiSform (modifies and returns ``hdr``)."""
    m = np.array(mtx44, dtype=float)
    hdr["sform44"] = m
    hdr["srow_x"], hdr["srow_y"], hdr["srow_z"] = (m[i:i + 1, :].copy() for i in range(3))
    sc = hdr.get("sform_code", None)
    if sc is None or sc == 0:
        hdr["sform_code"] = 1.0
    return hdr


# ----------------------------------------------------------------------------------------------
# header reading
# ----------------------------------------------------------------------------------------------
_HDR_FMT = (  # (name, struct code, count) in file order after sizeof_hdr; '_' = skipped
    ("_", "35s", 1), ("dim_info", "B", 1), ("dim", "h", 8), ("intent_ps", "f", 3),
    ("intent_code", "h", 1), ("datatype", "h", 1), ("bitpix", "h", 1), ("slice_start", "h", 1),
    ("pixdim", "f", 8), ("vox_offset", "f", 1), ("scl_slope", "f", 1), ("scl_inter", "f", 1),
    ("slice_end", "h", 1), ("slice_code", "B", 1), ("xyzt_units", "B", 1), ("cal_max", "f", 1),
    ("cal_min", "f", 1), ("slice_duration", "f", 1), ("toffset", "f", 1), ("_", "8s", 1),
    ("descrip", "80s", 1), ("aux_file", "24s", 1), ("qform_code", "h", 1), ("sform_code", "h", 1),
    ("quatern_b", "f", 1), ("quatern_c", "f", 1), ("quatern_d", "f", 1), ("qoffset_x", "f", 1),
    ("qoffset_y", "f", 1), ("qoffset_z", "f", 1), ("srow_x", "f", 4), ("srow_y", "f", 4),
    ("srow_z", "f", 4), ("intent_name", "16s", 1), ("magic", "4s", 1),
)
_COLUMNS = {"dim", "intent_ps", "pixdim"}  # MATLAB fread returns column vectors
_ROWS = {"srow_x", "srow_y", "srow_z"}     # transposed in cbiReadNiftiHeader


def _parse_header_bytes(raw: bytes, endian: str) -> dict:
    vals = {}
    pos = 4
    for name, code, count in _HDR_FMT:
        if code.endswith("s"):
            n = int(code[:-1])
            v = raw[pos:pos + n]
            pos += n
            if name != "_":
                vals[name] = v.decode("latin-1")
            continue
        fmt = endian + code * count
        size = _struct.calcsize(fmt)
        v = _struct.unpack_from(fmt, raw, pos)
        pos += size
        if name == "_":
            continue
        if name in _COLUMNS:
            vals[name] = np.array(v, dtype=float).reshape(-1, 1)
        elif name in _ROWS:
            vals[name] = np.array(v, dtype=float).reshape(1, -1)
        else:
            vals[name] = float(v[0])
    return vals


def read_header(fname) -> MatStruct:
    """cbiReadNiftiHeader: read a NIfTI-1 (or Analyze 7.5) header.

    Returns a MatStruct with fields (in this order): single_file, hdr_name, img_name, endian,
    sizeof_hdr, dim_info, dim (8x1), intent_ps (3x1), intent_code, datatype, bitpix,
    slice_start, pixdim (8x1), vox_offset, scl_slope, scl_inter, slice_end, slice_code,
    xyzt_units, cal_max, cal_min, slice_duration, toffset, descrip (80 chars), aux_file (24),
    qform_code, sform_code, quatern_b/c/d, qoffset_x/y/z, srow_x/y/z (1x4), intent_name (16),
    magic (4), matlab_datatype, is_analyze, qform44, sform44.
    """
    single_file, hdr_name, img_name = nifti_paths(fname)
    with open(hdr_name, "rb") as f:
        raw = f.read(348)
    if len(raw) < 348:
        raise ValueError(f"{hdr_name}: file too short for a NIfTI-1 header")
    endian = None
    for e, tag in ((">", "b"), ("<", "l")):
        if _struct.unpack_from(e + "i", raw, 0)[0] == 348:
            endian, etag = e, tag
            break
    if endian is None:
        raise ValueError(f"(read_header) Incorrect header size (should be 348 bytes) for file {fname}")
    v = _parse_header_bytes(raw, endian)
    h = MatStruct()
    h.single_file = float(single_file)
    h.hdr_name = os.fspath(hdr_name)
    h.img_name = os.fspath(img_name)
    h.endian = etag
    h.sizeof_hdr = 348.0
    for name, _, _ in _HDR_FMT:
        if name != "_":
            h[name] = v[name]
    h.matlab_datatype = NIFTI_TO_MATLAB.get(int(h.datatype), "")
    # cbiReadNiftiHeader: is_analyze = (~single_file & ~strfind(magic,'ni1')). Because strfind
    # returns [] when not found, this is [] (falsy) for a hdr/img pair without the magic.
    # .nii: (0 & []) = []; pair with 'ni1': (1 & 0) = false; pair without: (1 & []) = []
    if not single_file and "ni1" in h.magic:
        h.is_analyze = False
    elif single_file and "ni1" in h.magic:
        h.is_analyze = False
    else:
        h.is_analyze = np.zeros((0, 0), dtype=bool)
    # ... and since is_analyze is never truthy, qform44/sform44 are always computed.
    h.qform44 = quaternion_to_homogeneous(h)
    s = np.eye(4)
    if h.sform_code > 0:
        s[0, :] = h.srow_x.ravel()
        s[1, :] = h.srow_y.ravel()
        s[2, :] = h.srow_z.ravel()
    h.sform44 = s
    return h


def _numpy_dtype(hdr) -> np.dtype:
    md = hdr["matlab_datatype"]
    if md in ("binary", "RGB", "float128", "complex256") or md not in _NUMPY_OF:
        raise ValueError(f"No support for NIfTI data type {md!r}")
    e = "<" if hdr["endian"] == "l" else ">"
    return np.dtype(_NUMPY_OF[md]).newbyteorder(e)


# ----------------------------------------------------------------------------------------------
# data reading
# ----------------------------------------------------------------------------------------------
def read_nifti(fname, subset=None, prec: str = "double", short_nan: bool = True,
               verbose: bool = False, hdr: MatStruct | None = None):
    """cbiReadNifti: returns ``(data, hdr)``.

    ``subset``: 4 entries for x, y, z, t (dim 5 for quasi-5-D data); each ``None``/empty for
    all, a scalar (1-based) or a 1-based inclusive ``[first, last]`` pair.
    ``prec``: 'double' (default), 'single' or 'native' (no scaling).

    Data are memory-mapped, so reading one slice or one frame of a large file is cheap.
    """
    if hdr is None:
        hdr = read_header(fname)
    else:
        hdr = hdr.copy()
    dim = np.asarray(hdr.dim, dtype=float).ravel().astype(np.int64)
    img_name = hdr.img_name
    dt = _numpy_dtype(hdr)

    # old-style surface file (1 x 32767 header with more data in the file)
    if dim[1] == 1 and dim[2] == MAX_WIDTH:
        nbytes = os.path.getsize(os.path.splitext(img_name)[0] + ".img") if os.path.exists(
            os.path.splitext(img_name)[0] + ".img") else os.path.getsize(img_name)
        n = nbytes // dt.itemsize
        if n != dim[2]:
            warnings.warn(f"(read_nifti) old-style surface file {fname}: using {n} values; "
                          "re-save it from MATLAB or mrpytools to update the format")
            dim[2] = n
            hdr.dim = dim.astype(float).reshape(-1, 1)

    headerdim = dim[1:5].copy()
    headerdim[headerdim == 0] = 1
    if dim[5] > 1:
        if dim[4] > 1:
            raise ValueError("No support for 5D data with multiple time points!")
        headerdim[3] = dim[5]

    sub = list(subset) if subset is not None else [None] * 4
    sub += [None] * (4 - len(sub))
    ranges = []
    for n in range(4):
        s = sub[n]
        if s is None or (np.size(s) == 0):
            ranges.append((1, int(headerdim[n])))
        else:
            s = np.ravel(s).astype(int)
            if s.size == 1:
                ranges.append((int(s[0]), int(s[0])))
            elif s.size == 2:
                ranges.append((int(s[0]), int(s[1])))
            else:
                raise ValueError("subset should be a scalar or 2-vector")
        if ranges[-1][1] > headerdim[n] or ranges[-1][0] < 1:
            raise ValueError("subset index larger than image dimensions!")

    offset = int(hdr.vox_offset) if hdr.single_file else 0
    count = int(np.prod(headerdim))
    size = os.path.getsize(img_name)
    if offset + count * dt.itemsize > size:
        raise ValueError(f"(read_nifti) File {img_name} contains {size - offset} bytes, "
                         f"but expected {count * dt.itemsize} (file corrupted?)")
    mm = np.memmap(img_name, dtype=dt, mode="r", offset=offset, shape=tuple(headerdim), order="F")
    sl = tuple(slice(a - 1, b) for a, b in ranges)
    raw = np.array(mm[sl], order="F")  # copy out of the memmap
    del mm

    if prec == "native":
        data = raw.astype(dt.newbyteorder("="), copy=False)
    else:
        if raw.dtype.kind == "c":
            data = raw.astype(np.complex128)
        else:
            data = raw.astype(np.float64)
        if hdr.scl_slope != 0:
            if int(hdr.datatype) == 4 and short_nan:
                data[raw == -32768] = np.nan
            data = data * hdr.scl_slope + hdr.scl_inter
        if prec == "single":
            data = data.astype(np.complex64 if data.dtype.kind == "c" else np.float32)

    # 1-D curvature file fix (width stored in descrip as "<N>:")
    if dim[2] == MAX_WIDTH:
        import re
        m = re.match(r"^([0-9]*):", hdr.descrip)
        if m and m.group(1):
            real_width = int(m.group(1))
            desc = hdr.descrip[m.end():]
            hdr.descrip = desc + "\x00" * (80 - len(desc))
            d = np.asarray(hdr.dim, dtype=float).copy()
            d[1, 0] = 1
            d[2, 0] = real_width
            hdr.dim = d
            data = data.reshape(-1, order="F")[:real_width].reshape(1, real_width)
        elif dim[1] == 1:
            raise ValueError(f"{fname} is an old style surface curvature file. You need to "
                             "re-import the surface")
    # MATLAB drops trailing singleton dimensions (beyond 2)
    data = drop_trailing_singletons(data)
    return data, hdr


# ----------------------------------------------------------------------------------------------
# header creation and writing
# ----------------------------------------------------------------------------------------------
def _empty_header(h: MatStruct | None = None) -> MatStruct:
    """generateEmptyNiftiHeader (inside cbiCreateNiftiHeader)."""
    h = MatStruct() if h is None else h.copy()
    h.sizeof_hdr = 348.0
    defaults = [
        ("dim_info", " "), ("dim", np.zeros((8, 1))), ("intent_ps", np.zeros((3, 1))),
        ("intent_code", 0.0), ("endian", "native"), ("datatype", 16.0),
    ]
    for k, v in defaults:
        if k not in h:
            h[k] = v
    h.matlab_datatype = NIFTI_TO_MATLAB.get(int(h.datatype), "")
    h.bitpix = float(8 * _SIZEOF.get(h.matlab_datatype, 0))
    defaults = [
        ("slice_start", 0.0), ("slice_end", 0.0), ("pixdim", np.zeros((8, 1))),
        ("vox_offset", 0.0), ("scl_slope", 1.0), ("scl_inter", 0.0), ("slice_code", 0.0),
        ("xyzt_units", 10.0), ("cal_max", 0.0), ("cal_min", 0.0), ("slice_duration", 0.0),
        ("toffset", 0.0), ("descrip", "\x00" * 80), ("aux_file", "\x00" * 24),
        ("qform_code", 0.0), ("sform_code", 0.0), ("quatern_b", 0.0), ("quatern_c", 0.0),
        ("quatern_d", 0.0), ("qoffset_x", 0.0), ("qoffset_y", 0.0), ("qoffset_z", 0.0),
        ("srow_x", np.zeros((1, 4))), ("srow_y", np.zeros((1, 4))), ("srow_z", np.zeros((1, 4))),
        ("intent_name", "\x00" * 16), ("magic", ""), ("qform44", None), ("sform44", None),
    ]
    for k, v in defaults:
        if k not in h:
            h[k] = v
    return h


def _is_eye(m):
    return m is not None and np.shape(m) == (4, 4) and np.array_equal(np.asarray(m, float), np.eye(4))


def create_header(hdr: MatStruct | None = None, data: np.ndarray | None = None,
                  matlab_datatype: str | None = None) -> MatStruct:
    """cbiCreateNiftiHeader(hdr, data, 'matlab_datatype', prec) — the form cbiWriteNifti uses."""
    h = _empty_header(hdr)
    if matlab_datatype is not None:
        h.matlab_datatype = matlab_datatype
        h.datatype = float(MATLAB_TO_NIFTI[matlab_datatype])
        h.matlab_datatype = NIFTI_TO_MATLAB[int(h.datatype)]
        h.bitpix = float(8 * _SIZEOF.get(h.matlab_datatype, 0))
    if data is not None:
        s = list(np.shape(data))
        while len(s) > 2 and s[-1] == 1:  # MATLAB size() drops trailing singletons
            s.pop()
        if len(s) < 2:
            s = [1] * (2 - len(s)) + s
        d = np.zeros((8, 1))
        d[0, 0] = len(s)
        d[1:len(s) + 1, 0] = s
        h.dim = d
        h.slice_end = float(s[2] - 1) if len(s) > 2 else 0.0
        pd = np.asarray(h.pixdim, dtype=float).reshape(-1, 1).copy()
        for n in range(1, len(s) + 1):
            if pd[n, 0] == 0:
                pd[n, 0] = 1
        h.pixdim = pd
    # qform (use_qform branch)
    q = h.qform44
    if (q is not None and np.size(q) and not (h.qform_code == 0 and _is_eye(q))
            and not np.array_equal(np.asarray(q, float), np.zeros((4, 4))) and np.shape(q) == (4, 4)):
        set_qform(h, q)
    else:
        h.quatern_b = h.quatern_c = h.quatern_d = 0.0
        h.qoffset_x = h.qoffset_y = h.qoffset_z = 0.0
        h.qform44 = None
    # sform (use_sform branch)
    s4 = h.sform44
    if (s4 is not None and np.size(s4) and not (h.sform_code == 0 and _is_eye(s4))
            and not np.array_equal(np.asarray(s4, float), np.zeros((4, 4))) and np.shape(s4) == (4, 4)):
        s4 = np.asarray(s4, float)
        h.srow_x, h.srow_y, h.srow_z = (s4[i:i + 1, :].copy() for i in range(3))
    else:
        h.srow_x = np.zeros((1, 4))
        h.srow_y = np.zeros((1, 4))
        h.srow_z = np.zeros((1, 4))
        h.sform44 = None
    h.qform_code = 1.0 if h.qform44 is not None else 0.0
    if h.sform44 is not None:
        if h.sform_code is None or h.sform_code == 0:
            h.qform_code = 1.0  # sic: cbiCreateNiftiHeader sets qform_code here, not sform_code
    else:
        h.sform_code = 0.0
    if "hdr_name" in h and isinstance(h.hdr_name, str):
        ext = os.path.splitext(h.hdr_name)[1]
        if ext == ".nii":
            h.single_file, h.magic = 1.0, "n+1"
        elif ext in (".hdr", ".img"):
            h.single_file, h.magic = 0.0, "ni1"
    h.aux_file = (h.aux_file or "")[:24].ljust(24, "\x00")
    h.descrip = (h.descrip or "")[:80].ljust(80, "\x00")
    h.intent_name = (h.intent_name or "")[:16].ljust(16, "\x00")
    return h


def _header_bytes(h: MatStruct, endian: str) -> bytes:
    def f(name, code, count):
        v = np.asarray(h[name], dtype=float).ravel() if not isinstance(h[name], float) else [h[name]]
        if len(v) != count:
            raise ValueError(f"hdr.{name} must have {count} values ({len(v)} given)")
        return _struct.pack(endian + code * count, *[(int(round(x)) if code in "hHbB" else float(x)) for x in v])

    def s(name, n):
        v = h[name] if h[name] is not None else ""
        b = v.encode("latin-1")
        if len(b) != n:
            raise ValueError(f"hdr.{name} must be {n} chars ({len(b)} given)")
        return b

    di = h["dim_info"]
    di_b = di.encode("latin-1")[:1] if isinstance(di, str) else bytes([int(di)])
    out = [
        _struct.pack(endian + "i", 348), b"\x00" * 10, b"\x00" * 18, _struct.pack(endian + "i", 0),
        _struct.pack(endian + "h", 0), b"\x00", di_b,
        f("dim", "h", 8), f("intent_ps", "f", 3), f("intent_code", "h", 1), f("datatype", "h", 1),
        f("bitpix", "h", 1), f("slice_start", "h", 1), f("pixdim", "f", 8), f("vox_offset", "f", 1),
        f("scl_slope", "f", 1), f("scl_inter", "f", 1), f("slice_end", "h", 1),
        f("slice_code", "B", 1), f("xyzt_units", "B", 1), f("cal_max", "f", 1), f("cal_min", "f", 1),
        f("slice_duration", "f", 1), f("toffset", "f", 1), _struct.pack(endian + "ii", 0, 0),
        s("descrip", 80), s("aux_file", 24), f("qform_code", "h", 1), f("sform_code", "h", 1),
        f("quatern_b", "f", 1), f("quatern_c", "f", 1), f("quatern_d", "f", 1),
        f("qoffset_x", "f", 1), f("qoffset_y", "f", 1), f("qoffset_z", "f", 1),
        f("srow_x", "f", 4), f("srow_y", "f", 4), f("srow_z", "f", 4),
        s("intent_name", 16), s("magic", 4),
    ]
    b = b"".join(out)
    assert len(b) == 348, len(b)
    return b


def write_header(hdr: MatStruct, fname) -> MatStruct:
    """cbiWriteNiftiHeader for a hdr/img pair or (header part of) a .nii file. (Inside the folder
    of a session open read-only nothing is written: io/writeguard.py.)"""
    single, hdr_name, img_name = nifti_paths(fname)
    check_write(hdr_name)
    h = hdr.copy()
    h.single_file, h.hdr_name, h.img_name = float(single), hdr_name, img_name
    h.magic = ("n+1" if single else "ni1") + "\x00"
    e = _endian_code(h)
    b = _header_bytes(h, e)
    mode = "r+b" if (single and os.path.exists(hdr_name)) else "wb"
    with open(hdr_name, mode) as f:
        f.seek(0)
        f.write(b)
    return h


def _endian_code(h) -> str:
    e = h.get("endian", "native")
    if e in ("l", "ieee-le"):
        return "<"
    if e in ("b", "ieee-be"):
        return ">"
    return "<" if np.little_endian else ">"


_MAXINT = {"uint8": 2**8 - 1, "uint16": 2**16 - 1, "uint32": 2**32 - 1, "uint64": 2**64 - 1,
           "int8": 2**7 - 1, "int16": 2**15 - 1, "int32": 2**31 - 1, "int64": 2**63 - 1}
_MATLAB_NAN = np.array([0xFFF8000000000000], dtype=np.uint64).view(np.float64)[0]


def _to_int(x, dtype):
    """MATLAB conversion of doubles to an integer class: round half away from zero,
    saturate at the type limits, NaN -> 0 (also what fwrite does for integer precisions).

    Built in the integer type itself. float(info.max) rounds up for int64 and uint64 (to 2^63
    and 2^64), so only values strictly inside the limits are cast from float -- casting a float
    outside an integer type's range gives different results on different CPUs -- and the limits
    are assigned as integers. (The earlier np.where(..., info.max, <int64 array>) relied on numpy
    2.2 wrapping the Python int 2^64-1 to -1; numpy 2.5 raises OverflowError there.)"""
    dtype = np.dtype(dtype)
    info = np.iinfo(dtype)
    r = mround(np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0))
    hi = r >= float(info.max)
    lo = r <= float(info.min)
    out = np.zeros(r.shape, dtype=dtype)
    out[hi] = info.max
    out[lo] = info.min
    mid = ~(hi | lo)
    out[mid] = r[mid].astype(dtype)
    return out


def write_nifti(fname, data, hdr: MatStruct | None = None, prec: str | None = None,
                short_nan: bool = True) -> MatStruct:
    """cbiWriteNifti(fname, data, hdr, prec): write a whole image; returns the header written.

    ``prec`` (e.g. 'float32', 'int16'): output data type; ``None`` keeps the header's datatype
    (float32 for a new header), as in MATLAB. mrTools' saveAnat/saveNewTSeries pass 'float32'.

    Value conversion follows cbiWriteNifti's convertData exactly, including MATLAB integer
    arithmetic for integer input data, rounding half away from zero and saturation. NaN is
    written as 0 for every integer type, int16 included: convertData's first case lists 'int16'
    (cbiWriteNifti.m:286), so its ``short_nan`` case ({'int16','short'}, NaN -> -32768) is
    reached only when ``prec`` is 'short' -- cbiCreateNiftiHeader then keeps that name, while a
    header's datatype 4 is always 'int16'. ``short_nan`` has that meaning here too.
    (cbiReadNifti does read -32768 in an int16 file as NaN.)

    Includes the 1-D surface hack: a 1xN image with N > 32767 is stored as
    ceil(N/32767) x 32767 padded with NaN and ``"<N>:"`` prefixed to descrip. Inside the folder
    of a session open read-only nothing is written (io/writeguard.py).
    """
    fname = os.fspath(fname)
    check_write(fname)
    data = np.asarray(data)
    if data.ndim == 0:
        data = data.reshape(1, 1)
    elif data.ndim == 1:  # MATLAB has no 1-D arrays: a vector is a row
        data = data.reshape(1, -1)
    if data.dtype == np.bool_:
        data = data.astype(np.uint8)
    real_width = None
    if data.ndim == 2 and data.shape[0] == 1 and data.shape[1] > MAX_WIDTH:
        real_width = data.shape[1]
        nrows = int(np.ceil(real_width / MAX_WIDTH))
        padded = np.full(nrows * MAX_WIDTH, np.nan, dtype=np.result_type(data.dtype, np.float32))
        padded[:real_width] = data.ravel()
        data = padded.reshape(nrows, MAX_WIDTH, order="F")
    single, hdr_name, img_name = nifti_paths(fname)
    h = MatStruct() if hdr is None else hdr.copy()
    h.single_file, h.hdr_name, h.img_name = float(single), hdr_name, img_name
    h.magic = ("n+1" if single else "ni1") + "\x00"
    h.vox_offset = 352.0 if single else 0.0
    h = create_header(h, data, prec) if prec else create_header(h, data)
    h.magic = ("n+1" if single else "ni1") + "\x00"
    md = h.matlab_datatype
    if md in ("binary", "RGB", "float128", "complex256"):
        raise ValueError(f"No support for {md} data")

    # convertData (cbiWriteNifti.m)
    int_in = data.dtype.kind in "iu"
    slope_is_int = False
    if md in _MAXINT:
        if int_in:
            # max(data(:))/MAXINT is computed in the integer class of the data in MATLAB
            h.scl_slope = float(_to_int(float(data.max()) / _MAXINT[md], data.dtype))
            slope_is_int = True
        else:
            h.scl_slope = float(np.nanmax(data.astype(np.float64))) / _MAXINT[md]
    slope, inter = float(h.scl_slope), float(h.scl_inter)
    if data.dtype.kind == "c":
        out = data.astype(np.complex128)
    else:
        out = data.astype(np.float64)
    if not np.isnan(slope) and slope != 0 and (slope != 1 or inter != 0):
        out = (out - inter) / slope
        if slope_is_int:
            out = _to_int(out, data.dtype).astype(np.float64)  # double ./ intN -> intN
        elif md in _MAXINT:
            out = mround(out)
    if md in _MAXINT:
        # (MATLAB's matlab_datatype stays 'short' only for prec='short': the second case)
        out[np.isnan(out)] = -32768 if (short_nan and prec == "short") else 0
    elif out.dtype.kind == "f":
        # MATLAB's NaN has the sign bit set (0xFFF8... / 0xFFC00000); match it bit for bit
        out[np.isnan(out)] = _MATLAB_NAN

    if real_width is not None:
        desc = f"{real_width}:{h.descrip}"[:80]
        h.descrip = desc.ljust(80, "\x00")

    e = _endian_code(h)
    hb = _header_bytes(h, e)
    ddt = np.dtype(_NUMPY_OF[md]).newbyteorder(e)
    if md in _MAXINT:
        out = _to_int(out, np.dtype(_NUMPY_OF[md]))  # fwrite rounds and saturates
    payload = np.asarray(out, order="F").astype(ddt).tobytes(order="F")
    if single:
        pad = b"\x00" * (int(h.vox_offset) - 348)
        with open(hdr_name, "wb") as f:
            f.write(hb + pad + payload)
    else:
        with open(hdr_name, "wb") as f:
            f.write(hb)
        with open(img_name, "wb") as f:
            f.write(payload)
    return h


class NiftiFrameWriter:
    """``cbiWriteNifti(fname, data, hdr, prec)`` of a 3-D or 4-D image given one frame -- or a
    few frames -- at a time: the header is written first, then each :meth:`write` appends its
    frames to the file with ordinary writes, so memory holds one frame and a full disk raises an
    OSError where it happens. The file is byte for byte :func:`write_nifti`'s for the whole
    array (the same header, convertData's arithmetic element by element: scaling by the header's
    scl_slope/scl_inter, MATLAB's NaN), for the floating-point output types only -- an integer
    type's scale comes from the maximum of all the data (convertData), which is not known before
    the last frame.

    ``shape``: (nx, ny, nz) or (nx, ny, nz, nt). Use it as a context manager: on leaving it
    normally :meth:`close` checks that every frame was written; on an exception -- or by
    :meth:`abort` -- the file is closed and the files it made are removed."""

    def __init__(self, fname, shape, hdr: MatStruct | None = None, prec: str = "float32"):
        fname = os.fspath(fname)
        check_write(fname)                  # (a session open read-only: nothing written)
        shape = tuple(int(s) for s in shape)
        if len(shape) not in (3, 4):
            raise ValueError(f"(NiftiFrameWriter) a 3-D or 4-D shape is needed, got {shape}")
        single, hdr_name, img_name = nifti_paths(fname)
        h = MatStruct() if hdr is None else hdr.copy()
        h.single_file, h.hdr_name, h.img_name = float(single), hdr_name, img_name
        h.magic = ("n+1" if single else "ni1") + "\x00"
        h.vox_offset = 352.0 if single else 0.0
        # (create_header reads only the shape of the data: a zero-strided stand-in)
        h = create_header(h, np.broadcast_to(np.float32(0), shape), prec)
        h.magic = ("n+1" if single else "ni1") + "\x00"
        md = h.matlab_datatype
        if md not in ("float32", "double"):
            raise ValueError(f"(NiftiFrameWriter) frame by frame only for float32 or double "
                             f"output, not {md!r} (an integer type is scaled by the maximum of "
                             "all the data: write_nifti)")
        slope, inter = float(h.scl_slope), float(h.scl_inter)
        self._scale = (not np.isnan(slope) and slope != 0 and (slope != 1 or inter != 0))
        self._slope, self._inter = slope, inter
        e = _endian_code(h)
        self._dtype = np.dtype(_NUMPY_OF[md]).newbyteorder(e)
        self.header = h
        self.frame_shape = shape[:3]
        self.n_frames = shape[3] if len(shape) == 4 else 1
        self.frames_written = 0
        self._paths = [hdr_name] if single else [hdr_name, img_name]
        self._file = None
        hb = _header_bytes(h, e)
        try:
            if single:
                self._file = open(hdr_name, "wb")
                self._file.write(hb + b"\x00" * (int(h.vox_offset) - 348))
            else:
                with open(hdr_name, "wb") as f:
                    f.write(hb)
                self._file = open(img_name, "wb")
        except BaseException:
            self.abort()
            raise

    def write(self, frames):
        """Append one frame (nx, ny, nz) or k frames (nx, ny, nz, k), converted as
        :func:`write_nifti` converts its data."""
        if self._file is None:
            raise ValueError("(NiftiFrameWriter) the file is closed")
        a = np.asarray(frames)
        k = 1 if a.ndim == 3 else (a.shape[3] if a.ndim == 4 else -1)
        if k < 0 or tuple(a.shape[:3]) != self.frame_shape:
            raise ValueError(f"(NiftiFrameWriter) frames of {self.frame_shape} expected, got "
                             f"{a.shape}")
        if self.frames_written + k > self.n_frames:
            raise ValueError(f"(NiftiFrameWriter) {self.frames_written + k} frames written to a "
                             f"file of {self.n_frames}")
        out = a.astype(np.float64)
        if self._scale:
            out = (out - self._inter) / self._slope
        out[np.isnan(out)] = _MATLAB_NAN
        self._file.write(np.asarray(out, order="F").astype(self._dtype).tobytes(order="F"))
        self.frames_written += k

    def close(self):
        """Close the file; raises if frames are missing (the file is then removed)."""
        if self._file is None:
            return
        if self.frames_written != self.n_frames:
            missing = self.n_frames - self.frames_written
            self.abort()
            raise ValueError(f"(NiftiFrameWriter) {missing} of {self.n_frames} frames were not "
                             "written")
        f, self._file = self._file, None
        f.close()

    def abort(self):
        """Close the file and remove what was written (also after an error)."""
        f, self._file = self._file, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass
        for p in self._paths:
            try:
                if os.path.lexists(p):
                    os.remove(p)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False
