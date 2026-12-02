"""FreeSurfer surfaces, curvature and MGH volumes, and mlrImportFreeSurfer without FreeSurfer.

Ports ``mrUtilities/File/FreeSurfer``: ``freesurfer_fread3.m``, ``freesurfer_read_surf.m``,
``freesurfer_read_curv.m``, ``freeSurfer2off.m`` and ``mlrImportFreeSurfer.m``, plus the two
writers from ``mrLoadRet/File`` that they need, ``saveVFF.m`` and ``writeOFF.m``.

mlrImportFreeSurfer turns a FreeSurfer subject (``surf/``, ``mri/T1.mgz``) into the SurfRelax
files that importSurfaceOFF (io/surface.py) reads, all in ``<subject>/surfRelax``: one ``.off``
per surface, the curvature as a ``.vff`` and the volume anatomy as NIfTI. For the volume, MATLAB
shells out to FreeSurfer's ``mri_convert --out_orientation RAS --cropsize ... --crop ...``.
Here that step is done in Python -- :func:`load_mgh`, :func:`mri_reorient_ras`,
:func:`mri_extract` and :func:`mri_write_nifti`, chained by :func:`mri_convert` -- so no
FreeSurfer installation is needed. mrTools has no MGH reader (FreeSurfer's own load_mgh.m and
MRIread.m are not in the tree), so :func:`load_mgh` follows the format as load_mgh.m reads it.

Verification status
-------------------
**Checked against MATLAB's output on 2026-11-24** (tests/test_freesurfer_import.py, with
``MRPY_TEST_FREESURFER`` or ``~/dataLocal/freesurfer/CBPatient4_7T`` holding the subject): for
CBPatient4_7T (0.7 mm, cropped to 256^3), the direct reader plus freeSurfer2off reproduces the
.off files MATLAB wrote, vertex for vertex and triangle for triangle, and the curvature file; the
Python mri_convert reproduces the voxel data, qform and sform of the volume MATLAB's import
produced exactly, and every other header field once dim_info, dim(5:8) and scl_slope take MATLAB's
cbiCreateNiftiHeader values (that file's header was last written by MATLAB, so mri_convert's own
choice there is unknown; see :func:`mri_write_nifti`). Only one subject has been compared, so the
conventions in :func:`mri_reorient_ras` and :func:`mri_extract` are confirmed for a conformed
256^3 volume cropped to its full size; other crop sizes rest on the same rules, checked
synthetically. The readers were also checked against nibabel 5.3's independent readers.

**MATLAB's chain displaces the surfaces** (confirmed 2026-11-24; the .off files written here stay
MATLAB's, and io.surface.import_surface_off corrects it at import by default): freeSurfer2off
subtracts 1 mm and importSurfaceOFF's world2array adds 2 mm back where the 1-based offset should
be one *voxel*, so surfaces land (1/d - 1) voxels off the anatomy along +x, +y, +z for voxel size
d -- 0.43 voxel (0.3 mm per axis) for the 0.7 mm CBPatient4_7T, nothing at 1 mm.
validation/surface_offset_check.py shows it in the image: the white/grey boundary is sharpest at
FreeSurfer's own vertex positions, not at MATLAB's (docs/differences.md, "FreeSurfer import").
"""

from __future__ import annotations

import gzip
import os
import struct

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import get_last_dir, setext
from ..mlab import mlength, mround
from . import nifti as nifti_io
from .matfile import MatStruct, is_empty

__all__ = ["freesurfer_fread3", "freesurfer_read_surf", "freesurfer_read_curv", "load_mgh",
           "load_surf_freesurfer", "freesurfer2off", "write_off", "save_vff",
           "mri_reorient_ras", "mri_extract", "mri_write_nifti", "mri_convert",
           "mlr_import_freesurfer"]

TRIANGLE_FILE_MAGIC_NUMBER = 16777214
QUAD_FILE_MAGIC_NUMBER = 16777215
NEW_VERSION_MAGIC_NUMBER = 16777215          # curvature files (freesurfer_read_curv)

DEFAULT_VOLUME_SIZE = (176, 256, 256)        # freeSurfer2off / mlrImportFreeSurfer
DEFAULT_PIXEL_SIZE = (1.0, 1.0, 1.0)


def _fread(fid, dtype, count):
    """MATLAB ``fread(fid, count, precision)`` as float64. MATLAB returns fewer values at the end
    of the file and then fails on the reshape; this raises straight away."""
    dt = np.dtype(dtype)
    buf = fid.read(dt.itemsize * count)
    if len(buf) != dt.itemsize * count:
        raise ValueError(f"unexpected end of file reading {count} values from {fid.name}")
    return np.frombuffer(buf, dtype=dt).astype(float)


# ------------------------------------------------------------------------ freesurfer_fread3.m
def freesurfer_fread3(fid) -> int:
    """``retval = freesurfer_fread3(fid)``: a 3-byte big-endian integer."""
    b = fid.read(3)
    if len(b) != 3:
        raise ValueError("(freesurfer_fread3) unexpected end of file")
    return (b[0] << 16) + (b[1] << 8) + b[2]


def _fread3_many(fid, count) -> np.ndarray:
    """``count`` successive freesurfer_fread3 values (the quad-file face loop, vectorised)."""
    buf = fid.read(3 * count)
    if len(buf) != 3 * count:
        raise ValueError("(freesurfer_fread3) unexpected end of file")
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3).astype(np.int64)
    return ((b[:, 0] << 16) + (b[:, 1] << 8) + b[:, 2]).astype(float)


# ---------------------------------------------------------------------- freesurfer_read_surf.m
def freesurfer_read_surf(fname):
    """``[vertices, faces] = freesurfer_read_surf(fname)``: a FreeSurfer surface file.

    Returns ``(vertices, faces)`` as float64, like MATLAB's fread: vertices (Nvertices x 3) in mm,
    in FreeSurfer's surface RAS (tkregister RAS: +x right, +y anterior, +z superior, origin at
    the centre voxel of the conformed volume); faces (Nfaces x 3 for a triangle file, x 4 for a
    quadrangle file) **1-based** as in MATLAB. The volume-geometry block that recent FreeSurfer
    versions append after the faces is ignored, as in MATLAB.

    Triangle files: 3-byte magic 16777214, a "created by ..." line and an empty line (MATLAB's
    two ``fgets``), int32 counts, float32 vertices, int32 faces, all big-endian. Quadrangle files
    (magic 16777215): 3-byte counts, int16 vertices in 1/100 mm and 3-byte face indices. Other
    magic numbers (including FreeSurfer's newer float quad files) raise, as in MATLAB.
    """
    fname = os.fspath(fname)
    mlr.disp(f"(freesurfer_read_surf) reading surface file: {fname}")
    with open(fname, "rb") as fid:
        magic = freesurfer_fread3(fid)
        if magic == QUAD_FILE_MAGIC_NUMBER:
            n_vertices = freesurfer_fread3(fid)
            n_faces = freesurfer_fread3(fid)
            vertices = _fread(fid, ">i2", n_vertices * 3) / 100
            # MATLAB reads the faces only when asked for two outputs (and then fails on its
            # own `faces = faces + 1` with one output); here they are always read
            faces = _fread3_many(fid, n_faces * 4).reshape(n_faces, 4)
        elif magic == TRIANGLE_FILE_MAGIC_NUMBER:
            fid.readline()                                 # creation date text line
            fid.readline()                                 # info text line
            n_vertices = int(_fread(fid, ">i4", 1)[0])
            n_faces = int(_fread(fid, ">i4", 1)[0])
            vertices = _fread(fid, ">f4", n_vertices * 3)
            faces = _fread(fid, ">i4", n_faces * 3).reshape(n_faces, 3)
        else:
            raise ValueError(f"unknown magic number in surface file {fname}.")
    # MATLAB: reshape(vertices, 3, Nvertices)' -- x, y, z of each vertex are consecutive
    vertices = vertices.reshape(n_vertices, 3)
    return vertices, faces + 1                             # 1-based for MATLAB compatibility


# ---------------------------------------------------------------------- freesurfer_read_curv.m
def freesurfer_read_curv(fname):
    """``[curv, fnum] = freesurfer_read_curv(fname)``: a FreeSurfer curvature (morph data) file.

    Returns ``(curv, fnum)``: one float64 value per vertex as a 1-D array (MATLAB: a column) and
    the number of faces stored in the file. New-format files (3-byte magic 16777215, int32 vnum,
    fnum and values per vertex, float32 values) and old-format files (3-byte vnum and fnum,
    int16 values in 1/100) are read, both big-endian.
    """
    fname = os.fspath(fname)
    mlr.disp(f"(freesurfer_read_curv) reading curvature file: {fname}")
    with open(fname, "rb") as fid:
        vnum = freesurfer_fread3(fid)
        if vnum == NEW_VERSION_MAGIC_NUMBER:
            vnum = int(_fread(fid, ">i4", 1)[0])
            fnum = int(_fread(fid, ">i4", 1)[0])
            _fread(fid, ">i4", 1)                          # vals_per_vertex, unused
            curv = _fread(fid, ">f4", vnum)
        else:
            fnum = freesurfer_fread3(fid)
            curv = _fread(fid, ">i2", vnum) / 100
    return curv, fnum


# ----------------------------------------------------------------------- load_mgh (FreeSurfer)
_MGH_DATA_OFFSET = 284
# MGH type code -> (FreeSurfer name, big-endian dtype, NIfTI datatype code, bitpix)
_MGH_TYPES = {0: ("MRI_UCHAR", ">u1", 2, 8), 1: ("MRI_INT", ">i4", 8, 32),
              3: ("MRI_FLOAT", ">f4", 16, 32), 4: ("MRI_SHORT", ">i2", 4, 16),
              10: ("MRI_USHRT", ">u2", 512, 16)}
# FreeSurfer's default "coronal" geometry (MRIallocHeader) for a file without RAS information:
# x towards left, y towards inferior, z towards anterior (LIA), 1 mm voxels, centre at 0.
_LIA = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _vox2ras(dims, delta, mdc, pxyz_c) -> np.ndarray:
    """FreeSurfer's vox2ras (0-based voxels): ``[Mdc*D, Pxyz_c - Mdc*D*dims/2]``.

    The centre of the volume -- the voxel that sits at ``c_ras`` -- is ``dims/2`` in floating
    point (load_mgh.m's ``Pcrs_c = [ndim1/2 ndim2/2 ndim3/2]``, MRIxfmCRS2XYZ's
    ``width/2.0``): voxel 128 of 256, not 127.5."""
    m = np.eye(4)
    m[:3, :3] = np.asarray(mdc, dtype=float) * np.asarray(delta, dtype=float)   # scales columns
    m[:3, 3] = np.asarray(pxyz_c, dtype=float) - m[:3, :3] @ (np.asarray(dims[:3], float) / 2)
    return m


def load_mgh(fname, header_only: bool = False):
    """FreeSurfer's ``[vol, M, mr_parms, volsz] = load_mgh(fname)`` for .mgh and .mgz files.

    Returns a :class:`MatStruct` with

    * ``vol``: the data, indexed ``vol[i, j, k(, frame)]`` with i the fastest-varying (column)
      index, as load_mgh returns it (MRIread swaps the first two dimensions; this does not).
      The file's data type is kept (MATLAB converts to double); None with ``header_only``.
    * ``M``: the 4x4 vox2ras for 0-based voxel indices (load_mgh's ``M``).
    * ``mr_parms``: ``[tr flipangle te ti (fov)]`` from the optional block after the data (TR
      in ms, flip angle in radians), or None when the file has no such block.
    * ``volsz``: ``[width height depth nframes]``.
    * the raw header: ``type`` (MGH type code), ``dof``, ``ras_good_flag``, ``delta`` (voxel
      sizes), ``Mdc`` (3x3, columns = direction cosines of the i, j, k axes) and ``Pxyz_c``
      (``c_ras``, the scanner coordinate of voxel ``volsz/2``). The float32 values are kept
      exactly (as float64), so voxel sizes written back out are bit-identical.

    The file is recognised as gzip-compressed (.mgz) by its first two bytes. Without RAS
    information (``ras_good_flag`` 0) load_mgh.m returns an empty ``M``; this uses FreeSurfer's
    default coronal geometry instead (what mri_convert would use). Types: uchar, short, int,
    float and ushort (MRI_LONG and MRI_BITMAP raise).
    """
    fname = os.fspath(fname)
    with open(fname, "rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"
    with (gzip.open if compressed else open)(fname, "rb") as f:
        hdr = f.read(_MGH_DATA_OFFSET)
        if len(hdr) < _MGH_DATA_OFFSET:
            raise ValueError(f"(load_mgh) {fname}: file too short for an MGH header")
        version, width, height, depth, nframes, mtype, dof = struct.unpack(">7i", hdr[:28])
        ras_good_flag = struct.unpack(">h", hdr[28:30])[0]
        if version != 1:
            raise ValueError(f"(load_mgh) {fname}: unknown MGH version {version}")
        if mtype not in _MGH_TYPES:
            raise ValueError(f"(load_mgh) {fname}: unsupported MGH data type {mtype}")
        if ras_good_flag > 0:
            delta = np.frombuffer(hdr, ">f4", 3, 30).astype(float)
            # stored x_r x_a x_s y_r y_a y_s z_r z_a z_s; MATLAB reshape(Mdc,[3 3]) makes
            # them the columns
            mdc = np.frombuffer(hdr, ">f4", 9, 42).astype(float).reshape(3, 3).T
            pxyz_c = np.frombuffer(hdr, ">f4", 3, 78).astype(float)
        else:
            delta, mdc, pxyz_c = np.ones(3), _LIA.copy(), np.zeros(3)
        volsz = [width, height, depth, nframes]
        vol = None
        mr_parms = None
        if not header_only:
            dt = np.dtype(_MGH_TYPES[mtype][1])
            n = width * height * depth * nframes
            buf = f.read(n * dt.itemsize)
            if len(buf) != n * dt.itemsize:
                raise ValueError(f"(load_mgh) {fname}: file has fewer voxels than its header says")
            vol = np.frombuffer(buf, dtype=dt).astype(dt.newbyteorder("="))
            vol = vol.reshape(volsz, order="F")
            if nframes == 1:
                vol = vol[..., 0]                          # MATLAB drops the trailing singleton
            tail = f.read(20)                              # tr, flip angle, te, ti, fov
            if len(tail) >= 16:
                mr_parms = np.frombuffer(tail, ">f4", len(tail) // 4).astype(float)

    mgh = MatStruct()
    mgh.filename = fname
    mgh.vol = vol
    mgh.M = _vox2ras(volsz, delta, mdc, pxyz_c)
    mgh.mr_parms = mr_parms
    mgh.volsz = np.asarray(volsz, dtype=float)
    mgh.type = float(mtype)
    mgh.dof = float(dof)
    mgh.ras_good_flag = float(ras_good_flag)
    mgh.delta = delta
    mgh.Mdc = mdc
    mgh.Pxyz_c = pxyz_c
    return mgh


# ---------------------------------------------------------------- freeSurfer2off.m, writeOFF.m
def _three(x, default, what):
    v = list(default) if x is None else [float(a) for a in np.ravel(np.asarray(x, dtype=float))]
    if len(v) < 3:
        raise ValueError(f"(freeSurfer2off) {what} needs three values, got {v}")
    return v[:3]


def _off_vertices(vertices, volume_size, pixel_size) -> np.ndarray:
    """freeSurfer2off's shift, in double as MATLAB does it: ``vertices - 1``, then
    ``+ pixelSize(k)*volumeSize(k)/2`` per axis (the product first, then the division)."""
    v = np.asarray(vertices, dtype=float) - 1
    for k in range(3):
        v[:, k] = v[:, k] + pixel_size[k] * volume_size[k] / 2
    return v


def _refuse_read_only(path, what=None):
    """Before each write of the FreeSurfer conversion: these files go into a subject's surfRelax
    folder -- the session's data outside its folder (at work the NFS master copy) --, so while
    the session is open read-only (the GUI's --read-only) nothing is written, wherever the file
    is: ReadOnlySessionError (io/writeguard.py ``anywhere``). Nothing otherwise."""
    from .writeguard import check_write
    path = os.fspath(path)
    check_write(path, what=what or f"FreeSurfer conversion: {os.path.basename(path)}",
                anywhere=True)


def _write_off_binary(path, vtcs, tris0, n_vtcs=None, n_tris=None):
    """The OFF BINARY layout freeSurfer2off and writeOFF write: big endian, int32 counts
    [Nvtcs Ntris 0], float32 x y z per vertex, then per face int32 [3 i j k 0] (0-based). A
    session open read-only refuses it first (:func:`_refuse_read_only`)."""
    _refuse_read_only(path)
    tris0 = np.asarray(tris0, dtype=float)
    n = tris0.shape[0]
    faces = np.column_stack([np.full(n, 3.0), tris0, np.zeros(n)])
    n_vtcs = np.asarray(vtcs).shape[0] if n_vtcs is None else n_vtcs
    n_tris = n if n_tris is None else n_tris
    with open(path, "wb") as fid:
        fid.write(b"OFF BINARY\n")
        fid.write(np.asarray([float(n_vtcs), float(n_tris), 0.0]).astype(">i4").tobytes())
        fid.write(np.asarray(vtcs, dtype=float).astype(">f4").tobytes())   # x1 y1 z1 x2 ...
        fid.write(faces.astype(">i4").tobytes())


def load_surf_freesurfer(fs_surf, volume_size=None, pixel_size=None):
    """The surface loadSurfOFF would return for the .off file freeSurfer2off writes.

    Reads ``fs_surf`` with :func:`freesurfer_read_surf` and applies freeSurfer2off's conversion
    from FreeSurfer's surface RAS to SurfRelax world coordinates,
    ``vtcs - 1 + pixelSize.*volumeSize/2`` (defaults [176 256 256] and [1 1 1]), rounded to
    float32 as the .off file stores them -- so this *is* the direct FreeSurfer import, without
    the file. Returns a :class:`MatStruct` with loadSurfOFF's fields (``filename`` is the
    FreeSurfer file): ``Nvtcs``, ``Ntris``, ``Nedges`` (0), ``vtcs`` and ``tris`` (1-based).

    Quadrangle surfaces raise: freeSurfer2off would write a corrupt file (see
    :func:`freesurfer2off`).
    """
    volume_size = _three(volume_size, DEFAULT_VOLUME_SIZE, "volumeSize")
    pixel_size = _three(pixel_size, DEFAULT_PIXEL_SIZE, "pixelSize")
    vertices, faces = freesurfer_read_surf(fs_surf)
    if faces.shape[1] != 3:
        raise ValueError(f"(freeSurfer2off) {fs_surf} is a quadrangle surface; freeSurfer2off "
                         "only converts triangle surfaces")
    surf = MatStruct()
    surf.filename = os.fspath(fs_surf)
    surf.Nvtcs = float(vertices.shape[0])
    surf.Ntris = float(faces.shape[0])
    surf.Nedges = 0.0
    surf.vtcs = _off_vertices(vertices, volume_size, pixel_size).astype(np.float32).astype(float)
    surf.tris = faces
    return surf


def freesurfer2off(fs_surf, off_surf, volume_size=None, pixel_size=None):
    """``freeSurfer2off(fsSurf, offSurf, <volumeSize>, <pixelSize>)``: FreeSurfer surface -> .off.

    FreeSurfer's surface coordinates are mm from the centre of the volume; SurfRelax's start at
    a corner, so half the volume size in mm is added (``volumeSize`` defaults to [176 256 256],
    the size mlrImportFreeSurfer crops the anatomy to, ``pixelSize`` to [1 1 1]), and 1 is
    subtracted "for OFF compatibility". Faces become 0-based. ``off_surf`` is used as given.

    Deviations (docs/differences.md): a quadrangle surface raises (MATLAB writes faces of four
    indices with a vertex count of 3, a file loadSurfOFF misreads), and surfaces with one or two
    triangles work (MATLAB's ``repmat(3,1,length(triangles))`` fails for them).
    """
    surf = load_surf_freesurfer(fs_surf, volume_size, pixel_size)
    # float64(float32(x)) is written back as float32 x: the file is what MATLAB writes
    _write_off_binary(os.fspath(off_surf), surf.vtcs, surf.tris - 1)


def write_off(surf, out_name):
    """``writeOFF(surf, outName)``: write a surface struct (as loadSurfOFF returns it) as .off.

    The extension is forced to .off. Triangles go back to 0-based; if the vertices were shifted
    into array coordinates by xformSurfaceWorld2Array, the untouched ``originalVtcs`` are
    written. The counts come from ``Nvtcs``/``Ntris``, as in MATLAB.
    """
    vtcs = surf.vtcs
    # MATLAB tests isfield; an empty originalVtcs (which nothing creates) would leave the file
    # without vertices, so it is skipped here
    if "originalVtcs" in surf and not is_empty(surf.originalVtcs):
        vtcs = surf.originalVtcs
    _write_off_binary(setext(os.fspath(out_name), "off"), vtcs, np.asarray(surf.tris) - 1,
                      n_vtcs=float(np.ravel(surf.Nvtcs)[0]), n_tris=float(np.ravel(surf.Ntris)[0]))


# ---------------------------------------------------------------------------------- saveVFF.m
def save_vff(filename, data):
    """``saveVFF(filename, data)``: per-vertex values as a VFF "volume", the curvature format.

    The values are stored as big-endian uint16 ``data/scale + 32767`` with
    ``scale = max(abs(data))/32767``, rounded half away from zero (MATLAB's fwrite), and the
    header records ``value=32767 <scale>`` with scale printed by ``%f`` -- six decimals, so a
    small scale loses digits. loadVFF (io/surface.py) decodes ``(v - (65535 - 32767))*scale``,
    i.e. one quantum below the value saved: both MATLAB quirks, kept so the files match.
    All-zero data give scale 0, NaN values and, as in fwrite, zeros in the file. A session open
    read-only refuses it first (:func:`_refuse_read_only`).
    """
    filename = setext(os.fspath(filename), "vff")          # sprintf('%s.vff',stripext(filename))
    _refuse_read_only(filename)
    data = np.squeeze(np.asarray(data, dtype=float))
    datalen = mlength(data)
    max_value = 2 ** 15 - 1
    scale = float(np.nanmax(np.abs(data))) / max_value
    offset = max_value
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.ravel(data, order="F") / scale + offset
    lines = ["ncaa",
             "rank=3;",
             "type=raster;",
             "format=slice;",
             "size=1 1 %i;" % datalen,
             "origin=-1.000000 -1.000000 -0.000000;",
             "extent=0 0 %i;" % (datalen - 1),
             "aspect=1.000000 1.000000 1.000000;",
             "bands=1;",
             "bits=16;",
             "value=%i %f;" % (offset, scale),               # %f: six decimals, as MATLAB's
             "byte_order=big_endian;",
             "data_origin=left_anterior_superior;",
             "data_order=yzx;"]
    header = "".join(line + "\n" for line in lines)
    # fwrite(f,data,'uint16'): round half away from zero, saturate, NaN -> 0
    stored = np.clip(mround(np.nan_to_num(values, nan=0.0)), 0, 2 ** 16 - 1)
    with open(filename, "wb") as f:
        f.write(header.encode("latin-1"))
        f.write(bytes([12]))                               # fwrite(f,12,'uint8')
        f.write(b"\n")
        f.write(stored.astype(">u2").tobytes())


# ------------------------------------------------------------------ mri_convert (FreeSurfer)
def _signed_permutation(vox2vox, tol_rot=1e-6, tol_shift=1e-4):
    """(R, t) with R a signed permutation and t integers if ``vox2vox`` is one (within
    floating-point noise), else None."""
    r = np.asarray(vox2vox, dtype=float)[:3, :3]
    t = np.asarray(vox2vox, dtype=float)[:3, 3]
    rr, tr = np.rint(r), np.rint(t)
    if np.abs(r - rr).max() > tol_rot or np.abs(t - tr).max() > tol_shift:
        return None
    if not (np.all(np.count_nonzero(rr, axis=0) == 1) and np.all(np.count_nonzero(rr, axis=1) == 1)
            and np.all(np.abs(rr[rr != 0]) == 1)):
        return None
    return rr.astype(int), tr.astype(int)


def _permute_volume(vol, rr, tr, out_dims) -> np.ndarray:
    """Output voxel x (0-based) takes input voxel ``rr @ x + tr``; outside the input -> 0."""
    src_dims = vol.shape[:3]
    feeds, idx, ok = [], [], []                            # per *input* axis r
    for r in range(3):
        a = int(np.flatnonzero(rr[r])[0])                  # the output axis that drives axis r
        ii = rr[r, a] * np.arange(out_dims[a]) + tr[r]
        feeds.append(a)
        idx.append(ii)
        ok.append((ii >= 0) & (ii < src_dims[r]))
    gathered = np.zeros(tuple(out_dims[a] for a in feeds) + vol.shape[3:], dtype=vol.dtype)
    gathered[np.ix_(ok[0], ok[1], ok[2])] = vol[np.ix_(idx[0][ok[0]], idx[1][ok[1]], idx[2][ok[2]])]
    axes = list(np.argsort(feeds)) + list(range(3, vol.ndim))
    return np.asfortranarray(gathered.transpose(axes))


def mri_reorient_ras(mgh):
    """``mri_convert --out_orientation RAS``: the volume resliced into RAS orientation.

    ``mgh`` is what :func:`load_mgh` returns, and so is the result, with ``vol``, ``M`` and
    ``Mdc`` replaced (``volsz``, ``delta``, ``Pxyz_c``, ``type`` and ``mr_parms`` are kept).

    mri_convert copies the input header into a template, replaces only its direction cosines
    by the requested orientation (MRIorientationStringToDircos) and reslices the input into it
    (MRIresample): the template keeps the input's width/height/depth, voxel sizes and ``c_ras``
    as they are. FreeSurfer's T1.mgz is "conformed" (cubic, isotropic, LIA), so the reslice is
    an exact permutation of voxels and that is all this implements; any other geometry raises
    NotImplementedError (mri_convert would interpolate trilinearly).

    UNVERIFIED (to check against the volume mlrImportFreeSurfer wrote):

    * the centre: the template's voxel ``dims/2`` sits at ``c_ras`` as the input's does
      (FreeSurfer's vox2ras), so on a flipped axis output voxel ``i`` samples input voxel
      ``N - i``, not ``N - 1 - i``: output slice 0 is outside the input and set to 0, and input
      slice 0 is dropped. An exact flip (nibabel's ``as_closest_canonical``) differs by one
      voxel on those axes -- for LIA -> RAS, on x and z. Mailing-list reports of mri_convert
      --out_orientation "losing the last slice" agree with this rule.
    * values are copied exactly. mri_convert computes the voxel map in single precision and
      samples trilinearly, so if its coordinates come out a hair off integers its edge slices,
      or (if it truncates rather than rounds to uchar) some values, could differ by one.
    * input voxels within one or two of the far edge: FreeSurfer's resampler may treat them as
      outside (its trilinear bounds test); here only voxels outside the volume are zero.
    """
    vol = mgh.vol
    if vol is None:
        raise ValueError("(mri_reorient_ras) the volume was loaded with header_only")
    dims = [int(x) for x in np.ravel(mgh.volsz)[:3]]
    src_v2r = _vox2ras(dims, mgh.delta, mgh.Mdc, mgh.Pxyz_c)
    out_v2r = _vox2ras(dims, mgh.delta, np.eye(3), mgh.Pxyz_c)   # the RAS template
    perm = _signed_permutation(np.linalg.solve(src_v2r, out_v2r))
    if perm is None:
        raise NotImplementedError(
            "(mri_reorient_ras) the volume is not a voxel permutation of an RAS volume (oblique, "
            "anisotropic or non-cubic); mri_convert would interpolate, which is not ported. "
            "FreeSurfer's conformed volumes (T1.mgz, orig.mgz, ...) are always permutations.")
    out = mgh.copy(deep=False)
    out.vol = _permute_volume(vol, perm[0], perm[1], dims)
    out.M = out_v2r
    out.Mdc = np.eye(3)
    return out


def mri_extract(mri, x0, y0, z0, dx, dy, dz):
    """FreeSurfer's ``MRIextract(mri, NULL, x0, y0, z0, dx, dy, dz)``: a sub-volume.

    ``(x0, y0, z0)`` is the 0-based first voxel. The vox2ras is shifted so every voxel keeps its
    scanner coordinate (MRIcalcCRASforExtractedVolume moves ``c_ras`` accordingly).

    UNVERIFIED: as MRIextractInto validates its arguments, a start beyond the volume raises, a
    negative start is moved to 0 and the size is cut at the far edge -- the result is smaller
    than asked for, never padded -- and the geometry follows the clipped window. (With
    mlrImportFreeSurfer's centred crop this only happens when the anatomy is smaller than
    volumeCropSize, and freeSurfer2off then still shifts the surfaces by the requested size.)
    """
    vol = mri.vol
    w, h, d = vol.shape[:3]
    x0, y0, z0, dx, dy, dz = (int(v) for v in (x0, y0, z0, dx, dy, dz))
    if x0 >= w or y0 >= h or z0 >= d:
        raise ValueError(f"MRIextractInto: bad src location ({x0}, {y0}, {z0})")
    x0, y0, z0 = max(x0, 0), max(y0, 0), max(z0, 0)
    dx, dy, dz = min(dx, w - x0), min(dy, h - y0), min(dz, d - z0)
    out = mri.copy(deep=False)
    out.vol = np.asfortranarray(vol[x0:x0 + dx, y0:y0 + dy, z0:z0 + dz])
    m = np.array(mri.M, dtype=float)
    m[:3, 3] = m[:3, :3] @ np.array([x0, y0, z0], dtype=float) + m[:3, 3]
    out.M = m
    out.volsz = np.asarray([dx, dy, dz] + list(np.ravel(mri.volsz)[3:]), dtype=float)
    out.Pxyz_c = (m @ np.array([dx / 2, dy / 2, dz / 2, 1.0]))[:3]
    return out


def _mri_convert_crop(mri, cropsize=None, crop=None):
    """mri_convert's ``--cropsize sx sy sz --crop cx cy cz`` (defaults 256 256 256 and 128 128 128):
    MRIextract from ``crop - cropsize/2`` (C integer division)."""
    size = [256, 256, 256] if cropsize is None else [int(mround(v)) for v in np.ravel(cropsize)]
    center = [128, 128, 128] if crop is None else [int(mround(v)) for v in np.ravel(crop)]
    start = [c - s // 2 for c, s in zip(center, size)]
    return mri_extract(mri, *start, *size)


def mri_write_nifti(mri, fname):
    """Write ``mri`` as mri_convert does with ``--out_type nii`` (a ``.nii`` name) or
    ``--out_type nifti1`` (``.img``/``.hdr``: a pair). Returns the header written.

    Native (little-endian) byte order, the data type of the MGH file, column-major data. Header:
    dim ``[3 w h d 0 0 0 0]`` (4 and the frame count with frames); pixdim ``[qfac xsize ysize
    zsize TR/1000 1 1 1]`` (TR from the MGH file's optional block, 0 without one); xyzt_units 10
    (mm, s); qform_code and sform_code 1 (scanner anat), both the vox2ras (quaternion via the
    NIfTI algorithm, cbiHomogeneousToQuaternion); vox_offset 352 with 4 zero extension bytes for
    ``.nii``, 0 for a pair; magic ``n+1``/``ni1``.

    Checked on 2026-11-24 against CBPatient4_7T_mprage_pp.nii, the volume MATLAB's import wrote:
    voxel data, qform and sform identical, and every other header field equal once dim_info,
    dim(5:8) and scl_slope take MATLAB's cbiCreateNiftiHeader values (that file's header was
    last written by MATLAB, so what mri_convert itself puts in those three is still unknown;
    they do not affect reading). ``descrip`` cannot match mri_convert's "FreeSurfer <build
    date>"; this writes "mrpytools mri_convert". A session open read-only refuses it first
    (:func:`_refuse_read_only`).
    """
    single, hdr_name, img_name = nifti_io.nifti_paths(os.fspath(fname))
    for p in dict.fromkeys((hdr_name, img_name)):
        _refuse_read_only(p)
    vol = np.asarray(mri.vol)
    _, _, datatype, bitpix = _MGH_TYPES[int(mri.type)]
    nframes = vol.shape[3] if vol.ndim > 3 else 1
    m = np.array(mri.M, dtype=float)
    quatern, qfac, _ = nifti_io.homogeneous_to_quaternion(m)
    mr_parms = mri.get("mr_parms")
    tr = float(np.ravel(mr_parms)[0]) if mr_parms is not None and np.size(mr_parms) else 0.0
    delta = np.ravel(np.asarray(mri.delta, dtype=float))

    h = MatStruct()
    h.endian = "l"
    # dim_info, dim(5:8) and scl_slope as MATLAB's cbiCreateNiftiHeader makes them (' ' = 32,
    # zeros, 1): the one real volume available (CBPatient4_7T_mprage_pp.nii) has exactly these,
    # because its header was last written by MATLAB (mlrImportFreeSurfer itself does not rewrite
    # it). What mri_convert writes there is unknown; none of the three changes how it is read.
    h.dim_info = 32.0
    h.dim = np.array([3.0 if nframes == 1 else 4.0, vol.shape[0], vol.shape[1], vol.shape[2],
                      nframes if nframes > 1 else 0, 0, 0, 0]).reshape(8, 1)
    h.intent_ps = np.zeros((3, 1))
    h.intent_code = 0.0
    h.datatype = float(datatype)
    h.bitpix = float(bitpix)
    h.slice_start = 0.0
    h.pixdim = np.array([qfac, delta[0], delta[1], delta[2], tr / 1000.0, 1, 1, 1]).reshape(8, 1)
    h.vox_offset = 352.0 if single else 0.0
    h.scl_slope = 1.0
    h.scl_inter = 0.0
    h.slice_end = 0.0
    h.slice_code = 0.0
    h.xyzt_units = 10.0
    h.cal_max = 0.0
    h.cal_min = 0.0
    h.slice_duration = 0.0
    h.toffset = 0.0
    h.descrip = "mrpytools mri_convert".ljust(80, "\x00")
    h.aux_file = "\x00" * 24
    h.qform_code = 1.0
    h.sform_code = 1.0
    h.quatern_b, h.quatern_c, h.quatern_d = (float(q) for q in quatern)
    h.qoffset_x, h.qoffset_y, h.qoffset_z = (float(v) for v in m[:3, 3])
    h.srow_x, h.srow_y, h.srow_z = (m[i:i + 1, :].copy() for i in range(3))
    h.intent_name = "\x00" * 16

    dt = np.dtype(_MGH_TYPES[int(mri.type)][1]).newbyteorder("<")
    payload = vol.astype(dt, copy=False).tobytes(order="F")
    if single:
        with open(hdr_name, "wb") as f:                    # header filled in below
            f.write(b"\x00" * 352)
            f.write(payload)
        return nifti_io.write_header(h, hdr_name)
    written = nifti_io.write_header(h, hdr_name)
    with open(img_name, "wb") as f:
        f.write(payload)
    return written


def mri_convert(in_file, out_file, *, cropsize=None, crop=None):
    """``mri_convert --out_type nii|nifti1 --out_orientation RAS [--cropsize sx sy sz]
    [--crop cx cy cz] in_file out_file`` -- the two forms mlrImportFreeSurfer runs.

    The output type follows the extension of ``out_file`` (``.nii`` or ``.img``/``.hdr``).
    Cropping (mri_convert does it after reslicing) happens when either option is given; the
    other then takes mri_convert's default (size 256 256 256, centre 128 128 128). Returns the
    output's header as mrTools reads it (cbiReadNiftiHeader).
    """
    mri = mri_reorient_ras(load_mgh(in_file))
    if cropsize is not None or crop is not None:
        mri = _mri_convert_crop(mri, cropsize, crop)
    mri_write_nifti(mri, out_file)
    return nifti_io.read_header(out_file)


# ---------------------------------------------------------------------- mlrImportFreeSurfer.m
def mlr_import_freesurfer(freesurfer_dir=None, *, out_dir=None, wm_file="smoothwm",
                          gm_file="pial", curv_file="curv", inf_file="inflated",
                          anat_file="T1.mgz", base_name=None, volume_crop_size=DEFAULT_VOLUME_SIZE,
                          nifti_ext=None, default_params=False):
    """``params = mlrImportFreeSurfer(...)``: write a FreeSurfer subject's SurfRelax files.

    ``freesurfer_dir`` is the subject directory (MATLAB: the current directory), which must have
    ``surf/`` and ``mri/``. Into ``out_dir`` (default ``<subject>/surfRelax``) go, with
    ``base_name`` defaulting to the subject directory's name:

    * ``<base>_mprage_pp.img/.hdr`` (or ``.nii``, by the niftiFileExtension preference or
      ``nifti_ext``): ``mri/<anat_file>`` resliced to RAS and cropped around its centre to
      ``volume_crop_size`` (mri_convert's ``--cropsize`` with ``--crop round(dims/2)``); a
      volume with an odd dimension is not cropped and volumeCropSize becomes its size;
    * per hemisphere (lh -> left, rh -> right) ``<base>_<hemi>_WM.off``, ``_GM.off`` and
      ``_Inf.off`` from ``surf/<h>.<wm_file>``, ``<gm_file>`` and ``<inf_file>`` by
      freeSurfer2off, with volumeCropSize and the anatomy's voxel size; and
      ``<base>_<hemi>_Curv.vff``, the **negated** ``surf/<h>.<curv_file>``.

    Returns the parameters as MATLAB does (freeSurferDir, outDir, wmFile, gmFile, curvFile,
    infFile, anatFile, baseName, volumeCropSize), or None when a directory is missing or the
    dialog is cancelled. Without ``default_params`` they go through ``mlr.params_dialog``, which
    returns the defaults when no GUI is installed.

    Deviations (docs/differences.md): the anatomy is converted in Python, never by mri_convert;
    the directory created is ``outDir`` (MATLAB creates the default ``<pwd>/surfRelax`` even when
    another outDir was chosen); a missing anatomy falls back to 1 mm voxels, as MATLAB means to
    (it fails on a misspelt variable name). Unverified parts: see :func:`mri_reorient_ras`.
    While the open session is read-only (the GUI's --read-only, ``mlr.read_only``) nothing is
    converted: ReadOnlySessionError -- the subject's surfRelax folder is the user's data (at work
    the FreeSurfer master copy), refused as makeFlat's patch is.
    """
    from ..core.mlr import read_only_message
    from ..core.prefs import get_pref
    from .writeguard import ReadOnlySessionError

    if mlr.read_only:
        raise ReadOnlySessionError(read_only_message(
            "Import FreeSurfer subject", "converting the subject writes its surfRelax files"))
    freesurfer_dir = os.path.abspath(os.fspath(freesurfer_dir or os.getcwd()))
    if not os.path.isdir(os.path.join(freesurfer_dir, "surf")):
        mlr.disp("(mlrImportFreeSurfer) Could not find surf directory")
        return None
    if not os.path.isdir(os.path.join(freesurfer_dir, "mri")):
        mlr.disp("(mlrImportFreeSurfer) Could not find mri directory")
        return None
    if base_name is None:
        base_name = get_last_dir(freesurfer_dir)
    if out_dir is None:
        out_dir = os.path.join(freesurfer_dir, "surfRelax")

    info = [["freeSurferDir", freesurfer_dir, "directory where the freeSurfer files live"],
            ["outDir", os.fspath(out_dir), "directory that OFF surfaces will be written to"],
            ["wmFile", wm_file, "name of the surface defining the white/gray boundary"],
            ["gmFile", gm_file, "name of the surface defining the gray/pial boundary"],
            ["curvFile", curv_file, "name of the file specifing the curvature"],
            ["infFile", inf_file, "name of the inflated surface"],
            ["anatFile", anat_file, "name of the base anatomy file"],
            ["baseName", base_name, "subject initials"],
            ["volumeCropSize", [float(v) for v in np.ravel(volume_crop_size)],
             "Size to crop the volume anatomy to (in voxels)."]]
    defaults = {e[0]: e[1] for e in info}
    answer = dict(defaults) if default_params else mlr.params_dialog(
        "mlrImportFreeSurfer", info, defaults, modal=True)
    if answer is None:
        return None
    params = MatStruct()
    for e in info:
        params[e[0]] = answer.get(e[0], defaults[e[0]])
    params.volumeCropSize = np.asarray(params.volumeCropSize, dtype=float).reshape(1, -1)

    os.makedirs(params.outDir, exist_ok=True)

    # convert the volume to mlr volume
    anat = os.path.join(params.freeSurferDir, "mri", params.anatFile)
    nifti_ext = nifti_ext or get_pref("niftiFileExtension")
    if nifti_ext not in (".nii", ".img"):
        raise ValueError(f"(mlrImportFreeSurfer) niftiFileExtension must be .nii or .img, "
                         f"not {nifti_ext!r}")
    out_file = os.path.join(params.outDir, f"{params.baseName}_mprage_pp{nifti_ext}")
    if os.path.isfile(anat):
        mlr.disp("(mlrImportFreeSurfer) Converting the volume anatomy to nifti format")
        # MATLAB runs mri_convert once without cropping to read the dimensions, then again
        mri = mri_reorient_ras(load_mgh(anat))
        volume_size = list(mri.vol.shape[:3])
        if all(n % 2 == 0 for n in volume_size):          # iseven
            mri = _mri_convert_crop(mri, params.volumeCropSize,
                                    [int(mround(n / 2)) for n in volume_size])
        else:
            # an odd size would need a crop centre between voxels, which mri_convert cannot do
            mlr.disp("(mlrImportFreeSurfer) Odd number of voxels in original freesurfer anatomical "
                     "volume ([%d;%d;%d]), not going to crop..." % tuple(volume_size))
            params.volumeCropSize = np.asarray(volume_size, dtype=float).reshape(1, 3)
        mri_write_nifti(mri, out_file)
    if not os.path.isfile(out_file):
        mlr.disp("(mlrImportFreeSurfer) Could not determine voxel size. Assuming 1x1x1 mm.")
        pixel_size = list(DEFAULT_PIXEL_SIZE)
    else:
        # MATLAB: hdr.pixdim(2:4) of the converted file, as cbiReadNiftiHeader reads it
        pixel_size = [float(v) for v in np.ravel(nifti_io.read_header(out_file).pixdim)[1:4]]

    # import the white and gray matter surface, as well as the inflated surface and curvature
    mlr.disp("(mlrImportFreeSurfer) Converting FreeSurfer surfaces to OFF format")
    surf_dir = os.path.join(params.freeSurferDir, "surf")
    for hemi, hemi_name in (("lh", "left"), ("rh", "right")):
        for fs_name, suffix, what in (
                (params.wmFile, "WM", "inner (white matter) surface"),
                (params.gmFile, "GM", "outer (pial/gray matter) surface"),
                (params.infFile, "Inf", "inflated surface")):
            surf_file = os.path.join(surf_dir, f"{hemi}.{fs_name}")
            off_file = os.path.join(params.outDir, f"{params.baseName}_{hemi_name}_{suffix}.off")
            if os.path.isfile(surf_file):
                freesurfer2off(surf_file, off_file, params.volumeCropSize, pixel_size)
            else:
                mlr.disp(f"(mlrImportFreeSurfer) Could not find {what} "
                         f"{get_last_dir(surf_file, 2)}")
        curv_path = os.path.join(surf_dir, f"{hemi}.{params.curvFile}")
        if os.path.isfile(curv_path):
            curv, _ = freesurfer_read_curv(curv_path)
            save_vff(os.path.join(params.outDir, f"{params.baseName}_{hemi_name}_Curv.vff"), -curv)
        else:
            mlr.disp("(mlrImportFreeSurfer) Could not find curvature file "
                     f"{get_last_dir(curv_path)}")
    return params
