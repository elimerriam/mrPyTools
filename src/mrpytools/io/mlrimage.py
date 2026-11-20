"""mlrImage: mrTools' format-independent image header layer (``mrUtilities/File/mlrImage``).

Ports, restricted to what loadAnat and the tseries code need:

=================================  ==========================================================
MATLAB                             Python
=================================  ==========================================================
``mlrImageHeaderLoad(filename)``   :func:`header_load`
``mlrImageLoad(filename, ...)``    :func:`image_load` (``volNum`` and ``orient`` options)
``mlrImageLoad(data, h)``          :func:`image_load` with ``h=`` (data passed in)
``mlrImageIsHeader(h)``            :func:`is_header` (``fill=True`` = 2-output form)
``mlrImageGetAxisLabels(xform)``   :func:`get_axis_labels`
``mlrImageOrient(orient, d, h)``   :func:`image_orient`
``mlrImageGetNiftiHeader(h)``      :func:`get_nifti_header`
``mlrImageReadNiftiHeader(f)``     :func:`read_nifti_header`
=================================  ==========================================================

An mlrImage header is a :class:`MatStruct` with the fields (sorted, as MATLAB's
``orderfields``) ``base, dim, ext, filename, hdr, nDim, pixdim, qform, sform, talInfo, type,
vol2mag, vol2tal``. ``dim``/``pixdim`` are float row vectors ``(1, nDim)``; ``qform``/``sform``
are 4x4 or ``None`` (``[]``); ``hdr`` is the NIfTI header read from the file.

Supported file types: NIfTI/Analyze (``.nii``, ``.hdr``, ``.img``), ``.nii.gz`` (decompressed
to a temporary directory instead of next to the file as MATLAB does -- same result, no files
written into the session) and single-variable ``.mat`` arrays. Agilent fid/fdf and SDT/EDT
raise ``NotImplementedError``.

``mlrImageXform`` is only ever called by mlrImageLoad with its default arguments here, which
make it a no-op apart from two side effects that *are* reproduced (:func:`_xform_noop`): the
data become double (mlrImageParseArgs converts numeric arguments with ``double()``) and
``dim`` is reset from the data size.
"""

from __future__ import annotations

import gzip
import os
import shutil
import tempfile

import numpy as np

from . import matfile
from . import nifti as nifti_io
from .matfile import MatStruct, is_empty
from ..core.mlr import mlr
from ..core.mlrutil import getext, setext, stripext

__all__ = ["header_load", "image_load", "is_header", "get_axis_labels", "image_orient",
           "get_nifti_header", "read_nifti_header", "load_associated_matlab_header",
           "matlab_size", "loaded_header", "is_image", "get_all_filenames"]

_HEADER_FIELDS = ("dim", "nDim", "pixdim", "qform", "sform", "vol2mag", "vol2tal", "base", "hdr",
                  "ext", "type", "filename", "talInfo")
_OPTIONAL_DEFAULTS = (("qform", None), ("sform", None), ("vol2mag", None), ("vol2tal", None),
                      ("base", None), ("hdr", None), ("ext", ""), ("type", "unknown"),
                      ("filename", ""), ("talInfo", None))


# ----------------------------------------------------------------------------------------------
# small MATLAB helpers
# ----------------------------------------------------------------------------------------------
def matlab_size(a) -> list[int]:
    """MATLAB ``size(a)``: at least 2 entries, trailing singleton dimensions (beyond 2) dropped.
    ``None`` (``[]``) is ``[0 0]``; a scalar is ``[1 1]``; a str is ``[1 len]`` (char row)."""
    if a is None:
        return [0, 0]
    if isinstance(a, str):
        return [1, len(a)]
    s = list(np.shape(a))
    while len(s) > 2 and s[-1] == 1:
        s.pop()
    if len(s) < 2:
        s = [1] * (2 - len(s)) + s if s else [1, 1]
    return [int(x) for x in s]


def _row(values) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(1, -1)


def _vec(x) -> list[float]:
    """Numeric value -> list of floats in MATLAB linear order."""
    if x is None:
        return []
    return [float(v) for v in np.ravel(np.asarray(x, dtype=float), order="F")]


def _massign(lst: list, idx0: int, value, fill=0.0) -> list:
    """MATLAB ``x(idx0+1) = value`` on a vector: grows (zero-filled) if needed."""
    while len(lst) <= idx0:
        lst.append(fill)
    lst[idx0] = value
    return lst


def _matlab_double(data):
    """``double(x)`` (complex data stay complex)."""
    a = np.asarray(data)
    if a.dtype.kind == "c":
        return a.astype(np.complex128, copy=False)
    return a.astype(np.float64, copy=False)


def _permute(data: np.ndarray, order) -> np.ndarray:
    """MATLAB ``permute(data, order)`` with 1-based ``order`` that may exceed ``data.ndim``."""
    order = [int(o) for o in order]
    n = max(len(order), data.ndim)
    a = data.reshape(data.shape + (1,) * (n - data.ndim), order="F") if n > data.ndim else data
    full = order + [k for k in range(1, n + 1) if k not in order]
    out = np.transpose(a, [k - 1 for k in full])
    return nifti_io._matlab_squeeze_trailing(np.asfortranarray(out))


# ----------------------------------------------------------------------------------------------
# mlrImageIsHeader
# ----------------------------------------------------------------------------------------------
def _is_nifti_header(h) -> bool:
    """mlrImageIsNiftiHeader (subfunction of mlrImageIsHeader)."""
    return all(f in h for f in ("intent_ps", "qform44", "sform44", "dim", "pixdim"))


def is_header(h, fill: bool = True):
    """mlrImageIsHeader.

    ``fill=True`` is MATLAB's 2-output form ``[tf h] = mlrImageIsHeader(h)``: returns
    ``(tf, h)`` with defaults filled in, a 2-D image made 3-D, ``pixdim`` resized to ``nDim``
    and fields sorted. ``fill=False`` is the 1-output form: returns ``tf`` only (all 13 fields
    must be present). A NIfTI header is converted to an mlrImage header in both forms.
    """
    if not isinstance(h, MatStruct):
        return (False, h) if fill else False
    if _is_nifti_header(h):
        n = int(_vec(h.dim)[0])
        d = _vec(h.dim)
        p = _vec(h.pixdim)
        hdr = MatStruct()
        hdr.nDim = float(n)
        hdr.dim = _row(d[1:n + 1])
        hdr.qform = h.qform44
        # MATLAB: pixdim(2:dim(1)+1)
        hdr.pixdim = _row(p[1:n + 1])
        hdr.sform = h.sform44
        hdr.hdr = h
        tf, out = is_header(hdr, fill=True)
        return (tf, out) if fill else tf

    required = ("dim",) if fill else _HEADER_FIELDS
    for f in required:
        if f not in h:
            return (False, h) if fill else False
    if not fill:
        return True

    h = h.copy(deep=False)
    dim = _vec(h.dim)
    if "nDim" not in h:
        h.nDim = float(len(dim))
    n_dim = int(_vec(h.nDim)[0]) if not is_empty(h.nDim) else 0
    if n_dim == 2:
        mlr.disp(f"(mlrImageIsHeader) Header shows a 2D ({int(dim[0])}x{int(dim[1])}) image, "
                 f"converting to a 3D ({int(dim[0])}x{int(dim[1])}x1) image")
        n_dim = 3
        h.nDim = 3.0
        dim = _massign(dim, 2, 1.0)
    if "pixdim" not in h:
        pix = [np.nan] * len(dim)
    else:
        pix = _vec(h.pixdim)
    pix = (pix + [np.nan] * max(0, n_dim - len(pix)))[:n_dim]
    for name, default in _OPTIONAL_DEFAULTS:
        if name not in h:
            h[name] = default
    h.dim = _row(dim)
    h.pixdim = _row(pix)
    h.orderfields()
    return True, h


# ----------------------------------------------------------------------------------------------
# mlrImageHeaderLoad
# ----------------------------------------------------------------------------------------------
def _set_header_based_on_nifti(header: MatStruct, hdr: MatStruct) -> MatStruct:
    """setHeaderBasedOnNifti (subfunction of mlrImageHeaderLoad)."""
    qcode = float(hdr.qform_code)
    if qcode == 1:
        header.qform = hdr.qform44
    elif qcode != 0:
        header.qform = hdr.qform44
        mlr.disp(f"(mlrImageHeaderLoad) Unrecognized qform_code: {int(qcode)}")
    scode = float(hdr.sform_code)
    if scode == 1:
        header.sform = hdr.sform44
    elif scode != 0:
        header.sform = hdr.sform44
        mlr.disp(f"(mlrImageHeaderLoad) Unrecognized sform_code: {int(scode)}")
    d = _vec(hdr.dim)
    n_dim = int(d[0])
    if n_dim > 7:
        zeros = [i for i, x in enumerate(d) if x == 0]
        # MATLAB quirk: with no zero entry the code does 'header.nDim == 7' (a comparison),
        # leaving nDim = [] (and then dim/pixdim empty). We use 7, the evident intent.
        n_dim = zeros[0] + 1 if zeros else 7
        mlr.disp(f"(mlrImageheaderLoad) Nifti header has the first element of dim set to {int(d[0])} "
                 f"- but the max number of dimensions possible is 7. Resetting to {n_dim}")
    header.nDim = float(n_dim)
    header.dim = _row(d[1:n_dim + 1])
    p = _vec(hdr.pixdim)
    header.pixdim = _row(p[1:n_dim + 2])   # MATLAB: pixdim(2:nDim+2) (one extra; trimmed later)
    return header


def _header_load_nifti(filename: str, header: MatStruct):
    """mlrImageHeaderLoadNifti."""
    try:
        nifti = nifti_io.read_header(filename)
    except (OSError, ValueError):
        nifti = None
    if nifti is None:
        mlr.disp(f"(mlrImageHeaderLoad) Could not load header for {filename}")
        return None
    header.type = "nifti"
    header.hdr = nifti
    return _set_header_based_on_nifti(header, nifti)


def _gunzip_to_temp(filename: str):
    """Decompress ``x.nii.gz`` to a temporary ``x.nii``; returns (path, tempdir)."""
    tmpdir = tempfile.mkdtemp(prefix="mrpytools_")
    out = os.path.join(tmpdir, os.path.basename(stripext(filename)))
    with gzip.open(filename, "rb") as fi, open(out, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return out, tmpdir


def _header_load_compressed_nifti(filename: str, header: MatStruct):
    """mlrImageHeaderLoadCompressedNifti (header.hdr names refer to the temporary file)."""
    uncompressed = stripext(filename)
    if getext(uncompressed) != "nii":
        mlr.disp(f"(mlrImageHeaderLoadCompressedNifti) File {filename} does not appear to be a "
                 "compressed nifti file (which should have extensions like: filename.nii.gz)")
        return None
    if os.path.isfile(uncompressed):
        path, tmpdir = uncompressed, None
    else:
        path, tmpdir = _gunzip_to_temp(filename)
    try:
        try:
            nifti = nifti_io.read_header(path)
        except (OSError, ValueError):
            nifti = None
    finally:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)
    if nifti is None:
        mlr.disp(f"(mlrImageHeaderLoad) Could not load header for {uncompressed}")
        return None
    header.type = "nifti"
    header.hdr = nifti
    return _set_header_based_on_nifti(header, nifti)


def _header_load_mat(filename: str, header: MatStruct):
    """mlrImageHeaderLoadMAT: a .mat file holding one array."""
    d = matfile.loadmat(filename)
    names = [k for k in d if not k.startswith("__")]
    if len(names) != 1:
        mlr.disp(f"(mlrImageHeaderLoad:mlrImageHeaderLoadMAT) File {filename} has {len(names)} "
                 "variables in it. Should have one variable that contains the image array")
        return None
    header.dim = _row(matlab_size(d[names[0]]))
    return header


def load_associated_matlab_header(filename: str):
    """loadAssociatedMatlabHeader: the ``base`` struct in ``<stem>.mat`` (data set to []), or None."""
    from ..core.validate import isbase
    mat = setext(filename, "mat")
    if not os.path.isfile(mat):
        return None
    d = matfile.loadmat(mat)
    if "base" not in d or not isinstance(d["base"], MatStruct):
        mlr.disp(f"(mlrImageHeaderLoad) Ignoring associated mat file {filename} because is not a MLR header")
        return None
    base = d["base"]
    base.data = None
    try:
        tf, _ = isbase(base)
    except Exception:   # isbase on a malformed struct: MATLAB would just say "not a base"
        tf = False
    if not tf:
        mlr.disp(f"(mlrImageHeaderLoad) Ignoring associated mat file {filename} because is not a MLR header")
        return None
    return base


def header_load(filename):
    """mlrImageHeaderLoad(filename) -> mlrImage header (MatStruct) or None.

    ``filename`` may also be a struct with ``h`` (an mlrImage or NIfTI header) and/or ``data``
    fields, as mlrImageParseArgs packages a ``(data, h)`` argument pair.
    """
    if isinstance(filename, MatStruct):
        return _header_from_struct(filename)
    filename = os.fspath(filename)
    if not os.path.isfile(filename) and not os.path.isdir(filename):
        mlr.disp(f"(mlrImageHeaderLoad) Could not find file {filename}")
        return None
    header = MatStruct()
    header.filename = filename
    header.ext = getext(filename)
    ext = getext(filename).lower()
    if ext == "img" and os.path.isdir(filename):
        raise NotImplementedError("(mlrImageHeaderLoad) Agilent fdf directories are not supported")
    if ext in ("img", "hdr", "nii"):
        header = _header_load_nifti(filename, header)
    elif ext == "gz":
        header = _header_load_compressed_nifti(filename, header)
    elif ext == "mat":
        header = _header_load_mat(filename, header)
    elif ext in ("sdt", "spr", "edt", "epr", "fid"):
        raise NotImplementedError(f"(mlrImageHeaderLoad) .{ext} images are not supported")
    else:
        mlr.disp(f"(mlrImageHeaderLoad) Unknown image header type: {getext(filename)}")
        return None
    if header is None:
        return None
    header.base = load_associated_matlab_header(filename) if getext(filename) != "mat" else None
    base = header.base
    for f in ("vol2mag", "vol2tal", "talInfo"):
        if f not in header:
            header[f] = base[f] if isinstance(base, MatStruct) and f in base else None
    _, header = is_header(header)
    return header


def _header_from_passed_in_nifti(h: MatStruct):
    """mlrImageHeaderLoadPassedInNiftiHeader."""
    header = MatStruct()
    if not isinstance(h, MatStruct):
        return None
    is_nifti = True
    for f in ("qform_code", "qform44", "sform_code", "sform44", "dim", "pixdim"):
        if f in h:
            header[f] = h[f]
        else:
            is_nifti = False
    if is_nifti:
        header.type = "nifti"
        header.hdr = h
        header = _set_header_based_on_nifti(header, h)
        return header
    return header if len(header) else None


def _header_from_struct(s: MatStruct):
    """mlrImageHeaderLoad for a struct argument (fields ``h`` and/or ``data``)."""
    header = None
    if "h" in s:
        if is_header(s.h, fill=False):
            header = s.h
        else:
            header = _header_from_passed_in_nifti(s.h)
    if is_empty(header) and "data" in s:
        header = MatStruct()
        header.type = "data"
        header.ext = ""
        rest = s.copy(deep=False)
        rest.rmfield("data")
        header.hdr = rest
        header.dim = _row(matlab_size(s.data))
        _, header = is_header(header)
    if header is None:
        return None
    _, header = is_header(header)
    return header


# ----------------------------------------------------------------------------------------------
# mlrImageLoad
# ----------------------------------------------------------------------------------------------
def _xform_noop(data, h: MatStruct):
    """mlrImageXform(data, h) with all-default arguments, as called by mlrImageLoad.

    Steps that have an effect: double(data) (mlrImageParseArgs), the nested
    mlrImageLoad(...,'returnRaw=1') which resets dim/nDim from the data and re-runs
    mlrImageIsHeader, ``h.dim = size(d); h.dim(end+1:h.nDim) = 1`` and
    ``pixdim(1:3) = abs(eye(3)*pixdim(1:3)')``.
    """
    d = _matlab_double(data)
    return d, _xform_noop_header(h, matlab_size(d))


def _xform_noop_header(h: MatStruct, size: list[int]) -> MatStruct:
    """Header part of :func:`_xform_noop` for data of MATLAB size ``size``."""
    h = h.copy(deep=False)
    h.dim = _row(size)
    h.nDim = float(len(size))
    _, h = is_header(h)
    n_dim = int(_vec(h.nDim)[0])
    dim = list(size) + [1] * max(0, n_dim - len(size))
    h.dim = _row(dim)
    pix = _vec(h.pixdim)
    if len(pix) >= 3:
        # abs((eye(3)*pixdim(1:3)')') -- a matrix product, so one NaN makes all three NaN
        pix[:3] = list(np.abs(np.eye(3) @ np.array(pix[:3])))
        h.pixdim = _row(pix)
    return h


def loaded_header(header: MatStruct, size: list[int]) -> MatStruct:
    """The header ``mlrImageLoad(filename)`` returns for a file whose data have MATLAB size
    ``size``, given ``header = mlrImageHeaderLoad(filename)`` -- without loading the data
    (used by loadAnat to average 4-D files slice by slice)."""
    h = header.copy(deep=False)
    h.dim = _row(size)
    h.nDim = float(len(size))
    _, h = is_header(h)
    return _xform_noop_header(h, size)


def _clamp_vol_num(vol_num, header):
    if vol_num is None or header is None:
        return None
    if int(_vec(header.nDim)[0]) < 4:
        return None
    nt = _vec(header.dim)[3]
    return [int(min(max(x, 1), nt)) for x in vol_num]


def image_load(filename, vol_num=None, orient: str | None = None, h=None, return_raw: bool = False):
    """mlrImageLoad -> ``(data, header)`` (``(None, None)`` on failure).

    ``filename``: a path, or a data array (then ``h`` is its header, i.e. ``mlrImageLoad(d, h)``).
    ``vol_num``: 1-based frame number or ``[first, last]`` range of a 4-D image ('volNum').
    ``orient``: e.g. ``'LPI'`` to reorient the image and header ('orient').
    ``return_raw``: skip orient/xform ('returnRaw').

    Data are returned as float64 (complex128 for complex data), like MATLAB's ``double``.
    """
    if vol_num is not None:
        vol_num = sorted(int(x) for x in np.ravel(vol_num))
        if len(vol_num) > 2:
            mlr.disp("(mlrImageLoad) volNum must be either a single volume or a [min max] array. Ignoring.")
            vol_num = None
        elif not vol_num:
            vol_num = None

    if isinstance(filename, (str, os.PathLike)):
        source = os.fspath(filename)
    else:
        # mlrImageParseArgs: a numeric argument becomes struct('data', double(x)[, 'h', h])
        source = MatStruct()
        source.data = _matlab_double(filename)
        if h is not None:
            source.h = h

    header = header_load(source)
    if header is None:
        return None, None
    vol_num = _clamp_vol_num(vol_num, header)

    if isinstance(source, MatStruct):
        data = source.data
        if np.size(data) == 0:
            mlr.disp("(mlrImageLoad) Empty image")
            return None, None
    else:
        ext = getext(source).lower()
        if ext in ("img", "hdr", "nii"):
            data, _ = nifti_io.read_nifti(source, subset=[None, None, None, vol_num])
            vol_num = None
        elif ext == "gz":
            uncompressed = stripext(source)
            if getext(uncompressed) != "nii":
                mlr.disp(f"(mlrImageLoad) File {source} does not appear to be a compressed nifti "
                         "file (which should have extensions like: filename.nii.gz)")
                data = None
            elif os.path.isfile(uncompressed):
                data, _ = image_load(uncompressed, vol_num=vol_num)
            else:
                path, tmpdir = _gunzip_to_temp(source)
                try:
                    data, _ = image_load(path, vol_num=vol_num)
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)
            vol_num = None
        elif ext == "mat":
            d = matfile.loadmat(source)
            names = [k for k in d if not k.startswith("__")]
            if len(names) != 1:
                mlr.disp(f"(mlrImageLoad) File {source} has {len(names)} variables in it. "
                         "Should have one variable that contains the image array")
                data = None
            else:
                data = None if d[names[0]] is None else np.asarray(d[names[0]])
        else:
            raise NotImplementedError(f"(mlrImageLoad) .{ext} images are not supported")

    # now make sure dimensions match in header
    header = header.copy(deep=False)
    size = matlab_size(data) if data is not None else [0, 0]
    header.dim = _row(size)
    header.nDim = float(len(size))
    _, header = is_header(header)

    if not return_raw and data is not None and np.size(data) > 0:
        if orient:
            data, header, _ = image_orient(orient, data, header)
        data, header = _xform_noop(data, header)

    if vol_num is not None and int(_vec(header.nDim)[0]) >= 4:
        nt = _vec(header.dim)[3]
        vol_num = [int(min(max(x, 1), nt)) for x in vol_num]
        a = np.asarray(data)
        if len(vol_num) == 1:
            data = a[:, :, :, vol_num[0] - 1:vol_num[0], ...]
        else:
            data = a[:, :, :, vol_num[0] - 1:vol_num[1], ...]
        data = nifti_io._matlab_squeeze_trailing(data)
        dim = _vec(header.dim)
        dim[3] = float(data.shape[3]) if data.ndim > 3 else 1.0
        header.dim = _row(dim)
    return data, header


# ----------------------------------------------------------------------------------------------
# mlrImageGetAxisLabels / mlrImageOrient
# ----------------------------------------------------------------------------------------------
_CARDINAL_DIRS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
_CARDINAL_LABELS = ["right", "anterior", "superior", "left", "posterior", "inferior"]


def get_axis_labels(xform):
    """mlrImageGetAxisLabels(xform) -> MatStruct(labels, dirLabels, mapping, reverseMapping,
    dir, orient) or None for an empty xform.

    ``mapping``/``reverseMapping``/``dir`` are 1-based (3, 1) float columns as in MATLAB.
    """
    if is_empty(xform):
        mlr.disp("(mlrImageGetAxisLabels) Empty xform")
        return None
    x = np.asarray(xform, dtype=float)
    axis_names = ["X", "Y", "Z"]
    axis_dirs = np.zeros((3, 3))
    dir_labels, labels = [], []
    for k in range(3):
        v = x[:3, :3][:, k]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = v / np.sqrt(np.sum(v ** 2))
            # MATLAB acos of a dot product a rounding error above 1 is complex (tiny |angle|);
            # clipping keeps the same ordering
            angles = np.degrees(np.arccos(np.clip(_CARDINAL_DIRS @ v, -1.0, 1.0)))
        order = np.argsort(angles, kind="stable")   # MATLAB sort is stable, NaN last
        axis_dirs[k, :] = _CARDINAL_DIRS[order[0]]
        if angles[order[0]] < 5:
            dl = [_CARDINAL_LABELS[order[5]], _CARDINAL_LABELS[order[0]]]
        else:
            dl = [f"{_CARDINAL_LABELS[order[5]]}/{_CARDINAL_LABELS[order[4]]}",
                  f"{_CARDINAL_LABELS[order[0]]}/{_CARDINAL_LABELS[order[1]]}"]
        dir_labels.append(dl)
        labels.append(f"{dl[0]} <- {axis_names[k]} -> {dl[1]}")
    # [axisReverseMapping row axisDir] = find(axisDirs): column-major order of nonzeros
    rows, vals = [], []
    for j in range(3):
        for i in range(3):
            if axis_dirs[i, j] != 0:
                rows.append(i + 1)
                vals.append(axis_dirs[i, j])
    reverse_mapping = np.array(rows, dtype=float)
    mapping = np.argsort(reverse_mapping, kind="stable") + 1
    direction = np.array(vals, dtype=float)[mapping - 1]
    out = MatStruct()
    out.labels = labels
    out.dirLabels = dir_labels
    out.mapping = mapping.astype(float).reshape(-1, 1)
    out.reverseMapping = reverse_mapping.reshape(-1, 1)
    out.dir = direction.reshape(-1, 1)
    out.orient = "".join(dl[0][0].upper() for dl in dir_labels)
    return out


def image_orient(orient: str, data, h: MatStruct):
    """mlrImageOrient(orient, data, h) -> ``(data, h, xform)``.

    Flips and permutes the first three axes so the image is in ``orient`` order (e.g. 'LPI'),
    and updates qform/sform/pixdim/dim. ``xform`` maps new to original voxel coordinates
    (0-based offsets, as MATLAB: ``qform_new = qform_old * xform``). Returns ``xform=None``
    where MATLAB returns without assigning it.
    """
    data, h = image_load(data, h=h)
    if data is None:
        mlr.disp("(mlrImageOrient) No image to reorient")
        return data, h, None
    letters = "LRPAIS"
    axis_index = [letters.index(c) + 1 if c in letters else 0 for c in orient]
    desired_axis = np.ceil(np.array(axis_index) / 2).astype(int)
    desired_dir = np.array([1 if a % 2 == 1 else -1 for a in axis_index])
    desired_axis_reverse = np.argsort(desired_axis, kind="stable") + 1
    if len(set(desired_axis.tolist())) != 3 or 0 in axis_index:
        # (MATLAB lets e.g. 'LPX' through this check and then fails indexing with 0)
        mlr.disp("(mlrImageOrient) Invalid orientation, must have one each of the 3 axis: L/R P/A I/S")
        return data, h, None
    if not is_header(h, fill=False):
        mlr.disp("(mlrImageOrient) Header is not a standard mlrImage header")
        return data, h, None
    if is_empty(h.qform):
        mlr.disp("(mlrImageOrient) No qform available in image header")
        return data, h, None

    labels = get_axis_labels(h.qform)
    lab_mapping = labels.mapping.ravel().astype(int)
    lab_reverse = labels.reverseMapping.ravel().astype(int)
    axis_mapping = desired_axis_reverse[lab_mapping - 1]
    axis_reverse_mapping = lab_reverse[desired_axis - 1]
    desired_dir = desired_dir[axis_mapping - 1]
    axis_dir = labels.dir.ravel()

    data = np.asarray(data)
    for i in range(3):
        if axis_dir[i] * desired_dir[i] == -1 and i < data.ndim:
            data = np.flip(data, axis=i)
    n_dim = int(_vec(h.nDim)[0])
    order = list(range(1, n_dim + 1))
    order[:3] = [int(a) for a in axis_reverse_mapping]
    data = _permute(np.ascontiguousarray(data) if data.ndim < 3 else data, order)

    dim0 = _vec(h.dim)
    xform = np.zeros((4, 4))
    for i in range(3):
        xform[i, axis_mapping[i] - 1] = axis_dir[i] * desired_dir[i]
        if axis_dir[i] * desired_dir[i] == -1:
            xform[i, 3] = dim0[i] - 1
    xform[3, :] = [0, 0, 0, 1]

    h = h.copy(deep=False)
    h.qform = np.asarray(h.qform, dtype=float) @ xform
    if not is_empty(h.sform):
        h.sform = np.asarray(h.sform, dtype=float) @ xform
    pix = _vec(h.pixdim)
    if len(pix) >= 3:
        pix[:3] = list(np.abs(xform[:3, :3] @ np.array(pix[:3])))
        h.pixdim = _row(pix)
    h.dim = _row(matlab_size(data))
    return data, h, xform


# ----------------------------------------------------------------------------------------------
# mlrImageIsImage / mlrImageGetAllFilenames
# ----------------------------------------------------------------------------------------------
def is_image(filename) -> bool:
    """mlrImageIsImage(filename): a loadable header whose dims are not all 0."""
    from ..core.prefs import get_pref
    filename = os.fspath(filename)
    if not getext(filename):
        filename = setext(filename, get_pref("niftiFileExtension"))
    h = header_load(filename)
    if h is None:
        return False
    return not np.all(np.asarray(h.dim) == 0)


def get_all_filenames(dirname=None, must_not_have_dot_in_filename: bool = False) -> list[str]:
    """mlrImageGetAllFilenames(dirname,'mustNotHaveDotInFilename=0/1'): names (not paths) of the
    .hdr/.nii (and .nii.gz without an uncompressed twin) images in ``dirname``, in ``dir`` order.
    """
    from ..core.mlrutil import fix_bad_chars
    dirname = os.getcwd() if dirname is None else os.fspath(dirname)
    try:
        names = sorted(os.listdir(dirname))     # MATLAB dir: sorted by name
    except OSError:
        names = []
    out = []
    for name in names:
        ext = getext(name)
        if ext in ("hdr", "nii"):
            if is_image(os.path.join(dirname, name)):
                out.append(name)
        elif ext == "gz":
            if getext(stripext(name)) in ("nii",):
                path = os.path.join(dirname, name)
                if not os.path.isfile(stripext(path)) and is_image(path):
                    out.append(name)
    if must_not_have_dot_in_filename:
        keep = []
        for name in out:
            this = stripext(name) if getext(name) == "gz" else name
            if "." not in stripext(this):
                keep.append(name)
            else:
                new = setext(fix_bad_chars(stripext(name), [[".", "_"]]), "hdr")
                mlr.warn(f"(mlrImageGetAllFilenames) Ignoring file {name} because it has a . in the "
                         "filename that does not mark the file extension. If you want to use this "
                         f"file, consider renaming to {new}")
        out = keep
    return out


# ----------------------------------------------------------------------------------------------
# mlrImageGetNiftiHeader / mlrImageReadNiftiHeader
# ----------------------------------------------------------------------------------------------
def get_nifti_header(h):
    """mlrImageGetNiftiHeader(h): a fresh NIfTI header (cbiCreateNiftiHeader) with dim, pixdim,
    qform, sform from the mlrImage header, then datatype/endian/bitpix/vox_offset/xyzt_units/
    **pixdim** copied from the original NIfTI header ``h.hdr`` if there is one.

    MATLAB quirk kept: because pixdim is copied from the original file header, it is *not*
    permuted when the image was reoriented (mlrImageOrient), and keeps e.g. the TR in pixdim(5).
    ``matlab_datatype`` stays cbiCreateNiftiHeader's 'float32' whatever ``datatype`` is.
    """
    tf, h = is_header(h)
    if not tf:
        mlr.disp("(mlrImageGetNiftiHeader) Passed in header is not an mlrImage header")
        return None
    n_dim = _vec(h.nDim)[0]
    hdr = nifti_io.create_header()
    dim = ([n_dim] + _vec(h.dim) + [0.0] * 8)[:8]
    hdr.dim = np.array(dim, dtype=float).reshape(8, 1)
    pix = [n_dim] + _vec(h.pixdim)
    pix.append(3.0)                       # "specify ndims of origin"
    pix += [1.0] * max(0, 8 - len(pix))   # "nifti headers seem to default to [1 1 1]"
    hdr.pixdim = np.array(pix[:8], dtype=float).reshape(8, 1)
    orig = h.hdr if isinstance(h.hdr, MatStruct) else None
    if not is_empty(h.qform):
        nifti_io.set_qform(hdr, h.qform)
        hdr.qform_code = 1.0
        if orig is not None and "qform_code" in orig and float(orig.qform_code) > 1:
            hdr.qform_code = orig.qform_code
    if not is_empty(h.sform):
        nifti_io.set_sform(hdr, h.sform)
        hdr.sform_code = 1.0
        if orig is not None and "sform_code" in orig and float(orig.sform_code) > 1:
            hdr.sform_code = orig.sform_code
    if orig is not None:
        for f in ("datatype", "endian", "bitpix", "vox_offset", "xyzt_units", "pixdim"):
            if f in orig:
                x = orig[f]
                hdr[f] = x.copy() if isinstance(x, np.ndarray) else x
    return hdr


def read_nifti_header(fname):
    """mlrImageReadNiftiHeader(fname): cbiReadNiftiHeader-like header built through mlrImage.

    This is what mrTools stores in ``scanParams.niftiHdr``. On top of
    :func:`get_nifti_header`: ``single_file``/``hdr_name``/``img_name`` (``.hdr``/``.img`` names
    only when the file name ends in '.hdr', otherwise both '.nii' -- even for an '.img'), and
    ``dim``/``pixdim`` entries after ``dim(1)+1`` set to 1.
    """
    mlr_hdr = header_load(fname)
    hdr = get_nifti_header(mlr_hdr)
    if hdr is None:
        return None
    if mlr_hdr.ext == "hdr":
        hdr.single_file = 0.0
        hdr.hdr_name = setext(mlr_hdr.filename, "hdr")
        hdr.img_name = setext(mlr_hdr.filename, "img")
    else:
        hdr.single_file = 1.0
        hdr.hdr_name = setext(mlr_hdr.filename, "nii")
        hdr.img_name = setext(mlr_hdr.filename, "nii")
    k = int(_vec(hdr.dim)[0]) + 1   # MATLAB dim(1)+2:end -> 0-based k:
    pd = np.array(hdr.pixdim, dtype=float).reshape(-1, 1)
    pd[k:, 0] = 1
    hdr.pixdim = pd
    dm = np.array(hdr.dim, dtype=float).reshape(-1, 1)
    dm[k:, 0] = 1
    hdr.dim = dm
    return hdr
