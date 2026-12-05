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
``mlrImageXform(d, h, ...)``       :func:`image_xform` (:func:`xform_plan`: the same without
                                   the data -- the header, and the operations on each frame)
``mlrImageOrient`` without data    :func:`orient_plan`
``mlrImageSave(filename, d, h)``   :func:`image_save` (NIfTI; also frame by frame; into a
                                   temporary folder, moved onto the target when complete);
                                   :func:`save_targets`: the files it writes
``mlrImageHeaderDisp(h)``          :func:`header_disp_text`
``mlrImageHeaderEdit(h)``          :func:`header_edit` (and its ``setXform``: :func:`set_xform`)
``mlrImageArgFilename(arg)``       :func:`arg_filename`
``mlrnum2str`` (MatlabUtilities)   :func:`mlrnum2str`
``makeRotMatrix3D``                :func:`make_rot_matrix_3d`
=================================  ==========================================================

The functions of the second half serve mlrVol (plot/mlrvol.py, Edit > Scan > View in mlrVol).
mlrImageXform there works on one 3-D frame at a time (:class:`FrameOp`): a 4-D series is never
held whole. MATLAB's errors fixed in it are listed in :func:`xform_plan`.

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
from ..mlab import as_floats, as_row, drop_trailing_singletons
from ..core.mlr import mlr
from ..core.mlrutil import getext, setext, stripext

__all__ = ["header_load", "image_load", "is_header", "get_axis_labels", "image_orient",
           "get_nifti_header", "read_nifti_header", "load_associated_matlab_header",
           "matlab_size", "loaded_header", "is_image", "get_all_filenames",
           "mlrnum2str", "make_rot_matrix_3d", "FrameOp", "XformPlan", "xform_plan",
           "image_xform", "orient_plan", "apply_frame_ops", "header_disp_text", "header_edit",
           "set_xform", "image_save", "save_targets", "arg_filename", "nifti_frame_shape"]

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
    return drop_trailing_singletons(np.asfortranarray(out))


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
        n = int(as_floats(h.dim)[0])
        d = as_floats(h.dim)
        p = as_floats(h.pixdim)
        hdr = MatStruct()
        hdr.nDim = float(n)
        hdr.dim = as_row(d[1:n + 1])
        hdr.qform = h.qform44
        # MATLAB: pixdim(2:dim(1)+1)
        hdr.pixdim = as_row(p[1:n + 1])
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
    dim = as_floats(h.dim)
    if "nDim" not in h:
        h.nDim = float(len(dim))
    n_dim = int(as_floats(h.nDim)[0]) if not is_empty(h.nDim) else 0
    if n_dim == 2:
        mlr.disp(f"(mlrImageIsHeader) Header shows a 2D ({int(dim[0])}x{int(dim[1])}) image, "
                 f"converting to a 3D ({int(dim[0])}x{int(dim[1])}x1) image")
        n_dim = 3
        h.nDim = 3.0
        dim = _massign(dim, 2, 1.0)
    if "pixdim" not in h:
        pix = [np.nan] * len(dim)
    else:
        pix = as_floats(h.pixdim)
    pix = (pix + [np.nan] * max(0, n_dim - len(pix)))[:n_dim]
    for name, default in _OPTIONAL_DEFAULTS:
        if name not in h:
            h[name] = default
    h.dim = as_row(dim)
    h.pixdim = as_row(pix)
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
    d = as_floats(hdr.dim)
    n_dim = int(d[0])
    if n_dim > 7:
        zeros = [i for i, x in enumerate(d) if x == 0]
        # MATLAB quirk: with no zero entry the code does 'header.nDim == 7' (a comparison),
        # leaving nDim = [] (and then dim/pixdim empty). We use 7, the evident intent.
        n_dim = zeros[0] + 1 if zeros else 7
        mlr.disp(f"(mlrImageheaderLoad) Nifti header has the first element of dim set to {int(d[0])} "
                 f"- but the max number of dimensions possible is 7. Resetting to {n_dim}")
    header.nDim = float(n_dim)
    header.dim = as_row(d[1:n_dim + 1])
    p = as_floats(hdr.pixdim)
    header.pixdim = as_row(p[1:n_dim + 2])   # MATLAB: pixdim(2:nDim+2) (one extra; trimmed later)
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
    header.dim = as_row(matlab_size(d[names[0]]))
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
        header.dim = as_row(matlab_size(s.data))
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
    h.dim = as_row(size)
    h.nDim = float(len(size))
    _, h = is_header(h)
    n_dim = int(as_floats(h.nDim)[0])
    dim = list(size) + [1] * max(0, n_dim - len(size))
    h.dim = as_row(dim)
    pix = as_floats(h.pixdim)
    if len(pix) >= 3:
        # abs((eye(3)*pixdim(1:3)')') -- a matrix product, so one NaN makes all three NaN
        pix[:3] = list(np.abs(np.eye(3) @ np.array(pix[:3])))
        h.pixdim = as_row(pix)
    return h


def loaded_header(header: MatStruct, size: list[int]) -> MatStruct:
    """The header ``mlrImageLoad(filename)`` returns for a file whose data have MATLAB size
    ``size``, given ``header = mlrImageHeaderLoad(filename)`` -- without loading the data
    (used by loadAnat to average 4-D files slice by slice)."""
    h = header.copy(deep=False)
    h.dim = as_row(size)
    h.nDim = float(len(size))
    _, h = is_header(h)
    return _xform_noop_header(h, size)


def _clamp_vol_num(vol_num, header):
    if vol_num is None or header is None:
        return None
    if int(as_floats(header.nDim)[0]) < 4:
        return None
    nt = as_floats(header.dim)[3]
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
    header.dim = as_row(size)
    header.nDim = float(len(size))
    _, header = is_header(header)

    if not return_raw and data is not None and np.size(data) > 0:
        if orient:
            data, header, _ = image_orient(orient, data, header)
        data, header = _xform_noop(data, header)

    if vol_num is not None and int(as_floats(header.nDim)[0]) >= 4:
        nt = as_floats(header.dim)[3]
        vol_num = [int(min(max(x, 1), nt)) for x in vol_num]
        a = np.asarray(data)
        if len(vol_num) == 1:
            data = a[:, :, :, vol_num[0] - 1:vol_num[0], ...]
        else:
            data = a[:, :, :, vol_num[0] - 1:vol_num[1], ...]
        data = drop_trailing_singletons(data)
        dim = as_floats(header.dim)
        dim[3] = float(data.shape[3]) if data.ndim > 3 else 1.0
        header.dim = as_row(dim)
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
    n_dim = int(as_floats(h.nDim)[0])
    order = list(range(1, n_dim + 1))
    order[:3] = [int(a) for a in axis_reverse_mapping]
    data = _permute(np.ascontiguousarray(data) if data.ndim < 3 else data, order)

    dim0 = as_floats(h.dim)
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
    pix = as_floats(h.pixdim)
    if len(pix) >= 3:
        pix[:3] = list(np.abs(xform[:3, :3] @ np.array(pix[:3])))
        h.pixdim = as_row(pix)
    h.dim = as_row(matlab_size(data))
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

    With ``must_not_have_dot_in_filename`` a name with a '.' other than its extension's is left
    out with MATLAB's warning (mlrImageGetAllFilenames.m:73), whose proposed name keeps the
    file's own extension -- 'bold_2_5mm.nii' for 'bold_2.5mm.nii', 'x_y.nii.gz', 'x_y.hdr'.
    Fixed on purpose: MATLAB proposes '.hdr' whatever the file is (setext(...,'hdr')), and a
    single-file NIfTI renamed so is listed but cannot be read (its data are looked for in a
    .img file); importTSeries' warning keeps the extension (importTSeries.m:69).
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
            stem = stripext(this)
            if "." not in stem:
                keep.append(name)
            else:
                # (MATLAB: setext(fixBadChars(stripext(name),{'.','_'}),'hdr'))
                new = fix_bad_chars(stem, [[".", "_"]]) + name[len(stem):]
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
    n_dim = as_floats(h.nDim)[0]
    hdr = nifti_io.create_header()
    dim = ([n_dim] + as_floats(h.dim) + [0.0] * 8)[:8]
    hdr.dim = np.array(dim, dtype=float).reshape(8, 1)
    pix = [n_dim] + as_floats(h.pixdim)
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
    k = int(as_floats(hdr.dim)[0]) + 1   # MATLAB dim(1)+2:end -> 0-based k:
    pd = np.array(hdr.pixdim, dtype=float).reshape(-1, 1)
    pd[k:, 0] = 1
    hdr.pixdim = pd
    dm = np.array(hdr.dim, dtype=float).reshape(-1, 1)
    dm[k:, 0] = 1
    hdr.dim = dm
    return hdr


# ==============================================================================================
# mrTools' mlrnum2str and makeRotMatrix3D (mrUtilities/MatlabUtilities), as mlrVol uses them
# ==============================================================================================
def _sprintf_f(x, digits: int) -> str:
    """MATLAB ``sprintf('%0.0<digits>f', x)``: C's %f, and 'NaN', 'Inf', '-Inf'."""
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%.*f" % (int(digits), x)


def _sig_figs(a: np.ndarray, max_sig_figs=None) -> np.ndarray:
    """mlrnum2str's getSigFigs: the decimals each element needs -- the first k (1, 2, ...) at
    which ``round(x*10^k)/10^k`` is within ``minDiff`` of x (at most 6 and minDiff 1e-10 without
    ``max_sig_figs``, else ``max_sig_figs`` and 10^(-2*max_sig_figs)); 0 for NaN and Inf, all 0
    when ``max_sig_figs`` is 0."""
    from ..mlab import mround
    out = np.zeros(a.shape, dtype=int)
    if max_sig_figs is not None and max_sig_figs == 0:
        return out
    if max_sig_figs is None:
        top, min_diff = 6, 1e-10
    else:
        top, min_diff = int(max_sig_figs), 10.0 ** (-2 * max_sig_figs)
    for idx, x in np.ndenumerate(a):
        if not np.isfinite(x):
            continue
        k = 0
        for k in range(1, top + 1):
            p = 10.0 ** k
            if abs(float(mround(x * p)) / p - x) < min_diff:
                break
        out[idx] = k
    return out


def mlrnum2str(num, sigfigs=2, compact=True, tabs=False) -> str:
    """mrTools' ``mlrnum2str(num, 'sigfigs=..', 'compact=..', 'tabs=..')`` (mynum2str): a scalar,
    vector or matrix with ``sigfigs`` decimals (-1: as many as the numbers need, at most 6),
    each number rounded half away from zero first; ``compact`` (default) gives every number only
    the decimals it needs, ``compact=False`` aligns the columns ('  12.100  -0.001'); rows of a
    matrix on separate lines. '' for an empty value; a value of more than two dimensions gives
    '' (MATLAB prints a message)."""
    from ..mlab import mround, sprintf_i
    if num is None:
        return ""
    a = np.asarray(num, dtype=float)
    if a.size == 0:
        return ""
    if a.ndim > 2:
        mlr.disp("(mynum2str) Can not display %i dimensional matrix" % 2)
        return ""
    a = a.reshape(1, -1) if a.ndim < 2 else a
    sig_each = None
    if sigfigs == -1:
        sig_each = _sig_figs(a)
        sigfigs = int(sig_each.max())
    if compact and sig_each is None:
        sig_each = _sig_figs(a, sigfigs)
    # maxnumdigits: the digits left of the decimal point of the largest finite magnitude
    vals = np.abs(a[~np.isinf(a)])
    if vals.size == 0:
        maxnumdigits = 0
    else:
        finite = vals[~np.isnan(vals)]
        top = float(np.floor(finite.max())) if finite.size else np.nan
        maxnumdigits = len(sprintf_i(top))
    if np.any(~np.isfinite(a)):
        neg_inf = bool(np.any(a[np.isinf(a)] < 0))
        if sigfigs == 0:
            maxnumdigits = max(maxnumdigits, 3)
        else:
            maxnumdigits = max(maxnumdigits, 2)
        if neg_inf:
            maxnumdigits = max(maxnumdigits, 4)
    scale = 10.0 ** sigfigs
    rows = []
    for j in range(a.shape[0]):            # MATLAB loops over the rows of num (num' columns)
        s = ""
        for i in range(a.shape[1]):
            x = a[j, i]
            if compact:
                digits, pad, tail = int(sig_each[j, i]), "", ""
            else:
                pad = "" if x < 0 else " "
                if not np.isfinite(x):
                    left = 2 if sigfigs > 0 else 3
                else:
                    left = len(sprintf_i(float(np.floor(abs(x)))))
                pad += " " * max(0, maxnumdigits - left)
                digits = int(sigfigs)
                tail = " " * int(sigfigs) if not np.isfinite(x) else ""
            r = float(mround(x * scale)) / scale if np.isfinite(x) else x
            piece = pad + _sprintf_f(r, digits) + " " + tail
            if tabs:
                piece = piece[:-1] + "\t"
            s += piece
        rows.append(s[:-1])
    return "\n".join(rows)


def make_rot_matrix_3d(alpha=0.0, beta=0.0, gamma=0.0, offset=None, deg=False) -> np.ndarray:
    """mrTools' ``makeRotMatrix3D(alpha, beta, gamma, <offset>, <deg>)``: the Euler rotation
    ``Ry(alpha) * Rx(beta) * Rz(gamma)`` (MATLAB's formula: ``[ca 0 -sa;0 1 0;sa 0 ca] * [1 0 0;
    0 cb -sb;0 sb cb] * [cg -sg 0;sg cg 0;0 0 1]``), 3 x 3 -- or 4 x 4 with ``offset`` as its
    translation. Angles in radians, or degrees with ``deg`` (``(angle/360)*2*pi``)."""
    alpha, beta, gamma = float(alpha), float(beta), float(gamma)
    if deg:
        alpha, beta, gamma = ((x / 360.0) * 2 * np.pi for x in (alpha, beta, gamma))
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    r = (np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
         @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
         @ np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]]))
    if offset is None:
        return r
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = np.ravel(np.asarray(offset, dtype=float))[:3]
    return out


# ==============================================================================================
# mlrImageXform and mlrImageOrient, one 3-D frame at a time
# ==============================================================================================
class FrameOp:
    """One step of mlrImageXform / mlrImageOrient on a 3-D frame (x, y, z): ``op(frame)`` is the
    new frame (a new array; the frame given is not changed) and ``op.shape(shape3)`` its shape.
    MATLAB applies the step to the whole (x, y, z, ...) array at once; applied to every frame it
    gives the same numbers."""

    def shape(self, s) -> tuple:
        return tuple(int(x) for x in s)

    def __call__(self, frame):
        raise NotImplementedError


class _Permute(FrameOp):
    """``permute(d, [o1 o2 o3 4 ...])`` (swapXY/XZ/YZ, mlrImageOrient's permutation)."""

    def __init__(self, order):
        self.order = tuple(int(o) for o in order)

    def shape(self, s):
        return tuple(int(s[o]) for o in self.order)

    def __call__(self, frame):
        return np.transpose(np.asarray(frame), self.order)

    def __repr__(self):
        return f"Permute{tuple(o + 1 for o in self.order)}"


class _Flip(FrameOp):
    """``flipdim(d, axis)`` (flipX/Y/Z, mlrImageOrient's flips)."""

    def __init__(self, axis):
        self.axis = int(axis)

    def __call__(self, frame):
        return np.flip(np.asarray(frame), axis=self.axis)

    def __repr__(self):
        return f"Flip({self.axis + 1})"


class _Crop(FrameOp):
    """``d(xMin:xMax, yMin:yMax, zMin:zMax, :)`` (adjustDims), 1-based inclusive ranges."""

    def __init__(self, ranges):
        self.ranges = tuple((int(a), int(b)) for a, b in ranges)

    def shape(self, s):
        return tuple(b - a + 1 for a, b in self.ranges)

    def __call__(self, frame):
        (x0, x1), (y0, y1), (z0, z1) = self.ranges
        return np.asarray(frame)[x0 - 1:x1, y0 - 1:y1, z0 - 1:z1]

    def __repr__(self):
        return f"Crop{self.ranges}"


#: query points interpolated at a time (bounds the temporaries of a rotation of a large volume)
_INTERP_BLOCK = 1 << 20


def _interpn3(frame, q1, q2, q3, method):
    """MATLAB ``interpn(V, X1, X2, X3, method)`` of a 3-D V on its default grid (X1 indexes
    dimension 1, ...; 1-based), NaN outside -- render/imgproc.py interp3 with x and y swapped
    (its x is dimension 2). 'nearest', 'linear', 'cubic' (cubic convolution) and 'spline'
    (not-a-knot; render/interpn.py); 'pchip' and 'makima' raise NotImplementedError. A dimension
    of length 1 is allowed for 'nearest' and 'linear' (MATLAB's griddedInterpolant refuses it; so
    do 'cubic' and 'spline' here). ``frame`` may be the result of
    :func:`~mrpytools.render.imgproc.interp3_prepare` (a cubic's edge samples, a spline's slopes,
    made once for a loop over blocks of query points)."""
    from ..render.imgproc import interp3
    return interp3(frame, q2, q1, q3, method, np.nan)


def _prepare3(frame, method):
    """The frame as :func:`_interpn3` takes it for many blocks: prepared once for 'cubic' and
    'spline' (interp3_prepare), the frame itself otherwise."""
    from ..render.imgproc import interp3_prepare
    return interp3_prepare(frame, method)


class _Shift(FrameOp):
    """mlrImageXform's shift: ``interpn(d, ndgrid(1+sx:dim1+sx, 1+sy:dim2+sy, 1+sz:dim3+sz),
    method)`` -- the frame sampled at the shifted grid (NaN outside)."""

    def __init__(self, x, y, z, method):
        self.x, self.y, self.z = (np.ravel(v).astype(float) for v in (x, y, z))
        self.method = str(method)

    def shape(self, s):
        return (self.x.size, self.y.size, self.z.size)

    def __call__(self, frame):
        f = np.asarray(frame)
        f = f.reshape(f.shape + (1,) * (3 - f.ndim)) if f.ndim < 3 else f
        out = np.empty(self.shape(f.shape), dtype=np.result_type(f.dtype, np.float64))
        q1, q2 = np.meshgrid(self.x, self.y, indexing="ij")
        prepared = _prepare3(f, self.method)
        per = max(1, _INTERP_BLOCK // max(1, q1.size))
        for k0 in range(0, self.z.size, per):
            zs = self.z[k0:k0 + per]
            a1 = np.repeat(q1[:, :, None], zs.size, axis=2)
            a2 = np.repeat(q2[:, :, None], zs.size, axis=2)
            a3 = np.broadcast_to(zs[None, None, :], a1.shape)
            out[:, :, k0:k0 + zs.size] = _interpn3(prepared, a1, a2, a3, self.method)
        return out

    def __repr__(self):
        return f"Shift(x {self.x[0]}..{self.x[-1]}, y {self.y[0]}..{self.y[-1]}, " \
               f"z {self.z[0]}..{self.z[-1]}, {self.method})"


class _Rotate(FrameOp):
    """mlrImageXform's rotation: every voxel (x, y, z) of a dim1 x dim2 x dim3 grid taken from
    ``rotMatrix * [x - dim1/2; y - dim2/2; z - dim3/2; 1] + dim/2`` of the frame (interpn, NaN
    outside), then reshaped to dim1 x dim2 x dim3."""

    def __init__(self, rot, dims, method):
        self.rot = np.asarray(rot, dtype=float)
        self.dims = tuple(int(d) for d in dims)
        self.method = str(method)

    def shape(self, s):
        return self.dims

    def __call__(self, frame):
        f = np.asarray(frame)
        f = f.reshape(f.shape + (1,) * (3 - f.ndim)) if f.ndim < 3 else f
        nx, ny, nz = self.dims
        out = np.empty(self.dims, dtype=np.result_type(f.dtype, np.float64))
        x = np.arange(1, nx + 1, dtype=float) - nx / 2
        y = np.arange(1, ny + 1, dtype=float) - ny / 2
        z = np.arange(1, nz + 1, dtype=float) - nz / 2
        gx, gy = np.meshgrid(x, y, indexing="ij")
        prepared = _prepare3(f, self.method)
        per = max(1, _INTERP_BLOCK // max(1, gx.size))
        r = self.rot
        for k0 in range(0, nz, per):
            zs = z[k0:k0 + per]
            n = zs.size
            coords = np.ones((4, gx.size * n))
            coords[0] = np.repeat(gx[:, :, None], n, axis=2).ravel(order="F")
            coords[1] = np.repeat(gy[:, :, None], n, axis=2).ravel(order="F")
            coords[2] = np.broadcast_to(zs[None, None, :], (nx, ny, n)).ravel(order="F")
            c = r @ coords
            c1 = c[0] + nx / 2
            c2 = c[1] + ny / 2
            c3 = c[2] + nz / 2
            vals = _interpn3(prepared, c1, c2, c3, self.method)
            out[:, :, k0:k0 + n] = vals.reshape((nx, ny, n), order="F")
        return out

    def __repr__(self):
        return f"Rotate({self.dims}, {self.method})"


def apply_frame_ops(frame, ops):
    """``frame`` (x, y, z) taken through the :class:`FrameOp` s ``ops`` in order."""
    f = np.asarray(frame)
    for op in ops:
        f = op(f)
    return f


def _size3(shape) -> list:
    """A MATLAB size padded to at least three entries with 1."""
    s = [int(x) for x in shape]
    return s + [1] * (3 - len(s)) if len(s) < 3 else s


def _msize(shape) -> list:
    """MATLAB's ``size``: trailing singleton dimensions beyond the second dropped."""
    s = [int(x) for x in shape]
    while len(s) > 2 and s[-1] == 1:
        s.pop()
    return s


class XformPlan:
    """What :func:`xform_plan` returns: ``h`` (the header after the transformation), ``xform``
    (mlrImageXform's third output: from the new voxel coordinates to the old, a 4 x 4 -- with a
    crop, MATLAB adds a translation in mm to it), ``ops`` (the :class:`FrameOp` s each 3-D frame
    goes through; none without applyToData), ``shape`` (the data's MATLAB size after) and
    ``messages`` (what MATLAB prints with verbose)."""

    def __init__(self, h, xform, ops, shape, messages):
        self.h, self.xform, self.ops, self.shape, self.messages = h, xform, ops, shape, messages

    def __repr__(self):
        return f"XformPlan(shape={self.shape}, ops={self.ops})"


def _as_matrix(m):
    return None if is_empty(m) else np.asarray(m, dtype=float)


def xform_plan(h, size, *, swapXY=0, swapXZ=0, swapYZ=0, flipX=0, flipY=0, flipZ=0,  # noqa: N803
               shiftX=0, shiftY=0, shiftZ=0, rotateXY=0, rotateXZ=0, rotateYZ=0,
               xMin=1, xMax=np.inf, yMin=1, yMax=np.inf, zMin=1, zMax=np.inf,
               applyToHeader=1, applyToData=1, interpMethod=None, verbose=1,
               matlab=False) -> XformPlan:
    """mlrImageXform(data, h, 'swapXY', ..., 'xMin', ...) for an image of MATLAB size ``size``
    with header ``h``, without the data: the new header, mlrImageXform's ``xform`` and the
    operations every 3-D frame goes through (:class:`XformPlan`). The steps in MATLAB's order --
    swapXY, swapXZ, swapYZ, flipX, flipY, flipZ, the shift, the rotation, then the crop
    (adjustDims) -- each changing the data and, with ``applyToHeader``, the qform and sform
    (``h.qform*xform``) and ``h.dim``; then ``pixdim(1:3) = abs(xform(1:3,1:3)*pixdim(1:3)')``.
    The shift and the rotation interpolate with ``interpMethod`` (default the interpMethod
    preference; 'nearest' and 'linear' here), NaN outside.

    MATLAB errors fixed (``matlab=True`` reproduces them; docs/differences.md, "View in mlrVol"):

    * the rotation turns the data about voxel ``dim/2`` (1-based: ``(1:dim)-dim/2``) but the
      header about ``dim/2`` in the 0-based coordinates the qform takes -- voxel ``dim/2+1`` --
      so the qform and sform of a rotated image are off by ``(I-R)*[1 1 1]'`` voxels
      (mlrImageXform.m:147-170): here the header turns about the data's centre;
    * the crop (adjustDims) moves the qform's origin but not the sform's
      (mlrImageXform.m:245-250): here both move;
    * a crop without a qform errors (``[] * [xMin yMin zMin 1]'``): here the qform is left
      empty;
    * the shift and the rotation of a 4-D image error (interpn is given three coordinate arrays
      for four dimensions) and of an image with a single slice (griddedInterpolant needs two
      points per dimension): here every frame is shifted or rotated;
    * a rotation with ``applyToData=0`` errors (rotMatrix is made only with the data): here the
      header turns.
    """
    from ..core.prefs import get_pref
    from ..core.viewget_analysis import MatlabError
    from ..mlab import mcolon, mround

    size = [int(s) for s in size]
    # mlrImageLoad(data, h, 'returnRaw=1'): the header's dims from the data, then mlrImageIsHeader
    h = h.copy(deep=False)
    h.dim = as_row(size)
    h.nDim = float(len(size))
    _, h = is_header(h)
    n_dim = int(as_floats(h.nDim)[0])
    if interpMethod is None or is_empty(interpMethod):
        interpMethod = get_pref("interpMethod") or "linear"
    if isinstance(interpMethod, (list, tuple)):
        interpMethod = interpMethod[0]
    interp = str(interpMethod)
    xform = np.eye(4)
    shape = _size3(size)              # the data's size (x, y, z, ...)
    ops = []
    msgs = []

    def say(text):
        if verbose:
            msgs.append(text)

    def hdim():
        return as_floats(h.dim)

    def apply_xform(m):
        """applyXform: the total xform, qform, sform and h.dim follow (with applyToHeader)."""
        nonlocal xform
        if not applyToHeader:
            return
        m = np.asarray(m, dtype=float)
        xform = xform @ m
        q, s = _as_matrix(h.qform), _as_matrix(h.sform)
        if q is not None:
            h.qform = q @ m
        if s is not None:
            h.sform = s @ m
        sized = _msize(shape)
        dim = hdim()
        for i, v in enumerate(sized):
            if i < len(dim):
                dim[i] = float(v)
            else:
                dim.append(float(v))
        h.dim = as_row(dim)

    is_4d = len(_msize(shape)) > 3
    for flag, name, order, m in ((swapXY, "XY", (1, 0, 2), [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]]),
                                 (swapXZ, "XZ", (2, 1, 0), [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]),
                                 (swapYZ, "YZ", (0, 2, 1), [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]])):
        if flag:
            say(f"(mlrImageXform) Swapping {name}")
            if applyToData:
                op = _Permute(order)
                ops.append(op)
                shape[:3] = op.shape(shape[:3])
            apply_xform(np.vstack([np.asarray(m, float), [0, 0, 0, 1]]))
    for flag, axis, name in ((flipX, 0, "X"), (flipY, 1, "Y"), (flipZ, 2, "Z")):
        if flag:
            say(f"(mlrImageXform) Flipping {name}")
            if applyToData:
                ops.append(_Flip(axis))
            m = np.eye(4)
            m[axis, axis] = -1
            m[axis, 3] = hdim()[axis] - 1
            apply_xform(m)
    shifts = [float(shiftX), float(shiftY), float(shiftZ)]
    if any(s != 0 for s in shifts):
        say("(mlrImageXform) Using %s to shift by: [%s]" % (interp, mlrnum2str(shifts)))
        if applyToData:
            if matlab and (is_4d or 1 in shape[:3]):
                raise MatlabError("(mlrImageXform) interpn fails here in MATLAB: "
                                  + ("a 4-D image" if is_4d else "a single slice")
                                  + " (mlrImageXform.m:136)")
            d = hdim()
            grids = [mcolon(1 + shifts[i], 1, d[i] + shifts[i]) for i in range(3)]
            op = _Shift(grids[0], grids[1], grids[2], interp)
            ops.append(op)
            shape[:3] = op.shape(shape[:3])
        t = np.eye(4)
        t[:3, 3] = shifts
        apply_xform(t)
    rots = [float(rotateXY), float(rotateXZ), float(rotateYZ)]
    if any(r != 0 for r in rots):
        say("(mlrImageXform) Using %s to rotate: %s" % (interp, mlrnum2str(rots)))
        rot = make_rot_matrix_3d(np.pi * rots[1] / 180, np.pi * rots[2] / 180,
                                 np.pi * rots[0] / 180, [0, 0, 0])
        d = hdim()
        if applyToData:
            if matlab and (is_4d or 1 in shape[:3]):
                raise MatlabError("(mlrImageXform) interpn fails here in MATLAB: "
                                  + ("a 4-D image" if is_4d else "a single slice")
                                  + " (mlrImageXform.m:165)")
            ops.append(_Rotate(rot, (int(d[0]), int(d[1]), int(d[2])), interp))
            shape[:3] = [int(d[0]), int(d[1]), int(d[2])]
        elif matlab and applyToHeader:
            raise MatlabError("Undefined function or variable 'rotMatrix'. (mlrImageXform.m:170)")
        center = [d[i] / 2 for i in range(3)]
        if not matlab:
            center = [c - 1 for c in center]   # the data's centre, dim/2 (1-based), 0-based
        s = np.eye(4)
        s[:3, 3] = center
        apply_xform(s @ rot @ np.linalg.inv(s))
    # adjustDims
    if not (xMin == 1 and xMax == np.inf and yMin == 1 and yMax == np.inf and zMin == 1
            and zMax == np.inf):
        dims = shape
        lo = [int(mround(max(1, v))) for v in (xMin, yMin, zMin)]
        hi = [int(mround(min(v, dims[i]))) for i, v in enumerate((xMax, yMax, zMax))]
        if any(hi[i] < lo[i] for i in range(3)):
            msgs.append("(mlrImageXform:adjustDims) Could not adjust dims to [%i:%i,%i:%i,%i:%i]"
                        % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
        else:
            if applyToData:
                op = _Crop(list(zip(lo, hi)))
                ops.append(op)
                shape[:3] = op.shape(shape[:3])
            q = _as_matrix(h.qform)
            corner = np.array([lo[0], lo[1], lo[2], 1.0])
            if q is None:
                if matlab:
                    raise MatlabError("Inner matrix dimensions must agree: the image has no "
                                      "qform (mlrImageXform.m:245)")
                t = np.zeros((4, 4))
            else:
                v = q @ corner - q @ np.ones(4)
                t = np.zeros((4, 4))
                t[:3, 3] = v[:3]
            if applyToHeader:
                if q is not None:
                    h.qform = t + q
                sf = _as_matrix(h.sform)
                if not matlab and sf is not None:
                    w = sf @ corner - sf @ np.ones(4)
                    ts = np.zeros((4, 4))
                    ts[:3, 3] = w[:3]
                    h.sform = ts + sf
            xform = xform + t
            h.dim = as_row(_msize(shape))
    # h.dim = size(d); h.dim(end+1:h.nDim) = 1
    dim = [float(v) for v in _msize(shape)]
    dim += [1.0] * max(0, n_dim - len(dim))
    h.dim = as_row(dim)
    if applyToHeader:
        pix = as_floats(h.pixdim)
        if len(pix) >= 3:
            with np.errstate(invalid="ignore"):
                pix[:3] = list(np.abs(xform[:3, :3] @ np.array(pix[:3])))
            h.pixdim = as_row(pix)
    return XformPlan(h, xform, ops, _msize(shape), msgs)


def image_xform(data, h, *, matlab=False, **commands):
    """``[d h xform] = mlrImageXform(data, h, 'swapXY', 1, ...)`` -> ``(d, h, xform)``: the data
    (double: MATLAB's mlrImageParseArgs converts them) taken through :func:`xform_plan`'s
    operations frame by frame, the new header and the xform. ``commands``: mlrImageXform's
    arguments by name (swapXY, ..., xMin, ..., applyToHeader, applyToData, interpMethod,
    verbose); MATLAB's verbose messages go to ``mlr.disp``."""
    a = np.asarray(data)
    a = a.astype(np.complex128 if a.dtype.kind == "c" else np.float64, copy=False)
    size = matlab_size(a)
    plan = xform_plan(h, size, matlab=matlab, **commands)
    for m in plan.messages:
        mlr.disp(m)
    if not plan.ops:
        return a, plan.h, plan.xform
    s = _size3(size)
    a5 = a.reshape(s[:3] + [int(np.prod(s[3:])) if len(s) > 3 else 1], order="F")
    frames = [apply_frame_ops(a5[:, :, :, k], plan.ops) for k in range(a5.shape[3])]
    out = np.stack(frames, axis=3).reshape(tuple(frames[0].shape) + tuple(s[3:]), order="F") \
        if len(s) > 3 else frames[0]
    return drop_trailing_singletons(out), plan.h, plan.xform


def orient_plan(orient, h, size):
    """mlrImageOrient(orient, data, h) for an image of MATLAB size ``size``, without the data:
    ``(ops, h, xform)`` -- the flips and the permutation every 3-D frame goes through, the new
    header and the xform (new voxel coordinates to the old, 0-based) -- or, where MATLAB returns
    early with a message (an orientation without one each of L/R, P/A, I/S; no qform),
    ``([], h, None)`` with the header as mlrImageLoad gives it back. Frame by frame
    :func:`image_orient` (which reorients data held in memory)."""
    h = loaded_header(h, [int(s) for s in size])
    letters = "LRPAIS"
    axis_index = [letters.index(c) + 1 if c in letters else 0 for c in str(orient)]
    desired_axis = np.ceil(np.array(axis_index) / 2).astype(int)
    desired_dir = np.array([1 if a % 2 == 1 else -1 for a in axis_index])
    desired_axis_reverse = np.argsort(desired_axis, kind="stable") + 1
    if len(set(desired_axis.tolist())) != 3 or 0 in axis_index:
        mlr.disp("(mlrImageOrient) Invalid orientation, must have one each of the 3 axis: L/R P/A I/S")
        return [], h, None
    if not is_header(h, fill=False):
        mlr.disp("(mlrImageOrient) Header is not a standard mlrImage header")
        return [], h, None
    if is_empty(h.qform):
        mlr.disp("(mlrImageOrient) No qform available in image header")
        return [], h, None
    labels = get_axis_labels(h.qform)
    lab_mapping = labels.mapping.ravel().astype(int)
    lab_reverse = labels.reverseMapping.ravel().astype(int)
    axis_mapping = desired_axis_reverse[lab_mapping - 1]
    axis_reverse_mapping = lab_reverse[desired_axis - 1]
    desired_dir = desired_dir[axis_mapping - 1]
    axis_dir = labels.dir.ravel()
    ops = [_Flip(i) for i in range(3) if axis_dir[i] * desired_dir[i] == -1]
    perm = _Permute([int(a) - 1 for a in axis_reverse_mapping])
    if perm.order != (0, 1, 2):
        ops.append(perm)
    dim0 = as_floats(h.dim)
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
    pix = as_floats(h.pixdim)
    if len(pix) >= 3:
        with np.errstate(invalid="ignore"):
            pix[:3] = list(np.abs(xform[:3, :3] @ np.array(pix[:3])))
        h.pixdim = as_row(pix)
    shape = _size3([int(x) for x in size])
    shape[:3] = perm.shape(shape[:3])
    h.dim = as_row(_msize(shape))
    return ops, h, xform


# ==============================================================================================
# mlrImageHeaderDisp, mlrImageHeaderEdit, mlrImageArgFilename
# ==============================================================================================
def disp_header(header: str = "", length: int = 60, c: str = "=") -> str:
    """mrTools' dispHeader (also mlrVol's copy): ``header`` centred in a line of ``c`` --
    '==== text ====' -- or above and below it between two full lines when it is too long; a
    full line for no text."""
    header = str(header)
    n = len(header)
    if n + 2 >= length:
        return "\n".join([c * length, header, c * length])
    if n == 0:
        return c * length
    filler = (length - (n + 2)) / 2
    return "%s %s %s" % (c * int(np.floor(filler)), header, c * int(np.ceil(filler)))


def header_disp_text(h, verbose=1) -> str:
    """mlrImageHeaderDisp(h, 'verbose', verbose): the lines MATLAB prints for an mlrImage header --
    the file name between '=' lines, type, dim and pixdim, the qform and sform (with their codes
    when the NIfTI header has them), vol2mag and vol2tal, the orientation the qform gives, the
    talairach points; with ``verbose > 1`` every field of the file's own header."""
    from ..core.mlrutil import get_last_dir
    from ..mlab import sprintf_i
    lines = [disp_header(h.filename)]
    if h.ext:
        lines.append("type: %s (%s)" % (h.type, h.ext))
    else:
        lines.append("type: %s" % h.type)
    lines.append("dim: [%s]" % mlrnum2str(np.ravel(np.asarray(h.dim, float)), sigfigs=0))
    lines.append("pixdim: [%s]" % mlrnum2str(np.ravel(np.asarray(h.pixdim, float))))
    hdr = h.get("hdr") if isinstance(h, MatStruct) else None
    hdr = hdr if isinstance(hdr, MatStruct) else None
    for name in ("qform", "sform"):
        m = h.get(name)
        if not is_empty(m):
            lines.append("%s:" % name)
            lines.append(mlrnum2str(np.asarray(m, float), compact=False, sigfigs=-1))
            code = name + "_code"
            if hdr is not None and code in hdr:
                lines.append("%s: %s" % (code, sprintf_i(np.ravel(hdr[code])[0])))
    for name in ("vol2mag", "vol2tal"):
        m = h.get(name)
        if not is_empty(m):
            lines.append("%s:" % name)
            lines.append(mlrnum2str(np.asarray(m, float), compact=False, sigfigs=-1))
    labels = get_axis_labels(h.qform) if not is_empty(h.qform) else None
    if labels is not None:
        lines.append("Volume orientation is: %s" % labels.orient)
        for k, name in enumerate("XYZ"):
            lines.append("Axis %s goes from %s to %s" % (name, labels.dirLabels[k][0],
                                                       labels.dirLabels[k][1]))
    tal = h.get("talInfo")
    if not is_empty(tal):
        lines.append(disp_header("%s (Talairach info)" % get_last_dir(h.filename)))
        for f in ("AC", "PC", "SAC", "IAC", "PPC", "AAC", "LAC", "RAC"):
            lines.append("%s: [%s]" % (f, mlrnum2str(np.asarray(tal[f], float), compact=True,
                                                     sigfigs=0)))
    if verbose > 1 and hdr is not None:
        lines.append(disp_header("%s (detailed header)" % get_last_dir(h.filename)))
        for f in hdr.keys():
            val = hdr[f]
            if isinstance(val, str):
                lines.append("%s: %s" % (f, val))
            elif val is None or (isinstance(val, np.ndarray) and val.size == 0):
                lines.append("%s: []" % f)
            elif isinstance(val, MatStruct):
                lines.append("%s: struct" % f)
            elif isinstance(val, (int, float, np.integer, np.floating, np.ndarray)):
                a = np.asarray(val, dtype=float)
                a = a.reshape(1, 1) if a.ndim == 0 else (a.reshape(1, -1) if a.ndim == 1 else a)
                if a.shape == (1, 1):
                    lines.append("%s: %s" % (f, mlrnum2str(a)))
                elif a.shape[0] == 1:
                    lines.append("%s: [%s]" % (f, mlrnum2str(a)))
                elif a.shape[1] == 1:
                    lines.append("%s: [%s]" % (f, mlrnum2str(a.T)))
                else:
                    lines.append("%s:\n%s" % (f, mlrnum2str(a, compact=False)))
            else:
                lines.append("%s: Unknown type" % f)
    lines.append(disp_header())
    return "\n".join(lines)


_XFORM_SET = {"qform": ["Set qform", "Identity", "sform", "vol2mag", "vol2tal", "clear"],
              "sform": ["Set sform", "Identity", "qform", "vol2mag", "vol2tal", "clear"],
              "vol2mag": ["Set vol2mag", "Identity", "qform", "sform", "vol2tal", "clear"],
              "vol2tal": ["Set vol2tal", "Identity", "qform", "sform", "vol2mag", "clear"]}


def set_xform(xform_name, params):
    """mlrImageHeaderEdit's setXform (the callback of its 'Set qform' ... popups): the matrix
    ``xform_name`` set to the identity (``diag([pixdim(1:3) 1])`` when the three voxel sizes are
    numbers), to another of the four matrices, or to NaN ('clear'), and the popup back on its
    first entry -- shown in the dialog (mrParamsSet: ``mlr.ui.params_set``). Returns the values
    set, or None when the popup is on its first entry."""
    set_to = params.get(f"{xform_name}Set")
    xform = None
    if set_to == "Identity":
        xform = np.eye(4)
        pix = np.ravel(np.asarray(params.get("pixdim"), dtype=float))
        if pix.size >= 3 and np.sum(~np.isnan(pix[:3])) == 3:
            xform = np.diag(list(pix[:3]) + [1.0])
    elif set_to in ("qform", "sform", "vol2mag", "vol2tal"):
        xform = np.asarray(params.get(set_to), dtype=float)
    elif set_to == "clear":
        xform = np.full((4, 4), np.nan)
    if xform is None:
        return None
    values = dict(params)
    values[xform_name] = xform
    values[f"{xform_name}Set"] = f"Set {xform_name}"
    mlr.ui.params_set(values)
    return values


def header_edit(h):
    """mlrImageHeaderEdit(h): the header in a parameter dialog -- filename, ext, type, nDim and
    dim (not editable), pixdim, and the qform, sform, vol2mag and vol2tal (NaN where empty), each
    with its 'Set ...' popup (:func:`set_xform`) -- and back with the edits: a matrix with any
    NaN becomes []. Returns the edited header, or ``h`` when the dialog is cancelled or the
    result is not a valid header (MATLAB's message)."""
    tf, h = is_header(h)
    if not tf:
        mlr.disp("(mlrImageHeaderEdit) Must pass in an mlrImage header")
        return h

    def mat(name):
        m = h.get(name)
        return np.full((4, 4), np.nan) if is_empty(m) else np.asarray(m, dtype=float)
    info = [["filename", str(h.filename), "The filename"],
            ["ext", str(h.ext), "The filename extension"],
            ["type", str(h.type), "What type of file the image is (e.g. Nifti, data, fid, fdf, "
             "sdt, etc.)"],
            ["nDim", float(as_floats(h.nDim)[0]), "editable=0", "Number of dimensions in the data"],
            ["dim", np.asarray(h.dim, float).reshape(1, -1), "editable=0", "Size of data"],
            ["pixdim", np.asarray(h.pixdim, float).reshape(1, -1),
             "Size of data in mm. For volume dimension should be time in s"],
            ["qform", mat("qform"), "Specifies the xform from the image coordinates to the magnet "
             "coordinates. Same as a nifti header qform when qform_code = 1. Will be empty if no "
             "such information exists"],
            ["qformSet", list(_XFORM_SET["qform"]), "callback", set_xform, "callbackArg", "qform",
             "passParams=1", "Set the qform"],
            ["sform", mat("sform"), "Specifies the xform from the image coordinates to the magnet "
             "coordinates for the canonical volume. This is the same as a nifti header qform when "
             "sform_code = 1. Will be empty if no such info exists."],
            ["sformSet", list(_XFORM_SET["sform"]), "callback", set_xform, "callbackArg", "sform",
             "passParams=1", "Set the sform"],
            ["vol2mag", mat("vol2mag"), "This is the xform from the canonical volume coordinates to "
             "the magnet coordinates for the canonical. This is useful for checking which volume "
             "the image was aligned to (i.e. where it got the sform from). It is also useful for "
             "when trying to compute the talairach coordinates. Will be empty if no such info "
             "exists."],
            ["vol2magSet", list(_XFORM_SET["vol2mag"]), "callback", set_xform, "callbackArg",
             "vol2mag", "passParams=1", "Set the vol2mag"],
            ["vol2tal", mat("vol2tal"), "This is the xform from the canonical volume coordinates to "
             "the talairach coordinates for the canonical. Note that we keep this matrix since it "
             "allows us to go back and change the talairach points on the canonical volume and "
             "then easily redo the tal xforma for the image by simply replacing this matrix. To "
             "compute the xform from the image coordinates to talairach coordiates, you can do: "
             "img2tal = vol2tal * inv(vol2mag) * sform * shiftOriginXform; Will be empty if no "
             "such info exists."],
            ["vol2talSet", list(_XFORM_SET["vol2tal"]), "callback", set_xform, "callbackArg",
             "vol2tal", "passParams=1", "Set the vol2tal"]]
    params = mlr.ui.params_dialog("Edit mlrImage header", info)
    if params is None:
        return h
    original = h
    h = h.copy(deep=False)
    h.filename = str(params["filename"])
    h.ext = str(params["ext"])
    h.type = str(params["type"])
    h.pixdim = as_row(np.ravel(np.asarray(params["pixdim"], dtype=float)))
    for name in ("qform", "sform", "vol2mag", "vol2tal"):
        m = np.asarray(params[name], dtype=float)
        h[name] = m.copy() if m.shape == (4, 4) and np.all(~np.isnan(m)) else None
    tf, h = is_header(h)
    if not tf:
        mlr.disp("(mlrImageHeaderEdit) Invalid header, aborting changes")
        return original
    return h


def arg_filename(image_arg):
    """mlrImageArgFilename: the file name of an image argument (a path, a struct with
    ``filename``), 'passed in data' for one with ``data``, else None."""
    if isinstance(image_arg, (str, os.PathLike)):
        return os.fspath(image_arg)
    if isinstance(image_arg, (MatStruct, dict)):
        if "filename" in image_arg:
            return image_arg["filename"]
        if "data" in image_arg:
            return "passed in data"
    return None


# ==============================================================================================
# mlrImageSave
# ==============================================================================================
def nifti_frame_shape(hdr) -> list:
    """The MATLAB size of what cbiReadNifti returns for the NIfTI header ``hdr``: dim(2:5) with
    0 read as 1, a 5-D file's dim(6) as the fourth dimension when it has one time point,
    trailing singleton dimensions dropped (io/nifti.py read_nifti)."""
    dim = np.asarray(hdr.dim, dtype=float).ravel().astype(np.int64)
    s = [int(x) if x > 0 else 1 for x in dim[1:5]]
    if dim.size > 5 and dim[5] > 1 and s[3] == 1:
        s[3] = int(dim[5])
    return _msize(s)


#: the largest image (as doubles) image_save writes in one piece; a larger float image is
#: written frame by frame (io/nifti.py NiftiFrameWriter)
SAVE_WHOLE_BYTES = 256 * 2 ** 20


def _save_names(filename):
    """mlrImageSave's names: ``(nifti_name, ext, compress)`` -- the name cbiWriteNifti writes
    (for a '.gz' name the .nii that is then compressed) and its extension. A name without an
    extension takes the niftiFileExtension preference. A '.gz' name is a compressed .nii, as
    MATLAB's (``ext = getext(stripext(filename))``, empty -> 'nii', mlrImageSave.m:27-40:
    'x.nii.gz', 'x.img.gz' and 'x.gz' are all written as x.nii.gz); the inner extension is
    read from the name itself here, not from the whole path (MATLAB's getext also finds a dot in
    a folder's name, '/a.b/x' -> 'b/x', and would refuse the extension), and a name such as
    'x.v2.nii.gz' is written (MATLAB: unknown extension 'v2')."""
    from ..core.prefs import get_pref
    filename = os.fspath(filename)
    ext = getext(filename)
    if not ext:
        pref = get_pref("niftiFileExtension")
        pref = pref[0] if isinstance(pref, (list, tuple)) else pref
        filename = setext(filename, pref or ".img")
        ext = getext(filename)
    compress = False
    if ext == "gz":
        compress = True
        filename = stripext(filename)
        inner = os.path.splitext(os.path.basename(filename))[1].lstrip(".")
        if inner in ("", "img", "hdr"):
            filename = setext(filename, "nii") if inner else filename + ".nii"
            inner = "nii"
        ext = inner
    return filename, ext, compress


def save_targets(filename, with_mat=False):
    """The files :func:`image_save` writes (or replaces) for ``filename``: the .hdr and .img of a
    pair, a .nii, or the .nii.gz of a '.gz' name -- and with ``with_mat`` (a header with a
    ``base``) the associated ``<name>.mat`` (mlrImageHeaderSave's, named after the uncompressed
    name). None when the extension is not one image_save writes (it says so itself)."""
    name, ext, compress = _save_names(filename)
    if ext not in ("hdr", "img", "nii"):
        return None
    if compress:
        files = [name + ".gz"]
    else:
        single, hdr_name, img_name = nifti_io.nifti_paths(name)
        files = [hdr_name] if single else [img_name, hdr_name]
    if with_mat:
        files.append(setext(name, "mat"))
    return files


def _replace_into(written):
    """Move each finished temporary file onto its target (``[(temp, target), ...]``, in that
    order): ``os.replace`` -- atomic per file -- through a symbolic link to the file it names, the
    target's permission bits kept."""
    for tmp, target in written:
        if os.path.islink(target):
            target = os.path.realpath(target)
        if os.path.isfile(target):
            try:
                shutil.copymode(target, tmp)
            except OSError:
                pass
        os.replace(tmp, target)


def image_save(filename, data, h, *, shape=None, frames=None):
    """``mlrImageSave(filename, data, h)``: write the image as NIfTI (.hdr/.img pair or .nii; a
    name without an extension takes the niftiFileExtension preference; '.gz' compresses: always a
    .nii.gz, :func:`_save_names`), with the header mlrImageHeaderSave makes
    (:func:`get_nifti_header`: the file's own datatype and pixdim when the header came from a
    NIfTI file) -- and, when the header has a ``base``, ``<name>.mat`` holding it with the
    header's vol2mag and vol2tal (mlrImageHeaderSave's associated MATLAB header). ``data`` an
    array; or ``data=None`` with ``shape`` (the MATLAB size) and ``frames`` (a callable giving
    3-D frame k = 1, 2, ...) for an image written frame by frame (float types; an integer-typed
    one is written whole, up to :data:`SAVE_WHOLE_BYTES`). Returns the file written, or None
    (MATLAB's message) when the header is not valid or the format is not NIfTI.

    Every file is written into a temporary folder beside the target and moved onto it when all
    are complete (:func:`_replace_into`): a save that fails -- a full disk, a frame that cannot
    be read -- leaves the files that were there as they were. MATLAB writes in place: it deletes
    an old .gz first (mlrImageSave.m:30), writes ``<name>.mat`` before the image and, for a
    '.gz' name, writes and then gzips ``<name>.nii`` beside it (an existing x.nii next to the
    x.nii.gz is overwritten and removed); here nothing beside the targets is touched. Inside the
    folder of a session open read-only nothing is written -- not even the temporary folder --:
    io/writeguard.py raises first."""
    filename = os.fspath(filename)
    from .writeguard import check_write
    check_write(filename)
    name, ext, compress = _save_names(filename)
    tf, h = is_header(h)
    if not tf:
        mlr.disp("(mlrImageSave) Invalid header")
        return None
    if data is not None:
        a = np.asarray(data)
        size = matlab_size(a)
    else:
        if shape is None or frames is None:
            raise ValueError("(image_save) give the data, or their shape and frames")
        a = None
        size = _msize(shape)
    h = h.copy(deep=False)
    h.dim = as_row(size)
    h.nDim = float(len(size))
    hdr = get_nifti_header(h)
    if hdr is None:
        mlr.disp("(mlrImageSave) Could not make a valid header for saving")
        return None
    if ext not in ("hdr", "img", "nii"):
        if ext in ("sdt", "spr", "edt", "epr"):
            raise NotImplementedError("(mlrImageSave) BSI stimulate format (.sdt/.edt) is not "
                                      "ported")
        mlr.disp("(mlrImageSave) Unknown extension type: %s" % ext)
        return None
    with_mat = not is_empty(h.get("base"))
    final = name + ".gz" if compress else name
    single, hdr_final, img_final = nifti_io.nifti_paths(name)
    first = final if compress else img_final
    real = os.path.realpath(first) if os.path.islink(first) else os.path.abspath(first)
    tmpdir = tempfile.mkdtemp(prefix=".mrpytools-save-", dir=os.path.dirname(real))
    try:
        tmp_name = os.path.join(tmpdir, os.path.basename(name))
        written = []
        s = _size3(size)
        md = str(hdr.get("matlab_datatype") or nifti_io.NIFTI_TO_MATLAB.get(int(hdr.datatype),
                                                                           ""))
        if a is not None:
            nifti_io.write_nifti(tmp_name, a, hdr)
        elif md in ("float32", "double"):
            n_frames = int(np.prod(s[3:])) if len(s) > 3 else 1
            with nifti_io.NiftiFrameWriter(tmp_name, tuple(s[:3]) + ((n_frames,) if len(s) > 3
                                                                     else ()), hdr, md) as w:
                for k in range(1, n_frames + 1):
                    w.write(np.asarray(frames(k)))
        else:
            nbytes = 8 * int(np.prod(s))
            if nbytes > SAVE_WHOLE_BYTES:
                raise ValueError(f"(mlrImageSave) a {md} image of {nbytes // 2**20} MB is written "
                                 "in one piece (an integer type is scaled by the maximum of all "
                                 "the data): too large here -- save it as .nii with a float "
                                 "header")
            n_frames = int(np.prod(s[3:])) if len(s) > 3 else 1
            whole = np.stack([np.asarray(frames(k)) for k in range(1, n_frames + 1)], axis=3)
            whole = whole.reshape(tuple(s), order="F")
            nifti_io.write_nifti(tmp_name, drop_trailing_singletons(whole), hdr)
        _, hdr_tmp, img_tmp = nifti_io.nifti_paths(tmp_name)
        if compress:
            with open(tmp_name, "rb") as fi, gzip.open(tmp_name + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            os.remove(tmp_name)
            written.append((tmp_name + ".gz", final))
        elif single:
            written.append((tmp_name, final))
        else:                             # (the data first, then the header that describes it)
            written += [(img_tmp, img_final), (hdr_tmp, hdr_final)]
        if with_mat:
            # mlrImageHeaderSave's associated MATLAB header
            base = h.base.copy(deep=False) if isinstance(h.base, MatStruct) else h.base
            if isinstance(base, MatStruct):
                base.vol2mag = h.vol2mag
                base.vol2tal = h.vol2tal
            matfile.savemat(setext(tmp_name, "mat"), {"base": base})
            written.append((setext(tmp_name, "mat"), setext(name, "mat")))
        _replace_into(written)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return final
