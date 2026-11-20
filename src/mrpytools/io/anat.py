"""loadAnat (``mrLoadRet/File/loadAnat.m``): load an anatomy image as a base of a view.

    v, anat_file_path = load_anat(v, "anat01_mr_0050.nii")

Volumes are reoriented to LPI (mlrImageOrient) so the sagittal/coronal/axial buttons work;
flat maps and surfaces (``base.type`` 1/2 in the ``<stem>.mat`` sidecar written by mrLoadRet)
are not, and get their permutation matrix from the header (getPermutationMatrix).

Dialogs go through ``mlr.ask`` (see core/mlr.py):

* no file name -> ``mlr.ask("Choose anatomy file", {"dialog": "getfile", ...}, None)`` must
  return a path or list of paths (None = cancel; the default without a GUI);
* a 4-D image -> ``mlr.ask(<title>, paramsInfo, {"frameNum": 0})`` returns ``{"frameNum": n}``
  (0 = mean over frames, MATLAB's preselected answer) or None (cancel).
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from . import matfile
from . import mlrimage
from . import nifti as nifti_io
from .matfile import MatStruct, is_empty
from ..core.mlr import mlr
from ..core.mlrutil import getext, setext, stripext
from ..core.prefs import get_pref

__all__ = ["load_anat"]


def _fullfile(a: str, b: str) -> str:
    """MATLAB ``fullfile(a, b)``: joins with one separator even if ``b`` is absolute
    (``os.path.join`` would discard ``a``)."""
    if not a:
        return b
    return a.rstrip("/") + "/" + b.lstrip("/")


def _vec(x) -> list[float]:
    return [float(v) for v in np.ravel(np.asarray(x, dtype=float), order="F")]


def _load_nanmean_frames(p):
    """``[vol hdr] = mlrImageLoad(p); vol = nanmean(vol,4)`` without holding the whole 4-D
    image in memory (a 4-D tseries is easily several GB as double): the mean is computed one
    slice at a time and the header is the one mlrImageLoad would return. Equal to MATLAB up to
    summation-order rounding."""
    header = mlrimage.header_load(p)
    if header is None:
        return None, None
    if getext(p).lower() not in ("nii", "hdr", "img"):   # e.g. .nii.gz: load it all
        vol, hdr = mlrimage.image_load(p)
        if vol is None:
            return None, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN voxels -> NaN
            return nifti_io._matlab_squeeze_trailing(np.nanmean(vol, axis=3)), hdr
    nh = header.hdr
    d = [int(x) for x in _vec(nh.dim)]
    full = [x if x != 0 else 1 for x in d[1:5]]
    if d[5] > 1:
        full[3] = d[5]
    vol = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in range(full[2]):
            s, _ = nifti_io.read_nifti(p, subset=[None, None, k + 1, None], hdr=nh)
            m = np.nanmean(s.reshape(full[0], full[1], -1, order="F"), axis=2)
            if vol is None:   # complex data stay complex, as with MATLAB's nanmean
                vol = np.empty(full[:3], dtype=m.dtype, order="F")
            vol[:, :, k] = m
    size = list(full)
    while len(size) > 2 and size[-1] == 1:   # MATLAB size(): no trailing singletons
        size.pop()
    return nifti_io._matlab_squeeze_trailing(vol), mlrimage.loaded_header(header, size)


def load_anat(v, anat_file_name=None, anat_file_path=None):
    """[view anatFilePath] = loadAnat(view,[anatFileName],[anatFilePath])

    ``anat_file_name`` may be a list (loads each). Relative names are taken in the session's
    Anatomy directory unless ``anat_file_path`` is given. Returns ``(v, anat_file_path)``;
    the new base becomes the current base (viewSet 'newBase').
    """
    from ..core.view import view_get, view_set
    from ..core.viewget_analysis import MatlabError

    if is_empty(anat_file_path):
        anat_file_path = ""

    if is_empty(anat_file_name):
        start_path = view_get(v, "anatomyDir") if not anat_file_path else anat_file_path
        path_str = mlr.ask("Choose anatomy file",
                           {"dialog": "getfile", "startPath": start_path,
                            "filterspec": [["*.img;*.nii;*.nii.gz", "Nifti/Analyze files"]],
                            "multiSelect": True},
                           None)
    elif not anat_file_path:
        path_str = _fullfile(view_get(v, "anatomyDir"), anat_file_name) \
            if isinstance(anat_file_name, str) else \
            [_fullfile(view_get(v, "anatomyDir"), n) for n in anat_file_name]
    else:
        path_str = _fullfile(anat_file_path, anat_file_name) \
            if isinstance(anat_file_name, str) else \
            [_fullfile(anat_file_path, n) for n in anat_file_name]

    if is_empty(path_str):     # aborted
        return v, anat_file_path
    paths = [os.fspath(path_str)] if isinstance(path_str, (str, os.PathLike)) else \
        [os.fspath(p) for p in path_str]

    for p in paths:
        # [path,name,extension] = fileparts(pathStr): extension is only the last '.foo'
        path, base_name = os.path.split(p)
        name, extension = os.path.splitext(base_name)
        if not extension:
            p = setext(p, get_pref("niftiFileExtension"), False)
        elif extension not in (".nii", ".img", ".hdr", ".gz"):
            mlr.warn(f"(loadAnat) File type {extension} is not a valid anatomy file format")
            return v, anat_file_path
        if not os.path.exists(p):
            mlr.warn(f"(loadAnat) File {p} not found")
            return v, anat_file_path
        anat_file_path = path

        mlr.disp(f"(loadAnat) Loading volume: {p}. Please wait")
        hdr = mlrimage.header_load(p)
        if hdr is None:
            return v, anat_file_path
        hdr = mlrimage.get_nifti_header(hdr)
        dim = _vec(hdr.dim)

        # hdr.dim(1) should be the number of dimensions, but some files don't set it properly
        volume_dimension = sum(1 for d in dim[1:] if d != 1 and d != 0)
        # a 4-D file without slices (X x Y x 1 x N) is also treated as 4-D
        if dim[0] == 4 and dim[3] == 1 and dim[4] != 1:
            volume_dimension = 4
        if volume_dimension > 4:
            raise MatlabError(f"(loadAnat) Volume must be 3D or 4D. This file contains a "
                              f"{volume_dimension}D array.")

        if volume_dimension == 4:
            params_info = [["frameNum", 0, "incdec=[-1 1]", f"minmax=[0 {int(dim[4])}]",
                            "This volume is a 4D file, to display it as an anatomy you need to "
                            "choose a particular time point or take the mean over all time "
                            "points. Setting this value to 0 will compute the mean, otherwise "
                            "you can select a particular timepoint to display"]]
            params = mlr.ask("Choose which frame of 4D file. 0 for mean", params_info,
                             {"frameNum": 0})
            if params is None:
                return v, anat_file_path
            frame_num = int(dict(params)["frameNum"])
            if frame_num == 0:
                vol, hdr = _load_nanmean_frames(p)
                if vol is None:
                    return v, anat_file_path
            else:
                vol, hdr = mlrimage.image_load(p, vol_num=frame_num)
                if vol is None:
                    return v, anat_file_path
        else:
            vol, hdr = mlrimage.image_load(p)
            if vol is None:
                return v, anat_file_path

        # add a missing qform based on voxel dimensions (wrong, but lets the rest run)
        if is_empty(hdr.qform):
            mlr.warn("(loadAnat) !!!! Missing qform, making one based only on voxel dimensiosn !!!!")
            pix = _vec(hdr.pixdim)
            n = max(len(pix), 4)
            q = np.zeros((n, n))
            q[:len(pix), :len(pix)] = np.diag(pix)
            q[3, 3] = 1
            hdr.qform = q

        # associated .mat file written by mrLoadRet: the base struct minus data and hdr
        # (essential for flat files)
        base = None
        mat_filename = f"{stripext(p)}.mat"
        if os.path.isfile(mat_filename):
            l = matfile.loadmat(mat_filename)
            if "base" in l:
                base = l["base"]
        if not isinstance(base, MatStruct):
            base = MatStruct()   # MATLAB: base = [] and then base.x = ... makes a struct
        else:
            base = base.copy(deep=False)

        # Deviation: MATLAB errors (|| on an empty operand) if base.type is []; treat as a volume
        btype = base.get("type") if "type" in base else None
        if "type" not in base or is_empty(btype) or float(np.ravel(np.asarray(btype, float))[0]) == 0:
            # reorient volumes to LPI so L/R and the orientation buttons are right; keep the
            # original orientation for exports (mlrExportROI)
            axis_labels = mlrimage.get_axis_labels(hdr.qform)
            base.originalOrient = axis_labels.orient
            vol, hdr, base.xformFromOriginal = mlrimage.image_orient("LPI", vol, hdr)
            hdr = mlrimage.get_nifti_header(hdr)
            permutation_matrix = np.eye(3)
            if "rotate" not in base or is_empty(base.rotate):
                base.rotate = 90.0
            if "curCoords" not in base or is_empty(base.curCoords):
                # current slice half way through the volume
                base.curCoords = np.ceil(np.array(mlrimage.matlab_size(vol), dtype=float) / 2).reshape(1, -1)
        else:
            hdr = mlrimage.get_nifti_header(hdr)
            from ..core.xforms import get_permutation_matrix
            permutation_matrix, _ = get_permutation_matrix(hdr)

        if not float(hdr.sform_code):
            mlr.warn("(loadAnat) No base coordinate frame in the volume header. (i.e. sform is not "
                     "set). To fix this, run mrAlign and do an alignment or Set Base Coordinate "
                     "Frame. If this anatomy was taken in the same session, then overlay alignment "
                     "will use the qform and should look fine.")

        base.name = name
        base.data = vol
        base.hdr = hdr
        base.permutationMatrix = permutation_matrix
        view_set(v, "newBase", base)
    return v, anat_file_path
