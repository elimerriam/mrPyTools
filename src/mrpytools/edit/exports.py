"""File > Export: Overlay (``File/mrExport2SR.m``), ROI (``File/mlrExportROI.m``), Export for
Analysis (``File/mlrExportForAnalysis.m``, added by mrOpenWindow), Export Images (GLM_v2Plugin's
exportImage_Callback and ``Plugin/GLM_v2/mrSliceExport.m``); Anatomy and Time Series say what
MATLAB says ('not yet implemented').

Qt-free: the dialogs go through ``mlr.ui``. What is written, as MATLAB writes it:

* Overlay: the current overlay of the current scan resampled into the current base's space
  (render/basespace.py, getBaseSpaceOverlay), as a float32 NIfTI with the base's header
  (``<name><niftiFileExtension>``); for a flat map rows x cols x cortical depths with the
  estimated voxel size and the header's transforms replaced by ``diag([voxelSize 0])``.
* ROI: a 0/1 volume (or flat map x depths) in the base's space with the base's header -- its
  data type included (cbiWriteNifti scales the ones of an int16 base to 32767 with
  scl_slope 1/32767) -- turned back to the orientation the base file had if loadAnat reoriented
  it.
* Export for Analysis: the structure ``output`` (experiment, group, scan, dims, frame period,
  concatInfo, ROIs with their time series, the event-related or pRF analysis' d of the scan,
  the overlays with the scan's data) -- MATLAB saves it with -v7.3 (HDF5); this writes a MAT v7
  file, which MATLAB's ``load`` reads the same (docs/differences.md).
* Export Images: one TIFF per scan and slice (or cortical depth) of the displayed base and
  overlays (render/display.py, refreshMLRDisplay), cropped, and their montage (io/tiff.py).
"""

from __future__ import annotations

import math
import os
import re

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import get_last_dir, setext, stripext
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import mround

__all__ = ["export_overlay_command", "mr_export_2sr", "export_roi_command", "mlr_export_roi",
           "export_for_analysis_command", "export_for_analysis", "export_for_analysis_output",
           "export_for_analysis_params_info", "export_image_command", "export_image_params_info",
           "export_images", "mr_slice_export", "export_anatomy_command", "export_tseries_command",
           "put_path_str_dialog", "mr_sub2ind", "montage", "V7_LIMIT"]

#: the largest variable a MAT v7 file holds (its element sizes are 32-bit)
V7_LIMIT = 2 ** 31 - 1


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _pwd() -> str:
    """MATLAB's ``pwd`` in mrLoadRet's dialogs: the session directory, where mrLoadRet runs."""
    return mlr.home_dir if mlr.is_open and mlr.home_dir else os.getcwd()


def _nifti_ext() -> str:
    """mrGetPref('niftiFileExtension'), '.img' if empty (mrExport2SR's default)."""
    ext = get_pref("niftiFileExtension")
    if isinstance(ext, (list, tuple)):
        ext = ext[0] if ext else None
    return str(ext) if ext else ".img"


def put_path_str_dialog(start_path, title, filterspec="*"):
    """``pathstr = putPathStrDialog(startPathStr, title, filterspec)``: uiputfile in
    ``start_path`` (the session directory if that is not a directory). ``filterspec`` is a
    filter ('*.tif', or a bare extension '.img') or a file name the dialog proposes
    ('lV1.img'). Returns the full path, or None if cancelled."""
    start = os.fspath(start_path) if start_path and os.path.isdir(start_path) else _pwd()
    fs = str(filterspec or "*")
    if "*" in fs or (fs.startswith(".") and os.sep not in fs and fs.count(".") == 1):
        initial, qt_filter = start, (fs if "*" in fs else "*" + fs)
    else:
        initial = os.path.join(start, fs)
        ext = os.path.splitext(fs)[1]
        qt_filter = "*" + ext if ext else ""
    path = mlr.ui.put_file(title, start_path=initial, filterspec=qt_filter)
    return os.fspath(path) if path else None


def mr_sub2ind(dims, x, y, z) -> np.ndarray:
    """``mrSub2ind(dims, x, y, z)``: 1-based linear indices (as floats), NaN for coordinates
    outside ``dims`` or NaN (MATLAB >= R2024a's branch)."""
    d = [float(v) for v in np.ravel(dims)[:3]]
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    bad = ((x < 1) | (x > d[0]) | np.isnan(x) | (y < 1) | (y > d[1]) | np.isnan(y)
           | (z < 1) | (z > d[2]) | np.isnan(z))
    out = np.full(x.shape, np.nan)
    ok = ~bad
    out[ok] = x[ok] + (y[ok] - 1) * d[0] + (z[ok] - 1) * d[0] * d[1]
    return out


def _base_struct_field(v, field, base_num=None):
    """A field of the stored base struct (read only; viewGet 'base' would copy the data)."""
    b = view_get(v, "currentBase") if base_num is None else base_num
    if is_empty(b):
        return None
    bases = v.s.baseVolumes
    b = int(np.ravel(b)[0])
    if bases is None or not 1 <= b <= len(bases):
        return None
    return bases[b - 1].get(field)


def _voxel_size_changed(new, old) -> bool:
    return bool(np.any(np.asarray(new, dtype=float).ravel()[:3]
                       != np.asarray(old, dtype=float).ravel()[:3]))


def _flat_header(hdr, voxel_size):
    """mrExport2SR / mlrExportROI for a flat map whose estimated voxel size differs from the
    base's: ``pixdim = [0 voxelSize 0 0 0 0]'``, ``qform44 = sform44 = diag([voxelSize 0])``."""
    vs = [float(x) for x in np.ravel(voxel_size)[:3]]
    hdr.pixdim = np.array([0.0, *vs, 0.0, 0.0, 0.0, 0.0]).reshape(8, 1)
    hdr.qform44 = np.diag([*vs, 0.0])
    hdr.sform44 = hdr.qform44.copy()
    return hdr


# ----------------------------------------------------------------------------------------------
# Export > Anatomy / Time Series (not implemented in MATLAB either)
# ----------------------------------------------------------------------------------------------
def export_anatomy_command(v):
    """exportAnatomyMenuItem_Callback: MATLAB's message, nothing written."""
    mlr.warn("exportAnatomy not yet implemented")
    return None


def export_tseries_command(v):
    """exportTSeriesMenuItem_Callback: MATLAB's message, nothing written."""
    mlr.warn("exportTSeries not yet implemented")
    return None


# ----------------------------------------------------------------------------------------------
# Export > Overlay: mrExport2SR
# ----------------------------------------------------------------------------------------------
def export_overlay_command(v):
    """File > Export > Overlay (exportOverlayMenuItem_Callback): the file name
    (putPathStrDialog in the session directory), then :func:`mr_export_2sr`. Returns the file
    written, or None."""
    path = put_path_str_dialog(_pwd(), "Specify name of Nifti file to export overlay to",
                               _nifti_ext())
    if not path:
        return None
    return mr_export_2sr(v, path)


def mr_export_2sr(v, pathstr, *, interp_method=None, ask_overwrite=True):
    """``mrExport2SR(viewNum, pathstr)``: the current overlay of the current scan in the current
    base's space (getBaseSpaceOverlay with mrGetPref('interpMethod'), or ``interp_method``)
    written as ``stripext(pathstr)`` + mrGetPref('niftiFileExtension') ('.img' if empty) with
    the base's NIfTI header: datatype float32 (16), bitpix 32, scl_slope 1, little endian; for a
    flat map (whose voxel size is estimated) ``pixdim = [0 voxelSize 0 0 0 0]`` and qform and
    sform ``diag([voxelSize 0])``. Returns the file name, or None (a surface base: MATLAB's
    warning; no base or no overlay: a warning where MATLAB fails).

    Fixed on purpose (``ask_overwrite=False`` reproduces MATLAB): when the file written is not
    the one named -- another extension: the save dialog confirmed 'x.nii', the preference makes
    it x.hdr/x.img -- and it exists, ``mlr.ui.ask_question`` asks before overwriting it
    (default, and without a GUI: No, nothing written). MATLAB overwrites without a word: naming
    a flat base's .nii in Anatomy with the preference at '.img' replaces that base's .hdr/.img."""
    from ..io.nifti import nifti_paths, write_nifti
    from ..render.basespace import get_base_space_overlay
    scan = view_get(v, "curscan")
    base_num = view_get(v, "currentBase")
    overlay_num = view_get(v, "currentOverlay")
    if is_empty(base_num):
        mlr.warn("(mrExport2SR) No base anatomy loaded: nothing to export the overlay to")
        return None
    if is_empty(overlay_num):
        mlr.warn("(mrExport2SR) No overlay to export")
        return None
    data = view_get(v, "overlayData", scan, overlay_num)
    if is_empty(data):
        mlr.warn(f"(mrExport2SR) The overlay has no data for scan {scan}")
        return None
    filename = stripext(os.fspath(pathstr)) + _nifti_ext()
    if ask_overwrite:
        _, hdr_name, img_name = nifti_paths(filename)
        written = list(dict.fromkeys([hdr_name, img_name]))
        named = any(os.path.abspath(f) == os.path.abspath(os.fspath(pathstr))
                    or (os.path.exists(f) and os.path.exists(pathstr)
                        and os.path.samefile(f, pathstr)) for f in written)
        there = [f for f in written if os.path.exists(f)]
        if there and not named:
            names = " and ".join(os.path.basename(f) for f in there)
            answer = mlr.ui.ask_question(
                f"(mrExport2SR) The overlay is written as {os.path.basename(filename)} (the "
                f"niftiFileExtension preference is {_nifti_ext()}), not as "
                f"{os.path.basename(os.fspath(pathstr))}, and {names} already "
                f"{'exist' if len(there) > 1 else 'exists'} in {os.path.dirname(filename)}. "
                "Overwrite?", ["Yes", "No"], "No")
            if answer != "Yes":
                mlr.warn(f"(mrExport2SR) Nothing written: {names} not overwritten")
                return None
    new, voxel_size = get_base_space_overlay(v, data, scan, base_num, interp_method)
    if is_empty(new):
        return None
    hdr = view_get(v, "basehdr").copy()
    hdr.bitpix = 32.0
    hdr.datatype = 16.0
    hdr.is_analyze = 1.0
    hdr.scl_slope = 1.0
    hdr.endian = "l"
    if _voxel_size_changed(voxel_size, view_get(v, "basevoxelsize", base_num)):
        _flat_header(hdr, voxel_size)       # all pix dims must be specified here
    write_nifti(filename, new, hdr)
    return filename


# ----------------------------------------------------------------------------------------------
# Export > ROI: mlrExportROI
# ----------------------------------------------------------------------------------------------
def export_roi_command(v):
    """File > Export > ROI (exportROIMenuItem_Callback): a file name per current ROI
    (putPathStrDialog proposing ``<roi name><niftiFileExtension>``), then
    :func:`mlr_export_roi`. Returns the files written, or None."""
    roi_num = view_get(v, "currentroi")
    if is_empty(roi_num):
        mlr.warn("(mlrExportROI) No current ROI to export")
        return None
    names = view_get(v, "roiname")
    names = [names] if isinstance(names, str) else list(names or [])
    paths = []
    for name in names:
        p = put_path_str_dialog(_pwd(), "Specify name of Nifti file to export ROI to",
                                setext(str(name), _nifti_ext()))
        if not p:
            return None
        paths.append(p)
    return mlr_export_roi(v, paths)


def _flat_base_coords(v, base_type):
    """mlrExportROI's flat-map grid: getBaseSlice(v,1,3,baseRotate,curBase,baseType) at every
    cortical depth -- (coords rows x cols x 3 x depths, homogeneous 4 x pixels x depths)."""
    from ..render.base import get_base_slice
    rotate = float(view_get(v, "baseRotate") or 0)
    _, coords, coords_h = get_base_slice(v, 1, 3, rotate, view_get(v, "curBase"), base_type)
    return coords, coords_h


def mlr_export_roi(v, save_filename, hdr=None, *, fix_flat=True):
    """``mlrExportROI(v, saveFilename, 'hdr', hdr)``: each current ROI as a NIfTI volume of 0
    and 1 in the current base's space (getROICoordinates with scan 0), with the base's header
    (or ``hdr``), in the base file's original orientation if loadAnat reoriented the base.
    ``save_filename``: one name per current ROI (a single name may be a str). A flat map: one
    value per flat pixel and cortical depth, 1 where its rounded volume coordinate is in the
    ROI, with the estimated voxel size in the header as mrExport2SR.

    Fixed on purpose (``fix_flat=False`` reproduces MATLAB): for a flat map MATLAB keeps the
    ROI's voxels within the *flat* header's dimensions (361 x 361 x 1 for the example session's
    flats) and numbers them in those dimensions, while the flat's voxels are numbered in the
    volume's (the coordMap's dims, 176 x 256 x 256): every ROI voxel above slice 1 is dropped
    and the file is all zeros. Here both use the coordMap's dims.

    Returns the files written (MATLAB stops at an ROI with no voxel in the base, keeping the
    files written before it), or None."""
    from ..core.roi_coords import get_roi_coordinates
    from ..io.nifti import write_nifti
    from ..render.basespace import flat_voxel_size
    roi_num = view_get(v, "currentroi")
    if is_empty(roi_num):
        mlr.warn("(mlrExportROI) No current ROI to export")
        return None
    roi_nums = [int(r) for r in np.ravel(roi_num)]
    # (MATLAB converts a char name into a cell under a misspelt name, saveFileName, so a single
    # file name counts its characters and the call fails the check below)
    if isinstance(save_filename, (str, os.PathLike)):
        save_filename = [save_filename]
    names = [os.fspath(f) for f in save_filename]
    if len(roi_nums) != len(names):
        mlr.warn("(mlrExportROI) number of file names must be identical to number of ROIs")
        return None
    passed_in = hdr is not None
    if not passed_in:
        hdr = view_get(v, "basehdr")
        if is_empty(hdr):
            mlr.warn("(mlrExportROI) Could not get base anatomy header")
            return None
    hdr = hdr.copy()
    coord_map = view_get(v, "basecoordmap")
    base_type = view_get(v, "basetype")
    base_type = None if is_empty(base_type) else int(base_type)
    flat = not is_empty(coord_map) and base_type == 1
    if flat:
        coords, coords_h = _flat_base_coords(v, base_type)
        base_dims = [coords.shape[0], coords.shape[1], coords.shape[3]]
        ch = mround(coords_h.reshape(4, -1, order="F"))
        flat_dims = np.ravel(coord_map.dims)[:3]
        base_linear = mr_sub2ind(flat_dims, ch[0], ch[1], ch[2])
        old_vox = view_get(v, "basevoxelsize", view_get(v, "curBase"))
        x, y, z = (coords[:, :, k, :] for k in range(3))
        new_vox = flat_voxel_size(old_vox, x, y, z, x)
        if _voxel_size_changed(new_vox, old_vox):
            _flat_header(hdr, new_vox)
    else:
        base_dims = [int(d) for d in np.ravel(hdr.dim)[1:4]]
    hdr_dims = np.ravel(np.asarray(hdr.dim, dtype=float))[1:4]
    check_dims = flat_dims if (flat and fix_flat) else hdr_dims
    original_orient = None if passed_in else _base_struct_field(v, "originalOrient")
    written = []
    for name, r in zip(names, roi_nums):
        mlr.disp(f"(mlrExportROI) Exporting ROI to {name} with dimensions set to match base "
                 f"{view_get(v, 'baseName')}: [{base_dims[0]} {base_dims[1]} {base_dims[2]}]")
        d = np.zeros(base_dims)
        roi_coords, _ = get_roi_coordinates(v, r, 0)
        if roi_coords is None or roi_coords.size == 0:
            mlr.warn("(mlrExportROI) This ROI does not have any coordinates in the base")
            return written or None
        ok = ((roi_coords[0] >= 1) & (roi_coords[0] <= check_dims[0])
              & (roi_coords[1] >= 1) & (roi_coords[1] <= check_dims[1])
              & (roi_coords[2] >= 1) & (roi_coords[2] <= check_dims[2]))
        roi_coords = roi_coords[:, ok]
        linear = mr_sub2ind(check_dims, roi_coords[0], roi_coords[1], roi_coords[2])
        flat_d = d.reshape(-1, order="F")
        if flat:
            # ismember(baseCoordsLinear, roiBaseCoordsLinear): NaN matches nothing
            mask = np.isin(base_linear, linear[~np.isnan(linear)])
            flat_d[mask] = 1
        else:
            flat_d[linear[~np.isnan(linear)].astype(np.int64) - 1] = 1
        d = flat_d.reshape(base_dims, order="F")
        if not passed_in and not is_empty(original_orient):
            from ..io.mlrimage import get_nifti_header, image_load, image_orient
            data, h = image_load(d, h=hdr)            # mlrImageLoad(d, hdr)
            data, h, _ = image_orient(str(original_orient), data, h)
            write_nifti(name, data, get_nifti_header(h))
        else:
            write_nifti(name, d, hdr)
        written.append(name)
    return written


# ----------------------------------------------------------------------------------------------
# Export > Export for Analysis: mlrExportForAnalysis
# ----------------------------------------------------------------------------------------------
_NO_INSTANCES = ("Compute and save instances that can be used for doing classification and other "
                 "analyses. Not available in mrPyTools (getInstances is part of the gru "
                 "repository, https://github.com/justingardner/gru.git, not of mrTools)")


def export_for_analysis_params_info(v) -> list:
    """mlrExportForAnalysis' paramsInfo for the view (what to save). getInstances (from the gru
    repository) is never available here: its box is offered as MATLAB offers it without gru."""
    n_rois = int(view_get(v, "nROIs") or 0)
    info = [["fullTimeSeries", 0, "type=checkbox", "Save full time series"]]
    if n_rois > 0:
        info.append(["roi", 1, "type=checkbox", "Save roi"])
        info.append(["roiFullTimeSeries", 1, "type=checkbox", "contingent=roi",
                     "Save full time series for all the voxels in the rois. If unclicked, will "
                     "still the average roi time series"])
    else:
        info.append(["roi", 0, "type=checkbox", "visible=0"])
        info.append(["roiTimeSeries", 0, "type=checkbox", "visible=0"])
    analysis = view_get(v, "analysis")
    a_type = analysis.get("type") if isinstance(analysis, MatStruct) else None
    if a_type == "erAnal":
        info.append(["eventRelatedAnalysis", 1, "type=checkbox", "Save event-related analysis"])
        if n_rois > 0:
            info.append(["getInstances", 0, "type=checkbox", "enable=0", _NO_INSTANCES])
            mlr.disp("(mlrExportForAnalysis) getInstances (gru repository) is not available in "
                     "mrPyTools: instances are not computed")
        else:
            info.append(["getInstances", 0, "type=checkbox", "enable=0",
                         "No ROIs are loaded, so it is not possible to compute instances. "])
            mlr.disp("(mlrExportForAnalysis) No ROIs found. Skipping getInstances")
    else:
        info.append(["eventRelatedAnalysis", 0, "visible=0"])
    if a_type == "pRFAnal":
        info.append(["pRFAnalysis", 1, "type=checkbox", "Save pRF analysis"])
    return info


def export_for_analysis_command(v):
    """File > Export > Export for Analysis (mlrExportForAnalysis called from its menu item):
    the options dialog, the file name (uiputfile proposing
    ``<session>_<group>_<scan>.mat`` in the session directory), then
    :func:`export_for_analysis`. Returns the file written, or None."""
    from ..core.paramsinfo import defaults_of, parse_params_info
    info = export_for_analysis_params_info(v)
    params = mlr.ui.params_dialog("Choose export options", info,
                                  defaults_of(parse_params_info(info)))
    if params is None:
        return None
    name = "%s_%s_%i.mat" % (get_last_dir(view_get(v, "homeDir")), view_get(v, "groupName"),
                             int(view_get(v, "curScan")))
    path = mlr.ui.put_file("Save as", start_path=os.path.join(_pwd(), name), filterspec="*.mat")
    if not path:
        return None
    return export_for_analysis(v, params, path)


def _flag(params, name) -> bool:
    x = params.get(name) if isinstance(params, dict) else params.get(name, None)
    if is_empty(x):
        return False
    return bool(np.ravel(np.asarray(x, dtype=float))[0])


def _tseries_bytes(v) -> int:
    dims = [int(d) for d in np.ravel(view_get(v, "scanDims"))[:3]]
    frames = int(view_get(v, "totalFrames") or 0)
    per = 4 if str(get_pref("defaultPrecision")) == "single" else 8
    return int(np.prod(dims)) * frames * per


#: what a MAT v5/v7 file adds per value (about: the miMATRIX tag, array flags, dimensions, name)
_MAT_HEADER = 64


def _mat_bytes(x) -> int:
    """About the bytes ``x`` takes in a MAT v7 file before compression: its arrays' data (UTF-16
    text, as mrpytools writes it) plus a small header per value and per struct field."""
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return _MAT_HEADER + sum(_mat_bytes(e) for e in x.ravel())
        return _MAT_HEADER + int(x.nbytes)
    if isinstance(x, MatStructArray):
        return _MAT_HEADER + sum(_mat_bytes(e) for e in as_list(x))
    if isinstance(x, MatStruct):
        return _MAT_HEADER + sum(_MAT_HEADER + _mat_bytes(val) for val in x.values())
    if isinstance(x, str):
        return _MAT_HEADER + 2 * len(x)
    if isinstance(x, (list, tuple)):
        return _MAT_HEADER + sum(_mat_bytes(e) for e in x)
    return _MAT_HEADER + 8


def _size_text(n) -> str:
    if n >= 2 ** 30:
        return f"{n / 2 ** 30:.1f} GB"
    if n >= 2 ** 20:
        return f"{n / 2 ** 20:.0f} MB"
    return f"{n / 2 ** 10:.0f} kB"


def export_for_analysis_output(v, params=None) -> MatStruct:
    """The structure ``output`` mlrExportForAnalysis saves, for the view's current group and
    scan: experimentName, groupName, scanNum, description, tSeries (the whole scan, all frames,
    if ``fullTimeSeries``; else []), dims ([x y z totalFrames]), framePeriod, concatInfo, nroi
    and roi (loadROITSeries of every ROI -- the struct of the ROI with scanNum, groupNum (the
    group's *name*, as MATLAB passes it), scanCoords, scan2roi, n, tSeries (voxels x frames,
    double; the mean over voxels without ``roiFullTimeSeries``), concatInfo, framePeriod,
    nFrames), and when there are some, eventRelated / pRF (the analysis' d of the scan) and
    overlay (each overlay of the current analysis with only the scan's data). ``params``: the
    dialog's values (default: its defaults, :func:`export_for_analysis_params_info`).

    Before any time series is read, the size of ``output`` is estimated -- the full time series
    in defaultPrecision, the ROIs' time series (double: voxels x frames, or frames), the
    overlays' data for the scan and the analysis' d, plus the rest -- and an export a MAT v7 file
    cannot hold (one variable of at most 2 GB; MATLAB saves this export as -v7.3) raises
    RuntimeError."""
    from ..core.paramsinfo import defaults_of, parse_params_info
    from ..core.roi_coords import get_roi_coordinates
    from ..io.tseries import load_roi_tseries, load_tseries
    if params is None:
        params = defaults_of(parse_params_info(export_for_analysis_params_info(v)))
    out = MatStruct()
    out.experimentName = get_last_dir(view_get(v, "homeDir"))
    out.groupName = view_get(v, "groupName")
    out.scanNum = float(view_get(v, "curScan"))
    out.description = view_get(v, "description")
    scan = int(out.scanNum)
    group_num = int(view_get(v, "currentGroup"))
    frames = int(view_get(v, "totalFrames") or 0)
    full = _flag(params, "fullTimeSeries")
    want_rois = _flag(params, "roi")
    n_rois = int(view_get(v, "nrois") or 0) if want_rois else 0

    # what is in memory already: the analysis' d of the scan and the overlays (with the scan's
    # data only)
    analysis = view_get(v, "analysis")
    analysis_parts = []
    for flag, field, what in (("eventRelatedAnalysis", "eventRelated", "event related"),
                              ("pRFAnalysis", "pRF", "pRF")):
        # (MATLAB reads params.pRFAnalysis unconditionally, which only a pRF analysis' dialog
        # has: every other export fails there)
        if _flag(params, flag):
            d = as_list(analysis.get("d")) if isinstance(analysis, MatStruct) else []
            if len(d) >= scan:
                analysis_parts.append((field, d[scan - 1]))
            else:
                mlr.disp(f"(mlrExportForAnalysis) No {what} analysis for {scan}")
                analysis_parts.append((field, None))
    n_overlays = int(view_get(v, "nOverlays") or 0)
    overlays = []
    for o in range(1, n_overlays + 1):
        ov = view_get(v, "overlay", o).copy(deep=False)
        ov.data = view_get(v, "overlayData", scan, o)
        overlays.append(ov)

    # the size of output, before anything is read from the files (MATLAB saves -v7.3 and has no
    # limit; savemat would refuse only after everything was loaded)
    sizes = {"full time series": _tseries_bytes(v) if full else 0, "ROI time series": 0,
             "overlays": sum(_mat_bytes(ov) for ov in overlays),
             "analysis": sum(_mat_bytes(x) for _, x in analysis_parts)}
    for r in range(1, n_rois + 1):
        coords, _ = get_roi_coordinates(v, r, scan, group_num)
        n = 0 if coords is None else int(np.shape(coords)[1])
        values = n * frames if _flag(params, "roiFullTimeSeries") else frames
        sizes["ROI time series"] += (_mat_bytes(view_get(v, "roi", r)) + 8 * (3 * n + values)
                                     + 32 * _MAT_HEADER)
    total = sum(sizes.values()) + 64 * _MAT_HEADER
    if total > V7_LIMIT:
        parts = ", ".join(f"{k} {_size_text(b)}" for k, b in sizes.items() if b)
        raise RuntimeError(
            f"(mlrExportForAnalysis) This export would be about {_size_text(total)} ({parts}), "
            "more than a MAT v7 file holds in one variable (2 GB); MATLAB saves this export as "
            "-v7.3 (HDF5), which mrPyTools cannot write. Leave out the full time series (or the "
            "ROIs' voxels: 'roiFullTimeSeries'), or export from MATLAB")

    if full:
        with mlr.ui.progress("(mlrExportForAnalysis) Loading time series") as bar:
            out.tSeries = load_tseries(v)
            bar.update(1.0)
    else:
        out.tSeries = None
    out.dims = np.array([[*np.ravel(view_get(v, "scanDims")).astype(float),
                          float(view_get(v, "totalFrames"))]])
    out.framePeriod = view_get(v, "framePeriod")
    out.concatInfo = view_get(v, "concatInfo")
    if want_rois:
        out.nroi = float(n_rois)
        rois = []
        for r in range(1, n_rois + 1):
            roi = load_roi_tseries(v, r, scan, group_num)
            roi.groupNum = out.groupName           # loadROITSeries is given the group's name
            if not _flag(params, "roiFullTimeSeries") and not is_empty(roi.get("tSeries")):
                # MATLAB indexes the cell with () here and fails; the mean ROI time series
                roi.tSeries = np.mean(np.asarray(roi.tSeries, dtype=float), axis=0,
                                      keepdims=True)
            rois.append(roi)
        if rois:                                   # (MATLAB leaves out roi when there are none)
            cell = np.empty((1, len(rois)), dtype=object)
            for i, roi in enumerate(rois):
                cell[0, i] = roi
            out.roi = cell
    else:
        out.nroi = 0.0
        out.roi = np.empty((0, 0), dtype=object)
    for field, x in analysis_parts:
        out[field] = x
    if overlays:
        out.overlay = MatStructArray(overlays, overlays[0].fieldnames, (1, len(overlays)))
    return out


def export_for_analysis(v, params=None, path=None):
    """``mlrExportForAnalysis(v, ...)`` without its dialogs: :func:`export_for_analysis_output`
    saved as the variable ``output`` in ``path`` (a MAT v7 file; MATLAB writes -v7.3). Returns
    ``path``. Raises before any time series is loaded if ``output`` would exceed what a v7 file
    can hold (2 GB)."""
    from ..io import matfile
    if path is None:
        raise ValueError("(mlrExportForAnalysis) No file name given")
    output = export_for_analysis_output(v, params)
    matfile.savemat(os.fspath(path), {"output": output})
    mlr.disp(f"(mlrExportForAnalysis) Saved {path}")
    return os.fspath(path)


# ----------------------------------------------------------------------------------------------
# Export > Export Images: GLM_v2's exportImage_Callback and mrSliceExport
# ----------------------------------------------------------------------------------------------
def export_image_params_info(v) -> list:
    """exportImage_Callback's paramsInfo for the view (a volume or a flat base)."""
    base_type = int(view_get(v, "basetype"))
    n_scans = int(view_get(v, "nScans") or 0)
    info = [["tifFileName", os.path.join(view_get(v, "homedir"), "Images", "image.tif"),
             "Where to save the image montage file (TIF format)"],
            ["horizontalRange", np.array([[0.0, 1.0]]), "minmax=[0 1]",
             "Horizontal coordinates of the image cropped from the slice [left right] "
             "(normalized between 0 and 1)"],
            ["verticalRange", np.array([[0.0, 1.0]]), "minmax=[0 1]",
             "Vertical coordinates of the image cropped from the slice [top bottom] "
             "(normalized between 0 and 1)"],
            ["scanList", "[1:1:%d]" % n_scans,
             "List of scans to export. Must be expressed in a string taht can be evaluated into "
             "a row vector"]]
    if base_type:
        info.append(["depthMode", ["as displayed", "one image per depth"],
                     "'As displayed' = only one image is exported per scan, with the current "
                     "depth settings, 'One image per depth'= exports one image per depth/scan "
                     "within the displayed depth range"])
    else:
        basedims = np.ravel(view_get(v, "basedims"))
        n_slices = int(basedims[int(view_get(v, "basesliceindex")) - 1])
        info.append(["sliceList", "[1:1:%d]" % n_slices,
                     "List of slices to export. Must be expressed in a string that can be "
                     "evaluated into a row vector"])
    info.append(["nRows", 1.0, "minmax=[1 inf]", "incdec=[-1 1]",
                 "Number of rows in the montage if multiple scans/slices/depths are exported"])
    info.append(["exportImage", 0, "type=pushbutton", "callback", _export_button,
                 "callbackArg", int(view_get(v, "viewNum")), "buttonString=Export Image",
                 "passParams=1", "Previews and saves the montage without closing the menu"])
    return info


def export_image_command(v):
    """File > Export > Export Images (GLM_v2Plugin's exportImage_Callback): the modeless
    'Export Slices Parameters' dialog, whose Export Image button exports with the values shown
    (:func:`export_images`) and leaves it open. Surfaces: MATLAB's 'not implemented'. Returns
    the dialog (None without a GUI)."""
    base_type = view_get(v, "basetype")
    if is_empty(base_type):
        mlr.warn("(GLM_v2Plugin) No base anatomy loaded: nothing to export")
        return None
    if int(base_type) >= 2:
        # if surface, would need to change the output of refreshMLRDisplay to get a 2D image
        mlr.warn("(GLM_v2Plugin) This function is not implemented for surfaces.")
        return None
    return mlr.ui.params_dialog("Export Slices Parameters", export_image_params_info(v),
                                modal=False)


def _export_button(view_num, params):
    """The dialog's Export Image button (exportCallback): runs in the dialog's event, so errors
    are reported here (an error dialog), as a menu command's are."""
    from ..core.ui import report_error
    v = mlr.views[view_num - 1] if 1 <= view_num <= len(mlr.views) else None
    if v is None:
        mlr.warn("(GLM_v2Plugin) The view of this dialog is closed")
        return None
    try:
        with mlr.ui.wait_cursor():
            path = export_images(v, params)
    except Exception as e:  # noqa: BLE001   (mrErrorDlg)
        report_error(e, title="Export images")
        return None
    if path:
        mlr.ui.disp(f"Exported {path}")
    return path


def _eval_list(text, what) -> list:
    """MATLAB's ``eval(params.scanList)``: a row vector written as MATLAB code ('[1:1:5]',
    '1 3 5' is not code, '[1 3 5]' is)."""
    from ..combine import mexpr
    if not isinstance(text, str):
        return [float(x) for x in np.ravel(text)]
    try:
        value = mexpr.evaluate(text)
    except Exception as e:  # noqa: BLE001   (MATLAB's eval error)
        raise ValueError(f"(GLM_v2Plugin) {what} '{text}' cannot be evaluated into a row vector: "
                         f"{e}") from None
    return [float(x) for x in np.ravel(np.asarray(value, dtype=float))]


def export_images(v, params):
    """exportCallback: the scan and slice lists the dialog's strings evaluate to (for a flat map
    the depths: 'as displayed', or every depth bin within the displayed depth range), then
    :func:`mr_slice_export`. Returns the montage file."""
    from ..mlab import mcolon
    get = (lambda k, d=None: params.get(k, d))
    if int(view_get(v, "basetype")):
        mode = str(get("depthMode", "as displayed"))
        if mode == "one image per depth":
            bins = float(np.ravel(get_pref("corticalDepthBins"))[0])
            depth_bin = 1 / (bins - 1)
            depth = sorted([float(view_get(v, "corticalmindepth")),
                            float(view_get(v, "corticalmaxdepth"))])
            slice_list = [float(x) for x in np.ravel(mcolon(depth[0], depth_bin, depth[1]))]
        else:
            slice_list = []
    else:
        slice_list = _eval_list(get("sliceList", "[]"), "sliceList")
    scan_list = _eval_list(get("scanList", "[]"), "scanList")
    imrange = [*np.ravel(get("horizontalRange", [0, 1])), *np.ravel(get("verticalRange", [0, 1]))]
    return mr_slice_export(v, imrange, slice_list, get("tifFileName"),
                           float(np.ravel(get("nRows", 1))[0]), scan_list)


_PER_IMAGE = re.compile(r"^im_\d+_.+\.tif$")


def _fmt_d2(x) -> str:
    """sprintf('%02d', x) for a MATLAB double."""
    x = float(x)
    return "%02d" % int(x) if x == int(x) else "%e" % x


def montage(images, n_rows, n_cols) -> np.ndarray:
    """MATLAB's ``montage(..., 'Size', [nRows nColumns])`` of equally sized rows x cols x 3 uint8
    images: placed row by row, the cells left over black. Returns the montage image (cdata)."""
    if not images:
        raise ValueError("(mrSliceExport) No image to put in the montage")
    h, w = images[0].shape[:2]
    depth = images[0].shape[2] if images[0].ndim == 3 else 1
    out = np.zeros((n_rows * h, n_cols * w, depth), dtype=np.uint8)
    for k, img in enumerate(images[:n_rows * n_cols]):
        if img.shape[:2] != (h, w):
            raise ValueError(f"(mrSliceExport) images of different sizes: {img.shape[:2]} and "
                             f"{(h, w)}")
        r, c = divmod(k, n_cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w, :] = img.reshape(h, w, depth)
    return out if depth > 1 else out[:, :, 0]


def _crop_indices(imrange, n_cols, n_rows):
    """``newx = ceil(imrange(1:2)*(n-1))+1``, ``newy`` likewise: 1-based inclusive ranges."""
    newx = [int(math.ceil(float(imrange[0]) * (n_cols - 1))) + 1,
            int(math.ceil(float(imrange[1]) * (n_cols - 1))) + 1]
    newy = [int(math.ceil(float(imrange[2]) * (n_rows - 1))) + 1,
            int(math.ceil(float(imrange[3]) * (n_rows - 1))) + 1]
    return newx, newy


def _render(v):
    """The image refreshMLRDisplay draws for the current slice (rows x cols x 3, 0-1): the
    current slice orientation as the single-axis display shows it."""
    from ..render.display import disp_base
    return np.asarray(disp_base(v, view_get(v, "currentBase")).img, dtype=float)


def mr_slice_export(v, imrange=None, slice_list=None, fname=None, n_rows=None, scan_list=None, *,
                    crop_from_image=True, set_depth=True, show=True):
    """``mrSliceExport(thisView, imrange, sliceList, fname, nRows, scanList)``: for each scan of
    ``scan_list`` (default: the current scan) and each slice of ``slice_list`` (a volume: base
    slices, default nSlices:-1:1; a flat map: cortical depths, or none for the depths as
    displayed), the displayed base and overlays (refreshMLRDisplay) cropped to ``imrange``
    ([left right top bottom], 0-1) and written as ``<dir>/im_<scan>_<slice>.tif``; then their
    montage, ``n_rows`` rows (default 2), written to ``fname`` (default 'montage00.tif') and shown
    in the figure 'Exported Montage'. The view's scan and slice (or depths) are put back.
    Returns the montage file, or None (a scan number beyond the group's: MATLAB's warning).

    Fixed on purpose (switches reproduce MATLAB): ``crop_from_image`` -- MATLAB crops with
    ``basedims(1)`` for the columns and ``basedims(2)`` for the rows, which matches the image
    only for some orientations and rotations (an axial slice of the example session's anatomy,
    224 x 320, unrotated: an index error); here the image's own columns and rows.
    ``set_depth`` -- for a flat map, one image per depth: MATLAB moves the depth sliders only
    (mlrGuiSet), not the view's depth, so every image shows the depth displayed; here the view's
    depth is set for each image. Also: the montage is in scan and slice order (MATLAB's comes
    from the directory listing, which puts slice 100 between 10 and 11); only the per-image
    files of earlier exports (im_<n>_*.tif) are deleted from the directory (MATLAB deletes every
    im*.tif there); the files are uncompressed TIFF (MATLAB's PackBits; the pixels are the
    same)."""
    from ..io.tiff import im2uint8, write_tiff
    imrange = [0.0, 1.0, 0.0, 1.0] if imrange is None or np.size(imrange) == 0 else \
        [min(max(float(x), 0.0), 1.0) for x in np.ravel(imrange)[:4]]
    if not fname:
        fname = "montage00.tif"
    base_num = view_get(v, "currentBase")
    if is_empty(base_num):
        mlr.warn("(mrSliceExport) No base anatomy loaded: nothing to export")
        return None
    base_type = int(view_get(v, "basetype"))
    mode = base_type
    if base_type == 0:
        if slice_list is None or np.size(slice_list) == 0:
            n = int(view_get(v, "nslices") or 0)
            slice_list = list(range(n, 0, -1))
    else:
        if base_type >= 2:
            mlr.warn("(GLM_v2Plugin) This function is not implemented for surfaces.")
            return None
        if slice_list is None or np.size(slice_list) == 0:
            # the image in the current depth settings
            mode = -1
            slice_list = [1.0]
    slice_list = [float(s) for s in np.ravel(slice_list)]
    if scan_list is None or np.size(scan_list) == 0:
        scan_list = [int(view_get(v, "curscan"))]
    else:
        scan_list = [int(s) for s in np.ravel(scan_list)]
        n_scans = int(view_get(v, "nscans") or 0)
        if any(s > n_scans for s in scan_list):
            mlr.warn(f"There are only {n_scans} scans")
            return None
        if any(s < 1 for s in scan_list):
            mlr.warn(f"(mrSliceExport) Scan numbers must be between 1 and {n_scans}")
            return None
    n_slices = len(slice_list)
    n_rows = 2 if n_rows is None or is_empty(n_rows) else max(1, int(float(n_rows)))
    n_cols = int(math.ceil(len(scan_list) * n_slices / n_rows))
    basedims = [int(d) for d in np.ravel(view_get(v, "basedims"))]
    pathname, name = os.path.split(os.fspath(fname))
    if not pathname:
        pathname = _pwd()
    # (a session open read-only: a folder inside it is refused before anything is made or deleted
    # there -- io/writeguard.py; elsewhere the export goes on)
    from ..io.writeguard import check_write
    check_write(os.path.join(pathname, name), what="Export images")
    if not os.path.isdir(pathname):
        os.makedirs(pathname)
        mlr.disp(f"(mrSliceExport) Created directory {pathname}")
    else:
        for old in os.listdir(pathname):
            if _PER_IMAGE.match(old) and os.path.isfile(os.path.join(pathname, old)):
                os.remove(os.path.join(pathname, old))
    view_num = int(view_get(v, "viewNum"))
    cur_scan = int(view_get(v, "curscan"))
    cur_slice = view_get(v, "curslice") if base_type == 0 else None
    cur_depth = None
    if base_type != 0:
        min_depth = float(view_get(v, "corticalmindepth"))
        max_depth = float(view_get(v, "corticalmaxdepth"))
        cur_depth = view_get(v, "corticalDepth")
    images = {}
    printed = False
    try:
        for i_scan in scan_list:
            view_set(v, "curscan", i_scan)
            for s in slice_list:
                if mode == 0:
                    view_set(v, "curslice", s)
                    mlr.disp(f"rendering scan {i_scan} slice {int(s) if s == int(s) else s} .")
                    image_name = f"im_{i_scan:02d}_{_fmt_d2(s)}.tif"
                elif mode in (1, 2):
                    if set_depth:
                        view_set(v, "corticalDepth", [s, s])
                    mlr.disp(f"rendering scan {i_scan} depth {s:f} .")
                    image_name = f"im_{i_scan:02d}_{s:f}.tif"
                else:
                    mlr.disp(f"rendering scan {i_scan} .")
                    image_name = f"im_{i_scan:02d}_{min_depth:f}_{max_depth:f}.tif"
                img = _render(v)
                rows, cols = img.shape[0], img.shape[1]
                if crop_from_image:
                    newx, newy = _crop_indices(imrange, cols, rows)
                else:
                    newx, newy = _crop_indices(imrange, basedims[0], basedims[1])
                    if newy[1] > rows or newx[1] > cols:
                        raise IndexError(
                            f"(mrSliceExport) Index exceeds the image ({rows} x {cols}): rows "
                            f"{newy[0]}:{newy[1]}, columns {newx[0]}:{newx[1]} (MATLAB's crop "
                            "from basedims)")
                if not printed:
                    mlr.disp(f"Image coordinates: X: {newx[0]} -> {newx[1]} - Y: {newy[0]} -> "
                             f"{newy[1]} ")
                    printed = True
                reduced = img[newy[0] - 1:newy[1], newx[0] - 1:newx[1], :]
                u8 = im2uint8(reduced)
                write_tiff(os.path.join(pathname, image_name), u8)
                images[image_name] = ((i_scan, s), u8)
    finally:
        # re-install the original scan and slice / depth
        view_set(v, "curscan", cur_scan)
        if base_type == 0:
            if not is_empty(cur_slice):
                view_set(v, "curslice", cur_slice)
        elif set_depth and cur_depth is not None:
            view_set(v, "corticalDepth", cur_depth)
        mlr.refresh_display(view_num)
    ordered = [u8 for _, (key, u8) in sorted(images.items(), key=lambda kv: kv[1][0])]
    cdata = montage(ordered, n_rows, n_cols)
    out_path = os.path.join(pathname, name)
    write_tiff(out_path, cdata)
    if show:
        from ..plot.figure import FigureSpec, Image, Panel
        mlr.ui.show_figure(FigureSpec("Exported Montage", 1, 1, [
            Panel(0, 0, image=Image(cdata), equal=True, axis_off=True)]))
    mlr.disp(f"wrote: {out_path}")
    return out_path
