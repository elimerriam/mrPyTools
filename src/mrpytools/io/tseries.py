"""``File/loadTSeries.m`` and ``File/loadROITSeries.m`` (single-ROI, single-scan form);
``saveNewTSeries.m`` with ``copyNiftiFile.m`` and ``linkFile.m`` (a new scan from an array or a
file), and saveTSeries' append."""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.roi_coords import get_roi_coordinates
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.nifti import read_nifti
from ..io.writeguard import check_write

__all__ = ["load_tseries", "read_tseries", "load_roi_tseries", "save_new_tseries",
           "save_new_tseries_file", "copy_nifti_file", "link_file", "move_file",
           "new_tseries_name", "append_tseries", "scans_using_files"]


def load_tseries(v, scan=None, slice_="all", frame=None, x=None, y=None, precision=None,
                 group=None):
    """``tseries = loadTSeries(view,[scan],[slice],[frame],[x],[y],[precision],[groupNum])``.

    ``slice_``/``frame``/``x``/``y``: None (all), a 1-based scalar or a 1-based ``[first, last]``
    pair. Returns the 4-D array ``[x y z t]`` read by ``read_nifti`` (junk frames are *not*
    removed -- callers do that). Raises ``FileNotFoundError`` / ``ValueError`` where MATLAB
    calls mrErrorDlg. The reading itself is :func:`read_tseries`."""
    if scan is None:
        scan = view_get(v, "curScan")
    if isinstance(slice_, str) and slice_ == "all":
        slice_ = None
    if precision is None:
        precision = get_pref("defaultPrecision")
    if group is None:
        group = view_get(v, "curGroup")

    path = view_get(v, "tseriesPathStr", scan, group)
    _check_file(path)
    nslices = None if is_empty(slice_) else view_get(v, "nslices", scan, group)
    nframes = None if is_empty(frame) else view_get(v, "nframes", scan, group)
    return read_tseries(path, slice_, frame, x, y, precision, nslices=nslices, nframes=nframes)


def _check_file(path):
    if is_empty(path) or not os.path.isfile(path):
        raise FileNotFoundError(f"File {path} not found")


def read_tseries(path, slice_=None, frame=None, x=None, y=None, precision="double", *,
                 nslices=None, nframes=None):
    """loadTSeries' checks and reading without the view: ``path``, ``nslices`` and ``nframes``
    are what loadTSeries looks up with viewGet (tseriesPathStr, nSlices, nFrames). The analyses'
    compute stages read their time series with this (they may run off the GUI thread and must
    not touch the view, core/jobs.py); :func:`load_tseries` reads through it too."""
    _check_file(path)
    if not is_empty(slice_):
        sl = np.ravel(np.asarray(slice_, dtype=float))
        if sl.min() < 1 or sl.max() > nslices:
            raise ValueError(f"Invalid slice number: {slice_}")
    if not is_empty(frame):
        fr = np.ravel(np.asarray(frame, dtype=float))
        if np.any(fr < 1) or np.any(fr > nframes):
            raise ValueError(f"Invalid frame number: {frame}")
    data, _ = read_nifti(path, [x, y, slice_, frame], precision)
    return data


def load_roi_tseries(v, roi_num, scan=None, group=None, keep_nan=False, load_type="block",
                     straight_xform=False):
    """``roi = loadROITSeries(view,roiNum,scan,group,...)`` for one ROI of the view and one scan.

    Returns a MatStruct: the ROI's fields plus ``scanNum``, ``groupNum``, ``scanCoords`` (3 x n),
    ``scan2roi``, ``n``, ``tSeries`` (n x totalFrames; voxels with NaNs are dropped unless
    ``keep_nan``), ``concatInfo``, ``framePeriod``, ``nFrames``. ``load_type='none'`` skips the
    time series. ``tSeries`` is double with the default 'block' load whatever the
    defaultPrecision preference (loadROITSeries copies the block's voxels into an array it made
    with ``nan(n, frames)``); 'vox' keeps loadTSeries' precision (MATLAB builds the field from
    the first voxel's series)."""
    if group is None:
        group = view_get(v, "currentGroup")
    if scan is None:
        scan = view_get(v, "currentScan")
    src = view_get(v, "roi", roi_num)
    roi = MatStruct()
    for f in src.fieldnames:
        roi[f] = src[f]
    roi.scanNum = float(scan)
    roi.groupNum = float(group)
    coords, s2r = get_roi_coordinates(v, roi_num, scan, group, straight_xform=straight_xform)
    roi.scanCoords = coords
    roi.scan2roi = s2r
    if coords is None or coords.size == 0:
        roi.scanCoords = None
        roi.n = 0.0
        roi.tSeries = None
    else:
        x, y, s = coords[0], coords[1], coords[2]
        roi.n = float(len(x))
        if load_type == "none":
            pass
        else:
            if load_type == "vox":
                ts = np.stack([np.ravel(load_tseries(v, scan, s[i], None, x[i], y[i], group=group))
                               for i in range(len(x))])
            else:   # 'block': the block containing the min/max voxels, then pick the voxels
                blk = load_tseries(v, scan, [s.min(), s.max()], None, [x.min(), x.max()],
                                   [y.min(), y.max()], group=group)
                blk = np.asarray(blk).reshape(int(x.max() - x.min() + 1), int(y.max() - y.min() + 1),
                                              int(s.max() - s.min() + 1), -1)
                # (loadROITSeries.m:183: rois{end}.tSeries = nan(n, frames), then each voxel
                # assigned into it -- double, also when loadTSeries read single)
                ts = np.asarray(blk[(x - x.min()).astype(int), (y - y.min()).astype(int),
                                    (s - s.min()).astype(int), :], dtype=np.float64)
                del blk
            roi.tSeries = ts
            nan_vox = np.isnan(ts).any(axis=1)
            if nan_vox.any():
                if keep_nan:
                    mlr.disp(f"(loadROITSeries) {roi.name} has {int(nan_vox.sum())}/{int(roi.n)} voxels "
                             "with NaNs in timeseries")
                else:
                    roi.tSeries = ts[~nan_vox]
                    roi.scanCoords = coords[:, ~nan_vox]
                    mlr.disp(f"(loadROITSeries) Deleted {int(nan_vox.sum())}/{int(roi.n)} voxels with "
                             f"NaNs in timeseries in ROI {roi.name}")
                    roi.n = float((~nan_vox).sum())
    roi.concatInfo = view_get(v, "concatInfo", scan, group)
    roi.framePeriod = view_get(v, "framePeriod", scan, group)
    roi.nFrames = view_get(v, "nFrames", scan, group)
    return roi


def new_tseries_name(directory, ext, date_format="%y%m%d", now=None) -> str:
    """``['tseries-', datestr(now, <date>), '-', datestr(now, 'HHMMSS'), ext]`` -- saveNewTSeries'
    'yymmdd' (Add Scan writes 'mmddyy': ``date_format='%m%d%y'``) -- moved on by a second while a
    file of that name, or of that stem with another NIfTI/.mat extension, exists in
    ``directory``. (MATLAB's two scans made within one second get the same name: the second
    overwrites the first's data, and both scans then point at it.)"""
    from datetime import datetime, timedelta
    now = datetime.now() if now is None else now
    while True:
        name = f"tseries-{now.strftime(date_format)}-{now:%H%M%S}{ext}"
        stem = os.path.join(directory, os.path.splitext(name)[0])
        if not any(os.path.exists(stem + e) for e in (ext, ".hdr", ".img", ".nii", ".mat")):
            return name
        now += timedelta(seconds=1)


def link_file(from_filename, to_filename, link_type=1):
    """linkFile.m: link ``to_filename`` to ``from_filename`` -- a symbolic link (``link_type``
    1), made relative to the link's directory when possible, as MATLAB's; a hard link (2). An
    existing ``to_filename`` is replaced (MATLAB's ``ln`` fails on it; copyNiftiFile has asked
    before overwriting it) -- unless it is ``from_filename`` itself, which is refused.

    The relative target is computed from the real paths of both folders (MATLAB's from the
    paths as written): the system resolves a link's target from the folder the link really is
    in, so through a directory link whose real target lies at another depth MATLAB's relative
    link does not resolve. (The source's own name is kept: a source that is itself a link is
    linked to, as by MATLAB.) A link that still does not resolve is made absolute."""
    check_write(to_filename)            # (inside a read-only session's folder: refused)
    src = os.path.abspath(os.fspath(from_filename))
    dst = os.fspath(to_filename)
    if os.path.lexists(dst):
        if not os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src):
            raise OSError(f"(linkFile) Cannot link {src} to itself")
        os.remove(dst)
    if int(link_type) == 2:
        os.link(src, dst)
        return
    real_src = os.path.join(os.path.realpath(os.path.dirname(src)), os.path.basename(src))
    try:
        target = os.path.relpath(real_src, os.path.realpath(os.path.dirname(os.path.abspath(dst))))
    except ValueError:                      # (another drive, on Windows)
        target = real_src
    os.symlink(target, dst)
    if not os.path.exists(dst) and target != real_src:
        os.remove(dst)
        os.symlink(real_src, dst)


def _copy_extensions(from_filename) -> list:
    """copyNiftiFile's files: ['hdr', 'img'] for a pair, else the file's own extension, plus
    'mat' when a .mat file of the same name is beside it."""
    stem, ext = os.path.splitext(os.fspath(from_filename))
    ext = ext.lstrip(".")
    extensions = ["hdr", "img"] if ext in ("img", "hdr") else [ext]
    if os.path.isfile(stem + ".mat"):
        extensions.append("mat")
    return extensions


def _remove_files(paths):
    for p in paths:
        try:
            if os.path.lexists(p):
                os.remove(p)
        except OSError:
            pass


#: the rename of :func:`move_file` (a test makes it fail as across file systems)
_rename = os.rename


def move_file(src, dst):
    """Move a file: a rename when ``src`` and ``dst`` are on one file system (instant, no space
    needed), else a copy -- removed again if it fails, e.g. on a full disk -- after which
    ``src`` is removed. An existing ``dst`` is replaced (the callers ask first)."""
    import errno
    import shutil
    check_write(dst)                    # (both ends: the source goes too)
    check_write(src)
    try:
        _rename(src, dst)
        return
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
    try:
        shutil.copy2(src, dst)
    except BaseException:
        _remove_files([dst])
        raise
    os.remove(src)


def copy_nifti_file(from_filename, to_filename, make_link=False, caller="copyNiftiFile",
                    created=None, move=False) -> bool:
    """copyNiftiFile.m: copy a NIfTI file -- a .hdr/.img pair or a .nii file, plus an associated
    .mat file of the same name if there is one -- to ``to_filename`` (each file keeps its own
    extension). Checks that every file exists first (copyNiftiFile's warning and False
    otherwise); asks before overwriting the destination (askuser; without a GUI: No, nothing
    copied, False). ``make_link``: symbolic links instead of copies (1), hard links (2)
    (:func:`link_file`). ``move`` (not in MATLAB): the files are moved (:func:`move_file`).
    ``caller`` names the function in the messages (MATLAB's dbstack).
    ``created``: a list the files this call made (that were not there before) are appended to;
    if a copy or link fails, those are removed again before the error is raised. Returns True
    when done."""
    import shutil
    from_filename, to_filename = os.fspath(from_filename), os.fspath(to_filename)
    check_write(to_filename)            # (inside a read-only session's folder: refused)
    if move:
        check_write(from_filename)
    stem_from = os.path.splitext(from_filename)[0]
    stem_to = os.path.splitext(to_filename)[0]
    extensions = _copy_extensions(from_filename)
    for e in extensions:
        if not os.path.isfile(f"{stem_from}.{e}"):
            mlr.warn(f"({caller}) Could not find nifti file {from_filename}")
            return False
    made = []
    try:
        for k, e in enumerate(extensions):
            src, dst = f"{stem_from}.{e}", f"{stem_to}.{e}"
            if k == 0 and os.path.isfile(dst):
                answer = mlr.ui.ask_question(f"({caller}) File {os.path.basename(to_filename)} "
                                             "already exists, overwrite", ["Yes", "No"], "No")
                if answer != "Yes":
                    return False
            new = not os.path.lexists(dst)
            if move:
                mlr.disp(f"({caller}) Moving file {src} to {dst}")
                move_file(src, dst)
            elif make_link:
                mlr.disp(f"({caller}) Linking file {src} to {dst}")
                link_file(src, dst, make_link)
            else:
                mlr.disp(f"({caller}) Copying file {src} to {dst}")
                shutil.copy2(src, dst)
            if new:
                made.append(dst)
    except BaseException:
        _remove_files(made)
        raise
    if created is not None:
        created.extend(made)
    return True


def _same_file(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.abspath(a) == os.path.abspath(b)


def scans_using_files(v, paths) -> list:
    """The scans of the view's current group whose time series files -- the NIfTI file or
    .hdr/.img pair, and the .mat file beside it -- include one of ``paths``: the same file
    (links and the case-insensitive names of macOS count), or the same path where the file is
    missing (a pruned scan's: copying one there would give that scan this file's data).
    1-based scan numbers."""
    paths = [os.path.abspath(os.fspath(p)) for p in paths]
    if not paths:
        return []
    existing = [p for p in paths if os.path.lexists(p)]
    directory = view_get(v, "tseriesdir")
    hits = []
    for s in range(1, int(view_get(v, "nScans") or 0) + 1):
        name = view_get(v, "tSeriesFile", s)
        if is_empty(name):
            continue
        path = os.path.abspath(os.path.join(directory, str(name)))
        stem = os.path.splitext(path)[0]
        files = [stem + "." + e for e in _copy_extensions(path)] + [stem + ".mat"]
        if any(f in paths or (existing and os.path.lexists(f)
                              and any(_same_file(f, p) for p in existing)) for f in files):
            hits.append(s)
    return hits


def save_new_tseries_file(v, tseries_path, scan_params=None, make_link=False, *,
                          protect_scan_files=True, move=False):
    """``[view, filename] = saveNewTSeries(view, tseriesFilename, scanParams, hdr, makeLink)``
    for a file: copy the NIfTI file into the current group's TSeries directory (copyNiftiFile)
    under ``scanParams.fileName`` -- if empty, ``tseries-<yymmdd>-<HHMMSS>`` with the source's
    extension (:func:`new_tseries_name`) -- and add it as a scan (viewSet newScan, which reads
    the header and saves mrSession.mat). ``scanParams.nFrames`` defaults to the file's frames;
    MATLAB's ``hdr`` is not used for a file (the copied file's header is). Returns the new file
    name, or None when the copy did not happen (copyNiftiFile's warning, or the answer No to
    overwriting); MATLAB returns the name then, though it added no scan. ``move`` (not in
    MATLAB): the file is moved there instead (a rename on one file system: what a command that
    wrote the finished file into a temporary folder does).

    Not in MATLAB (``protect_scan_files=False`` gives MATLAB's question only): a destination
    that is a scan's time series file in that group (Import Time Series of a file named like
    one) is not overwritten -- answering Yes to copyNiftiFile's 'File x already exists,
    overwrite' replaces that scan's data and leaves two scans using one file; a warning names
    the scan, and nothing is copied. And if the scan cannot be added (viewSet newScan fails),
    the files this call copied, linked or moved are removed again (MATLAB leaves them in
    TSeries); a scan that was added keeps them, also when its save of mrSession.mat was
    declined."""
    from .mlrimage import read_nifti_header
    check_write(None, what="New scan (saveNewTSeries)")   # (a read-only session: refused)
    sp = MatStruct(fileName=None, junkFrames=0.0, description="") if scan_params is None \
        else scan_params.copy(deep=False)
    directory = view_get(v, "tseriesdir")
    os.makedirs(directory, exist_ok=True)
    if is_empty(sp.get("fileName")):
        sp.fileName = new_tseries_name(directory, os.path.splitext(os.fspath(tseries_path))[1])
    path = os.path.join(directory, sp.fileName)
    if protect_scan_files:
        stem = os.path.splitext(path)[0]
        used = scans_using_files(v, [stem + "." + e for e in _copy_extensions(tseries_path)])
        if used:
            group = view_get(v, "groupName")
            which = ", ".join("%i (%s)" % (s, _description(v, s)) for s in used)
            mlr.warn(f"(saveNewTSeries) {sp.fileName} is the time series file of scan "
                     f"{which} of group {group}: not overwritten. Copying over it would replace "
                     "that scan's data, and two scans would use the one file. Rename the file "
                     "to import, or delete that scan first")
            return None
    created = []
    if not copy_nifti_file(tseries_path, path, make_link, caller="saveNewTSeries",
                           created=created, move=move):
        return None
    n_before = int(view_get(v, "nScans") or 0)
    try:
        if "nFrames" not in sp:
            # (MATLAB reads the source's header: the same bytes -- and after a move the source
            # is gone)
            sp.nFrames = float(np.ravel(read_nifti_header(path).dim)[4])
        view_set(v, "newScan", sp)
    except BaseException:
        if int(view_get(v, "nScans") or 0) <= n_before:      # (not added: no debris)
            _remove_files(created)
        raise
    return sp.fileName


def _description(v, scan) -> str:
    d = view_get(v, "description", scan)
    return "" if is_empty(d) else str(d)


def save_new_tseries(v, tseries, scan_params=None, hdr=None, make_link=False, *,
                     protect_scan_files=True, move=False):
    """``[view, filename] = saveNewTSeries(view, tseries, scanParams, hdr, makeLink)``: write a
    new 4-D time series (single precision NIfTI named ``tseries-yymmdd-HHMMSS<ext>``, ext from
    the niftiFileExtension preference, unless ``scanParams.fileName`` names it) into the view's
    current group and add it as a scan (``viewSet newScan``, which also saves mrSession.mat).
    ``tseries`` may also be the path of an existing NIfTI file, which is copied (or linked:
    ``make_link``; or moved: ``move``) there by :func:`save_new_tseries_file` -- the filename
    is then None when the copy did not happen (``protect_scan_files``: see there). Returns
    ``(view, filename)``.

    Not in MATLAB: if writing the file fails (a full disk), the file this call began is removed
    before the error is raised -- MATLAB leaves a partial NIfTI in TSeries --, and so it is if
    the scan cannot be added (viewSet newScan fails before adding it); a scan that was added
    keeps its file, also when its save of mrSession.mat was declined. A file of that name that
    was there before is not removed (MATLAB writes over it)."""
    from . import nifti
    check_write(None, what="New scan (saveNewTSeries)")   # (a read-only session: refused)
    if isinstance(tseries, (str, os.PathLike)):
        return v, save_new_tseries_file(v, tseries, scan_params, make_link,
                                        protect_scan_files=protect_scan_files, move=move)
    sp = scan_params.copy() if scan_params is not None else MatStruct(fileName=None, junkFrames=0.0, description="")
    directory = view_get(v, "tseriesdir")
    if is_empty(sp.get("fileName")):
        sp.fileName = new_tseries_name(directory, get_pref("niftiFileExtension") or ".img")
    name = sp.fileName
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    _, hdr_name, img_name = nifti.nifti_paths(path)
    fresh = [p for p in dict.fromkeys((hdr_name, img_name)) if not os.path.lexists(p)]
    arr = np.asarray(tseries, dtype=np.float32)
    try:
        nifti.write_nifti(path, arr, hdr, "float32")
    except BaseException:
        _remove_files(fresh)
        raise
    n_frames = float(arr.shape[3]) if arr.ndim > 3 else 1.0
    if "nFrames" not in sp:
        sp.nFrames = n_frames
    n_before = int(view_get(v, "nScans") or 0)
    try:
        view_set(v, "newScan", sp)
    except BaseException:
        if int(view_get(v, "nScans") or 0) <= n_before:      # (not added: no debris)
            _remove_files(fresh)
        raise
    return v, name


def append_tseries(v, tseries, scan_num, scan_params, hdr=None):
    """``saveTSeries(view, tseries, scanNum, scanParams, hdr, append=1)``: append the frames of ``tseries``
    (x, y, z, t) to the end of scan ``scan_num``'s file, update the header and the scan's params
    (``viewSet updateScan``)."""
    from . import nifti
    check_write(None, what="Time series appended to a scan (saveTSeries)")    # (read-only: refused)
    sp = scan_params.copy()
    path = os.path.join(view_get(v, "tseriesdir"), sp.fileName)
    arr = np.asarray(tseries)
    old_n = float(view_get(v, "nFrames", scan_num))
    new_n = old_n + (arr.shape[3] if arr.ndim > 3 else 1)
    h = (hdr if hdr is not None else view_get(v, "niftiHdr", scan_num)).copy()
    d = np.asarray(h.dim, dtype=float).copy().reshape(-1, 1)
    d[4, 0] = new_n
    h.dim = d
    sp.totalFrames = new_n
    sp.nFrames = new_n
    h = nifti.write_header(h, path)
    e = nifti._endian_code(h)
    dt = np.dtype(nifti._NUMPY_OF[h.matlab_datatype]).newbyteorder(e)
    out = arr.astype(np.float64)
    if dt.kind == "f":
        out[np.isnan(out)] = nifti._MATLAB_NAN
    with open(h.img_name, "ab") as f:
        f.write(np.asarray(out, order="F").astype(dt).tobytes(order="F"))
    sp.niftiHdr = h
    view_set(v, "updateScan", sp, scan_num)
    return v
