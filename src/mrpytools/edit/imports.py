"""File > Import: Group (``File/importGroupScans.m``), Time Series (``File/importTSeries.m``) and
Overlay (``File/importOverlay.m``).

Qt-free: the dialogs go through ``mlr.ui``. What each writes, as MATLAB does:

* Group: the chosen scans of a group of another session copied -- or linked (a symbolic or a hard
  link) -- into a group of this one through saveNewTSeries (``tseries-<yymmdd>-<HHMMSS>`` with the
  source's extension and its .mat file), each a new scan whose params are the source scan's with
  the description ``<session>:<description>`` and no original file or group; the scan's stimulus
  files copied into this session's Etc directory (a file of that name already there is used when
  it is the same file; MATLAB uses it whatever it holds) and linked to it; its other auxParams
  set; mrSession.mat saved.
* Time Series: each chosen NIfTI file copied into the current group's TSeries directory under its
  own name and added as a scan (description, frames and junk frames from the dialog);
  mrSession.mat saved; abnormal frame periods offered for correction (fixFramePeriods), and saved
  (MATLAB leaves the corrected values in memory only).
* Overlay: overlays installed into the current analysis, in memory only (as MATLAB: save the
  analysis to keep them) -- one per chosen frame of an image file, given to the chosen scans as it
  is or, with 'useSform', resampled into each scan through the file's sform (render/basespace.py
  getNewSpaceOverlay).

The two that add scans first check that mrSession.mat is the file mrPyTools read or last wrote
(core/mlr.py ``check_session_file``: MATLAB's mrLoadRet may have saved the same session
meanwhile), before anything is copied; their saves may raise ``SessionChangedError``, which stops
them.
"""

from __future__ import annotations

import contextlib
import os
import shutil

import numpy as np

from ..core import memo
from ..core.mlr import check_session_file, mlr, save_session
from ..core.mlrutil import datestr_now, fix_bad_chars, get_last_dir, setext, stripext
from ..core.prefs import get_pref
from ..core.selectinlist import scan_entry
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, as_list, is_empty

__all__ = ["import_group_scans", "import_tseries", "import_overlay", "switched_session",
           "MIN_FRAME_PERIOD", "MAX_FRAME_PERIOD", "IMPORT_OVERLAY_MAX_FRAMES", "image_frames",
           "overlay_fit", "scan_space_frame"]

#: importTSeries: frame periods (s) outside which the user is asked whether they are in ms
MIN_FRAME_PERIOD, MAX_FRAME_PERIOD = 0.01, 100.0
#: importOverlay: up to this many frames get a name field each in the dialog
IMPORT_OVERLAY_MAX_FRAMES = 20


def _pwd() -> str:
    """MATLAB's ``pwd`` in mrLoadRet's dialogs: the session directory, where mrLoadRet runs."""
    return mlr.home_dir if mlr.is_open and mlr.home_dir else os.getcwd()


def _defaults(info) -> dict:
    """mrParamsDefault(paramsInfo)."""
    from ..core.paramsinfo import defaults_of, parse_params_info
    return defaults_of(parse_params_info(info))


def _dialog(title, info, default_params=False):
    """mrParamsDialog(paramsInfo[, title]) -- or mrParamsDefault with ``default_params``."""
    if default_params:
        return _defaults(info)
    return mlr.ui.params_dialog(title, info, _defaults(info))


# ----------------------------------------------------------------------------------------------
# File > Import > Time Series: importTSeries
# ----------------------------------------------------------------------------------------------
def import_tseries(v, params=None, *, just_get_params=False, default_params=False, pathname=None,
                   save_fixed_frame_periods=True, protect_scan_files=True):
    """``[v, params] = importTSeries(v, params, 'justGetParams=1', 'defaultParams=1',
    'pathname=...')``: import NIfTI time series as new scans of the current group.

    Without ``params`` the files are chosen (uigetfile, several at once; ``pathname`` names one
    instead) and a dialog per file asks for the description, the number of frames and the junk
    frames. Each file is copied into the group's TSeries directory under its own name
    (saveNewTSeries: copyNiftiFile asks before overwriting a file of that name) and becomes a
    scan; a file name with a '.' before its extension is refused (as MATLAB). Scans whose frame
    period is below 0.01 s or above 100 s are then offered for correction (fixFramePeriods).
    Returns the params with ``just_get_params``, else the file names of the scans added (None if
    cancelled before any).

    Fixed on purpose: a corrected frame period is saved into mrSession.mat
    (``save_fixed_frame_periods=False`` reproduces MATLAB): importTSeries sets it with viewSet
    'scanParams', which does not save, while fixFramePeriods has rewritten the copied file's
    header -- so the session file kept the wrong TR (1500 s for a 1.5 s TR stored in ms), which
    analyses use once the session is reopened, and nothing asked about it on quitting. A save
    declined (core/mlr.py) raises SessionChangedError and leaves ``mlr.unsaved_change`` set, as
    for any other command. And a file named like one of the group's scans is not copied over
    that scan's file (``protect_scan_files=False``: MATLAB's 'already exists, overwrite' question
    only; io/tseries.py save_new_tseries_file)."""
    from ..core.mrinit import fix_frame_periods
    from ..io.mlrimage import read_nifti_header
    from ..io.tseries import save_new_tseries_file
    if params is None:
        if pathname is not None:
            directory, name = os.path.split(os.fspath(pathname))
            files = [(directory, name)]
        else:
            if default_params:
                mlr.warn("(importTSeries) Specify a filename when using option defaultParams")
                return None
            chosen = mlr.ui.get_file("Select nifti tSeries that you want to import",
                                     start_path=_pwd(), filterspec="*.nii;*.img",
                                     multi_select=True)
            if not chosen:
                return None
            chosen = [chosen] if isinstance(chosen, (str, os.PathLike)) else list(chosen)
            files = [os.path.split(os.fspath(p)) for p in chosen]
    else:
        names = params["filename"] if isinstance(params, dict) else params.filename
        directory = params["pathname"] if isinstance(params, dict) else params.pathname
        names = [names] if isinstance(names, str) else list(names)
        files = [(directory, n) for n in names]
    if len(files) > 1 and (just_get_params or default_params):
        mlr.warn("(importTSeries) Scripting mode not implemented for multiple files")
        return None
    checked = False
    added, scan_nums, scan_params, weird = [], [], [], []
    for i_file, (directory, name) in enumerate(files):
        if "." in stripext(name):
            stem, ext = os.path.splitext(name)
            mlr.warn(f"(importTSeries) Ignoring file {name} because it has a . in the filename "
                     "that does not mark the file extension. If you want to use this file, consider "
                     f"renaming to {setext(fix_bad_chars(stem, [['.', '_']]), ext)}")
            continue
        full = os.path.join(directory, name)
        hdr = read_nifti_header(full) if os.path.isfile(full) else None
        if hdr is None:
            mlr.warn(f"(importTSeries) Could not read timeseries file {full}")
            return added or None                     # (MATLAB returns: no frame-period check)
        n_dim = int(float(np.ravel(hdr.dim)[0]))
        if n_dim not in (3, 4):
            mlr.warn(f"(importTSeries) Could not import tSeries because it is a {n_dim} "
                     "dimensional file")
            return added or None
        n_frames = 1.0 if n_dim == 3 else float(np.ravel(hdr.dim)[4])
        if params is None or i_file > 0:
            info = [["pathname", directory, "The folder of the nifti file that you are importing",
                     "editable=0"],
                    ["filename", name, "The name of the nifti file that you are importing",
                     "editable=0"],
                    ["description", "", "A description for the nifti tSeries you are imporint"],
                    ["nFrames", n_frames, "incdec=[-1 1]", "minmax=[0 %i]" % n_frames,
                     "Number of total frames in your nfiti tSeries"],
                    ["junkFrames", 0.0, "incdec=[-1 1]", "minmax=[0 %i]" % n_frames,
                     "How many frames should be junked at the beginning"]]
            params = _dialog("Set parameters", info, default_params)
        if just_get_params:
            return params
        if params is None:
            return added or None                     # (cancelled: MATLAB returns)
        get = params.get
        sp = MatStruct()
        given = get("filename")
        sp.fileName = given if isinstance(given, str) else name
        sp.description = get("description")
        sp.nFrames = float(np.ravel(get("nFrames"))[0])
        sp.junkFrames = float(np.ravel(get("junkFrames"))[0])
        if not checked:
            # not in MATLAB: before the first file is copied (core/mlr.py)
            check_session_file("Import time series")
            checked = True
        n_before = int(view_get(v, "nScans") or 0)
        file_name = save_new_tseries_file(v, full, sp, protect_scan_files=protect_scan_files)
        new_scan = int(view_get(v, "nScans") or 0)
        # (MATLAB compares with the number of scans before the *first* file, so a file that
        # was not copied counts the previous file's scan again)
        if file_name is not None and new_scan > n_before:
            added.append(file_name)
            scan_nums.append(new_scan)
            p = view_get(v, "scanParams", new_scan)
            scan_params.append(p)
            fp = float(np.ravel(p.framePeriod)[0])
            weird.append(fp if (float(np.ravel(p.nFrames)[0]) > 1
                                and (fp > MAX_FRAME_PERIOD or fp < MIN_FRAME_PERIOD)) else 0.0)
    if just_get_params:
        return params                                # (every file was skipped)
    if any(weird):
        before = [float(np.ravel(p.framePeriod)[0]) for p in scan_params]
        scan_params = fix_frame_periods(scan_params, weird, MIN_FRAME_PERIOD, MAX_FRAME_PERIOD,
                                        view_get(v, "tseriesDir"))
        for p, s, w in zip(scan_params, scan_nums, weird):
            if w:
                view_set(v, "scanParams", p, s)
        # (MATLAB stops here: viewSet scanParams does not save, so mrSession.mat keeps the
        # frame periods the copied files' headers no longer have)
        changed = [float(np.ravel(p.framePeriod)[0]) != b for p, b in zip(scan_params, before)]
        if save_fixed_frame_periods and any(changed):
            save_session()
    return added or None


# ----------------------------------------------------------------------------------------------
# File > Import > Overlay: importOverlay
# ----------------------------------------------------------------------------------------------
def _frame_list(n):
    """buttondlg('Choose the frames to import', [frame numbers; 'All']): the chosen frames, or
    None if cancelled (or nothing chosen)."""
    items = [str(i) for i in range(1, n + 1)] + ["All"]
    chosen = mlr.ui.select_from_list("Choose the frames to import", items, [])
    chosen = [int(c) for c in (chosen or [])]
    if not chosen:
        return None
    if n + 1 in chosen:
        return list(range(1, n + 1))
    return sorted(c for c in chosen if 1 <= c <= n)


def _put_on_top(top, lst) -> list:
    """putOnTopOfList(topVal, inList)."""
    if is_empty(top):
        return list(lst)
    return [top] + [x for x in lst if x != top]


def import_overlay(v, params=None, *, just_get_params=False, default_params=False, pathname=None):
    """``[thisView, params] = importOverlay(thisView, params, 'justGetParams=1',
    'defaultParams=1', 'pathname=...')``: overlays from an image file (NIfTI, .nii.gz, or a .mat
    file holding one array) installed into the current analysis.

    The scans (selectInList; all with ``default_params``; the only one if there is one), the file
    (uigetfile, or ``pathname``), the frames of a 4-D image (buttondlg; all with
    ``default_params``) and, in a dialog, whether to use the file's sform -- forced on when the
    image's dimensions differ from a scan's, off when its sform is empty -- the interpolation
    (mrGetPref('interpMethod') first) and a name per frame (one name for more than 20 frames).
    Each frame becomes an overlay '<name> (<file name>)': hot colormap (the brightest 256 of
    hot(312)), range and clip the min and max of the whole image, the frame's data in each chosen
    scan -- as it is, or resampled into the scan through the sform. Nothing is saved (MATLAB
    neither: save the analysis to keep them). Returns the params with ``just_get_params``, else
    the names of the overlays installed (None if cancelled)."""
    from ..core.validate import isanalysis
    from ..io.mlrimage import image_load
    from ..mlab import hot
    from ..core.selectinlist import select_scans
    analysis = view_get(v, "analysis")
    if not isinstance(analysis, MatStruct) or not isanalysis(analysis)[0]:
        mlr.warn("(importOverlay) Overlays must be imported into an analysis. Use Edit -> "
                 "Analysis -> New Analysis.")
        return None
    n_scans = int(view_get(v, "nScans") or 0)
    params = MatStruct() if params is None else (
        MatStruct(dict(params)) if isinstance(params, dict) else params.copy(deep=False))
    if "scanlist" not in params or "pathname" not in params:
        if n_scans == 0:
            mlr.warn("(importOverlay) Group must have at least one scan.")
            return None
        if n_scans == 1:
            params.scanlist = np.array([[1.0]])
        elif default_params:
            params.scanlist = np.arange(1, n_scans + 1, dtype=float).reshape(1, -1)
        else:
            scans = select_scans(v)
            # (MATLAB goes on with no scans when the list is cancelled)
            if not scans:
                return None
            params.scanlist = np.array([scans], dtype=float)
        if pathname is None:
            if default_params:
                mlr.warn("(importOverlay) Specify a filename when using option defaultParams")
                return None
            chosen = mlr.ui.get_file("Select image file that you want to import",
                                     start_path=_pwd(),
                                     filterspec="*.img;*.nii;*.nii.gz;*.mat")
            if not chosen:
                return None
            params.pathname = os.fspath(chosen)
        else:
            params.pathname = os.fspath(pathname)
    data, hdr = image_load(params.pathname)
    if hdr is None:
        return None
    dim, n_vol = _image_dims(hdr)
    if n_vol < 1:
        mlr.warn(f"(importOverlay) Could not import image because it has {n_vol} frames")
        return None
    if is_empty(params.get("frameList")):
        if default_params or n_vol == 1:
            params.frameList = np.arange(1, n_vol + 1, dtype=float).reshape(1, -1)
        else:
            frames = _frame_list(n_vol)
            # (MATLAB goes on with no frames when OK is pressed with none ticked, and fails)
            if frames is None:
                return None
            params.frameList = np.array([frames], dtype=float)
    frame_list = [int(f) for f in np.ravel(params.frameList)]
    n_frames = len(frame_list)
    if is_empty(params.get("useSform")):
        params.useSform = False
    scan_list = [int(s) for s in np.ravel(params.scanlist)]
    sform = hdr.get("sform")
    mismatch, empty_sform, this_dims = overlay_fit(v, dim, sform, scan_list)
    sform_editable = True
    if mismatch and empty_sform:
        mlr.warn("(importOverlay) Could not import overlay because dimensions differ (%s vs %s) "
                 "and overlay sform is empty" % (_num2str_row(dim[:3]), _num2str_row(this_dims)))
        return None
    if mismatch:
        params.useSform = True
        sform_editable = False
    elif empty_sform:
        params.useSform = False
        sform_editable = False
    max_frames = IMPORT_OVERLAY_MAX_FRAMES
    if is_empty(params.get("nameFrame")) and is_empty(params.get("nameFrame1")):
        filename = os.path.basename(params.pathname)
        enable = "enable=1" if sform_editable else "enable=0"
        info = [["filename", filename, "editable=0",
                 "The name of the nifti file that you are importing"],
                ["useSform", 1 if params.useSform else 0, "type=checkbox", enable,
                 "Whether to use the sForm rotation matrix. If yes, the overlay will be "
                 "interpolated using its (sform) transformation relative to the destination "
                 "scan(s). If not, the overlay's original sform will be ignored and set to that "
                 "of the destination scan(s)" + ("" if sform_editable else
                                                 " (cannot be changed for this file)")],
                ["interpMethod", _put_on_top(_interp_pref(), ["nearest", "linear", "spline"]),
                 "type=popupmenu", "contingent=useSform", "Interpolation method if sform is used"]]
        if n_frames <= max_frames:
            for f in frame_list:
                info.append([f"nameFrame{f}", f"Frame {f}",
                             f"A description for the overlay corresponding to frame{f}"])
        else:
            info.append(["nameFrame", "", "A description for the overlay you are importing. the "
                         "frame number will be added at the end for each overlay"])
        temp = _dialog("Set parameters", info, default_params)
        if temp is None:
            return None
        temp = dict(temp)
        if not sform_editable:
            # (mrParamsDialog returns [] for a field that is not enabled)
            temp["useSform"] = params.useSform
        for k, val in temp.items():                    # copyFields(tempParams, params)
            if k != "paramInfo":
                params[k] = val
    if just_get_params:
        return params
    if n_frames > max_frames:
        for f in frame_list:
            params[f"nameFrame{f}"] = f"{params.nameFrame}(Frame {f})"
    use_sform = bool(np.ravel(np.asarray(params.useSform, dtype=float))[0]) \
        if not isinstance(params.useSform, str) else bool(params.useSform)
    a = np.asarray(data)
    finite = a[~np.isnan(a)] if a.dtype.kind in "fc" else a.ravel()
    lo = float(np.min(finite)) if finite.size else float("nan")
    hi = float(np.max(finite)) if finite.size else float("nan")
    a4 = a.reshape(a.shape + (1,) * (4 - a.ndim)) if a.ndim < 4 else a
    cmap = hot(312)[-256:, :]
    group_name = view_get(v, "groupName")
    overlays = []
    for f in frame_list:
        ov = MatStruct()
        ov.name = ""
        ov.groupName = group_name
        ov["function"] = "importOverlay"
        ov.reconcileFunction = "defaultReconcileParams"
        ov.data = None
        ov.date = datestr_now()
        ov.params = params.copy(deep=False)
        ov.colormap = cmap
        ov.alpha = 1.0
        ov.interrogator = ""
        ov.mergeFunction = "defaultMergeParams"
        ov.colormapType = "normal"
        ov.range = np.array([[lo, hi]])
        ov.clip = np.array([[lo, hi]])
        ov.name = f"{params[f'nameFrame{f}']} ({params.filename})"
        cells = [None] * n_scans
        frame = np.array(a4[:, :, :, f - 1])
        if use_sform:
            with mlr.ui.wait_cursor():
                for s in scan_list:
                    cells[s - 1] = _scan_space_frame(v, frame, sform, s, params.get("interpMethod"))
        else:
            for s in scan_list:
                cells[s - 1] = frame
        cell = np.empty((n_scans, 1), dtype=object)            # cell(nScans,1)
        for i, c in enumerate(cells):
            cell[i, 0] = c
        ov.data = cell
        overlays.append(ov)
    view_set(v, "newoverlay", overlays)
    mlr.refresh_display(view_get(v, "viewNum"))
    return [o.name for o in overlays]


def _interp_pref():
    p = get_pref("interpMethod")
    if isinstance(p, (list, tuple)):
        p = p[0] if p else None
    return p


# -- importOverlay's reading and checking of a file, shared with mrDispOverlay's terminal
# -- command (analysis/dispoverlay.py load_overlay_maps, ``mrpytools disp-overlay``)
def _image_dims(hdr):
    """importOverlay.m:74-77: the header's dim with a 4th dimension of 1 for a 3-D image
    (hdr.nDim 3), and the number of frames (dim(4))."""
    dim = [float(d) for d in np.ravel(hdr.dim)]
    if int(float(np.ravel(hdr.nDim)[0])) == 3:
        dim = (dim + [1.0])[:4] if len(dim) < 4 else dim[:3] + [1.0] + dim[4:]
    n_vol = int(dim[3]) if len(dim) > 3 else 1
    return dim, n_vol


def image_frames(path):
    """An image file read as File > Import > Overlay reads it (mlrImageLoad: NIfTI .nii /
    .nii.gz, .hdr/.img, or a .mat file holding one array): ``(data, header, n_frames)``, the
    data as x * y * slices * frames (a 3-D image one frame); ``(None, None, 0)`` when the file
    cannot be read, ``(None, header, n)`` when its header gives fewer than one frame
    (importOverlay's 'Could not import image because it has n frames')."""
    from ..io.mlrimage import image_load
    data, hdr = image_load(path)
    if hdr is None:
        return None, None, 0
    _, n_vol = _image_dims(hdr)
    if n_vol < 1:
        return None, hdr, n_vol
    a = np.asarray(data)
    a4 = a.reshape(a.shape + (1,) * (4 - a.ndim)) if a.ndim < 4 else a
    return a4, hdr, n_vol


def overlay_fit(v, dim, sform, scan_list, group=None):
    """importOverlay.m:105-115: the image's dimensions ``dim`` (x, y, slices first) against each
    scan of ``scan_list`` (of ``group``; default the view's current group): ``(mismatch,
    empty_sform, this_dims)`` -- whether a scan's size differs (then importOverlay resamples
    through the sform, which it forces on), whether the image's sform is empty (for a scan of
    the same size, or of another: then it cannot be resampled -- importOverlay refuses), and the
    last differing scan's size (its message)."""
    mismatch, empty_sform, this_dims = False, False, None
    for s in scan_list:
        sizes = view_get(v, "datasize", s) if group is None else view_get(v, "datasize", s, group)
        scan_dims = [float(d) for d in np.ravel(sizes)]
        if list(dim[:3]) != scan_dims[:3]:
            mismatch, this_dims = True, scan_dims
            # (MATLAB tests the sform only for scans of the same size, so with every scan of
            # another size and no sform it goes on to resample with [] and fails)
            if is_empty(sform):
                empty_sform = True
        elif is_empty(sform):
            empty_sform = True
    return mismatch, empty_sform, this_dims


def _num2str_row(values) -> str:
    """num2str of a row of integers: separated by two spaces (MATLAB's num2str)."""
    from ..mlab import mround
    vals = [int(mround(float(x))) for x in values]
    width = max(len(str(x)) for x in vals) if vals else 0
    return "  ".join(str(x).rjust(width) for x in vals)


def scan_space_frame(v, frame, sform, scan, interp_method, group=None):
    """importOverlay's useSform branch for one scan (of ``group``; default the view's current
    group): the frame through ``(hdr.sform*shiftOriginXform) \\ (scanSform*shiftOriginXform)``
    -- as it is when that is the identity to 1e-6, else resampled at every voxel of the scan
    (getNewSpaceOverlay)."""
    from ..core.xforms import S
    from ..render.basespace import get_new_space_overlay
    if group is None:
        sizes, scan_sform = view_get(v, "datasize", scan), view_get(v, "scansform", scan)
    else:
        sizes = view_get(v, "datasize", scan, group)
        scan_sform = view_get(v, "scansform", scan, group)
    scan_dims = [int(d) for d in np.ravel(sizes)[:3]]
    scan_sform = np.asarray(scan_sform, dtype=float)
    scan2overlay = np.linalg.solve(np.asarray(sform, dtype=float) @ S, scan_sform @ S)
    if np.all(np.abs(scan2overlay - np.eye(4)) < 1e-6):      # already in scan space
        return frame
    x, y, z = np.meshgrid(np.arange(1, scan_dims[0] + 1, dtype=float),
                          np.arange(1, scan_dims[1] + 1, dtype=float),
                          np.arange(1, scan_dims[2] + 1, dtype=float), indexing="ij")
    return get_new_space_overlay(frame, scan2overlay, x, y, z, interp_method)


#: (the name importOverlay's code calls)
_scan_space_frame = scan_space_frame


# ----------------------------------------------------------------------------------------------
# File > Import > Group: importGroupScans
# ----------------------------------------------------------------------------------------------
_KEEP = ("_hook_overrides", "_ui", "_compat_progress")


@contextlib.contextmanager
def switched_session(path):
    """importGroupScans' switchSession: inside the block ``mlr`` holds the session in ``path``
    (its own views: ``new_view()`` makes one), afterwards the session it held before, untouched
    -- its views, stamp and all. Nothing in the block may ask the user or let the GUI run
    (views of the open session are not valid in it), so only reading goes in it. The memo
    caches are emptied on the way in and out (they key on arrays of either session).

    The open session's panels (core/panels.py) are not closed: they leave ``mlr.panels`` for the
    block -- open_session's close_session would otherwise take them out with a 'removed' event,
    the window would drop their column and View menu items, and the Panels put back afterwards
    would be dead ones (marked removed, without listeners) -- and come back as they were. Panels
    added in the block, to the other session's views, go with a 'removed' event when it ends, as
    when a session closes."""
    from ..core.mlr import open_session
    saved = {k: val for k, val in vars(mlr).items() if k not in _KEEP}
    mlr.panels = None                       # (saved above: back, untouched, in the finally)
    try:
        open_session(path)
        yield mlr
    finally:
        try:
            if mlr.panels:
                from ..core.panels import remove_panels
                remove_panels()
        finally:
            for k in [k for k in vars(mlr) if k not in _KEEP]:
                if k not in saved:
                    delattr(mlr, k)
            for k, val in saved.items():
                setattr(mlr, k, val)
            memo.clear_all()


def _aux_names(aux) -> list:
    """``setdiff(fieldnames(auxParams), 'stimFileName')`` (sorted, as setdiff returns them)
    followed by 'volTrigRatio', 'tSense', 'fidFilename'."""
    names = sorted(set(aux.fieldnames) - {"stimFileName"}) if isinstance(aux, MatStruct) else []
    return names + ["volTrigRatio", "tSense", "fidFilename"]


def import_group_scans(v=None, *, path=None, params=None, scan_list=None,
                       aux_params_from_selected_scans=True, rename_different_stimfiles=True):
    """``importGroupScans``: copy scans of a group of another session into a group of this one.

    The session (uigetdir from this session's directory, or ``path``), then a dialog -- the group
    to import from ('<session>:<group> (<n> scans)'), the group to import into, link rather than
    copy (default on), hard links -- (``params`` gives its values), then the scans (selectInList;
    ``scan_list`` gives them). Each scan's file (and .mat file) is copied or linked into the
    group's TSeries directory as a new ``tseries-<yymmdd>-<HHMMSS>`` file and added as a scan with
    the source scan's params (description '<session>:<description>', no original file or group);
    the source's stimulus files are copied into this session's Etc directory and linked to the
    scan; its other auxParams are set (stimFileName apart, plus volTrigRatio, tSense and
    fidFilename, as MATLAB lists them; the empty ones are left out); mrSession.mat is saved. Both
    groups' TSeries directories must exist (as MATLAB). Returns the new scans' file names, or
    None.

    Fixed on purpose (switches reproduce MATLAB):

    * ``aux_params_from_selected_scans=False``: MATLAB reads those auxParams with viewGet
      'auxParam' without a scan number, i.e. from the *current* scan of the source group for
      every scan imported (so a spike detection, say, ends up on scans it was not computed for).
    * ``rename_different_stimfiles=False``: MATLAB keeps a stimfile of the same name already in
      this session's Etc directory and links the scan to it, whatever it holds -- mgl names
      stimfiles by date ('261204_stim01.mat'), so two sessions recorded the same day collide
      and the imported scan gets another run's timing (event-related and GLM designs built from
      it, silently). Here the two files are compared byte for byte: the same file is reused, a
      different one is copied as '<name>_<session>.mat' ('_2', '_3', ... if that is taken by
      yet another file) and the scan linked to that, with a warning.

    Also: a scan whose file was not copied (a missing source file) gets no stimulus file or
    auxParams (MATLAB gives them to the group's last scan); no one-second pause between scans
    (the file names are made unique instead). Run with no view open (a script), the session
    stays open afterwards: MATLAB's deleteView of its own last view clears MLR -- here that would
    throw away the scans just added when their save was declined, ``mlr.unsaved_change`` with
    them, and leave the copied files unused."""
    from ..core.view import new_view
    from ..io.tseries import save_new_tseries_file
    home = view_get(v, "homeDir") if v is not None else mlr.home_dir
    if path is None:
        path = mlr.ui.get_directory("Select session you want to import from", start_path=home)
        if not path:
            return None
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    session_file = os.path.join(path, "mrSession.mat")
    if not os.path.isfile(session_file):
        mlr.disp(f"(importGroupScans) Could not find mrSession in {os.path.dirname(path)}")
        mlr.disp("                   Make sure you clicked on the directory")
        mlr.disp("                   with the mrSession.mat file (not the group")
        mlr.disp("                   directory you wanted to import)")
        return None
    from ..io import matfile
    try:
        names = {n for n, _, _ in matfile.whosmat(session_file)}
    except Exception:  # noqa: BLE001   (not a MAT file mrPyTools reads)
        names = set()
    if "session" not in names or "groups" not in names:
        mlr.warn(f"(importGroupScans) Unknown format for mrSession in {os.path.dirname(path)}")
        return None
    to_home = mlr.home_dir
    to_group_names = list(view_get(v, "groupNames") if v is not None else
                          [g.name for g in as_list(mlr.groups)])
    from_name = get_last_dir(path)

    # -- what the dialogs show, read from the other session (nothing asked meanwhile)
    with switched_session(path):
        from_view = new_view()
        n_groups = int(view_get(from_view, "numGroups") or 0)
        group_names = [str(view_get(from_view, "groupName", g)) for g in range(1, n_groups + 1)]
        from_groups = ["%s:%s (%i scans)" % (from_name, group_names[g - 1],
                                             int(view_get(from_view, "numScans", g) or 0))
                       for g in range(1, n_groups + 1)]
        scan_names, current_scan = {}, {}
        for g in range(1, n_groups + 1):
            # selectInList's entries, sprintf('%i:%s (%s)', ...) as MATLAB writes them (a
            # description [] gives '1:run01.nii (': core/selectinlist.py scan_entry)
            scan_names[g] = [scan_entry(s, view_get(from_view, "description", s, g),
                                        view_get(from_view, "tSeriesFile", s, g))
                             for s in range(1, int(view_get(from_view, "numScans", g) or 0) + 1)]
            view_set(from_view, "curGroup", g)        # (selectInList ticks the current scan)
            current_scan[g] = int(view_get(from_view, "curScan") or 1)
    if not from_groups:
        mlr.warn(f"(importGroupScans) The session in {path} has no groups")
        return None
    info = [["fromGroup", from_groups, "type=popupmenu", "The group to import from"],
            ["toGroup", to_group_names, "type=popupmenu", "The group to import into"],
            ["linkFiles", 1, "type=checkbox", "Link rather than copy the files. This will make a "
             "soft link rather than copying the files which saves disk space."],
            ["hardLink", 0, "type=checkbox", "contingent=linkFiles",
             "Use hard links when linking files instead of soft links."]]
    if params is None:
        params = mlr.ui.params_dialog("Set parameters", info, _defaults(info))
        if params is None:
            return None
    else:
        params = dict(_defaults(info), **dict(params))
    link_type = 0
    if _truthy(params.get("linkFiles")):
        link_type = 2 if _truthy(params.get("hardLink")) else 1
    from_group_num = from_groups.index(params["fromGroup"]) + 1 \
        if params["fromGroup"] in from_groups else None
    if from_group_num is None:
        mlr.warn(f"(importGroupScans) No group {params['fromGroup']} in {path}")
        return None
    from_group = group_names[from_group_num - 1]
    to_group = params["toGroup"]
    from_dir = os.path.join(path, from_group, "TSeries")
    if not os.path.isdir(from_dir):
        mlr.warn(f"(importGroupScans) Could not find directory {from_dir}")
        return None
    to_dir = os.path.join(to_home, str(to_group), "TSeries")
    if not os.path.isdir(to_dir):
        mlr.warn(f"(importGroupScans) Could not find directory {to_dir}")
        return None
    if scan_list is None:
        names_g = scan_names[from_group_num]
        if not names_g:
            mlr.warn("(selectInList) No Scans found!")
            return None
        items = names_g + (["All"] if len(names_g) > 1 else [])
        chosen = mlr.ui.select_from_list("Choose scans to import", items,
                                         [current_scan[from_group_num]])
        chosen = [int(c) for c in (chosen or [])]
        if len(names_g) > 1 and len(names_g) + 1 in chosen:
            chosen = list(range(1, len(names_g) + 1))
        scan_list = sorted(c for c in chosen if 1 <= c <= len(names_g))
    scan_list = [int(s) for s in np.ravel(scan_list)] if not is_empty(scan_list) else []
    if not scan_list:
        return None

    # -- the scans' params, auxParams and stimulus files, read from the other session
    with switched_session(path):
        from_view = new_view()
        view_set(from_view, "curGroup", from_group_num)
        cur = int(view_get(from_view, "curScan") or 1)
        sources = []
        for s in scan_list:
            sp = view_get(from_view, "scanParams", s)
            aux = view_get(from_view, "auxParams", s) if \
                int(view_get(from_view, "nScans") or 0) and _has_aux(from_group_num, s) else None
            names = _aux_names(aux)
            at = s if aux_params_from_selected_scans else cur
            values = [view_get(from_view, "auxParam", n, at, from_group_num) for n in names]
            stim = view_get(from_view, "stimFileName", s)
            sources.append((sp, names, values, [get_last_dir(str(f)) for f in stim]))

    # -- now write into this session
    # not in MATLAB: before anything is copied (core/mlr.py)
    check_session_file("Import group scans")
    to_view = new_view()
    added = []
    try:
        view_set(to_view, "currentGroup", view_get(to_view, "groupNum", to_group))
        # (viewGet etcDir is [] while the directory does not exist, and MATLAB then copies the
        # stimfiles into the current directory, where viewGet stimFileName does not look)
        etc_dir = view_get(to_view, "etcDir") or os.path.join(to_home, "Etc")
        with mlr.ui.progress("Copying group scans") as bar:
            for k, (sp, names, values, stim) in enumerate(sources):
                from_file = os.path.join(from_dir, sp.fileName)
                to_sp = sp.copy(deep=False)
                to_sp.description = f"{from_name}:{_text(sp.get('description'))}"
                # and remove any reference to originalFileName/GroupName
                to_sp.originalFileName = None
                to_sp.originalGroupName = None
                # clear filename, so that it gets a new unique filename
                to_sp.fileName = None
                n_before = int(view_get(to_view, "nScans") or 0)
                file_name = save_new_tseries_file(to_view, from_file, to_sp, make_link=link_type)
                to_scan = int(view_get(to_view, "nScans") or 0)
                if file_name is None or to_scan <= n_before:
                    bar.update((k + 1) / len(sources))
                    continue
                to_stim = []
                for stim_name in stim:
                    to_stim.append(_import_stimfile(path, etc_dir, stim_name, from_name, to_scan,
                                                    rename_different_stimfiles))
                view_set(to_view, "stimFileName", to_stim or None, to_scan)
                for n, val in zip(names, values):
                    if not is_empty(val):
                        view_set(to_view, "auxParam", n, val, to_scan)
                added.append(file_name)
                bar.update((k + 1) / len(sources))
        save_session()
    finally:
        # (after the save: MATLAB's deleteView of the last view would close the session)
        _delete_view_keeping_session(to_view)
    return added or None


def _delete_view_keeping_session(view):
    """deleteView, except that the session stays open when ``view`` is its last view: deleteView
    then clears MLR (core/view.py delete_view closes the session) -- with what is only in memory,
    such as scans whose save was declined and ``mlr.unsaved_change``."""
    from ..core.view import delete_view
    if any(w is not view for w in mlr.live_views()):
        delete_view(view)
        return
    n = view.view_num
    if 1 <= n <= len(mlr.views) and mlr.views[n - 1] is view:
        mlr.views[n - 1] = None
        if n <= len(mlr.caches):
            mlr.caches[n - 1] = None
    memo.clear_all()


def _same_bytes(a, b) -> bool:
    import filecmp
    try:
        return filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def _import_stimfile(path, etc_dir, stim_name, from_name, to_scan, rename_different):
    """importGroupScans' copy of one stimulus file into this session's Etc directory; returns the
    name to link the scan to. MATLAB: an existing file of that name is kept and linked, the
    source copied otherwise. ``rename_different``: an existing file that is not byte for byte the
    source is kept, and the source copied as '<stem>_<from_name><ext>' (or with '_2', '_3', ...
    when that name holds yet another file), which the scan is linked to."""
    src = os.path.join(path, "Etc", stim_name)
    dst = os.path.join(etc_dir, stim_name)
    if not os.path.isfile(dst):
        if not os.path.isfile(src):
            mlr.warn(f"(importGroupScans) !!! Missing stimfile: {src} !!!")
        else:
            os.makedirs(etc_dir, exist_ok=True)
            shutil.copyfile(src, dst)
        return stim_name
    if not rename_different or not os.path.isfile(src) or _same_bytes(src, dst):
        mlr.disp(f"(importGroupScans) Stimfile {dst} already exists")
        if rename_different and not os.path.isfile(src):
            mlr.warn(f"(importGroupScans) !!! Missing stimfile: {src} !!! Scan {to_scan} is linked "
                     f"to this session's {stim_name}, which may be another run's")
        return stim_name
    stem, ext = os.path.splitext(stim_name)
    k, copied = 1, False
    while True:
        name = f"{stem}_{from_name}{ext}" if k == 1 else f"{stem}_{from_name}_{k}{ext}"
        new = os.path.join(etc_dir, name)
        if not os.path.exists(new):
            shutil.copyfile(src, new)
            copied = True
            break
        if _same_bytes(src, new):                   # (imported before)
            break
        k += 1
    mlr.warn(f"(importGroupScans) This session's stimfile {stim_name} is not the file of that "
             f"name in {os.path.join(path, 'Etc')} (another run's? mgl names stimfiles by date, "
             f"so sessions recorded the same day share names): {from_name}'s is "
             f"{'copied' if copied else 'already here'} as {name}, and scan {to_scan} is "
             "linked to that")
    return name


def _text(x) -> str:
    """sprintf('%s', x) of a description or file name ([] -> '')."""
    return "" if is_empty(x) else str(x)


def _has_aux(group_num, scan) -> bool:
    """MLR.groups(g).auxParams has an element for the scan (viewGet 'auxParams' indexes it)."""
    g = as_list(mlr.groups)[group_num - 1]
    ap = g.get("auxParams") if "auxParams" in g else None
    return ap is not None and len(as_list(ap)) >= scan


def _truthy(x) -> bool:
    if is_empty(x):
        return False
    if isinstance(x, str):
        return x not in ("0", "")
    return bool(np.ravel(np.asarray(x, dtype=float))[0])
