"""Edit > Scan commands: Add Scan, Copy scan(s)..., Paste Scan, Delete Scan, Link Stimfile and
Unlink Stimfile (mrLoadRetGUI.m's callbacks, with GLM_v2's multi-scan copy/paste and Unlink
Stimfile; File/deleteScans.m). Qt-free: the dialogs go through ``mlr.ui``. A file becomes a scan
through io/tseries.py's ports of saveNewTSeries.m and copyNiftiFile.m
(:func:`~mrpytools.io.tseries.save_new_tseries_file`,
:func:`~mrpytools.io.tseries.copy_nifti_file`; re-exported here).

What each writes, as MATLAB does: Add Scan and Paste Scan a time series file in the group's
TSeries directory (Add Scan only when the chosen file is elsewhere) and the new scan into
mrSession.mat (viewSet newScan); Delete Scan, Link and Unlink Stimfile only mrSession.mat
(Delete Scan leaves the files: mrCleanDir removes them). The saves may raise
``SessionChangedError`` (core/mlr.py: another program changed mrSession.mat and the user chose
not to overwrite it); it propagates and stops the command.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
# (io/tseries.py's ports, re-exported: their first home was this module)
from ..io.tseries import copy_nifti_file, new_tseries_name, save_new_tseries_file

__all__ = ["add_scan", "copy_scans", "paste_scans", "delete_scans", "link_stimfile",
           "unlink_stimfile", "copy_nifti_file", "save_new_tseries_file", "isscan_strict",
           "new_tseries_name", "SCAN_FIELDS"]

#: isscan.m's fields with one output (all required, no others allowed).
SCAN_FIELDS = ("description", "fileName", "fileType", "niftiHdr", "voxelSize", "totalFrames",
               "junkFrames", "nFrames", "dataSize", "framePeriod", "originalFileName",
               "originalGroupName", "totalJunkedFrames", "vol2tal", "vol2mag")


# ----------------------------------------------------------------------------------------------
# helpers: isscan (one output), directories
# ----------------------------------------------------------------------------------------------
def isscan_strict(sp) -> bool:
    """``tf = isscan(scanParams)`` with one output, as the paste callbacks call it: every one of
    the 15 fields present (a warning per missing field, mrWarnDlg) and no other field."""
    if not isinstance(sp, MatStruct):
        return False
    tf = True
    for f in SCAN_FIELDS:
        if f not in sp:
            mlr.warn(f"Invalid scanParams, missing field: {f}")
            tf = False
    return tf and all(f in SCAN_FIELDS for f in sp.keys())


def _same_dir(a, b) -> bool:
    """MATLAB compares the directory strings (``strcmp(dir, tseriesDir)``); the same directory
    spelled differently (a symbolic link, a trailing separator) is the same directory here."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normpath(os.path.abspath(a)) == os.path.normpath(os.path.abspath(b))


def _start_dir(path):
    """mlrGetPathStrDialog's start: the directory if it exists, else the current one."""
    return path if path and os.path.isdir(path) else os.getcwd()


# ----------------------------------------------------------------------------------------------
# Add Scan
# ----------------------------------------------------------------------------------------------
def add_scan(v, path=None):
    """Edit > Scan > Add Scan (addScanMenuItem_Callback): choose a NIfTI file (``path`` skips the
    dialog); a file in the group's TSeries directory is used where it is, any other is read and
    written there as ``tseries-<mmddyy>-<HHMMSS><niftiFileExtension>`` (cbiWriteNifti with its
    own header: its data type is kept). The file becomes a new scan (viewSet newScan: description
    '', no junk frames, all frames; mrSession.mat saved), then Edit Group's dialog asks for the
    descriptions, junk frames and frames (saved again on OK). Returns the scan's file name, or
    None if cancelled. Raises for a path that is not a file ('Invalid nifti file'). A session
    open read-only (the GUI's --read-only) raises ReadOnlySessionError first: nothing asked or
    written."""
    from ..core.mlr import check_writable
    from ..io.nifti import read_nifti, write_nifti
    from .objects import edit_group
    check_writable(what="Add scan")
    tseries_dir = view_get(v, "tseriesDir")
    ext = get_pref("niftiFileExtension") or ".img"
    if path is None:
        path = mlr.ui.get_file("Add scan: choose nifti file", start_path=_start_dir(tseries_dir),
                               filterspec=f"*{ext}")
    if not path:
        return None
    if not os.path.isfile(path):
        raise RuntimeError("Invalid nifti file")
    directory, file_name = os.path.split(os.path.abspath(path))
    if not (tseries_dir and os.path.isdir(tseries_dir) and _same_dir(directory, tseries_dir)):
        os.makedirs(tseries_dir, exist_ok=True)
        file_name = new_tseries_name(tseries_dir, ext, date_format="%m%d%y")
        data, hdr = read_nifti(path)
        write_nifti(os.path.join(tseries_dir, file_name), data, hdr)
        del data
    view_set(v, "newScan", MatStruct(fileName=file_name))
    edit_group(v)
    return file_name


# ----------------------------------------------------------------------------------------------
# Copy scan(s)... / Paste Scan (GLM_v2Plugin.m copyScanCallback / pasteScanCallback)
# ----------------------------------------------------------------------------------------------
def copy_scans(v, scan_list=None):
    """Edit > Scan > Copy scan(s)... (GLM_v2's copyScanCallback): choose scans of the current
    group (selectInList; a single scan is taken without asking, ``scan_list`` skips the dialog)
    and put them on the clipboard (MLR.clipboard) as ``{scanParams, tseries}`` -- each scan's
    params with fileName emptied, and the path of its time series (the file is read only when
    pasting). Returns the scan numbers copied, or None (no scan: MATLAB's warning; cancelled:
    the clipboard is left as it was)."""
    from ..core.selectinlist import select_scans
    n = int(view_get(v, "nScans") or 0)
    if scan_list is None:
        if n > 1:
            scan_list = select_scans(v, None, "Select Scans to copy")
        elif n == 1:
            scan_list = [1]
        else:
            mlr.warn("(copyScanCallback) There is no scan to copy")
            return None
    scan_list = [int(s) for s in np.ravel(scan_list)] if not is_empty(scan_list) else []
    if not scan_list:
        return None
    clipboard = []
    for s in scan_list:
        sp = view_get(v, "scanParams", s).copy()        # (a copy: MATLAB's clipboard has values)
        sp.fileName = None
        clipboard.append(MatStruct(scanParams=sp, tseries=view_get(v, "tseriesPathStr", s)))
    mlr.clipboard = clipboard
    return scan_list


def _clipboard_scans():
    clip = mlr.clipboard
    items = list(clip) if isinstance(clip, (list, tuple)) else ([clip] if clip is not None else [])
    if not items or not all(isinstance(c, MatStruct) and "tseries" in c and "scanParams" in c
                            for c in items):
        return None
    return items


def paste_scans(v):
    """Edit > Scan > Paste Scan (GLM_v2's pasteScanCallback): each scan on the clipboard whose
    params are valid (isscan) is added to the current group by saveNewTSeries with its file name:
    its time series copied into the group's TSeries directory as ``tseries-<yymmdd>-<HHMMSS>``
    with the source's extension (with an associated .mat file), the scan's params kept --
    description, junk frames, frames, original file and group -- and the rest read from the
    copied header (viewSet newScan; mrSession.mat saved after each). Stimfile links are not
    copied (newScan gives the scan empty auxParams). Returns the new file names, or None when the
    clipboard holds no scans (MATLAB's warning)."""
    items = _clipboard_scans()
    if items is None:
        mlr.warn("(paste scan) Cannot paste. Clipboard does not contain valid scans. Use Edit -> "
                 "Scan -> Copy Scan.")
        return None
    pasted = []
    for item in items:
        if isscan_strict(item.scanParams):
            name = save_new_tseries_file(v, item.tseries, item.scanParams)
            if name is not None:
                pasted.append(name)
        else:
            mlr.warn(f"(paste scan) Could not paste scan {item.tseries} because its parameters "
                     "are not valid")
    return pasted


# ----------------------------------------------------------------------------------------------
# Delete Scan (deleteScanMenuItem_Callback -> deleteScans.m)
# ----------------------------------------------------------------------------------------------
def delete_scans(v, scan_list=None, group=None, *, fix_aux_params=True):
    """Edit > Scan > Delete Scan (deleteScanMenuItem_Callback, deleteScans(v,scanList,group)):
    choose scans of the current group (selectInList, the current scan ticked; ``scan_list`` skips
    the dialog; ``group`` switches group first) and remove them from the session (viewSet
    deleteScan, with their auxParams -- stimfile links and the like -- unless
    ``fix_aux_params=False`` asks for MATLAB's deleteScan, which leaves them and so shifts every
    later scan's; mrSession.mat saved after each). The time series files stay (mrCleanDir removes
    them). Returns the file names of the scans deleted, in the order chosen, or None (no scans in
    the group, cancelled, or a number that is not a scan).

    Fixed on purpose (docs/differences.md): deleteScans finds each scan again by its file name
    (viewGet scanNum without a group: in every group) and deletes, in the current group, the
    number of the first match -- another scan when an earlier group has a scan of that file name
    under another number, or when two scans of the group share the file (Add Scan of a file
    already in the TSeries directory makes such twins): the first twin goes, whichever was
    chosen. Here the chosen numbers are deleted, highest first, so that the numbers of the scans
    still to go do not move."""
    from ..core.selectinlist import select_scans
    if group is not None:
        view_set(v, "curGroup", group)
    if int(view_get(v, "nScans") or 0) == 0:
        mlr.disp(f"(mrLoadRetGUI) No scans in group {view_get(v, 'groupName')} to delete")
        return None
    if scan_list is None:
        scan_list = select_scans(v)
    scan_list = [int(s) for s in np.ravel(scan_list)] if not is_empty(scan_list) else []
    n = int(view_get(v, "nScans") or 0)
    bad = sorted(set(scan_list) - set(range(1, n + 1)))
    if bad:
        mlr.disp(f"(mrDeleteScans) No scans {'  '.join(str(b) for b in bad)}")
        return None
    scan_list = list(dict.fromkeys(scan_list))                # (each scan once, in order)
    files = {s: view_get(v, "tSeriesFile", s) for s in scan_list}
    has_figure = v.s.get("figure") is not None
    for s in sorted(scan_list, reverse=True):
        view_set(v, "deleteScan", s, bool(fix_aux_params))
        mlr.disp(f"Scan for file {files[s]} deleted.")
        if has_figure:
            view_set(v, "overlayCache", "init")     # scan numbers have changed
            mlr.refresh_display(view_get(v, "viewNum"))
    if scan_list:
        mlr.disp("To remove the nifti files for these deleted scans run mrCleanDir")
    return [files[s] for s in scan_list] or None


# ----------------------------------------------------------------------------------------------
# Link Stimfile / Unlink Stimfile
# ----------------------------------------------------------------------------------------------
def _current_scan_or_refuse(v, caller):
    """The current scan number, or None -- with a message -- when the current group has no scan
    to link a stimfile to. (MATLAB's viewSet stimfilename then sets nothing but still saves
    mrSession.mat, and the menu items report nothing.)"""
    n = int(view_get(v, "nScans") or 0)
    s = view_get(v, "curScan")
    s = None if is_empty(s) else int(np.ravel(s)[0])
    if n == 0 or s is None or not 1 <= s <= n:
        mlr.warn(f"({caller}) No scan in group {view_get(v, 'groupName')}: no stimfile "
                 f"{'linked' if caller == 'linkStimfile' else 'unlinked'}")
        return None
    return s


def link_stimfile(v, path=None):
    """Edit > Scan > Link Stimfile (linkStimfileMenuItem_Callback): choose a stimulus file
    (``path`` skips the dialog), which must be in the session's Etc directory, and link it to
    the current scan (viewSet stimfilename; mrSession.mat saved). Returns the file name, or None
    if cancelled -- or refused, with a message, when the current group has no scan (MATLAB saves
    and says nothing then). Raises 'Invalid stimfile file' for a path that is not a file and
    'Stimfile must be in the Etc directory' for one elsewhere (mrErrorDlg)."""
    if _current_scan_or_refuse(v, "linkStimfile") is None:
        return None
    etc_dir = view_get(v, "etcDir")
    if path is None:
        path = mlr.ui.get_file("Link Stimfile: choose matlab file", start_path=_start_dir(etc_dir),
                               filterspec="*.mat")
    if not path:
        return None
    if not os.path.isfile(path):
        raise RuntimeError("Invalid stimfile file")
    directory, file_name = os.path.split(os.path.abspath(path))
    if not (etc_dir and os.path.isdir(etc_dir) and _same_dir(directory, etc_dir)):
        raise RuntimeError("Stimfile must be in the Etc directory")
    view_set(v, "stimfilename", file_name)
    return file_name


def unlink_stimfile(v):
    """Edit > Scan > Unlink Stimfile (GLM_v2's unlinkStimfileMenuItem_Callback): the current
    scan has no stimulus file any more (viewSet stimfilename ''; mrSession.mat saved). Returns
    the scan number, or None -- refused, with a message -- when the current group has no scan
    (MATLAB saves and says nothing then)."""
    s = _current_scan_or_refuse(v, "unlinkStimfile")
    if s is None:
        return None
    view_set(v, "stimfilename", "")
    return s
