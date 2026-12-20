"""ROI operations without a GUI: ``ROI/newROI.m``, ``modifyROI.m``, ``combineROIs.m``,
``restrictROI.m``, ``findROI.m``, the Undo / Copy / Paste callbacks of mrLoadRetGUI.m, and
``File/saveROI.m`` / ``loadROI.m`` (file part).

ROIs live in the view (``view.ROIs``); coordinates are 4 x N ``[x; y; z; 1]`` in the ROI's own
voxel frame (``roi.xform``, ``roi.voxelSize``). Operations that MATLAB's dialogs parametrise take
the parameters as arguments here (the GUI asks the user and then calls these).
"""

from __future__ import annotations

import copy
import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars
from ..core.validate import isroi
from ..core.view import view_get, view_set, view_set_tf
from ..io import session as session_io
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import mround
from ..render.rois import xform_roi_coords

__all__ = ["new_roi", "modify_roi", "combine_rois", "restrict_roi", "undo_roi", "copy_rois",
           "paste_rois", "save_roi", "load_roi", "find_roi", "roi_overlay_mask", "ROI_ACTIONS"]

ROI_ACTIONS = ("A not B", "Intersection", "Union", "XOR")


# ----------------------------------------------------------------------------------------------
# helpers: MATLAB set operations on rows (sorted, unique) for 4 x N coordinate arrays
# ----------------------------------------------------------------------------------------------
def _rows(c):
    """4 x N (or empty) -> sorted unique list of row tuples (MATLAB ``unique(c','rows')``)."""
    if c is None or np.size(c) == 0:
        return []
    c = np.asarray(c, dtype=float)
    return sorted({tuple(r) for r in c.T})


def _cols(rows):
    return np.array(rows, dtype=float).T if rows else np.zeros((4, 0))


def _is_empty_coords(c):
    return c is None or np.size(c) == 0


def _home(c):
    """Make sure coordinates are 4 x N (``coords(4,:) = 1``)."""
    if _is_empty_coords(c):
        return np.zeros((4, 0))
    c = np.asarray(c, dtype=float)
    if c.shape[0] == 3:
        c = np.vstack([c, np.ones(c.shape[1])])
    return c


def _roi_index(v, roi):
    """ROI number from a number, a name or None (current ROI); None if invalid."""
    n = view_get(v, "numberofROIs") or 0
    if roi is None:
        cur = view_get(v, "currentROI")
        roi = None if is_empty(cur) else np.ravel(cur)[0]
    if isinstance(roi, str):                  # (viewGet roiNum would treat 1-character names as char codes)
        names = view_get(v, "roiNames") or []
        hits = [i + 1 for i, nm in enumerate(names) if nm == roi]
        roi = hits[-1] if hits else None
    if roi is None or not (1 <= float(roi) <= n):
        return None
    return int(roi)


# ----------------------------------------------------------------------------------------------
# newROI
# ----------------------------------------------------------------------------------------------
def new_roi(v, name=None, select=True, color="black", notes="", xform=None, voxel_size=None,
            coords=None, sform_code=None, vol2tal=None, vol2mag=None):
    """newROI without its dialog (the GUI asks for name, colour and notes first). Makes an empty
    ROI on the current base (or the given geometry), adds it to the view and selects it.
    Returns the new ROI number, or None when it was not added (e.g. name conflict cancelled)."""
    if is_empty(view_get(v, "curBase")) and xform is None and voxel_size is None:
        raise RuntimeError("You must load a base anatomy before creating an ROI.")
    base_num = view_get(v, "currentBase")
    if name is None:
        maxnum = 0
        for r in as_list(v.s.ROIs) if not is_empty(v.s.ROIs) else []:
            import re
            if re.fullmatch(r"ROI\d+", r.name):
                maxnum = max(maxnum, int(r.name[3:]))
        name = "ROI%d" % (maxnum + 1)
    if sform_code is None:
        sform_code = view_get(v, "baseSformCode", base_num)
    if xform is None:
        if view_get(v, "baseSformCode", base_num) == 0:
            xform = view_get(v, "baseQform", base_num)      # sform not set: use the qform
            sform_code = 0.0
        else:
            xform = view_get(v, "baseSform", base_num)
    if voxel_size is None:
        voxel_size = view_get(v, "baseVoxelSize", base_num)
    if vol2mag is None:
        vol2mag = view_get(v, "baseVol2mag", base_num)
    if vol2tal is None:
        vol2tal = view_get(v, "baseVol2tal", base_num)
    base_name = view_get(v, "baseName")
    roi = MatStruct()
    roi.name = name
    roi.viewType = v.s.viewType
    roi.color = color
    roi.xform = np.asarray(xform, dtype=float)
    roi.sformCode = float(sform_code) if sform_code is not None else 0.0
    roi.voxelSize = np.asarray(voxel_size, dtype=float).reshape(1, 3)
    roi.coords = None if _is_empty_coords(coords) else _home(coords)
    roi.notes = notes
    roi.vol2mag = vol2mag
    roi.vol2tal = vol2tal
    roi.createdOnBase = base_name
    roi.displayOnBase = base_name
    roi.createdFromSession = os.path.basename(os.path.normpath(view_get(v, "homeDir") or ""))
    _, tf = view_set_tf(v, "newROI", roi)
    if not tf:
        return None
    num = int(view_get(v, "nROIs"))
    if select and num > 0:
        view_set(v, "currentROI", num)
        view_set(v, "prevROIcoords", None)
    return num


# ----------------------------------------------------------------------------------------------
# modifyROI
# ----------------------------------------------------------------------------------------------
def modify_roi(v, coords, xform, voxel_size, sgn=1, exclude=None):
    """``modifyROI(view,coords,xform,voxelSize,sgn)``: add (sgn > 0), remove (sgn == 0) or replace
    (sgn < 0) ``coords`` (4 x N in the frame of ``xform``, which maps them to the ROI's frame) in
    the current ROI. The previous coordinates are kept for Undo. ``exclude`` (the port's: roi/
    draw.py draw_roi ``keep_out``): voxels of the ROI's own grid (3 x M or 4 x M) that are not
    added -- nor put in when replacing; taking out is not held back."""
    cur = view_get(v, "currentROI")
    if is_empty(cur):
        raise RuntimeError("No ROI currently selected.")
    roi_num = int(np.ravel(cur)[0])
    cur_coords = view_get(v, "roiCoords", roi_num)
    view_set(v, "prevROIcoords", cur_coords)
    roi_vox = view_get(v, "roiVoxelSize", roi_num)
    new = xform_roi_coords(coords, xform, voxel_size, roi_vox) if not _is_empty_coords(coords) else None
    if sgn != 0 and not _is_empty_coords(new) and not _is_empty_coords(exclude):
        drop = {tuple(r) for r in np.asarray(mround(np.asarray(exclude, dtype=float)[:3]), dtype=float).T}
        new = np.asarray(new, dtype=float)
        keep = [k for k, r in enumerate(np.asarray(mround(new[:3]), dtype=float).T) if tuple(r) not in drop]
        new = new[:, keep] if keep else None
    if sgn < 0:
        out = new
    elif sgn == 0:                                    # setdiff(curCoords', newCoords', 'rows')'
        if not _is_empty_coords(new) and not _is_empty_coords(cur_coords):
            drop = set(_rows(new))
            out = _cols([r for r in _rows(cur_coords) if r not in drop])
        else:
            out = cur_coords
    else:                                             # union(curCoords', newCoords', 'rows')'
        if not _is_empty_coords(cur_coords) and not _is_empty_coords(new):
            out = _cols(sorted(set(_rows(cur_coords)) | set(_rows(new))))
        else:
            parts = [np.asarray(c, float) for c in (cur_coords, new) if not _is_empty_coords(c)]
            out = np.hstack(parts) if parts else None          # [coords1 coords2]
    view_set(v, "ROIcoords", out)
    return v


# ----------------------------------------------------------------------------------------------
# combineROIs
# ----------------------------------------------------------------------------------------------
def combine_rois(v, roi1=None, roi2=None, action="Intersection", new_name=None):
    """``combineROIs``: ``roi1`` := roi1 (action) roi2 -- or a new ROI called ``new_name``. ROIs are
    numbers or names (None: the current ROI). ``action``: 'A not B', 'Intersection', 'Union', 'XOR'."""
    a, b = _roi_index(v, roi1), _roi_index(v, roi2)
    if a is None or b is None:
        raise RuntimeError("Invalid ROI")
    vox1, c1 = view_get(v, "roiVoxelSize", a), _home(view_get(v, "roiCoords", a))
    vox2, c2 = view_get(v, "roiVoxelSize", b), _home(view_get(v, "roiCoords", b))
    r2r = view_get(v, "roi2roi", b, a)
    if not _is_empty_coords(c2):
        x = xform_roi_coords(c2, r2r, vox2, vox1)
        c2 = np.zeros((4, 0)) if x is None else mround(x)
    rows1, rows2 = _rows(c1), _rows(c2)
    act = str(action).lower()
    if act == "intersection":
        new = rows1 if not rows1 else (rows2 if not rows2 else sorted(set(rows1) & set(rows2)))
    elif act == "union":
        new = rows2 if not rows1 else (rows1 if not rows2 else sorted(set(rows1) | set(rows2)))
    elif act == "xor":
        new = rows2 if not rows1 else (rows1 if not rows2 else sorted(set(rows1) ^ set(rows2)))
    elif act == "a not b":
        new = rows1 if (not rows1 or not rows2) else sorted(set(rows1) - set(rows2))
    else:
        raise ValueError(f"unknown action: {action}")
    new_coords = _cols(new) if new else None
    if not new_name:
        view_set(v, "currentROI", a)
        modify_roi(v, new_coords, np.eye(4), vox1, -1)      # replace, so that Undo works
    else:
        roi = copy.deepcopy(view_get(v, "roi", a))
        roi.name = new_name
        roi.coords = new_coords
        _, tf = view_set_tf(v, "newROI", roi)
        if tf:
            n = _roi_index(v, new_name)
            if n:
                view_set(v, "currentROI", n)
    return v


# ----------------------------------------------------------------------------------------------
# restrictROI
# ----------------------------------------------------------------------------------------------
def _overlay_lists(v):
    cur = [int(x) for x in np.ravel(view_get(v, "curOverlay"))]
    alpha = []
    for o in cur:
        an = view_get(v, "alphaOverlay", o)
        n = view_get(v, "overlayNum", an) if not is_empty(an) else None
        alpha.append(0 if is_empty(n) else int(np.ravel(n)[0]))
    return cur, alpha


def roi_overlay_mask(v, coords_scan, scan):
    """Which of ``coords_scan`` (4 x N scan voxel coordinates) pass the clip of the current
    overlay(s) and their alpha overlays (restrictROI / drawROI contiguous): non-zero in any
    current overlay, and non-zero in its alpha overlay if it has one. Returns a bool array (N,)."""
    from ..render.overlay import mask_overlay
    cur, alpha = _overlay_lists(v)
    n = len(cur)
    box = {"base2overlay": np.eye(4), "baseCoordsHomogeneous": np.asarray(coords_scan, float),
           "baseDims": [coords_scan.shape[1], 1, 1]}
    masks, _, _ = mask_overlay(v, cur + alpha, [scan], box)
    m = np.asarray(masks[0]).reshape(coords_scan.shape[1], n, 2, order="F")    # [overlays | alpha]
    for k, a in enumerate(alpha):
        if not a:                                    # no alpha overlay: as if all voxels were 1
            m[:, k, 1] = True
    return np.any(np.all(m, axis=2), axis=1)


def restrict_roi(v, roi=None, scan=None):
    """``restrictROI``: keep only the ROI voxels that are not clipped in the current overlay(s)."""
    n = _roi_index(v, roi)
    if n is None:
        raise RuntimeError("Invalid ROI")
    if scan is None:
        scan = view_get(v, "curScan")
    coords = view_get(v, "roiCoords", n)
    view_set(v, "prevROIcoords", coords)
    if _is_empty_coords(coords):
        return v
    coords = np.asarray(coords, dtype=float)
    s2r = np.asarray(view_get(v, "scan2roi", n, scan), dtype=float)
    scan_coords = np.linalg.solve(s2r, coords)
    scan_coords = mround(scan_coords)
    keep = roi_overlay_mask(v, scan_coords, scan)
    view_set(v, "roiCoords", coords[:, keep], n)
    return v


# ----------------------------------------------------------------------------------------------
# undo / copy / paste / find
# ----------------------------------------------------------------------------------------------
def undo_roi(v) -> bool:
    """Undo callback: swap the current ROI's coordinates with the saved previous ones. False (with
    a message) when there is nothing to undo."""
    prev = view_get(v, "prevROIcoords")
    cur = view_get(v, "roiCoords")
    same = (isinstance(prev, str) or
            (_is_empty_coords(prev) and _is_empty_coords(cur)) or
            (not _is_empty_coords(prev) and not _is_empty_coords(cur) and np.shape(prev) == np.shape(cur)
             and np.array_equal(prev, cur)))
    if same:
        mlr.disp("(mrLoadRetGUI: undoROI) Nothing to undo")
        return False
    if len(np.ravel(view_get(v, "currentRoi"))) > 1:
        mlr.disp("(mrLoadRetGUI: undoROI) Undo not implemented for several selected ROIs")
        return False
    view_set(v, "prevROIcoords", cur)
    view_set(v, "ROIcoords", prev)
    return True


def copy_rois(v):
    """Edit > ROI > Copy: the selected ROI(s) go on the clipboard (``MLR.clipboard``)."""
    sel = view_get(v, "roi")
    mlr.clipboard = [] if sel is None else [copy.deepcopy(r) for r in as_list(sel)]   # a copy: later edits don't leak


def paste_rois(v) -> int:
    """Edit > ROI > Paste: add the clipboard's ROIs; the last one becomes the current ROI.
    Returns the number pasted."""
    pasted = 0
    for roi in list(getattr(mlr, "clipboard", None) or []):
        ok, r = isroi(copy.deepcopy(roi))
        if ok:
            _, tf = view_set_tf(v, "newROI", r)
            pasted += 1 if tf else 0
        else:
            mlr.warn("(paste ROI) Cannot paste. Clipboard does not contain a valid ROI. "
                     "Use Edit -> ROI -> Copy ROI.")
    if pasted:
        n = view_get(v, "numberofROIs")
        if n:
            view_set(v, "currentROI", int(n))
    return pasted


def find_roi(v):
    """findROI: the slice (of the current slice orientation) closest to the current slice that
    contains voxels of the first current ROI; sets curSlice. Returns the slice or None."""
    if view_get(v, "baseType") != 0:
        mlr.disp("(findROI) Base anatomy cannot be flat or surface to look for an ROI")
        return None
    cur = view_get(v, "currentROI")
    if is_empty(cur):
        return None
    from ..core.roi_coords import get_roi_coordinates
    base_num = view_get(v, "currentBase")
    slice_index = int(view_get(v, "baseSliceIndex", base_num))
    cur_slice = view_get(v, "curSlice")
    for r in np.ravel(cur):
        coords, _ = get_roi_coordinates(v, int(r), 0)       # in base coordinates
        if coords is None or coords.size == 0:
            continue
        s = np.unique(coords[slice_index - 1])
        s = s[(s >= 1)]
        if s.size == 0:
            continue
        closest = s[np.argmin(np.abs(s - cur_slice))]
        view_set(v, "curSlice", float(closest))
        return float(closest)
    mlr.warn("(findROI) Could not find ROI %s in base anatomy" % view_get(v, "roiName"))
    return None


# ----------------------------------------------------------------------------------------------
# save / load
# ----------------------------------------------------------------------------------------------
def save_roi(v, roi=None, confirm=None, path=None):
    """saveROI: write ROI ``roi`` (number or name; default current) to ``<roiDir>/<name>.mat``.
    ``confirm``: ask (mlr.ask) before overwriting an existing file (default: unless the
    'overwritePolicy' preference is 'Overwrite'). Returns the file path, or None if not saved.
    A session open read-only (the GUI's --read-only) refuses the session's ROI folder -- and a
    ``path`` inside the session's folder -- before anything is asked or written
    (ReadOnlySessionError: io/writeguard.py)."""
    from ..core.mlr import check_writable
    from ..core.prefs import get_pref
    n = _roi_index(v, roi)
    if n is None:
        raise RuntimeError(f"Bad ROI: {roi}")
    if confirm is None:
        confirm = get_pref("overwritePolicy") != "Overwrite"
    r = view_get(v, "roi", n)
    if path is None:
        check_writable(what=f"ROI {r.name}")
    else:
        check_writable(os.path.join(os.fspath(path), fix_bad_chars(r.name) + ".mat"),
                       what=f"ROI {r.name}")
    directory = path if path is not None else view_get(v, "roiDir")
    target = os.path.join(os.fspath(directory), fix_bad_chars(r.name) + ".mat")
    if os.path.exists(target) and confirm:
        ans = mlr.ask(f"{target[:-4]} already exists. Overwrite?", ["Yes", "No"], "No")
        if ans != "Yes":
            return None
    return session_io.save_roi_file(r, directory)


def load_roi(v, files=None, select=True, start_path=None, replace_duplicates=0):
    """``view = loadROI(view,[filename],[select],[startPath])``: ``files`` = names or paths
    (without/with .mat), taken in ``start_path`` -- the session's ROI directory when it is empty
    (MATLAB's ieNotDefined) --; without ``files`` the user picks one or more ROI files in a file
    dialog opened there ('Choose one or more ROIs'; in the session directory if that is not a
    folder: mlrGetPathStrDialog), None if cancelled. ROIs whose file names are already loaded
    ask MATLAB's question first ('Some ROIs are already loaded': 'Replace all' replaces them --
    replace_duplicates -- 'Deal with individually' lets viewSet newROI ask for each; Cancel loads
    nothing: None). Each file's first variable is the ROI, named after it; the last one added becomes
    the current ROI (``select``). Returns the number of ROIs added. Missing files give a
    warning."""
    start = start_path if not is_empty(start_path) else view_get(v, "roiDir")
    start = os.fspath(start) if not is_empty(start) else ""
    if is_empty(files):
        directory = start if start and os.path.isdir(start) else \
            (mlr.home_dir if mlr.is_open and mlr.home_dir else os.getcwd())
        files = mlr.ui.get_file("Choose one or more ROIs", start_path=directory,
                                filterspec="*.mat", multi_select=True)
        if is_empty(files):
            return None
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    paths = []
    for f in files:
        f = os.fspath(f)
        path = f if os.path.isabs(f) else os.path.join(start, f)
        paths.append(os.path.splitext(path)[0] + ".mat" if path.endswith(".mat") else path + ".mat")
    # loadROI.m:61-82: the names already loaded, then one question for all of them
    roi_names = list(view_get(v, "roiNames") or [])
    collided = [n for n in (os.path.splitext(os.path.basename(p))[0] for p in paths)
                if n in roi_names]
    if collided:
        names = "".join(f" '{n}'" for n in collided)
        info = [["nameCollision", ["Replace all", "Deal with individually"], "type=popupmenu",
                 f"ROIs {names} are already loaded. For these ROIs, you can either just replace "
                 "with the new ones from disk, or be asked individually what to do about them."]]
        params = mlr.ui.params_dialog("Some ROIs are already loaded", info)
        if params is None:
            return None
        if params.get("nameCollision") == "Replace all":
            replace_duplicates = 1
    added = 0
    for path in paths:
        if not os.path.isfile(path):
            mlr.warn(f"ROI {path} not found.")
            continue
        roi = session_io.load_roi_file(path)
        _, tf = view_set_tf(v, "newROI", roi, replace_duplicates)
        if tf:
            added += 1
            if select:
                n = view_get(v, "numberofROIs")
                if n:
                    view_set(v, "currentROI", int(n))
    return added


def load_roi_from_volume_directory(v):
    """File > ROI > Load from volume directory (mrLoadRetGUI.m:862
    loadFromVolumeDirectoryROIMenuItem_Callback): :func:`load_roi` with its file dialog opened in
    the volumeDirectory preference (the session's ROI directory when that is empty: loadROI's
    ieNotDefined), then the display refreshed. Returns the number of ROIs added (None if the
    dialog was cancelled)."""
    from ..core.prefs import get_pref
    added = load_roi(v, None, 1, get_pref("volumeDirectory"))
    mlr.refresh_display(view_get(v, "viewNum"))
    return added
