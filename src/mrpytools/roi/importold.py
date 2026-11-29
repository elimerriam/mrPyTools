"""File > ROI > Import (mrLoadRetGUI.m:876 importROIMenuItem_Callback -> mrLoadRet/ROI/
importROI.m): ROIs of the old mrLoadRet (3.x), a variable ``ROI`` per file -- name, color,
viewType and 3 x N voxel coordinates of the anatomy they were drawn on, no alignment -- made into
mrLoadRet 4 ROIs of the current base anatomy.

The coordinates are turned into the base's voxel order: an Inplane ROI's first two rows swap
(``[y; x; z]`` -> ``[x; y; z]``), as does an ROI without a viewType field; any other viewType
(Gray, Volume, Flat, an empty one) -- importROI.m's "not sure why gray rois are different from
inplane but this seems to work in conversion" -- becomes ``[c3; ny - c2 + 1; nz - c1 + 1]`` with
the base's dimensions ``[nx ny nz]``. The ROI gets
the view's viewType, the base's xform (viewGet 'baseXform': its sform, the qform when it has
none) and voxel size and the date; viewSet newROI fills the other fields as isroi does (sformCode
1: the xform is in magnet coordinates -- 'baseXform' is --, no vol2mag / vol2tal), and asks for a
new name when one is taken. The last ROI imported becomes the current one.

MATLAB's note comes first, every time (mrMsgBox: a message box when the 'verbose' preference is
'Yes' -- not modal, as mrMsgBox's msgbox: the import goes on to its file dialog --, else only
printed): the base must be the anatomy the ROIs were drawn on, aligned by
mrAlign. The file dialog starts in the importROIPath preference -- 'Inplane/ROIs' of the session
when it is empty, the session's folder when that is no folder -- and the folder of the first
file chosen becomes the preference (in memory: MATLAB's mrSetPref also writes ~/.mrDefaults.mat,
and its mrOpenWindow -- core/lastview.py too -- empties it at every start).

What differs from MATLAB (docs/differences.md, "File and Edit menu items"): without a base
anatomy the import refuses with an error that says why (MATLAB fails in viewGet 'baseXform',
whose ``(b > 0) && ...`` cannot test the empty base number); a file name given as text from a script is
one file (MATLAB's ``pathStr{1}`` needs a cell); a file whose ``ROI`` lacks a name or a color is
named after the file / gets isroi's 'blue' (MATLAB fails on the missing field); a struct array
``ROI`` imports each element (MATLAB fails); the coordinates are doubles whatever the file's
class (MATLAB keeps an integer class, which its later matrix products refuse).
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import datestr_now
from ..core.prefs import get_pref, set_pref
from ..core.view import view_get, view_set, view_set_tf
from ..io import matfile
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty

__all__ = ["import_roi", "import_roi_command", "convert_old_roi", "IMPORT_NOTE", "DIALOG_TITLE"]

#: importROI.m:16's note
IMPORT_NOTE = ("(importROI) Note that to import an ROI from the old mrLoadRet, you MUST have the "
               "same anatomy image loaded that the ROI was defined on. For example, if it is an "
               "inplane ROI, you must have that inplane as the current anatomy. If it is a 3D "
               "volume, you will need that 3D volume. Also, make sure that the anatomy has been "
               "correctly registered to your base anatomy by mrAlign and has its sform set "
               "appropriately. Old mrLoadRet ROIs do not have any alignment information and are "
               "just a list of voxels for a particular anatomy image.")
#: the file dialog's title (importROI.m:29)
DIALOG_TITLE = "Choose roi files to import"


def _pwd() -> str:
    """MATLAB's ``pwd`` in mrLoadRet: the session directory, where mrLoadRet runs."""
    return mlr.home_dir if mlr.is_open and mlr.home_dir else os.getcwd()


def _mr_msg_box(text):
    """mrMsgBox(msgstr): MATLAB's msgbox when the 'verbose' preference is 'Yes' -- not modal
    (mrMsgBox's default): the box stays up while the import goes on to its file dialog --,
    else disp."""
    if get_pref("verbose") == "Yes":
        mlr.ui.info_dialog(text, modal=False)
    else:
        mlr.disp(text)


def _is_inplane(view_type) -> bool:
    """``strcmp(l.ROI.viewType,'Inplane')``: text 'Inplane' (or a 1 x 1 cell holding it); [] or
    anything else is not -- so an empty viewType takes the Gray branch, as in MATLAB."""
    if isinstance(view_type, np.ndarray) and view_type.dtype == object and view_type.size == 1:
        view_type = view_type.ravel()[0]
    return isinstance(view_type, str) and view_type == "Inplane"


def convert_old_roi(old, view_type, xform, voxel_size, base_dims, file_name=""):
    """importROI.m:47-67 for one old ROI struct: the new ROI (a MatStruct with name, viewType,
    color, coords 4 x N, xform, voxelSize, date), its coordinates flipped as the module
    docstring says (an ROI with a viewType field that is not 'Inplane' -- [] included --, with
    ``base_dims``; else -- 'Inplane' or no such field -- the x/y swap)."""
    roi = MatStruct()
    roi.name = old.name if "name" in old else os.path.splitext(os.path.basename(file_name))[0]
    roi.viewType = view_type
    if "color" in old:
        roi.color = old.color
    c = np.asarray(old.coords, dtype=float)
    if c.ndim < 2:
        c = c.reshape(-1, 1)
    # isfield(l.ROI,'viewType') && ~strcmp(l.ROI.viewType,'Inplane')
    if "viewType" in old and not _is_inplane(old.viewType):
        # not sure why gray rois are different from inplane but this seems to work in conversion
        dims = [float(x) for x in np.ravel(base_dims)]
        rows = [c[2], dims[1] - c[1] + 1, dims[2] - c[0] + 1]
    else:
        # there is just an x/y flip for the inplane ROIs
        rows = [c[1], c[0], c[2]]
    roi.coords = np.vstack(rows + [np.ones(c.shape[1])])
    roi.xform = xform
    roi.voxelSize = voxel_size
    roi.date = datestr_now()
    return roi


def _added_name(v, before, roi) -> str:
    """The name viewSet newROI gave the ROI it just added -- the one its 'Non unique ROI name'
    dialog may have changed: the new last name when the list grew, else (it replaced the ROI of
    the name chosen) the name of the ROI that now holds ``roi``'s coordinates."""
    names = list(view_get(v, "roiNames") or [])
    if len(names) > len(before):
        return names[-1]
    for r in as_list(v.s.ROIs):
        if r.get("coords") is roi.coords:
            return r.name
    return roi.name


def import_roi(v, path_str=None):
    """``view = importROI(view, pathStr)``: import the old-mrLoadRet ROI files ``path_str`` (a
    list of paths, or one path; asked with the file dialog when not given) into the view, onto
    its current base anatomy (module docstring). Returns the names of the ROIs added, in order,
    as viewSet newROI named them (its 'Non unique ROI name' dialog may rename one) -- the view
    itself is changed (MATLAB returns it) --, or None when no file was chosen (MATLAB's 'No ROI
    selected'). The ROI made last becomes the current one by the name it was made with (MATLAB
    quirk kept: when viewSet newROI renamed it, the ROI that had the name becomes current)."""
    _mr_msg_box(IMPORT_NOTE)
    if is_empty(path_str):
        start = get_pref("importROIPath")
        if is_empty(start):
            start = os.path.join("Inplane", "ROIs")
        start = os.fspath(start)
        if not os.path.isabs(start):
            start = os.path.join(_pwd(), start)
        if not os.path.isdir(start):
            start = _pwd()                          # (mlrGetPathStrDialog: pwd)
        path_str = mlr.ui.get_file(DIALOG_TITLE, start_path=start, filterspec="*.mat",
                                   multi_select=True)
    if is_empty(path_str):
        mlr.disp("No ROI selected")
        return None
    paths = [os.fspath(path_str)] if isinstance(path_str, (str, os.PathLike)) else \
        [os.fspath(p) for p in path_str]
    set_pref("importROIPath", os.path.dirname(paths[0]))
    base_num = view_get(v, "currentBase")
    if is_empty(base_num):
        raise RuntimeError("(importROI) Load the anatomy the ROIs were drawn on first: an old "
                           "mrLoadRet ROI is a list of voxels of that anatomy")
    xform = view_get(v, "baseXform", base_num)
    voxel_size = view_get(v, "baseVoxelSize", base_num)
    base_dims = view_get(v, "baseDims", base_num)
    view_type = v.s.viewType
    imported = []
    last_name = None
    for path in paths:
        content = matfile.loadmat(path)
        old = content.get("ROI")
        olds = as_list(old) if isinstance(old, MatStructArray) else \
            ([old] if isinstance(old, MatStruct) else [])
        if not olds:
            mlr.disp("(importROI) No ROI variable found in mat file")
            continue
        for o in olds:
            roi = convert_old_roi(o, view_type, xform, voxel_size, base_dims, path)
            last_name = roi.name            # (MATLAB's ROI.name: as built, whatever newROI made)
            before = list(view_get(v, "roiNames") or [])
            _, added = view_set_tf(v, "newROI", roi)
            if added:
                imported.append(_added_name(v, before, roi))
    if last_name is not None:
        roi_num = view_get(v, "ROInum", last_name)
        if not is_empty(roi_num) and np.size(roi_num) == 1 and float(np.ravel(roi_num)[0]) > 0:
            view_set(v, "currentROI", int(np.ravel(roi_num)[0]))
            view_set(v, "prevROIcoords", None)
        mlr.refresh_display(view_get(v, "viewNum"))
    return imported


def import_roi_command(v):
    """File > ROI > Import (importROIMenuItem_Callback): :func:`import_roi` with its file
    dialog."""
    return import_roi(v)
