"""The ROI menu commands of mrLoadRetGUI.m as Qt-free functions: they ask the user through
``mlr.ask`` (a Qt dialog in the GUI; the defaults when there is no GUI) and call roi/ops.py.

``mlr.ask(title, paramsInfo, defaults)`` shows a parameter dialog and returns a dict (or None on
cancel); ``mlr.ask(title, {'dialog': 'selectInList', 'items': [...]}, None)`` (see
gui/dialogs.py) returns the 1-based numbers the user selected (or None).
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import COLOR_NAMES, fix_bad_chars
from ..core.mrinit import put_on_top_of_list
from ..core.selectinlist import select_in_list as core_select_in_list
from ..core.view import view_get, view_set
from ..io.matfile import is_empty
from . import ops

__all__ = ["cmd_new_roi", "cmd_edit_rois", "cmd_edit_all_rois", "cmd_combine", "select_in_list",
           "cmd_remove_rois", "cmd_save_rois", "roi_info_text"]


def _color_name(c):
    return c if isinstance(c, str) else None


def select_in_list(title, items, preselected=None):
    """A plain list dialog through ``mlr.ask``: the numbers (1-based) of the chosen ``items``, or
    None if cancelled / none chosen. Not MATLAB's selectInList -- no 'All' entry, no warning
    when the list is empty, no current item ticked: that is core/selectinlist.py's
    ``select_in_list(v, kind, ...)``, which the ROI commands below use."""
    ans = mlr.ask(title, {"dialog": "selectInList", "items": list(items),
                          "preselected": list(preselected or [])}, None)
    if ans is None or len(ans) == 0:
        return None
    return [int(x) for x in ans]


def cmd_new_roi(v, color="black"):
    """ROI > Create > New ROI: asks for name, colour and notes (newROI's dialog), creates and
    selects the ROI. Returns its number or None (cancelled)."""
    colors = put_on_top_of_list(color, COLOR_NAMES)
    n = view_get(v, "nROIs") or 0
    # the default name is chosen by new_roi; show it in the dialog
    import re
    maxnum = 0
    for nm in (view_get(v, "roiNames") or []):
        if re.fullmatch(r"ROI\d+", nm):
            maxnum = max(maxnum, int(nm[3:]))
    info = [["name", "ROI%d" % (maxnum + 1), "Name of roi, avoid using punctuation and space"],
            ["color", colors, "type=popupmenu", "The color that the roi will display in"],
            ["notes", "", "Brief notes about the ROI"]]
    params = mlr.ask("Create a new ROI", info, {"name": info[0][1], "color": colors[0], "notes": ""})
    if params is None:
        return None
    return ops.new_roi(v, name=params["name"], color=params["color"], notes=params.get("notes", ""))


def cmd_edit_rois(v, roi_nums):
    """Edit > ROI > Edit selected ROI(s) / Edit Many ROIs: name, colour, notes and display-on-base
    of each ROI. Returns True if applied."""
    roi_nums = [int(r) for r in roi_nums]
    if not roi_nums:
        mlr.disp("(editManyROIs) No ROI is loaded")
        return False
    base_names = view_get(v, "baseNames") or []
    info, defaults, names = [], {}, {}
    for r in roi_nums:
        nm = view_get(v, "roiName", r)
        names[r] = nm
        key = fix_bad_chars(nm)
        col = view_get(v, "roiColor", r)
        colors = put_on_top_of_list(_color_name(col), COLOR_NAMES) if _color_name(col) else list(COLOR_NAMES)
        disp = view_get(v, "roiDisplayOnBase", r)
        bases = put_on_top_of_list(disp, base_names) if disp else list(base_names)
        info += [[f"{key}Name", nm, "Name of roi, avoid using punctuation and space"],
                 [f"{key}Color", colors, "type=popupmenu", f"The color that roi {nm} will display in"],
                 [f"{key}Notes", view_get(v, "roiNotes", r), f"Note for roi {nm}"],
                 [f"{key}DisplayOnBase", bases, "type=popupmenu", f"Base that roi {nm} is best displayed on"]]
        defaults.update({f"{key}Name": nm, f"{key}Color": colors[0],
                         f"{key}Notes": view_get(v, "roiNotes", r),
                         f"{key}DisplayOnBase": bases[0] if bases else ""})
    params = mlr.ask("Edit Many ROIs", info, defaults)
    if params is None:
        return False
    for r in roi_nums:
        key = fix_bad_chars(names[r])
        view_set(v, "roiColor", params[f"{key}Color"], r)
        view_set(v, "roiName", params[f"{key}Name"], r)
        view_set(v, "roiNotes", params[f"{key}Notes"], r)
        if params.get(f"{key}DisplayOnBase"):
            view_set(v, "roiDisplayOnBase", params[f"{key}DisplayOnBase"], r)
    return True


def cmd_edit_all_rois(v):
    """Edit > ROI > Edit All ROIs: set colour and/or notes of all ROIs."""
    n = int(view_get(v, "numROIs") or 0)
    if n == 0:
        return False
    cur = view_get(v, "roiColor")
    colors = put_on_top_of_list(_color_name(cur), COLOR_NAMES) if _color_name(cur) else list(COLOR_NAMES)
    info = [["changeColor", 0, "type=checkbox", "Click to change color of all ROIs"],
            ["color", colors, "type=popupmenu", "contingent=changeColor", "Color for all ROIs"],
            ["changeNotes", 0, "type=checkbox", "Click to change notes of all ROIs"],
            ["notes", view_get(v, "roiNotes"), "contingent=changeNotes", "Notes for all ROIs"]]
    params = mlr.ask("Edit All ROIs", info, {"changeColor": 0, "color": colors[0], "changeNotes": 0,
                                             "notes": view_get(v, "roiNotes")})
    if params is None:
        return False
    for r in range(1, n + 1):
        if params.get("changeColor"):
            view_set(v, "roiColor", params["color"], r)
        if params.get("changeNotes"):
            view_set(v, "roiNotes", params["notes"], r)
    return True


def cmd_combine(v):
    """ROI > Combine: ``combineROI`` := combineROI (action) otherROI (or a new ROI ``newName``)."""
    names = view_get(v, "roiNames") or []
    if not names:
        return False
    cur = view_get(v, "roiName")
    cur = cur if isinstance(cur, list) else ([cur] if cur else [])
    n1 = put_on_top_of_list(cur[0] if cur else None, names)
    n2 = put_on_top_of_list(cur[1], names) if len(cur) > 1 else list(names)
    info = [["combineROI", n1, "type=popupmenu", "The ROI that will be combined with the otherROI"],
            ["otherROI", n2, "type=popupmenu",
             "The otherROI is combined with the combineROI and the result is put into combineROI."],
            ["action", list(ops.ROI_ACTIONS), "type=popupmenu", "Select action for combining ROIs."],
            ["newName", "", "Add a name here if you want to make the combination have a new roi name. "
                            "Otherwise it will rewrite the combineROI."]]
    params = mlr.ask("Combine ROIs", info, {"combineROI": n1[0], "otherROI": n2[0],
                                            "action": ops.ROI_ACTIONS[0], "newName": ""})
    if params is None:
        return False
    mlr.disp("(doCombine) %s %s %s%s" % (params["combineROI"], params["action"], params["otherROI"],
                                         f": Saving as {params['newName']}" if params.get("newName") else ""))
    ops.combine_rois(v, params["combineROI"], params["otherROI"], params["action"],
                     params.get("newName") or None)
    return True


def cmd_remove_rois(v, which="selected"):
    """ROI > Remove > Selected ROI(s) / Many / All. Many: removeManyROIMenuItem_Callback's
    ``selectInList(thisView,'rois','Select ROIs to remove')`` -- 'All' when there are several,
    the current ROI(s) ticked."""
    n = int(view_get(v, "numberofROIs") or 0)
    if which == "selected":
        cur = view_get(v, "currentROI")
        nums = [] if is_empty(cur) else [int(x) for x in np.ravel(cur)]
    elif which == "many":
        nums = core_select_in_list(v, "rois", "Select ROIs to remove") or []
    else:
        nums = list(range(n, 0, -1))
    if not nums:
        return False
    view_set(v, "deleteROI", nums if which != "selected" or len(nums) > 1 else nums[0])
    return True


def cmd_save_rois(v, which="selected"):
    """File > ROI > Save selected ROI(s) / Save Many / Save All (confirm before overwriting).
    Save Many: saveManyROIsMenuItem_Callback's ``selectInList(view,'rois','Select ROI(s) to
    save')``. Returns the list of files written."""
    n = int(view_get(v, "numberofROIs") or 0)
    if which == "selected":
        cur = view_get(v, "currentROI")
        nums = [] if is_empty(cur) else [int(x) for x in np.ravel(cur)]
    elif which == "many":
        nums = core_select_in_list(v, "rois", "Select ROI(s) to save") or []
    else:
        nums = list(range(1, n + 1))
    out = []
    for r in nums:
        p = ops.save_roi(v, r, True)
        if p:
            out.append(p)
    return out


def roi_info_text(v, roi_num=None):
    """A short report on an ROI (Edit > ROI > Info)."""
    n = roi_num or (None if is_empty(view_get(v, "currentROI")) else int(np.ravel(view_get(v, "currentROI"))[0]))
    if not n:
        return "No ROI selected"
    r = view_get(v, "roi", n)
    c = view_get(v, "roiCoords", n)
    nv = 0 if is_empty(c) else np.asarray(c).shape[1]
    vs = np.ravel(r.voxelSize)
    vol = nv * float(np.prod(vs))
    lines = [f"Name: {r.name}", f"Voxels: {nv}", f"Voxel size: {vs[0]:g} x {vs[1]:g} x {vs[2]:g} mm",
             f"Volume: {vol:g} mm^3", f"Color: {r.color if isinstance(r.color, str) else np.ravel(r.color).tolist()}",
             f"Created on base: {r.get('createdOnBase', '')}", f"Created from session: {r.get('createdFromSession', '')}",
             f"Notes: {r.get('notes', '')}"]
    return "\n".join(lines)
