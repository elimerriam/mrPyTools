"""ROI > Show > Set Group: mrLoadRetGUI.m's setROIGroupMenuItem_Callback (:2303-2358) and the
callbacks of its dialog, setSpecialGroupAll, setSpecialGroupBeginsWith and
setSpecialGroupContains (:2363-2408), without Qt.

The dialog 'Choose ROIs in group' has a checkbox per ROI (ticked for the ROIs of the current
group, viewGet roiGroup), the buttons 'all' and 'none' (tick or untick every ROI) and the fields
'begins' and 'contains' (tick the ROIs whose name begins with, or contains, the text typed, and
untick the others; case-sensitive, MATLAB's strncmp and strfind -- empty text in 'contains'
matches no ROI). On OK the ticked ROIs become the ROI group (viewSet roiGroup, a list of names)
and the ROIs are shown as a group: 'group perimeter' if they were shown with perimeters, 'group'
otherwise::

    from mrpytools.roi.groups import set_roi_group
    set_roi_group(v)                       # the dialog
    set_roi_group(v, ["lV1", "lV2"])       # a script: the group itself (names or numbers)

The buttons and fields set the dialog's checkboxes with ``mlr.ui.params_set`` (MATLAB's
mrParamsSet from the callbacks; QtUI sets the dialog whose callback runs).

Fixed (``matlab=True`` reproduces MATLAB; docs/differences.md, "ROI > Convert and Show > Set
Group"): the callbacks set ``params.(roiName)`` with the ROI's own name, which is not the name of
its checkbox when fixBadChars changes it (the dialog's names are fixBadChars'd: lh.V1_exvivo of
File > ROI > Import Freesurfer Label is lh_period_V1_exvivo): MATLAB's dynamic field name is
invalid, the callback fails ('Invalid field name') and the button or field does nothing; here
the checkbox of that ROI is set.
"""

from __future__ import annotations

import functools
import re

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars
from ..core.view import view_get, view_set
from ..io.matfile import is_empty

__all__ = ["TITLE", "set_group_params_info", "set_special_group_all",
           "set_special_group_begins_with", "set_special_group_contains", "group_from_values",
           "set_roi_group", "set_roi_group_command"]

#: the dialog's title (mrLoadRetGUI.m:2333)
TITLE = "Choose ROIs in group"

_MATLAB_FIELD = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,62}\Z")


def _field(name, matlab):
    """The dialog field a callback sets for the ROI ``name``: its checkbox's name (fixBadChars).
    ``matlab``: MATLAB's ``params.(roiName)``, which fails for a name that is not a valid field
    name."""
    if matlab:
        if not _MATLAB_FIELD.match(str(name)):
            raise ValueError(f"Invalid field name: '{name}'. (mrLoadRetGUI.m setSpecialGroup*: "
                             "params.(roiName) with the ROI's own name)")
        return str(name)
    return fix_bad_chars(str(name))


def _strncmp(text, prefix) -> bool:
    """``strncmp(text,prefix,length(prefix))``: the first characters of ``text`` are
    ``prefix`` (an empty prefix compares no character: true)."""
    return len(text) >= len(prefix) and text[:len(prefix)] == prefix


def _text(x) -> str:
    return "" if x is None or (not isinstance(x, str) and is_empty(x)) else str(x)


def set_special_group_all(arg, params, *, matlab=False):
    """setSpecialGroupAll(arg,params): the 'all' (``arg`` = (roiNames, 1)) and 'none' ((roiNames,
    0)) buttons tick or untick every ROI's checkbox. Returns 0 (MATLAB's retval, the button's
    value)."""
    names, value = arg[0], arg[1]
    new = {}
    for name in names:
        new[_field(name, matlab)] = value
    mlr.ui.params_set(new)
    return 0


def set_special_group_begins_with(roi_names, params, *, matlab=False):
    """setSpecialGroupBeginsWith(roiNames,params): the 'begins' field ticks the ROIs whose name
    begins with its text (strncmp, case-sensitive; empty text: every ROI) and unticks the
    others. Returns 0."""
    begins = _text(params.get("begins"))
    new = {}
    for name in roi_names:
        new[_field(name, matlab)] = 1 if _strncmp(str(name), begins) else 0
    mlr.ui.params_set(new)
    return 0


def set_special_group_contains(roi_names, params, *, matlab=False):
    """setSpecialGroupContains(roiNames,params): the 'contains' field ticks the ROIs whose name
    contains its text (strfind, case-sensitive; empty text matches no ROI: strfind of '' is
    empty) and unticks the others. Returns 0."""
    contains = _text(params.get("contains"))
    new = {}
    for name in roi_names:
        new[_field(name, matlab)] = 1 if (contains and contains in str(name)) else 0
    mlr.ui.params_set(new)
    return 0


def set_group_params_info(v, *, matlab=False):
    """mrLoadRetGUI.m:2312-2331: the dialog's rows -- a checkbox per ROI (named as MATLAB's
    dialog shows it: fixBadChars of the name) ticked for the ROIs of the current group, the
    'all' / 'none' buttons and the 'begins' / 'contains' fields with their callbacks. None
    without ROIs."""
    n = int(view_get(v, "nrois") or 0)
    if n == 0:
        return None
    names = list(view_get(v, "roiNames"))
    group = view_get(v, "roiGroup")
    in_group = set() if is_empty(group) else {int(x) for x in np.ravel(group)}
    info = [[fix_bad_chars(name), 1 if i in in_group else 0, "type=checkbox"]
            for i, name in enumerate(names, start=1)]
    info += [
        ["all", 0, "type=pushbutton", "callback",
         functools.partial(set_special_group_all, matlab=matlab), "buttonString=all",
         "passParams=1", "callbackArg", (list(names), 1),
         "Set all of the ROIS to be shown in the group"],
        ["none", 0, "type=pushbutton", "callback",
         functools.partial(set_special_group_all, matlab=matlab), "buttonString=none",
         "passParams=1", "callbackArg", (list(names), 0),
         "Set none of the ROIs to be shown in the group"],
        ["begins", "", "type=string", "callback",
         functools.partial(set_special_group_begins_with, matlab=matlab), "passParams=1",
         "callbackArg", list(names), "Set all the ROIs that begin with the letters input"],
        ["contains", "", "type=string", "callback",
         functools.partial(set_special_group_contains, matlab=matlab), "passParams=1",
         "callbackArg", list(names), "Set all the ROIs that contain the letters input"],
    ]
    return info


def group_from_values(roi_names, values) -> list:
    """mrLoadRetGUI.m:2337-2342: the names of the ROIs whose checkbox (fixBadChars of the name)
    is ticked in the dialog's ``values``, in the ROIs' order."""
    out = []
    for name in roi_names:
        x = values.get(fix_bad_chars(name))
        if x is not None and not isinstance(x, str) and np.any(np.asarray(x, dtype=float) != 0):
            out.append(name)
    return out


def _names(v, group) -> list:
    """A script's group as names: names as given, numbers as the ROIs' names."""
    if isinstance(group, str):
        group = [group]
    out = []
    for g in (np.ravel(group).tolist() if isinstance(group, np.ndarray) else list(group)):
        if isinstance(g, str):
            out.append(g)
        else:
            name = view_get(v, "roiName", int(g))
            if name is None:
                raise ValueError(f"(setROIGroup) there is no ROI {g}")
            out.append(name)
    return out


def set_roi_group(v, group=None, *, matlab=False):
    """setROIGroupMenuItem_Callback: the dialog 'Choose ROIs in group' (module docstring), then
    viewSet roiGroup with the names ticked and, unless the ROIs are already shown as a group,
    showROIs 'group perimeter' (when shown with perimeters) or 'group'; the display is redrawn.
    ``group`` (names or ROI numbers) sets the group without the dialog. Nothing happens without
    ROIs (as in MATLAB). Returns the group's names, or None (cancelled, or no ROI)."""
    n = int(view_get(v, "nrois") or 0)
    if n == 0:
        return None
    names = list(view_get(v, "roiNames"))
    if group is None:
        info = set_group_params_info(v, matlab=matlab)
        values = mlr.ui.params_dialog(TITLE, info)
        if values is None:
            return None
        group = group_from_values(names, values)
    else:
        group = _names(v, group)
    view_set(v, "roiGroup", list(group))
    # if the setting is not to show groups, change it to show groups
    show = view_get(v, "showROIs")
    if show not in ("group", "group perimeter"):
        view_set(v, "showROIs", "group perimeter" if "perimeter" in str(show) else "group")
    mlr.refresh_display(view_get(v, "viewNum"))
    return list(group)


def set_roi_group_command(v):
    """ROI > Show > Set Group (setROIGroupMenuItem_Callback): :func:`set_roi_group` with its
    dialog."""
    return set_roi_group(v)
