"""Edit > Preferences (``mrEditPrefs.m``): the same preference list; changed values are stored
with ``set_pref(..., save=True)`` (the MATLAB ``~/.mrDefaults.mat``, as MATLAB's mrSetPref does)."""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.mrinit import put_on_top_of_list
from ..core.prefs import get_pref, pref_choices, set_pref
from ..io.matfile import is_empty

__all__ = ["PREF_ENTRIES", "edit_prefs", "prefs_dialog_info"]

# (name, description, extra options) in the order of mrEditPrefs.m
PREF_ENTRIES = [
    ("site", "Where you are using this code", ()),
    ("verbose", "Yes if you want to have dialog waitbars, No to have information printed to the terminal", ()),
    ("graphWindow", "How to handle new graph windows when one already exists", ()),
    ("checkParamsConsistency", "Whether to check consistency of analysis and overlay parameters when loading them", ()),
    ("interpMethod", "Type of interpolation to use. Normally this is set to nearest for nearest neighbor interpolation", ()),
    ("corticalDepthBins", "Default number of bins for interpolating volume data to (flat) surfaces.", ()),
    ("multiSliceProjectionMethod", "Method to project data from multiple cortical depths to the 2D image", ()),
    ("colorBlending", "Method to blend multiple overlays: 'Alpha blend' depends on the order of the overlays, 'Additive' does not", ()),
    ("overlayRangeBehaviour", "Behaviour of the overlay 'range' field: Classic (range also sets the colour range) or New", ()),
    ("baseNaNsColor", "How NaNs in the base anatomy should be displayed.", ()),
    ("maxBlocksize", "Size of chunks of data to analyze at a time. If you are running out of memory, set lower.",
     ("minmax=[0 inf]", "incdec=[-10000000 10000000]")),
    ("volumeDirectory", "The directory to default to when you load base anatomy from the Volume directory", ()),
    ("overwritePolicy", "Method to use when analysis is going to overwrite an existing file", ()),
    ("niftiFileExtension", "Nifti file extension, usually .img", ()),
    ("selectedROIColor", "What color to use to draw the selected ROI.", ()),
    ("roiContourWidth", "What line width to use to draw the selected ROI.", ()),
    ("roiCorticalDepthDisplayRatio",
     "Proportion of displayed cortical depths the ROI has to be present at in order to appear on a flat map/surface.",
     ("minmax=[0 1]",)),
    ("roiPolygonMethod",
     "What ends an ROI polygon. With every method its corners can be changed until then -- drag a corner to move "
     "it, drag an edge to pull a new corner out of it, Backspace removes the corner under the pointer --, a "
     "click on the first corner closes the outline, and Return applies it. getpts: a double-click where the last "
     "corner goes, or a right-click, finishes at once. roipoly: they close the outline, which stays to be "
     "adjusted; Return, or a double-click away from the outline, applies it. getptsNoDoubleClick: only Return "
     "finishes. (MATLAB reads the same preference: its roipoly is its own adjustable polygon, its getpts shows no "
     "lines.)", ()),
    ("defaultInterrogators", "A comma separated list that contains interrogators that you can use.", ()),
    ("roiCacheSize", "Size of ROI cache, usually 100.", ("minmax=[0 inf]", "incdec=[-1 1]")),
    ("baseCacheSize", "Size of base image cache.", ("minmax=[0 inf]", "incdec=[-1 1]")),
    ("overlayCacheSize", "Size of overlay image cache.", ("minmax=[0 inf]", "incdec=[-1 1]")),
]


def _is_choice_pref(name):
    ch = pref_choices(name)
    return isinstance(ch, (list, tuple)) and ch and all(isinstance(c, str) for c in ch)


def _interrogators_text():
    system = get_pref("systemInterrogators") or []
    cur = get_pref("defaultInterrogators") or []
    cur = [cur] if isinstance(cur, str) else list(cur)
    return ", ".join(sorted(set(cur) - set(system)))


def prefs_dialog_info():
    """(paramsInfo, defaults) for the preferences dialog."""
    info, defaults = [], {}
    for name, desc, extra in PREF_ENTRIES:
        if name == "defaultInterrogators":
            val = _interrogators_text()
            info.append([name, val, desc])
            defaults[name] = val
        elif _is_choice_pref(name):
            lst = put_on_top_of_list(get_pref(name), list(pref_choices(name)))
            info.append([name, lst, "type=popupmenu", desc])
            defaults[name] = lst[0]
        else:
            val = get_pref(name)
            val = "" if val is None else val
            if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                val = float(val)
            info.append([name, val, desc, *extra])
            defaults[name] = val
    return info, defaults


def edit_prefs(save=True):
    """Show the dialog and store the changed preferences. Returns the dict of changed values (None if cancelled)."""
    info, defaults = prefs_dialog_info()
    params = mlr.params_dialog("Set mrTools preferences", info, defaults, modal=True)
    if params is None:
        return None
    changed = {}
    for name, _, _ in PREF_ENTRIES:
        new = params.get(name)
        if name == "defaultInterrogators":
            names = [t.strip() for t in str(new).split(",") if t.strip()]
            if names == [t.strip() for t in str(defaults[name]).split(",") if t.strip()]:
                continue
            new = names
        elif new == defaults[name]:
            continue
        changed[name] = new
        set_pref(name, new, save=save)
    return changed
