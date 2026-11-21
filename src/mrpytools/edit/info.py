"""Info dialogs of the Edit menu: ``scanInfo``, ``baseInfo``, ``overlayInfo``, analysis info
(mrLoadRetGUI EditAnalysisInfoMenuItem), ``groupInfo`` and ROI info. Each builds a list of
read-only parameters (``editable=0``) and shows it with ``mlr.params_dialog``; the ``*_fields``
functions return the list so it can be tested without a GUI."""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import MatStruct, as_list, is_empty

__all__ = ["scan_info_fields", "base_info_fields", "overlay_info_fields", "analysis_info_fields",
           "group_info_fields", "roi_info_fields", "show_info", "scan_info", "base_info", "overlay_info",
           "analysis_info", "group_info", "roi_info"]


def _g(v, *args):
    """viewGet that gives None for parameters that are not ported / not available."""
    try:
        return view_get(v, *args)
    except (NotImplementedError, KeyError, IndexError, AttributeError, TypeError, ValueError):
        return None


def _ro(name, value, desc=""):
    """A read-only entry; non-displayable values become text."""
    if isinstance(value, (MatStruct,)) or value is None:
        value = "" if value is None else "(struct)"
    elif isinstance(value, np.ndarray) and (value.dtype == object or value.ndim > 2):
        value = str(value.tolist())
    elif isinstance(value, (list, tuple)):
        value = ", ".join(str(x) for x in value)
    elif isinstance(value, np.ndarray) and value.size == 0:
        value = ""
    return [name, value, "editable=0"] + ([desc] if desc else [])


def show_info(title, fields):
    """Show a read-only parameter list (closes with OK)."""
    mlr.params_dialog(title, fields, None, modal=True)
    return fields


# ----------------------------------------------------------------------------------------------
def scan_info_fields(v, scan=None, group=None):
    scan = scan if scan is not None else view_get(v, "curScan")
    group = group if group is not None else view_get(v, "curGroup")
    f = []
    f.append(_ro("description", _g(v, "description", scan, group), "Scan description"))
    f.append(_ro("Filename", _g(v, "tSeriesFile", scan, group), "Name of file"))
    f.append(_ro("GroupName", _g(v, "groupName", group), "Name of group"))
    ofn = _g(v, "originalFilename", scan, group)
    ogn = _g(v, "originalGroupname", scan, group)
    for i, (fn, gn) in enumerate(zip(as_list(ofn) if ofn is not None else [], as_list(ogn) if ogn is not None else []), 1):
        f.append(_ro(f"Original{i}", f"{gn}: {fn}", "Name of original group and filename that this scan came from"))
    f.append(_ro("voxelSize", _g(v, "scanVoxelSize", scan, group), "Voxel dimensions in mm"))
    f.append(_ro("dims", _g(v, "scanDims", scan, group), "Dimensions of scan"))
    f.append(_ro("TR", _g(v, "TR", scan, group), "TR. This is retrieved from the dicom header information."))
    f.append(_ro("framePeriod", _g(v, "framePeriod", scan, group), "Time each volume takes to acquire."))
    f.append(_ro("numVolumes", _g(v, "totalFrames", scan, group), "Number of volumes"))
    f.append(_ro("junkFrames", _g(v, "junkFrames", scan, group), "Number of junk frames"))
    tj = _g(v, "totalJunkedFrames", scan, group)
    f.append(_ro("totalJunkedFrames", "" if tj is None else str(np.ravel(tj).tolist() if np.size(tj) else ""),
                 "Number of junk frames that have already been discarded from this time series"))
    f.append(_ro("qform", _g(v, "scanQform", scan, group), "Qform matrix: transformation to the scanner coordinate frame"))
    f.append(_ro("qformCode", _g(v, "scanQformCode", scan, group), "0: the qform has never been set"))
    f.append(_ro("sform", _g(v, "scanSform", scan, group), "Sform matrix, set by mrAlign: transformation to the volume anatomy"))
    f.append(_ro("sformCode", _g(v, "scanSformCode", scan, group), "0: the sform has never been set"))
    f.append(_ro("vol2mag", _g(v, "scanVol2mag", scan, group), "Canonical base -> magnet coordinates"))
    f.append(_ro("vol2tal", _g(v, "scanVol2tal", scan, group), "Canonical base -> talairach coordinates"))
    return f


def base_info_fields(v):
    f = []
    f.append(_ro("baseName", _g(v, "baseName"), "The name of the base anatomy"))
    f.append(_ro("voxelSize", _g(v, "baseVoxelSize"), "Voxel dimensions in mm"))
    f.append(_ro("baseDim", _g(v, "baseDims"), "Dimensions of base anatomy"))
    f.append(_ro("qform", _g(v, "baseQform"), "Qform matrix: transformation to the scanner coordinate frame"))
    f.append(_ro("sform", _g(v, "baseSform"), "Sform matrix, set by mrAlign"))
    f.append(_ro("sform_code", _g(v, "baseSformCode"), "0 if the sform has never been set; 1 magnet; 3 talairach"))
    f.append(_ro("vol2mag", _g(v, "baseVol2mag"), "Canonical base -> magnet coordinates"))
    f.append(_ro("vol2tal", _g(v, "baseVol2tal"), "Canonical base -> talairach coordinates"))
    f.append(_ro("clip", _g(v, "baseClip"), "Clip values for display"))
    f.append(_ro("range", _g(v, "baseRange"), "Range of values in anatomy image"))
    f.append(_ro("gamma", _g(v, "baseGamma"), "Gamma for display"))
    base_type = _g(v, "baseType")
    f.append(_ro("baseType", base_type, "Type of base. 0 = inplane. 1 = flat. 2 = surface"))
    f.append(_ro("baseAlpha", _g(v, "baseAlpha"), "Alpha value with which this base will be drawn"))
    f.append(_ro("baseDisplayOverlay", _g(v, "baseDisplayOverlay"), "Whether this base will display overlays"))
    f.append(_ro("baseMultiDisplay", _g(v, "baseMultiDisplay"), "Whether this base is shown together with other bases"))
    cm = _g(v, "baseCoordMap")
    if base_type == 1 and cm is not None:
        for k, d in (("path", "Directory from which this flat map was originally created"),
                     ("flatFileName", "Name of the off file of this flat map"),
                     ("innerCoordsFileName", "Inner mesh (gray matter)"), ("outerCoordsFileName", "Outer mesh (white matter)"),
                     ("curvFileName", "Curvature file"), ("anatFileName", "Anatomy file the xform was taken from")):
            f.append(_ro(k, cm.get(k), d))
    if base_type == 2 and cm is not None:
        for k, d in (("path", "Directory from which this surface was created"), ("innerSurfaceFileName", "Inner surface"),
                     ("innerCoordsFileName", "Inner surface coordinates"), ("outerSurfaceFileName", "Outer surface"),
                     ("outerCoordsFileName", "Outer surface coordinates"), ("curvFileName", "Curvature file"),
                     ("anatFileName", "Anatomy file the xform was taken from")):
            f.append(_ro(k, cm.get(k), d))
    return f


def overlay_info_fields(v):
    o = _g(v, "overlay")
    if o is None:
        return []
    return [_ro(k, o[k]) for k in o.keys() if k not in ("colormap", "data", "params")]


def analysis_info_fields(v):
    cur = _g(v, "curAnalysis")
    if is_empty(cur):
        return []
    a = _g(v, "analysis", cur)
    f = [_ro(k, a[k]) for k in a.keys() if k not in ("d", "overlays", "params", "curOverlay")]
    if "d" in a and not is_empty(a.d):
        have = [i + 1 for i, d in enumerate(as_list(a.d)) if not is_empty(d)]
        f.append(_ro("dScans", " ".join(str(i) for i in have), "Scans that d structure exists for"))
    for n, o in enumerate(as_list(a.overlays) if not is_empty(a.overlays) else [], 1):
        have = [i + 1 for i, d in enumerate(as_list(o.data)) if not is_empty(d)] if not is_empty(o.data) else []
        f.append(_ro(f"overlay{n}", o.name, f"Name of overlay {n}"))
        f.append(_ro(f"overlay{n}Scans", " ".join(str(i) for i in have), f"Scans that overlay {o.name} exists for"))
    return f


def group_info_fields(v, group=None):
    group = group if group is not None else view_get(v, "curGroup")
    f = []
    for s in range(1, int(_g(v, "numberOfScans", group) or 0) + 1):
        d = _g(v, "description", s, group)
        n = _g(v, "totalFrames", s, group)
        f.append(_ro("Scan%02i" % s, f"{d}: {int(n) if n is not None else '?'} volumes"))
    return f


def roi_info_fields(v, roi_num=None):
    from ..roi.commands import roi_info_text
    return [_ro(line.split(": ", 1)[0], line.split(": ", 1)[1] if ": " in line else "")
            for line in roi_info_text(v, roi_num).split("\n")]


def _show(title, fields):
    if fields:
        show_info(title, fields)
    return fields


def scan_info(v):
    return _show("Scan info", scan_info_fields(v))


def base_info(v):
    return _show("Base anatomy information", base_info_fields(v))


def overlay_info(v):
    return _show("Overlay Info", overlay_info_fields(v))


def analysis_info(v):
    return _show("Analysis Info", analysis_info_fields(v))


def group_info(v):
    return _show("groupInfo", group_info_fields(v))


def roi_info(v):
    return _show("ROI Info", roi_info_fields(v))


def transform_fields(v, which):
    """Edit > Scan/Base Anatomy > Transforms (read-only display): ``which`` in 'scan sform', 'scan2base',
    'base sform', 'base2scan'."""
    getters = {"scan sform": ("sform", lambda: _g(v, "scanSform"), "The scan's sform (set by mrAlign)"),
               "scan2base": ("scan2base", lambda: _g(v, "scan2base"), "Transform from scan to base coordinates"),
               "base sform": ("sform", lambda: _g(v, "baseSform"), "The base anatomy's sform (set by mrAlign)"),
               "base2scan": ("base2scan", lambda: _g(v, "base2scan"), "Transform from base to scan coordinates")}
    name, get, desc = getters[which]
    m = get()
    return [_ro(name, m if m is not None else "", desc)]


def show_transform(v, which):
    return _show(f"Transform: {which}", transform_fields(v, which))
