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
           "group_info_fields", "roi_info_fields", "show_info", "scan_info", "base_info",
           "overlay_info", "analysis_info", "group_info", "roi_info", "scan_info_stimfile_rows",
           "scan_info_params_rows"]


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
#: scanInfo.m:71: the fields of the associated mat file's params that are not shown (also every
#: field whose lowercased name holds 'groupname', :80)
SCAN_INFO_IGNORED_PARAMS = ("tseriesfiles", "groupname", "description", "filename")


def _flat_cell(x) -> list:
    """cellArray(x,-1) (mrUtilities/MatlabUtilities/cellArray.m:29-41): the elements of a cell
    and of the cells inside it, in order, as one list; a lone value as a one-element list; None
    (viewGet's [] for no value) gives []."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object):
        items = list(x) if isinstance(x, (list, tuple)) else list(x.ravel(order="F"))
        return [y for item in items for y in _flat_cell(item)]
    return [x]


def scan_info_stimfile_rows(v, scan, group) -> list:
    """scanInfo.m:58 and :105-121: the scan's stimfiles (viewGet stimFilename, flattened by
    cellArray(...,-1): those of its original scans for a scan made from others), four to a row
    so that a long concatenation does not fill the dialog -- each row 'stimFilenames<k>' (one
    file) or 'stimFilenames<first>to<last>', the files' last path components joined by ', ', help
    'Names of associated stimfiles'; [] for a scan without stimfiles."""
    from ..core.mlrutil import get_last_dir
    names = [_s_text(x) for x in _flat_cell(_g(v, "stimFilename", scan, group))]
    rows = []
    for first in range(1, len(names) + 1, 4):
        last = min(len(names), first + 3)
        text = ", ".join(get_last_dir(n) for n in names[first - 1:last])
        name = f"stimFilenames{last}" if last == first else f"stimFilenames{first}to{last}"
        rows.append(_ro(name, text, "Names of associated stimfiles"))
    return rows


def _isnumeric(x) -> bool:
    """MATLAB ``isnumeric`` of a value as io/matfile.py reads it: a number or a numeric array
    (MATLAB's [] is None there), not logical, text, cell or struct."""
    if x is None:
        return True
    if isinstance(x, (bool, np.bool_)):
        return False
    if isinstance(x, (int, float, complex, np.number)):
        return True
    return isinstance(x, np.ndarray) and x.dtype.kind in "iufc"


def _ischar(x) -> bool:
    """MATLAB ``ischar``: a text (a char row is a str; a char matrix a '<U1' array)."""
    return isinstance(x, str) or (isinstance(x, np.ndarray) and x.dtype.kind == "U")


def _char_text(x) -> str:
    """A char value as text: a char matrix's rows joined with newlines."""
    if isinstance(x, str):
        return x
    a = np.asarray(x)
    if a.ndim < 2:
        return "".join(a.ravel().tolist())
    return "\n".join("".join(row) for row in a.reshape(a.shape[0], -1).tolist())


def scan_info_params_rows(v, scan, group) -> list:
    """scanInfo.m:70-93 and :136-139: the fields of the ``params`` struct in the scan's
    associated mat file (viewGet 'params': ``<tseries name>.mat`` beside its time series -- a
    motion-compensated, averaged or concatenated scan's), in their order, as rows at the end of
    the dialog with the help 'Parameter from associated mat file': a numeric field as num2str
    writes it, a text field as it is; left out: logical, cell and struct fields, the fields
    tseriesfiles, groupname, description and filename (in any case) and every field whose
    lowercased name holds 'groupname'. [] when there is no such file or it has no ``params``.

    Deviations (MATLAB errors): a ``params`` that is not one struct -- a struct array, whose
    fields MATLAB's ``matfile.params.(f)`` returns as several values, or no struct --, or a mat
    file that cannot be read, gives no rows."""
    from ..io.matfile import MatStructArray
    from ..mlab import num2str
    try:
        mat = view_get(v, "params", scan, group)
    except Exception:  # noqa: BLE001  (an unreadable mat file: no rows; MATLAB's load errors)
        return []
    if mat is None or not isinstance(mat, MatStruct) or "params" not in mat:
        return []
    params = mat["params"]
    if isinstance(params, MatStructArray):
        if len(params) != 1:
            return []
        params = params[0]
    if not isinstance(params, MatStruct):
        return []
    rows = []
    for name in params.keys():
        low = name.lower()
        if low in SCAN_INFO_IGNORED_PARAMS or "groupname" in low:
            continue
        value = params[name]
        if _isnumeric(value):
            if value is None:
                text = ""                                    # (num2str([]))
            elif np.iscomplexobj(value):
                text = str(value)                            # (MATLAB writes '1+2i')
            else:
                try:
                    text = num2str(value)
                except (TypeError, ValueError):
                    text = str(value)
        elif _ischar(value):
            text = _char_text(value)
        else:
            continue
        rows.append(_ro(name, text, "Parameter from associated mat file"))
    return rows


def scan_info_fields(v, scan=None, group=None):
    """scanInfo(scanNum,groupNum,1)'s dialog rows (mrLoadRet/File/scanInfo.m:99-139), in its
    order, with its names and help texts: description, Filename, GroupName, one 'Original<i>'
    row per original scan ('<group>: <file>'), the stimfiles four to a row
    (:func:`scan_info_stimfile_rows`), voxelSize, dims, TR, framePeriod, numVolumes, junkFrames,
    totalJunkedFrames (num2str, 'type=string'), qform, qformCode, sform, sformCode, vol2mag,
    vol2tal, then the fields of the associated mat file's params
    (:func:`scan_info_params_rows`). Every row is read-only ('editable=0'). ``scan`` and
    ``group`` default to the view's current ones (Edit > Scan > Info's)."""
    from ..mlab import num2str
    scan = scan if scan is not None else view_get(v, "curScan")
    group = group if group is not None else view_get(v, "curGroup")
    f = []
    f.append(_ro("description", _g(v, "description", scan, group), "Scan description"))
    f.append(_ro("Filename", _g(v, "tSeriesFile", scan, group), "Name of file"))
    f.append(_ro("GroupName", _g(v, "groupName", group), "Name of group"))
    ofn = _g(v, "originalFilename", scan, group)
    ogn = _g(v, "originalGroupname", scan, group)
    originals = zip([] if ofn is None else as_list(ofn), [] if ogn is None else as_list(ogn))
    for i, (fn, gn) in enumerate(originals, 1):
        f.append(_ro(f"Original{i}", f"{gn}: {fn}",
                     "Name of original group and filename that this scan came from"))
    f.extend(scan_info_stimfile_rows(v, scan, group))
    f.append(_ro("voxelSize", _g(v, "scanVoxelSize", scan, group), "Voxel dimensions in mm"))
    f.append(_ro("dims", _g(v, "scanDims", scan, group), "Dimensions of scan"))
    f.append(_ro("TR", _g(v, "TR", scan, group),
                 "TR. This is retrieved frome the dicom header information."))
    f.append(_ro("framePeriod", _g(v, "framePeriod", scan, group),
                 "Time each volume takes to acquire. Note that this is usually the same as TR, "
                 "except for 3D scans in which this should be number of slices times the TR."))
    f.append(_ro("numVolumes", _g(v, "totalFrames", scan, group), "Number of volumes"))
    f.append(_ro("junkFrames", _g(v, "junkFrames", scan, group), "Number of junk frames"))
    tj = _g(v, "totalJunkedFrames", scan, group)
    f.append(["totalJunkedFrames", "" if tj is None or is_empty(tj) else num2str(tj),
              "type=string", "editable=0",
              "Number of junk frames that have already been discarded from this time series "
              "(this is useful for aligning the volume number of a stimulus set in a stimulus "
              "file with the volumes in the time series)"])
    f.append(_ro("qform", _g(v, "scanQform", scan, group),
                 "Qform matrix specifies the transformation to the scanner coordinate frame"))
    f.append(_ro("qformCode", _g(v, "scanQformCode", scan, group),
                 "If qformCode is 0 it means the qform has never been set."))
    f.append(_ro("sform", _g(v, "scanSform", scan, group),
                 "Sform matrix is set by mrAlign and usually specifies the transformation to the "
                 "volume anatomy"))
    f.append(_ro("sformCode", _g(v, "scanSformCode", scan, group),
                 "If sformCode is 0 it means the sform has never been set and mrLoadRet will use "
                 "the qform to compute the transform to the base anatomy. If mrAlign has been run "
                 "properly, then this value should be set to 1. This value can also be 3 if the "
                 "sform is a transformation to talairach coordinates."))
    f.append(_ro("vol2mag", _g(v, "scanVol2mag", scan, group),
                 "This is the xformation that takes the canonical base that this scan was aligned "
                 "to into magnet coordinates. To set this field, you can use export from mrAlign."))
    f.append(_ro("vol2tal", _g(v, "scanVol2tal", scan, group),
                 "This is the xformation that takes the canonical base that this scan was aligned "
                 "to into talairach coordinates. To set this field, you can export talairach "
                 "coordinates from mrAlign."))
    f.extend(scan_info_params_rows(v, scan, group))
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


# (Edit > Scan / Base Anatomy > Transforms -- sform, scan2base, base2scan -- are MATLAB's editable
# dialogs: edit/transforms.py.)


# ----------------------------------------------------------------------------------------------
# groupInfo's printout (the group form; edit/setstimfile.py prints it, as setStimfile does)
# ----------------------------------------------------------------------------------------------
__all__ += ["group_info_lines"]


def _f_text(x, decimals) -> str:
    """MATLAB ``sprintf('%0.<decimals>f', x)`` of a real scalar (its first element for an
    array): C's %f with MATLAB's 'NaN', 'Inf', '-Inf'; '' for an empty value."""
    if x is None or is_empty(x):
        return ""
    x = float(np.ravel(np.asarray(x, dtype=float))[0])
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return f"{x:.{decimals}f}"


def _i_text(x) -> str:
    """MATLAB ``sprintf('%i', x)`` (mlab.sprintf_i: %e for a value that is not an integer), ''
    for an empty value."""
    from ..mlab import sprintf_i
    return "" if x is None or is_empty(x) else sprintf_i(x)


def _s_text(x) -> str:
    """MATLAB ``sprintf('%s', x)`` of a text: the text; '' for an empty value; anything else as
    num2str writes it (MATLAB would print a number's character code)."""
    from ..mlab import num2str
    if isinstance(x, str):
        return x
    if x is None or is_empty(x):
        return ""
    try:
        return num2str(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        return str(x)


def _num2str_text(x) -> str:
    """MATLAB ``num2str(x)`` of a number or vector (mlab.num2str), '' for an empty value."""
    from ..mlab import num2str
    if x is None or is_empty(x):
        return ""
    return num2str(np.asarray(x, dtype=float))


def _three(x) -> list:
    """The first three elements of a vector (voxel size, dims), None for those it lacks."""
    a = [] if x is None or is_empty(x) else list(np.ravel(np.asarray(x, dtype=float)))
    return (a + [None, None, None])[:3]


def group_info_lines(v, group=None, verbose=0) -> list:
    """What MATLAB's ``groupInfo(groupNum)`` / ``groupInfo('Raw')`` / ``groupInfo(group,1)``
    prints (mrLoadRet/File/groupInfo.m:85-153), one string per line: for each scan of the group
    ``<n>: <description>``, ``   Filename: <file> GroupName: <group>``, a line per original file
    (``   Original Filename: <file> Group: <group>``) and per stimfile (``   StimFilename:
    <path in Etc>``; each of a nested cell's too), ``   junkFrames=[<num2str>]
    totalJunkedFrames=[<num2str>]`` and ``   voxelSize=[%0.1f %0.1f %0.1f] TR=%0.4f Dims: [%i
    %i %i] Volumes=%i`` (the frame period; the total frames); with ``verbose`` >= 1 the scan's
    sform: ``   scanSform:`` and its four rows (``   %0.3f %0.3f %0.3f %0.3f``), or ``
    scanSform: []``. ``group``: a number or a name (default: the view's current group); an
    unknown name gives viewGet's own message and groupInfo's, ``['(viewGet) Could not find
    group: <name>', '(groupInfo): No group <name>']`` (MATLAB's viewGet 'groupNum' prints the
    first, viewGet.m, before groupInfo.m:89 prints the second: recorded by setstimfile_check,
    2026-12-05), and a number out of range ``['(groupInfo): No group number <n>']``, as MATLAB
    prints them. Nothing is printed here
    (setStimfile prints the lines: edit/setstimfile.py); :func:`group_info_fields` is the dialog
    form (groupInfo's dispDialog).

    Not ported: groupInfo without a group (the session's summary with each group's disk usage
    from du), its return value (the struct of the scans' values) and its check that the current
    folder is the session's (groupInfo.m:35-40: the view names the session here). An empty value
    prints as nothing. For an empty text (a description '') that is what MATLAB's sprintf prints
    too: '%s' takes the '' and writes nothing. An empty number MATLAB's sprintf skips instead, so
    the values after it would move one conversion to the left (an empty frame period would put
    the first dimension after 'TR='), and ``scanVoxelSize(1)`` of an empty voxel size errors; no
    scan mrInit makes lacks one."""
    if group is None:
        group = view_get(v, "curGroup")
    if isinstance(group, str):
        name = group
        # (the name looked up without viewGet 'groupNum', whose own message for an unknown
        #  group would go to the log as well: it is the first line returned instead)
        names = [str(n) for n in (view_get(v, "groupNames") or [])]
        if name not in names:
            return [f"(viewGet) Could not find group: {name}", f"(groupInfo): No group {name}"]
        group = names.index(name) + 1
    g = float(np.ravel(np.asarray(group, dtype=float))[0])
    if g < 1 or g > int(view_get(v, "numberOfGroups") or 0):
        return [f"(groupInfo): No group number {_i_text(g)}"]
    g = int(g)
    from ..mlab import as_cell_items, iscell
    group_name = _s_text(view_get(v, "groupName", g))
    lines = []
    for s in range(1, int(view_get(v, "numberOfScans", g) or 0) + 1):
        lines.append(f"{s}: {_s_text(view_get(v, 'description', s, g))}")
        lines.append(f"   Filename: {_s_text(view_get(v, 'tSeriesFile', s, g))} "
                     f"GroupName: {group_name}")
        originals = as_cell_items(view_get(v, "originalFilename", s, g))
        original_groups = as_cell_items(view_get(v, "originalGroupname", s, g))
        for i, f in enumerate(originals):
            gn = original_groups[i] if i < len(original_groups) else ""
            lines.append(f"   Original Filename: {_s_text(f)} Group: {_s_text(gn)}")
        for item in as_cell_items(view_get(v, "stimFilename", s, g)):
            for f in (as_cell_items(item) if iscell(item) else [item]):
                lines.append(f"   StimFilename: {_s_text(f)}")
        lines.append(f"   junkFrames=[{_num2str_text(view_get(v, 'junkFrames', s, g))}] "
                     "totalJunkedFrames="
                     f"[{_num2str_text(view_get(v, 'totalJunkedFrames', s, g))}]")
        vs = _three(view_get(v, "scanVoxelSize", s, g))
        dims = _three(view_get(v, "scanDims", s, g))
        lines.append(f"   voxelSize=[{_f_text(vs[0], 1)} {_f_text(vs[1], 1)} {_f_text(vs[2], 1)}]"
                     f" TR={_f_text(view_get(v, 'framePeriod', s, g), 4)} Dims: [{_i_text(dims[0])}"
                     f" {_i_text(dims[1])} {_i_text(dims[2])}] "
                     f"Volumes={_i_text(view_get(v, 'totalFrames', s, g))}")
        if verbose >= 1:
            sform = view_get(v, "scanSform", s, g)
            if sform is None or is_empty(sform):
                lines.append("   scanSform: []")
            else:
                m = np.asarray(sform, dtype=float)
                lines.append("   scanSform:")
                for i in range(4):
                    lines.append("   " + " ".join(_f_text(m[i, j], 3) for j in range(4)))
    return lines
