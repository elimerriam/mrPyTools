"""``ROI/getROICoordinates.m`` and ``ROI/getROICoordinatesMatching.m``: ROI voxels in scan (or
base) coordinates.

:func:`get_roi_coordinates` takes the ROI as the 1-based number or the name of an ROI loaded in
the view, or as an ROI struct. MATLAB also loads a name that is not loaded from the ROI
directory (loadROI); here such a name gives no coordinates. For a struct MATLAB installs the
struct in the view (viewSet newROI with replaceDuplicates, which replaces a loaded ROI of the same
name and is written into MLR.views) and then works on the installed ROI; here the coordinates are
computed from isroi's normalized copy of the struct -- the same numbers, but for a struct named
with one character (below) -- and the view is never changed (the user's decision of 2026-12-05
for loadROITSeries; docs/differences.md, "loadROITSeries").

MATLAB's messages ('(getROICoordinates) Invalid ROI passed in', '(getRoiCoordinates) No xform
available' -- the case as in the source) are printed only with ``messages=True``, which
loadROITSeries and :func:`get_roi_coordinates_matching` pass; the GUI's many other callers stay
quiet, as before.

A struct whose name is one character ('a') is a data error in MATLAB: after installing it,
getROICoordinates looks its number up by name (viewGet roiNum), which takes a one-character name
as its character code (isscalar: 'a' is 97, no such ROI unless the view holds 97), and getRoiNum
then falls back to the view's *current* ROI -- its voxels come back (in the GUI), or none (a
script's view has no current ROI). Here the struct's own voxels; ``matlab=True`` reproduces
MATLAB (:func:`_matlab_one_character`; docs/differences.md, "loadROITSeries").
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import MatStruct, as_list, is_empty
from ..mlab import mround, sprintf_i
from ..render.rois import xform_roi_coords
from .view import view_get

__all__ = ["get_roi_coordinates", "get_roi_coordinates_matching", "getROICoordinates",
           "getROICoordinatesMatching"]


def _quiet(msg):
    pass


def _say(messages):
    if not messages:
        return _quiet
    from .mlr import mlr
    return mlr.disp


def _int_or_none(x):
    """A scalar's integer value, or None (empty, several values, not an integer, NaN)."""
    if x is None or is_empty(x) or isinstance(x, str) or np.size(x) != 1:
        return None
    f = float(np.ravel(np.asarray(x, dtype=float))[0])
    return int(f) if np.isfinite(f) and f == int(f) else None


def _group_index(v, group_num):
    """A group given by number or name as its number, or None (unknown)."""
    if isinstance(group_num, str):
        return view_get(v, "groupNum", group_num)
    return _int_or_none(group_num)


def _struct_scan2roi(v, roi, scan_num, group_num):
    """viewGet(view,'scan2roi',roiNum,scanNum,groupNum) for the struct ``roi`` (isroi's copy):
    its xform, sformCode, vol2mag and vol2tal against the scan's; None where viewGet returns []
    (no such scan: ``(nscans >= s) && (s > 0)``)."""
    from . import xforms
    from .mlr import mlr
    g = _group_index(v, group_num)
    s = _int_or_none(scan_num)
    if g is None or s is None or not 1 <= g <= len(mlr.groups):
        return None
    nscans = view_get(v, "nScans", g)
    if not nscans or not 1 <= s <= int(nscans):
        return None
    return xforms.scan2roi(roi, mlr.groups[g - 1].scanParams[s - 1])


def _struct_base2roi(v, roi, base_num):
    """viewGet(view,'base2roi',roiNum,baseNum) for the struct ``roi``; None without that base."""
    from . import xforms
    b = _int_or_none(base_num)
    n = view_get(v, "numBase") or 0
    if b is None or not 1 <= b <= int(n):
        return None
    q = view_get(v, "baseQform")               # the current base's qform, as viewGet's case
    return xforms.base2roi(roi, view_get(v, "baseVolume", b),
                           cur_base_qform=np.zeros((0, 0)) if q is None else q)


def _matlab_one_character(v, roi):
    """The ROI whose voxels MATLAB's getROICoordinates reads for the struct ``roi`` (isroi's
    copy) named with one character (``matlab=True``): getROICoordinates.m:63 installs it --
    viewSet newROI with replaceDuplicates: in place of the loaded ROI of that name, else at the
    end of the list -- and :64 looks its number up by name; viewGet roiNum's isscalar branch
    takes the name as its character code (viewGet.m:2406-2411), the number of an ROI only in a
    list that long, else [], and every viewGet of [] falls back to the current ROI (getRoiNum,
    viewGet.m:4760-4762). Returns that ROI (the struct itself where it took the current ROI's
    place), or None (no current ROI: MATLAB's empty coordinates, n = 0). With several ROIs
    selected the first (MATLAB reads its voxel size and coordinates, then fails in viewGet
    scan2roi on the vector). The view is not changed."""
    rois = [] if is_empty(v.s.ROIs) else list(as_list(v.s.ROIs))
    same = [i for i, r in enumerate(rois) if r.get("name") == roi.name]
    for i in same:
        rois[i] = roi
    if not same:
        rois.append(roi)
    code = ord(roi.name)
    if code <= len(rois):                       # (ROIname >= 1) && (ROIname <= nROIs)
        return rois[code - 1]
    cur = view_get(v, "currentROI")
    if cur is None or is_empty(cur):
        return None
    r = np.ravel(np.asarray(cur, dtype=float))
    if not np.all((r > 0) & (r <= len(rois))):  # (if r & (r > 0) & (r <= n))
        return None
    return rois[int(r[0]) - 1]


def get_roi_coordinates(v, roi_num, scan_num=None, group_num=None, *, straight_xform=False,
                        base_num=None, messages=False, matlab=False):
    """``[scanCoords, scan2roi] = getROICoordinates(view,roiNum,scanNum,groupNum,...)``.

    ``roi_num``: the number or name of an ROI loaded in the view, or an ROI struct (module
    docstring: never installed in the view). Returns ``(coords, scan2roi)``: ``coords`` is
    ``3 x N`` (1-based, unique, sorted by x then y then z, only voxels inside the scan: ``3 x 0``
    when none is) or None (no coordinates, an invalid struct, no transform); ``scan2roi`` is the
    4x4 transform or None. ``scan_num=0`` returns coordinates in the base's coordinates
    (``base_num`` default: current base); ``group_num`` a number or a name (default: current
    group). ``straight_xform``: ``round(inv(scan2roi)*coords)`` instead of xformROIcoords'
    supersampling. ``messages``: print MATLAB's messages (module docstring). ``matlab``: a
    struct named with one character gives the voxels MATLAB reads, the current ROI's (module
    docstring)."""
    say = _say(messages)
    roi = None
    if isinstance(roi_num, MatStruct):
        from .validate import isroi
        tf, roi = isroi(roi_num)
        if not tf:
            say("(getROICoordinates) Invalid ROI passed in")
            return None, None
        name = roi.get("name")
        if matlab and isinstance(name, str) and len(name) == 1:
            roi = _matlab_one_character(v, roi)
            if roi is None:
                return None, None
    elif isinstance(roi_num, str):
        roi_num = view_get(v, "roiNum", roi_num)
        if is_empty(roi_num):
            return None, None
    if scan_num is None:
        scan_num = view_get(v, "currentScan") if base_num is None else 0

    if roi is not None:
        roi_vox, roi_coords = roi.get("voxelSize"), roi.get("coords")
    else:
        roi_vox = view_get(v, "roiVoxelSize", roi_num)
        roi_coords = view_get(v, "roiCoords", roi_num)
    if is_empty(roi_coords):
        return None, None
    roi_coords = np.asarray(roi_coords, dtype=float)
    if roi_coords.shape[0] == 3:
        roi_coords = np.vstack([roi_coords, np.ones(roi_coords.shape[1])])

    if scan_num:
        if group_num is None or is_empty(group_num):
            group_num = view_get(v, "currentGroup")
        if roi is not None:
            scan2roi = _struct_scan2roi(v, roi, scan_num, group_num)
        else:
            scan2roi = view_get(v, "scan2roi", roi_num, scan_num, group_num)
        scan_vox = view_get(v, "scanVoxelSize", scan_num, group_num) \
            if scan2roi is not None else None
    else:
        if base_num is None:
            base_num = view_get(v, "curBase")
        if roi is not None:
            scan2roi = _struct_base2roi(v, roi, base_num)
        else:
            scan2roi = view_get(v, "base2roi", roi_num, base_num)
        scan_vox = view_get(v, "baseVoxelSize", base_num) if scan2roi is not None else None
    if is_empty(scan2roi):
        say("(getRoiCoordinates) No xform available")
        return None, None
    scan2roi = np.asarray(scan2roi, dtype=float)

    inv = np.linalg.inv(scan2roi)
    if not straight_xform:
        coords = xform_roi_coords(roi_coords, inv, roi_vox, scan_vox)
        coords = None if coords is None else mround(coords)
    else:
        coords = mround(inv @ roi_coords)
    if coords is not None and coords.size:
        coords = np.unique(coords.T, axis=0).T          # unique(...,'rows')'
        coords = coords[:3]
    else:
        coords = None

    if coords is not None and scan_num:
        dims = np.ravel(view_get(v, "scanDims", scan_num, group_num)).astype(float)
        ok = np.all((coords >= 1) & (coords <= dims[:3, None]), axis=0)
        coords = coords[:, ok]
    return coords, scan2roi


def get_roi_coordinates_matching(v, roi, scan_num, match_scan_num, group_num=None,
                                 match_group_num=None, *, matlab=False):
    """``scanCoords = getROICoordinatesMatching(v,roiNum,scanNum,matchScanNum,<groupNum>,
    <matchGroupNum>)`` (Justin Gardner, 01/21/09).

    MATLAB's help: "This gets the rois scan coordinates for the scanNum/groupNum. It does this in
    a special way. It first gets the scan coordinates of the roi for the
    matchScanNum/matchGroupNum. It then finds the corresponding coordinate for each one of these
    coordinates in the scanNum. This is done so that the roi for the scanNum has exactly the same
    voxels as the matchScanNum roi. This can be useful for classification protocols in which you
    want to have the same voxels from different sessions. If matchGroupNum is not specified it is
    assumed to be the same as the groupNum. This would usually be run on two scans that have been
    imported from different sessions."

    ``roi``: the number or name of an ROI loaded in the view, or an ROI struct (never installed
    in the view: :func:`get_roi_coordinates`). ``group_num`` default: the current group;
    ``match_group_num`` default: ``group_num`` (each a number or a name). Returns ``(coords,
    None)`` -- MATLAB's second output, scan2roi, is always [] ("this should later add the correct
    xform ... just set to empty for now") --: ``coords`` is ``4 x n``, the homogeneous row of
    ones kept, one column per voxel of the ROI in the match scan (getROICoordinates' voxels,
    computed with its default supersampling: straightXform is not passed on), each that voxel's
    position in the target scan, ``round(scan2scan * [x; y; z; 1])``, in the same order. As
    MATLAB's: the columns are not checked against the target scan's dimensions (a voxel can map
    outside it) and are not made unique (two match voxels can map to one target voxel). None
    when the ROI has no voxel in the match scan.

    Prints, as MATLAB, getROICoordinates' messages for the match scan, then
    ``(getROICoordinatesMatching) Matching <group>:<scan> ROI coordinates to
    <matchGroup>:<matchScan>``. MATLAB fails (``[] * coords``) when the target scan does not
    exist and the ROI has voxels in the match scan: here a ValueError says so. ``matlab``: as
    :func:`get_roi_coordinates`' (a struct named with one character)."""
    from .mlr import mlr
    if group_num is None or is_empty(group_num):
        group_num = view_get(v, "currentGroup")
    if match_group_num is None or is_empty(match_group_num):
        match_group_num = group_num
    match, _ = get_roi_coordinates(v, roi, match_scan_num, match_group_num, messages=True,
                                   matlab=matlab)
    if match is not None and match.shape[0] == 3:
        match = np.vstack([match, np.ones((1, match.shape[1]))])
    scan2scan = view_get(v, "scan2scan", match_scan_num, match_group_num, scan_num, group_num)
    mlr.disp("(getROICoordinatesMatching) Matching %s:%s ROI coordinates to %s:%s" % (
        view_get(v, "groupName", group_num), sprintf_i(scan_num),
        view_get(v, "groupName", match_group_num), sprintf_i(match_scan_num)))
    if match is None or match.shape[1] == 0:
        return None, None
    if is_empty(scan2scan):
        raise ValueError("(getROICoordinatesMatching) No transform from scan %s of group %s to "
                         "scan %s of group %s (MATLAB: an error in the product scan2scan*coords)"
                         % (sprintf_i(match_scan_num), view_get(v, "groupName", match_group_num),
                            sprintf_i(scan_num), view_get(v, "groupName", group_num)))
    # (MATLAB's loop takes one column at a time: round(scan2scan*matchScanCoords(:,voxNum)))
    s2s = np.asarray(scan2scan, dtype=float)
    coords = np.column_stack([mround(s2s @ match[:, k]) for k in range(match.shape[1])])
    return coords, None


#: MATLAB's names
getROICoordinates = get_roi_coordinates
getROICoordinatesMatching = get_roi_coordinates_matching
