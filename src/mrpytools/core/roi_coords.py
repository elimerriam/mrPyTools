"""``ROI/getROICoordinates.m``: ROI voxels in scan (or base) coordinates.

Only the forms the GUI needs are ported: ``roiNum`` is the 1-based number of a ROI loaded in the
view (MATLAB also accepts a name, a file name or a struct; those load/add the ROI to a copy of the
view first, which only matters for finding its number).
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import is_empty
from ..render.imgproc import mround
from ..render.rois import xform_roi_coords
from .view import view_get

__all__ = ["get_roi_coordinates"]


def get_roi_coordinates(v, roi_num, scan_num=None, group_num=None, *, straight_xform=False,
                        base_num=None):
    """``[scanCoords, scan2roi] = getROICoordinates(view,roiNum,scanNum,groupNum,...)``.

    Returns ``(coords, scan2roi)``: ``coords`` is ``3 x N`` (1-based, unique, sorted by x then y
    then z, only voxels inside the scan) or None; ``scan2roi`` is the 4x4 transform or None.
    ``scan_num=0`` returns coordinates in the base's coordinates (``base_num`` default: current
    base)."""
    if isinstance(roi_num, str):
        roi_num = view_get(v, "roiNum", roi_num)
        if is_empty(roi_num):
            return None, None
    if scan_num is None:
        scan_num = view_get(v, "currentScan") if base_num is None else 0

    roi_vox = view_get(v, "roiVoxelSize", roi_num)
    roi_coords = view_get(v, "roiCoords", roi_num)
    if is_empty(roi_coords):
        return None, None
    roi_coords = np.asarray(roi_coords, dtype=float)
    if roi_coords.shape[0] == 3:
        roi_coords = np.vstack([roi_coords, np.ones(roi_coords.shape[1])])

    if scan_num:
        if group_num is None:
            group_num = view_get(v, "currentGroup")
        scan2roi = view_get(v, "scan2roi", roi_num, scan_num, group_num)
        scan_vox = view_get(v, "scanVoxelSize", scan_num, group_num)
    else:
        if base_num is None:
            base_num = view_get(v, "curBase")
        scan2roi = view_get(v, "base2roi", roi_num, base_num)
        scan_vox = view_get(v, "baseVoxelSize", base_num)
    if is_empty(scan2roi):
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
