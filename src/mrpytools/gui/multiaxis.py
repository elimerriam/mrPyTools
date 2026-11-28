"""Geometry of mrLoadret's multi-axis / 3D display (``baseMultiAxis`` 1 and 2; notes/02 section 3),
without Qt.

``parts`` are the three ``disp_base`` results of ``refresh_display`` (index k-1 = slice
orientation k: 1 sagittal, 2 coronal, 3 axial). In part k the image has rows = the first and
columns = the second in-plane base dimension (dims {1,2,3} minus k).

2-D panels (refreshMLRDisplay.m:473-481): the image is a texture on a surface seen with
``view(-90,90)`` and ``YDir reverse``: screen right = image row, screen up = image column, which
is ``rot90(img, 1)`` (same as single-axis display at rotate = 90).

3-D panel (:94-146): three textured planes at ``curCoords`` -- a plot/scene3d.py Scene that
gui/mainscene.py's multi_axis_scene builds (axes X = base dim 2, Y = dim 1, Z = dim 3, XDir
reversed, each axis scaled by its own dimension's voxel size: docs/differences.md, "Fixed on
purpose") with the camera of setMLRViewAngle (:func:`view_angles`).

Surface contours (displaySurfaceOnVolume, render/surfcontours.py) are drawn on the 2-D panels
only, as in MATLAB (dispBase draws them into each slice axes; the 3-D panel shows none).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["PANEL_LAYOUT", "Panel2D", "panel_2d", "display_to_image", "image_to_display",
           "mouse_base_coords", "view_angles"]

# (grid row, grid column) of each slice orientation in the 2x2 layout (mlrGuiSet.m:376-440):
# coronal top-left, sagittal top-right, axial bottom-left, 3-D bottom-right.
PANEL_LAYOUT = {2: (0, 0), 1: (0, 1), 3: (1, 0), "3d": (1, 1)}

_INPLANE = {1: (2, 3), 2: (1, 3), 3: (1, 2)}      # (row dim, column dim) of part k (1-based dims)


@dataclass
class Panel2D:
    slice_index: int
    img: np.ndarray                    # rot90(img, 1): what is shown (rows x cols x 3)
    shape: tuple                       # (nr, nc) of the *unrotated* image
    aspect: tuple                      # (sx, sy): pixel width, height of the *displayed* image
    rois: list = field(default_factory=list)   # [(lines x, lines y, rgb)] in displayed pixel units
    # [(x (k,), y (k,), rgb)]: surface contours, polylines (connected in order) in displayed pixel
    # units, transformed as the ROI lines; MATLAB draws them with line's default width (0.5 pt)
    contours: list = field(default_factory=list)


def display_to_image(slice_shape, row, col):
    """Displayed (rotated) pixel (row, col), 1-based -> (r, c) of the unrotated image."""
    nr, nc = slice_shape
    return int(col), int(nc - row + 1)


def image_to_display(slice_shape, r, c):
    """Inverse of :func:`display_to_image` (works on arrays and on line coordinates)."""
    nr, nc = slice_shape
    return nc - np.asarray(c, float) + 1, np.asarray(r, float)      # (row, col)


def mouse_base_coords(slice_index, slice_shape, row, col, cur_coords):
    """mlrGetMouseCoords for the multi-axis slice axes: the base voxel under displayed pixel
    (row, col) of part ``slice_index``. Returns None outside the image."""
    nr, nc = slice_shape
    if not (1 <= row <= nc and 1 <= col <= nr):
        return None
    r, c = display_to_image(slice_shape, row, col)
    x, y, z = (float(t) for t in np.ravel(cur_coords)[:3])
    if slice_index == 1:
        return np.array([x, r, c], float)           # y = row, z = column
    if slice_index == 2:
        return np.array([r, y, c], float)           # x = row, z = column
    return np.array([r, c, z], float)               # x = row, y = column


def _lines_of(roi):
    ln = roi.get("lines") if roi is not None else None
    if ln is None or ln.x is None or np.size(ln.x) == 0:
        return None
    return np.asarray(ln.x, float), np.asarray(ln.y, float)


def panel_2d(part, slice_index, base_vox, base_dims=None) -> Panel2D:
    """One 2-D panel: rotated image, aspect, and ROI segments and surface contours (the part's
    ``surfaceContours``, refresh_display in multi-axis mode 1) in displayed pixel units
    (``x`` = displayed column, ``y`` = displayed row, pixel centres at integers)."""
    img = np.asarray(part.img)
    nr, nc = img.shape[:2]
    vox = np.ravel(base_vox).astype(float)
    r_dim, c_dim = (d - 1 for d in _INPLANE[slice_index])
    # image_aspect with rotate = 0: pixel (column) width / (row) height before rotation
    ar = np.array([vox[r_dim], vox[c_dim]])
    # daspect([ar(1) ar(2) 1]): x axis (image columns) unit is ar(2)/ar(1) times a row unit
    col_len, row_len = ar[1] / ar[0], 1.0
    # after the 270 degree view: screen right = rows (length row_len), up = columns (col_len)
    p = Panel2D(slice_index, np.rot90(img, 1), (nr, nc), (row_len, col_len))
    for roi in (part.roi or []):
        ln = _lines_of(roi)
        if ln is None:
            continue
        cols, rows = ln                                   # MATLAB lines.x = column, lines.y = row
        drow, dcol = image_to_display((nr, nc), rows, cols)
        color = tuple(float(c) for c in np.ravel(roi.color)[:3])
        p.rois.append((dcol, drow, color))                # x = displayed column, y = displayed row
    contours = part.get("surfaceContours") if hasattr(part, "get") else None
    for xy, rgb in (contours or []):
        c = np.asarray(xy, float)
        if c.ndim != 2 or len(c) == 0:
            continue
        # line(c(:,1), c(:,2)): x = column, y = row of the unrotated image, as the ROI lines
        drow, dcol = image_to_display((nr, nc), c[:, 1], c[:, 0])
        p.contours.append((dcol, drow, tuple(float(x) for x in np.ravel(rgb)[:3])))
    return p


def view_angles(rotate_surface, base_tilt):
    """setMLRViewAngle: MATLAB ``view(360-rotateSurface, -baseTilt)`` as (azimuth, elevation, up_z)
    with the tilt nudged off +-90 degrees; ``up_z`` is -1 when ``camup`` is [0 0 -1]."""
    tilt = float(base_tilt)
    if np.fmod(tilt, 180) in (-90.0, 90.0):
        tilt -= 0.1
    return 360.0 - float(rotate_surface), -tilt, (-1 if np.cos(tilt / 180 * np.pi) < 0 else 1)
