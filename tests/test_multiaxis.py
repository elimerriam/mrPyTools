"""Tests for gui/multiaxis.py: the geometry of the multi-axis / 3-D display (no Qt)."""

import numpy as np
import pytest

from mrpytools.gui import multiaxis as M
from mrpytools.io.matfile import MatStruct

NR, NC = 5, 7
VOX = (1.5, 2.0, 3.0)
CUR = (4, 6, 8)


def test_display_image_mapping_matches_rot90():
    A = np.arange(NR * NC).reshape(NR, NC)
    D = np.rot90(A, 1)
    assert D.shape == (NC, NR)
    for row in range(1, NC + 1):
        for col in range(1, NR + 1):
            r, c = M.display_to_image((NR, NC), row, col)
            assert D[row - 1, col - 1] == A[r - 1, c - 1]
            back_row, back_col = M.image_to_display((NR, NC), r, c)
            assert (back_row, back_col) == (row, col)


def test_mouse_base_coords_follow_mlrgetmousecoords():
    # MATLAB: axis 1: z = mouseX (column), y = mouseY (row); axis 2: z = column, x = row;
    # axis 3: y = column, x = row; the third coordinate is curCoords
    for k, expect in ((1, lambda r, c: [4, r, c]), (2, lambda r, c: [r, 6, c]), (3, lambda r, c: [r, c, 8])):
        for row, col in ((1, 1), (3, 2), (NC, NR)):
            b = M.mouse_base_coords(k, (NR, NC), row, col, CUR)
            r, c = M.display_to_image((NR, NC), row, col)
            np.testing.assert_array_equal(b, expect(r, c))
    assert M.mouse_base_coords(1, (NR, NC), 0, 1, CUR) is None
    assert M.mouse_base_coords(1, (NR, NC), NC + 1, 1, CUR) is None
    assert M.mouse_base_coords(1, (NR, NC), 1, NR + 1, CUR) is None


@pytest.mark.parametrize("k", [1, 2, 3])
def test_plane_matrix_places_pixels_at_their_base_voxel(k):
    """Pixel (r, c) (1-based) has centre (u, v) = (c - 0.5, r - 0.5) in the Image visual; it must land
    on the base voxel mlrGetMouseCoords reports for that pixel, in the world frame
    X = -vox2*dim2, Y = vox1*dim1, Z = vox3*dim3."""
    W = M.world_matrix(VOX)
    for r, c in ((1, 1), (3, 5), (NR, NC)):
        p = M.plane_matrix(k, CUR, VOX) @ [c - 0.5, r - 0.5, 0, 1]
        dims = np.linalg.solve(W, p)[:3]                         # (dim1, dim2, dim3)
        expect = {1: [4, r, c], 2: [r, 6, c], 3: [r, c, 8]}[k]
        np.testing.assert_allclose(dims, expect)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_plane_matrix_is_invertible(k):
    """vispy's MatrixTransform inverts the matrix as soon as it is set, so a singular one raised
    LinAlgError in the 3-D panel (the GUI tests caught it on 2026-11-24). The image's local z
    (always 0) maps onto the plane's normal, which keeps every pixel where it was."""
    m = M.plane_matrix(k, CUR, VOX)
    assert abs(np.linalg.det(m)) > 1e-9
    np.testing.assert_allclose(np.linalg.inv(m) @ m, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_roi_line_points_agree_with_plane(k):
    # a line point at (row r, column c) in axis units is the centre of pixel (r, c)
    r, c = 3.0, 5.0
    pt = M.world_points(k, CUR, VOX, [r], [c])[:, 0]
    pix = M.plane_matrix(k, CUR, VOX) @ [c - 0.5, r - 0.5, 0, 1]
    np.testing.assert_allclose(pt, pix[:3])


def _part(roi_lines=None):
    img = np.arange(NR * NC * 3, dtype=float).reshape(NR, NC, 3)
    rois = None
    if roi_lines is not None:
        x, y = roi_lines
        rois = [MatStruct(lines=MatStruct(x=np.array(x, float).reshape(2, -1), y=np.array(y, float).reshape(2, -1)), color=np.array([[1.0, 0, 0]]))]
    return MatStruct(img=img, roi=rois)


def test_panel_2d_rotates_image_aspect_and_rois():
    # ROI segment between the centres of pixel (row 2, col 3) and (row 2, col 4): x = column, y = row
    part = _part(([3.0, 4.0], [2.0, 2.0]))
    p = M.panel_2d(part, 3, VOX)                  # axial: rows = dim1 (1.5), columns = dim2 (2.0)
    np.testing.assert_array_equal(p.img, np.rot90(part.img, 1))
    assert p.aspect == (1.0, pytest.approx(2.0 / 1.5))
    (x, y, color), = p.rois
    # displayed pixel of (r=2, c=3): row = NC - c + 1, col = r
    np.testing.assert_allclose(x.ravel(), [2, 2])                 # displayed columns (= image row)
    np.testing.assert_allclose(y.ravel(), [NC - 3 + 1, NC - 4 + 1])
    assert color == (1.0, 0.0, 0.0)
    # the displayed pixel at (y, x) is the unrotated pixel (2, 3)
    np.testing.assert_array_equal(p.img[int(y.ravel()[0]) - 1, int(x.ravel()[0]) - 1], part.img[1, 2])
    # sagittal / coronal use their own in-plane voxel sizes
    assert M.panel_2d(part, 1, VOX).aspect == (1.0, pytest.approx(3.0 / 2.0))   # rows dim2, cols dim3
    assert M.panel_2d(part, 2, VOX).aspect == (1.0, pytest.approx(3.0 / 1.5))   # rows dim1, cols dim3
    assert M.panel_2d(_part(), 3, VOX).rois == []


def test_view_angles_matches_setmlrviewangle():
    assert M.view_angles(215, 23) == (145.0, -23.0, 1)
    az, el, up = M.view_angles(0, 90)
    assert (az, el) == (360.0, pytest.approx(-89.9)) and up == 1
    assert M.view_angles(0, 120)[2] == -1                 # cos(120 deg) < 0: camup [0 0 -1]


def test_layout_positions():
    assert M.PANEL_LAYOUT == {2: (0, 0), 1: (0, 1), 3: (1, 0), "3d": (1, 1)}


def test_plane_3d_segments_are_paired():
    part = _part(([3.0, 4.0], [2.0, 2.0]))
    # two segments; lines.x/y are 2 x n: row 0 = first end points, row 1 = second end points
    part.roi[0].lines.x = np.array([[3.0, 1.0], [4.0, 1.0]])          # columns
    part.roi[0].lines.y = np.array([[2.0, 5.0], [2.0, 6.0]])          # rows
    pl = M.plane_3d(part, 3, CUR, VOX)
    (pos, color), = pl.lines
    assert pos.shape == (4, 3) and color == (1.0, 0.0, 0.0)
    W = M.world_matrix(VOX)
    # segment 1 runs from (row 2, col 3) to (row 2, col 4); axial: dims (row, col, curCoords(3))
    np.testing.assert_allclose(np.linalg.solve(W, np.r_[pos[0], 1])[:3], [2, 3, 8])
    np.testing.assert_allclose(np.linalg.solve(W, np.r_[pos[1], 1])[:3], [2, 4, 8])
    np.testing.assert_allclose(np.linalg.solve(W, np.r_[pos[2], 1])[:3], [5, 1, 8])
    np.testing.assert_allclose(np.linalg.solve(W, np.r_[pos[3], 1])[:3], [6, 1, 8])


# ----------------------------------------------------------------------------------------------
# surface contours on the 2-D panels (render/surfcontours.py; refresh_display mode 1)
# ----------------------------------------------------------------------------------------------
def test_panel_2d_surface_contours_transform_as_roi_lines():
    """A part's surfaceContours (polylines, x = column and y = row of the unrotated image) go to
    the panel exactly as its ROI lines do: the same points give the same displayed coordinates."""
    part = _part(([3.0, 4.0], [2.0, 2.0]))
    xy = np.array([[3.0, 2.0], [4.0, 2.0], [4.0, 5.0]])
    part.surfaceContours = [(xy, (0.9, 0.4, 0.9)), (np.zeros((0, 2)), (0.4, 0.7, 0.9))]
    p = M.panel_2d(part, 3, VOX)
    (cx, cy, rgb), = p.contours                       # (the empty polyline is dropped)
    (rx, ry, _), = p.rois
    assert rgb == (0.9, 0.4, 0.9)
    np.testing.assert_array_equal(cx[:2], rx.ravel())
    np.testing.assert_array_equal(cy[:2], ry.ravel())
    # displayed (row, col) of image point (row 5, col 4): row = NC - 4 + 1, col = 5
    assert (cy[2], cx[2]) == (NC - 4 + 1, 5)
    # the displayed pixel under each point is the unrotated pixel the point is on
    for (x, y), dx, dy in zip(xy, cx, cy):
        np.testing.assert_array_equal(p.img[int(dy) - 1, int(dx) - 1], part.img[int(y) - 1, int(x) - 1])
    assert M.panel_2d(_part(), 3, VOX).contours == []


def test_panel_2d_contours_of_a_multi_axis_display(tmp_path):
    """refresh_display in multi-axis mode 1 gives each part its surface contours; panel_2d puts
    them on the rotated panel -- checked against the geometry, not the transform panel_2d uses:
    each slice is one voxel off the centre of the WM (radius 4) and GM (radius 6) octahedra, so
    their contours are squares whose corners are 3 and 5 voxels out in the plane, on whole
    voxels. The voxel under every corner of the displayed panel (np.rot90 of the part's base
    coordinates, the rotation the panel shows) must be such a corner, in the slice."""
    from _session_factory import make_session
    from mrpytools.core.mlr import close_session
    from mrpytools.core.view import view_set
    from mrpytools.render.display import refresh_display
    from test_surfcontours import CENTRE, octahedron, surface_base, volume_base
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    try:
        view_set(v, "newBase", volume_base())
        wm, tris = octahedron(radius=4.0)
        gm, _ = octahedron(radius=6.0)
        view_set(v, "newBase", surface_base("s", wm, gm, tris))
        view_set(v, "baseMultiDisplayContours", 1, 2)
        view_set(v, "curBase", 1)
        cur = np.array([CENTRE[0] + 1, CENTRE[1] + 1, CENTRE[2] + 1])
        view_set(v, "curCoords", cur)
        view_set(v, "baseMultiAxis", 1)
        out = refresh_display(v)
        for k in (1, 2, 3):
            part = out.parts[k - 1]
            p = M.panel_2d(part, k, (1.0, 1.0, 1.0))
            assert [rgb for _, _, rgb in p.contours] == [(0.9, 0.4, 0.9), (0.4, 0.7, 0.9)]
            shown = np.rot90(np.asarray(part.base.coords)[:, :, :, 0], 1)   # (dim1, dim2, dim3)
            assert shown.shape[:2] == p.img.shape[:2]
            inplane = [d for d in range(3) if d != k - 1]
            for (dx, dy, _), out_by in zip(p.contours, (3.0, 5.0)):
                assert len(dx) == 5 and dx[0] == dx[-1] and dy[0] == dy[-1]     # closed
                corners = set()
                for x, y in zip(dx, dy):
                    assert x == int(x) and y == int(y)
                    voxel = shown[int(y) - 1, int(x) - 1]          # displayed row y, column x
                    assert voxel[k - 1] == cur[k - 1]              # in the slice
                    off = voxel - np.asarray(CENTRE)
                    assert sorted(abs(off[d]) for d in inplane) == [0.0, out_by]
                    corners.add(tuple(off[inplane]))
                assert len(corners) == 4                           # the four corners
    finally:
        close_session()
