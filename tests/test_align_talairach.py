"""Tests for mrAlign's Talairach tool (align/talairach.py: talairach.m and mrAlignGUI.m's
setTalXform_Callback).

The views, the click -> point mapping, the controls' handler, the straighten rotations, the plane
and the vol2tal arithmetic are compared with literal transcriptions of the MATLAB code written
here (dispVolumeSlice with sub2ind and flipud(slice'), mouseDownHandler, getRotMatrix,
calcACPCSliceCoords, setTalXform_Callback's pinv arithmetic) and with warpAffine3 itself
(analysis/registration.py). Files are written only into tmp_path copies; set_tal_xform refuses in
read-only mode. The MATLAB comparison is tests/test_align_display_reference.py
(validation/mraligndisplay_check.m)."""

import glob
import math
import os
import shutil

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools import mlab
from mrpytools.align import talairach as T
from mrpytools.align.state import new_state
from mrpytools.analysis.registration import warp_affine3
from mrpytools.core.validate import isbase
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, is_empty

LPI = np.array([[1.0, 0, 0, -12], [0, 1, 0, -14], [0, 0, 1, -10], [0, 0, 0, 1]])
#: mrTools calls it RAI (mlrImageGetAxisLabels: the side each axis comes from)
RAI = np.array([[-1.0, 0, 0, 12], [0, -1, 0, 14], [0, 0, 1, -10], [0, 0, 0, 1]])


def _write(path, data, qform=LPI):
    h = MatStruct()
    h.qform44 = np.asarray(qform, dtype=float)
    h.qform_code = 1.0
    h = nifti.create_header(h, data)
    nifti.write_nifti(str(path), data, h)
    return str(path)


def _volume(shape=(24, 28, 20), seed=1):
    rng = np.random.default_rng(seed)
    return np.round(rng.random(shape) * 100, 3)


@pytest.fixture(autouse=True)
def _no_open_tool():
    yield
    t = T.current_tool()
    if t is not None:
        t.close()


@pytest.fixture
def volfile(tmp_path):
    return _write(tmp_path / "vol.nii", _volume())


def _open(path, **kw):
    done = []
    tool = T.talairach(path, on_done=done.append, **kw)
    return tool, done


# ==============================================================================================
# literal transcriptions
# ==============================================================================================
def _ml_round(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _ml_get_rot_matrix(point1, point2, plane):
    if plane == "xy":
        opposite = point1[0] - point2[0]
        adjacent = point1[1] - point2[1]
    elif plane == "yz":
        opposite = point1[2] - point2[2]
        adjacent = point1[1] - point2[1]
    else:
        opposite = point1[0] - point2[0]
        adjacent = point1[2] - point2[2]
    hypotenuse = math.sqrt(opposite ** 2 + adjacent ** 2)
    if hypotenuse == 0:
        return np.eye(4)
    if plane == "xy":
        angle = -math.asin(opposite / hypotenuse)
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    if plane == "yz":
        angle = math.asin(opposite / hypotenuse)
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])
    angle = math.asin(opposite / hypotenuse)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]])


def _ml_vol2view(vol2view, volCoords):
    return _ml_round(vol2view @ np.r_[np.ravel(volCoords), 1.0])[:3]


def _ml_disp_volume_slice(viewVol, dim, sliceDim, sliceNum, vol2view, pos, points,
                          displayPoints=1, ACPCSliceCoords=None, gamma=0.4):
    otherDim = [d for d in (1, 2, 3) if d != sliceDim]
    if sliceDim == 1:
        sl = viewVol[sliceNum - 1, :, :].copy()
    elif sliceDim == 2:
        sl = viewVol[:, sliceNum - 1, :].copy()
    else:
        sl = viewVol[:, :, sliceNum - 1].copy()
    sMin = [1, 1, 1]
    sMax = list(dim)
    sMin[sliceDim - 1] = sliceNum
    sMax[sliceDim - 1] = sliceNum
    smax, smin = np.nanmax(sl), np.nanmin(sl)
    sl = (sl - smin) / (smax - smin)
    sl = 256 * (sl ** gamma)
    flat = sl.ravel(order="F")                       # MATLAB's linear indexing

    def sub2ind(r, c):
        return (np.asarray(r, int) - 1) + dim[otherDim[0] - 1] * (np.asarray(c, int) - 1)

    if ACPCSliceCoords is not None:
        cc = np.array([_ml_vol2view(vol2view, p) for p in ACPCSliceCoords[:3].T])
    else:
        cc = np.zeros((1, 3))
    keep = np.all(cc >= sMin, axis=1) & np.all(cc <= sMax, axis=1)
    disp_c = cc[keep]
    if disp_c.size:
        idx = sub2ind(disp_c[:, otherDim[0] - 1], disp_c[:, otherDim[1] - 1])
        flat[idx] = flat[idx] / 2 + 640
    if displayPoints:
        for name in T.REF_POINTS:
            t = _ml_vol2view(vol2view, points[name])
            if np.all(t >= sMin) and np.all(t <= sMax):
                flat[sub2ind(t[otherDim[0] - 1], t[otherDim[1] - 1])] = 512
        p = np.asarray(pos, dtype=float)
        if np.all(p >= sMin) and np.all(p <= sMax):
            flat[sub2ind(p[otherDim[0] - 1], p[otherDim[1] - 1])] = 1024
    sl = flat.reshape(sl.shape, order="F")
    return np.flipud(sl.T)


def _ml_acpc(AC, PC, SAC, dim, plane):
    ACOffset = np.array([[1, 0, 0, AC[0]], [0, 1, 0, AC[1]], [0, 0, 1, AC[2]], [0, 0, 0, 1]],
                        dtype=float)
    lineCoords = np.arange(-dim[0], dim[0] + 1, dtype=float)
    x, y = np.meshgrid(lineCoords, lineCoords)
    initCoords = np.vstack([x.ravel(order="F"), y.ravel(order="F"), np.zeros(x.size),
                            np.ones(x.size)])
    R = (ACOffset @ _ml_get_rot_matrix(AC, PC, "xy") @ _ml_get_rot_matrix(AC, PC, "yz")
         @ _ml_get_rot_matrix(AC, SAC, "xz"))
    if plane == "AC-PC-SAC axis":
        z = np.zeros(lineCoords.size)
        initCoords = np.vstack([np.r_[lineCoords, z, z], np.r_[z, lineCoords, z],
                                np.r_[z, z, lineCoords], np.ones(3 * lineCoords.size)])
        return R @ initCoords
    if plane == "AC-PC-SAC axial plane":
        return R @ initCoords
    if plane == "AC-PC-SAC coronal plane":
        rot = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    else:
        rot = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])
    return R @ rot @ initCoords


# ==============================================================================================
# pieces
# ==============================================================================================
def test_colormap():
    cmap = T.talairach_colormap()
    assert cmap.shape == (1536, 3)
    g = mlab.gray(256)
    assert np.array_equal(cmap[:256], g)
    assert np.array_equal(cmap[511], [1, 1, 0])          # 512: yellow
    assert np.array_equal(cmap[1023], [1, 0, 0])         # 1024: red
    assert np.array_equal(cmap[767], [0, 1, 1])          # the plane: cyan
    assert np.array_equal(cmap[639], [0, g[127, 1], g[127, 2]])
    assert np.array_equal(cmap[1024:1280], cmap[1280:1536])
    assert np.all(cmap[1024:1280, 1] == 0)


@pytest.mark.parametrize("plane", ["xy", "yz", "xz"])
def test_get_rot_matrix(plane, headless_ui):
    rng = np.random.default_rng(4)
    for _ in range(5):
        p1, p2 = rng.integers(1, 60, 3).astype(float), rng.integers(1, 60, 3).astype(float)
        assert np.allclose(T.get_rot_matrix(p1, p2, plane), _ml_get_rot_matrix(p1, p2, plane),
                           rtol=0, atol=1e-15)
    said = headless_ui.messages
    assert len(said) == 5 and all(m.startswith(f"(talairach) {plane} rotation = ") for m in said)
    m = T.get_rot_matrix([10, 20, 30], [10, 20, 30], plane)
    assert np.array_equal(m, np.eye(4))
    assert headless_ui.warnings[-1] == f"(talairach) {plane} angle of rotation invalid"
    # the angle printed: AC [88 130 100], PC [88 106 104] -> yz asin(-4/hypot(4,24))
    T.get_rot_matrix([88, 130, 100], [88, 106, 104], "yz")
    want = math.degrees(math.asin(-4 / math.hypot(4, 24)))
    assert headless_ui.messages[-1] == "(talairach) yz rotation = %0.1f deg" % want


def test_auto_ticks():
    assert T.auto_ticks(0.5, 256.5) == [50, 100, 150, 200, 250]
    assert T.auto_ticks(0.5, 176.5) == [20, 40, 60, 80, 100, 120, 140, 160]
    assert T.auto_ticks(0.5, 64.5) == [10, 20, 30, 40, 50, 60]
    assert T.auto_ticks(0.5, 28.5) == [5, 10, 15, 20, 25]


def test_pinv_and_vol2tal_round_trip():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(4, 8))
    assert np.allclose(T.matlab_pinv(a), np.linalg.pinv(a), atol=1e-12)
    vol2tal = np.array([[0.98, 0.05, 0.0, -88.0], [-0.04, 1.02, 0.1, -125.0],
                        [0.0, -0.08, 0.97, -110.0], [0, 0, 0, 1.0]])
    pts = T.vol2tal_to_points(vol2tal)
    tal = T.tal_points_matrix()
    assert tal.shape == (4, 8) and np.array_equal(tal[:, 1], [0, -24, 0, 1])
    # literal: points = pinv(vol2tal)*talPoints; talInfo.AC = points(1:3,1) (here a row)
    want = np.linalg.pinv(vol2tal) @ tal
    for k, n in enumerate(T.REF_POINTS):
        assert pts[n].shape == (1, 3)
        assert np.allclose(pts[n].ravel(), want[:3, k], atol=1e-9)
    t = MatStruct(pts)
    back = T.points_to_vol2tal(t)
    assert np.allclose(back, vol2tal, atol=1e-9)
    # literal: points = [AC;PC;...]'; points(4,:) = 1; talTransform = talPoints*pinv(points)
    points = np.vstack([np.vstack([pts[n] for n in T.REF_POINTS]).T, np.ones((1, 8))])
    assert np.allclose(back, tal @ np.linalg.pinv(points), atol=1e-12)


def test_chunked_warp_equals_warp_affine3():
    vol = _volume((9, 11, 7), seed=5)
    center = np.array([[1, 0, 0, -4.5], [0, 1, 0, -5.5], [0, 0, 1, -3.5], [0, 0, 0, 1.0]])
    rot = _ml_get_rot_matrix([5, 6, 3], [5, 2, 6], "yz")
    view2vol = np.linalg.inv(np.linalg.inv(center) @ np.linalg.inv(rot) @ center)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    want = warp_affine3(vol, swap @ view2vol @ swap, np.nan, 0, "linear")
    for chunk in (1 << 20, 99, 1):
        got = T._warp_linear(vol, swap @ view2vol @ swap, np.nan, chunk=chunk)
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.allclose(got, want, rtol=0, atol=1e-12, equal_nan=True)
    assert np.isnan(want).any() and (~np.isnan(want)).any()
    assert T.vol2view_vol(vol, np.eye(4)) is vol


# ==============================================================================================
# the tool
# ==============================================================================================
def test_opens_three_views_and_the_dialog(volfile, headless_ui):
    tool, done = _open(volfile)
    assert isinstance(tool, T.Talairach) and T.current_tool() is tool
    assert tool.dim == (24, 28, 20) and tool.pos == [12, 14, 10]
    assert [h.name for h in headless_ui.figures] == list(T.FIGURE_NAMES)
    assert headless_ui.messages[0] == "(talairach) Volume %s is in LPI orientation" % volfile
    calls = headless_ui.calls_to("params_dialog")
    assert calls[-1].args[0] == "Set Talairach Points" and calls[-1].kwargs["modal"] is False
    for view, h in enumerate(headless_ui.figures, start=1):
        spec = h.spec
        assert spec.name == "" and spec.nrows == spec.ncols == 1
        p = spec.panels[0]
        assert p.title == "%s\n%s" % (volfile, T.VIEW_LABELS[view - 1])
        other = [d for d in (1, 2, 3) if d != view]
        assert (p.xlabel, p.ylabel) == ("xyz"[other[0] - 1], "xyz"[other[1] - 1])
        assert p.equal and not p.axis_off and p.image.direct
        assert p.image.data.shape == (tool.dim[other[1] - 1], tool.dim[other[0] - 1])
        want = _ml_disp_volume_slice(tool.vol, tool.dim, view, tool.pos[view - 1], np.eye(4),
                                     tool.pos, tool.points)
        assert np.array_equal(np.isnan(p.image.data), np.isnan(want))
        assert np.allclose(p.image.data, want, rtol=0, atol=1e-12, equal_nan=True)
    # the dialog's rows
    assert list(tool.shown) == ["setPoint", "currentX", "currentY", "currentZ", *T.REF_POINTS,
                                "displayPlane", "displayPoints", "straighten", "showPoint"]
    assert tool.shown["currentX"] == 12 and tool.shown["displayPoints"] == 1
    assert tool.shown["setPoint"] == "None" and tool.shown["straighten"] == "None"
    info = {r[0]: r for r in tool.params_info()}
    assert info["setPoint"][1] == ["None", *T.REF_POINTS]
    assert "minmax=[1 28]" in info["currentY"] and "incdec=[-1 1]" in info["currentY"]
    assert info["displayPlane"][1] == list(T.DISPLAY_PLANES)
    assert info["straighten"][1] == list(T.STRAIGHTEN)
    assert not done


def test_ticks_are_matlabs_flipped_ones(volfile):
    """dispVolumeSlice's flip -- ``set(gca,'YTickLabel',flipud(get(gca,'YTickLabel')));
    set(gca,'YTick',YLim(2)-fliplr(get(gca,'YTick')))``: label t at row YLim(2) - t -- and the
    panel's ticks at those places on its unit square, written out for a 20 x 28 view.

    Partly circular, and only that part: the tick VALUES (5 ... 25, 2 ... 20) are auto_ticks', the
    port's approximation of MATLAB's choice, which no test here can check -- MATLAB's own axes
    do (tests/test_align_display_reference.py test_talairach_ticks and test_default_ticks). The
    flip and the placement are checked independently."""
    tool, _ = _open(volfile)
    t = tool.view_ticks(1)                    # 20 rows (z) x 28 columns (y)
    assert t["xtick"] == [5, 10, 15, 20, 25] and t["xticklabel"] == ["5", "10", "15", "20", "25"]
    assert T.auto_ticks(0.5, 20.5) == [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    # the labels flipped (20 at the top), each at row 20.5 - t
    assert t["yticklabel"] == ["20", "18", "16", "14", "12", "10", "8", "6", "4", "2"]
    assert t["ytick"] == [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5, 18.5]
    p = tool.handles[0].spec.panels[0]
    # the panel is the unit square: tick k at (pixel - 0.5) / n
    assert np.allclose(p.xticks, np.array([4.5, 9.5, 14.5, 19.5, 24.5]) / 28, rtol=0, atol=1e-12)
    assert np.allclose(p.yticks, np.arange(10) / 10, rtol=0, atol=1e-12)
    assert p.xticklabels == t["xticklabel"] and p.yticklabels == t["yticklabel"]
    assert p.image.xdata == (0.5 / 28, 1 - 0.5 / 28) and p.image.ydata == (0.5 / 20, 1 - 0.5 / 20)


@pytest.mark.parametrize("view", [1, 2, 3])
def test_click_maps_to_the_voxel(volfile, view):
    """mouseDownHandler: x is the column, the row counts from the bottom (flipud(slice'))."""
    tool, _ = _open(volfile)
    d = tool.dim
    x, y = 7.4, 5.6                           # -> mouseX 7, mouseY round(5.6) = 6
    before = list(tool.pos)
    tool.click(view, x, y)
    mouse_x, mouse_y = 7, 6
    if view == 1:
        want = [before[0], mouse_x, d[2] - mouse_y + 1]
    elif view == 2:
        want = [mouse_x, before[1], d[2] - mouse_y + 1]
    else:
        want = [mouse_x, d[1] - mouse_y + 1, before[2]]
    assert tool.pos == want
    assert [tool.shown[k] for k in ("currentX", "currentY", "currentZ")] == want
    assert tool.pointer[view - 1] == "crosshair"
    # the image shows the red current point where it was clicked
    img = tool.handles[view - 1].spec.panels[0].image.data
    assert img[mouse_y - 1, mouse_x - 1] == T.RED


def test_window_click_goes_through_the_unit_square(volfile, headless_ui):
    tool, _ = _open(volfile)
    h = headless_ui.figures[2]                # axial: 28 rows (y) x 24 columns (x)
    r, c = 9, 17                              # the pixel's centre on the unit square
    assert h.click(0, (c - 0.5) / 24, (r - 0.5) / 28) is None
    assert tool.pos == [17, 28 - 9 + 1, 10]


def test_refused_clicks(volfile):
    """Outside the image -- also the last row or column, MATLAB's strict test -- the point stays,
    the pointer is an arrow, and the dialog still gets the clicked coordinates (MATLAB)."""
    tool, _ = _open(volfile)
    tool.click(1, 28, 5)                      # the last column of the sagittal view (dim(2))
    assert tool.pos == [12, 14, 10] and tool.pointer[0] == "arrow"
    assert (tool.shown["currentY"], tool.shown["currentZ"]) == (28, 16)
    tool.click(3, -3, 2)
    assert tool.pos == [12, 14, 10] and tool.pointer[2] == "arrow"
    assert tool.shown["currentX"] == -3
    # the next edit uses those numbers: the views go to the nearest slice instead of failing
    tool.edit(displayPoints=0)
    assert tool.pos == [1, 27, 10]


def test_set_and_show_points(volfile):
    tool, _ = _open(volfile)
    tool.edit(setPoint="AC")
    assert np.array_equal(tool.points["AC"], [12, 14, 10])
    assert tool.shown["setPoint"] == "None"
    assert np.array_equal(tool.shown["AC"], [[12, 14, 10]])
    tool.step("currentZ", 1)
    tool.step("currentZ", 1)
    assert tool.pos == [12, 14, 12]           # (MATLAB's pos(3) = currentPos(2) would be 14)
    tool.edit(setPoint="PC")
    tool.edit(SAC=[5, 6, 7])
    assert np.array_equal(tool.points["SAC"], [5, 6, 7])
    tool.edit(showPoint="AC")
    assert tool.pos == [12, 14, 10] and tool.shown["showPoint"] == "None"
    assert [tool.shown[k] for k in ("currentX", "currentY", "currentZ")] == [12, 14, 10]
    # a point with a coordinate <= 0 is not shown
    tool.edit(showPoint="IAC")
    assert tool.pos == [12, 14, 10]
    # the yellow points: AC in the views through it, PC not in the sagittal slice of AC? (same x)
    img1 = tool.handles[0].spec.panels[0].image.data
    want = _ml_disp_volume_slice(tool.vol, tool.dim, 1, 12, np.eye(4), tool.pos, tool.points)
    assert np.allclose(img1, want, equal_nan=True)
    assert np.count_nonzero(img1 == T.YELLOW) == 1     # PC [12 14 12] (AC hidden by red)
    tool.edit(displayPoints=0)
    img1 = tool.handles[0].spec.panels[0].image.data
    assert not np.any(img1 == T.YELLOW) and not np.any(img1 == T.RED)
    # the arrows stop at minmax
    tool.edit(currentX=24)
    tool.step("currentX", 1)
    assert tool.shown["currentX"] == 24


def test_matlab_pos3_bug(volfile):
    tool, _ = _open(volfile, matlab=True)
    tool.edit(currentZ=4)
    assert tool.pos == [12, 14, 14]           # pos(3) = currentPos(2)
    tool2, _ = _open(volfile)
    tool2.edit(currentZ=4)
    assert tool2.pos == [12, 14, 4]


@pytest.mark.parametrize("plane", list(T.DISPLAY_PLANES[1:]))
def test_display_plane(volfile, plane, headless_ui):
    tool, _ = _open(volfile)
    tool.edit(AC=[12, 14, 10], PC=[12, 9, 12], SAC=[13, 14, 18])
    n = len(headless_ui.messages)
    tool.edit(displayPlane=plane)
    want = _ml_acpc(np.array([12, 14, 10.0]), np.array([12, 9, 12.0]),
                    np.array([13, 14, 18.0]), tool.dim, plane)
    assert np.allclose(tool.acpc_slice_coords, want, rtol=0, atol=1e-10)
    said = headless_ui.messages[n:]
    assert [m.split(" rotation")[0] for m in said] == ["(talairach) xy", "(talairach) yz",
                                                       "(talairach) xz"]
    for view in (1, 2, 3):
        img = tool.handles[view - 1].spec.panels[0].image.data
        ref = _ml_disp_volume_slice(tool.vol, tool.dim, view, tool.pos[view - 1], np.eye(4),
                                    tool.pos, tool.points, ACPCSliceCoords=want)
        assert np.allclose(img, ref, rtol=0, atol=1e-12, equal_nan=True)
    cyan = [np.count_nonzero((h.spec.panels[0].image.data >= 640)
                             & (h.spec.panels[0].image.data <= 768)) for h in tool.handles]
    assert sum(cyan) > 0
    tool.edit(displayPlane="None")
    assert tool.acpc_slice_coords is None


@pytest.mark.parametrize("how", ["AC-PC", "AC-SAC", "AC-PC-SAC"])
def test_straighten(volfile, how):
    tool, _ = _open(volfile)
    AC, PC, SAC = np.array([12, 15, 10.0]), np.array([11, 9, 12.0]), np.array([13, 15, 18.0])
    tool.edit(AC=AC, PC=PC, SAC=SAC)
    tool.edit(straighten=how)
    d = tool.dim
    c = np.array([[1, 0, 0, -d[0] / 2], [0, 1, 0, -d[1] / 2], [0, 0, 1, -d[2] / 2],
                  [0, 0, 0, 1.0]])
    R = {"AC-PC": lambda: _ml_get_rot_matrix(AC, PC, "xy") @ _ml_get_rot_matrix(AC, PC, "yz"),
         "AC-SAC": lambda: _ml_get_rot_matrix(AC, SAC, "xz"),
         "AC-PC-SAC": lambda: (_ml_get_rot_matrix(AC, PC, "xy") @ _ml_get_rot_matrix(AC, PC, "yz")
                               @ _ml_get_rot_matrix(AC, SAC, "xz"))}[how]()
    vol2view = np.linalg.inv(c) @ np.linalg.inv(R) @ c
    assert np.allclose(tool.vol2view, vol2view, rtol=0, atol=1e-12)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    want = warp_affine3(tool.vol, swap @ np.linalg.inv(tool.vol2view) @ swap, np.nan, 0,
                        "linear")
    assert np.allclose(tool.view_vol, want, rtol=0, atol=1e-12, equal_nan=True)
    assert tool.shown["straighten"] == "None"
    assert np.array_equal(tool.pos, np.clip(_ml_vol2view(vol2view, [12, 14, 10]), 1, d))
    # the views are slices of the straightened volume, the points through vol2view
    for view in (1, 2, 3):
        img = tool.handles[view - 1].spec.panels[0].image.data
        ref = _ml_disp_volume_slice(tool.view_vol, d, view, tool.pos[view - 1], tool.vol2view,
                                    tool.pos, tool.points)
        assert np.allclose(img, ref, rtol=0, atol=1e-12, equal_nan=True)
    # Revert to original: exactly the identity, the volume itself again
    tool.edit(straighten="Revert to original")
    assert np.array_equal(tool.vol2view, np.eye(4)) and tool.view_vol is tool.vol


def test_positions_outside_a_straightened_view_are_clamped(volfile):
    tool, _ = _open(volfile)
    tool.edit(AC=[12, 15, 10], PC=[12, 3, 18])
    tool.edit(straighten="AC-PC")
    tool.edit(currentX=1, currentY=1, currentZ=1)     # a corner: outside the turned view
    assert all(1 <= p <= n for p, n in zip(tool.pos, tool.dim))
    for h in tool.handles:
        assert h.spec.panels[0].image.data.shape[0] > 0


def test_ok_cancel_and_the_returned_talinfo(volfile):
    t0 = MatStruct()
    t0.filename = volfile
    t0.subject = "s01"                         # other fields are kept
    t0.AC = np.array([[11.0, 13, 9]])
    t0.vol2view = np.eye(4)
    tool, done = _open(t0)
    assert np.array_equal(tool.points["AC"], [11, 13, 9])
    tool.edit(setPoint="PC")
    tool.ok_pressed()
    assert tool.ended and T.current_tool() is None
    out = done[0]
    assert out.fieldnames == ["filename", "subject", "AC", "vol2view", "PC", "SAC", "IAC", "PPC",
                              "AAC", "LAC", "RAC"]
    assert out.subject == "s01" and out.filename == volfile
    assert out.PC.shape == (1, 3) and np.array_equal(out.PC, [[12, 14, 10]])
    assert np.array_equal(out.SAC, [[0, 0, 0]]) and np.array_equal(out.vol2view, np.eye(4))
    assert all(h.closed for h in tool.handles)
    tool2, done2 = _open(volfile)
    tool2.cancel()
    assert done2 == [None] and all(h.closed for h in tool2.handles)


def test_closing_a_view_keeps_the_dialog(volfile, headless_ui):
    """Closing one view's window closes the three, the dialog stays and its OK returns the points
    -- as MATLAB R2025b does (mraligndisplay_check's run 'closefig': endHandler's uiresume does
    not reach the hidden help figure talairach waits on)."""
    tool, done = _open(volfile)
    headless_ui.figures[1].window_closed()    # the user closes the coronal window
    assert all(h.closed for h in tool.handles) and not tool.ended and tool.ok == 1
    assert not done
    tool.edit(setPoint="AC")                  # the dialog still works, nothing is drawn
    assert np.array_equal(tool.points["AC"], [12, 14, 10])
    assert len(headless_ui.figures) == 3
    tool.ok_pressed()
    assert np.array_equal(done[0].AC, [[12, 14, 10]])
    tool2, done2 = _open(volfile)
    headless_ui.figures[3].window_closed()
    tool2.cancel()
    assert done2 == [None]


def test_dialog_callbacks_through_a_fake_dialog(volfile, monkeypatch, headless_ui):
    """The modeless dialog's callback, OK and close button (= Cancel; MATLAB's close button does
    nothing -- tests/test_align_display_reference.py test_talairach_close_button), as a GUI
    calls them."""
    made = {}

    class FakeDialog:
        def __init__(self, kw):
            self.kw, self.values, self.closed = kw, {}, False

        def set_values(self, v):
            self.values.update(v)

        def close(self):
            self.closed = True
            self.kw["cancel_callback"]()

    def params_dialog(title, info, defaults=None, **kw):
        made["dlg"] = FakeDialog(kw)
        return made["dlg"]

    monkeypatch.setattr(headless_ui, "params_dialog", params_dialog)
    tool, done = _open(volfile)
    dlg = made["dlg"]
    vals = dict(tool.shown)
    vals["setPoint"] = "AC"
    dlg.kw["callback"](vals)
    assert dlg.values["setPoint"] == "None" and np.array_equal(dlg.values["AC"], [[12, 14, 10]])
    tool.click(2, 3, 4)
    assert dlg.values["currentX"] == 3
    dlg.kw["ok_callback"](dict(tool.shown))
    assert np.array_equal(done[0].AC, [[12, 14, 10]])
    tool2, done2 = _open(volfile)
    made["dlg"].kw["cancel_callback"]()      # Cancel or the window's close button
    assert done2 == [None]


def test_a_second_tool_cancels_the_first(volfile):
    tool, done = _open(volfile)
    tool2, done2 = _open(volfile)
    assert done == [None] and tool.ended and T.current_tool() is tool2
    tool2.ok_pressed()
    assert done2[0] is not None


def test_cannot_start(tmp_path, headless_ui):
    done = []
    assert T.talairach(str(tmp_path / "missing.nii"), on_done=done.append) is None
    assert done == [None]
    assert headless_ui.messages[-1] == "(talairach) Could not open file %s" % (
        tmp_path / "missing.nii")
    assert T.talairach(MatStruct(AC=[1, 2, 3]), on_done=done.append) is None
    assert headless_ui.messages[-1] == "(talairach) Input tal strucutre must have a filename"
    with pytest.raises(TypeError):
        T.talairach(3)


def test_not_lpi_warns(tmp_path, headless_ui):
    f = _write(tmp_path / "rai.nii", _volume((10, 12, 8)), qform=RAI)
    tool, _ = _open(f)
    assert headless_ui.warnings == [
        "(talairach) !!!! Volume %s is in RAI orientation and should be LPI -> see mlrImageLoad "
        "to reorient volume !!!!" % f]
    assert headless_ui.messages.count("=" * 60) == 2


def test_four_d_volume(tmp_path, monkeypatch, headless_ui):
    d4 = np.stack([_volume((10, 12, 8), seed=s) for s in (1, 2, 3)], axis=3)
    f = _write(tmp_path / "v4.nii", d4)
    tool, _ = _open(f)                        # no GUI: the dialog's default 0, the mean
    assert np.allclose(tool.vol, d4.astype(np.float32).astype(float).mean(axis=3))
    call = [c for c in headless_ui.calls_to("params_dialog")
            if c.args[0] == "Choose volume to use (0 for mean)"]
    assert call and call[0].kwargs["modal"]
    tool.close()
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda title, info, defaults=None, **kw:
                        {"volNum": 2} if kw.get("callback") is None else None)
    tool, _ = _open(f)
    assert np.allclose(tool.vol, d4[:, :, :, 1].astype(np.float32))
    tool.close()
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda title, info, defaults=None, **kw: None)
    done = []
    assert T.talairach(f, on_done=done.append) is None and done == [None]


# ==============================================================================================
# Set Talairach Tranform
# ==============================================================================================
def _base(path, **fields):
    b = MatStruct()
    b.name = os.path.basename(path)
    b.data = _volume()
    b.hdr = None
    b.permutationMatrix = np.eye(3)
    for k, v in fields.items():
        b[k] = v
    _, b = isbase(b)
    return b


def _state(path, read_only=False, **fields):
    s = new_state(read_only=read_only)
    s.volume_path = path
    s.vol_base = _base(path, **fields)
    return s


def test_set_tal_xform_from_scratch(volfile):
    s = _state(volfile)
    out = []
    tool = T.set_tal_xform(s, on_done=out.append)
    assert isinstance(tool, T.Talairach)
    tool.edit(setPoint="AC")
    for name, p in zip(T.REF_POINTS[1:], ([12, 4, 10], [12, 14, 19], [12, 14, 1], [12, 1, 10],
                                          [12, 23, 10], [1, 14, 10], [23, 14, 10])):
        tool.edit(**{name: p})
    assert not s.gui.menu_enabled["exportTal2Session"]
    tool.ok_pressed()
    talinfo = out[0]
    mat = os.path.splitext(volfile)[0] + ".mat"
    assert os.path.isfile(mat)
    saved = matfile.loadmat(mat)["base"]
    vol2tal = T.points_to_vol2tal(talinfo)
    assert np.allclose(saved.vol2tal, vol2tal) and np.allclose(s.vol_base.vol2tal, vol2tal)
    assert saved.data is None and saved.hdr is None
    assert s.vol_base.data is not None                      # (in memory the data stay)
    assert saved.name == "vol.nii"
    assert np.array_equal(saved.talInfo.AC, [[12, 14, 10]])
    assert saved.talInfo.filename == volfile
    assert saved.talInfo.fieldnames == ["filename", *T.REF_POINTS, "vol2view"]
    assert s.gui.menu_enabled["exportTal2Session"]
    # the whole base as isbase leaves it (fields in order)
    assert saved.fieldnames == sorted(saved.fieldnames)


def test_set_tal_xform_from_tal_info_and_vol2tal(volfile, tmp_path):
    talinfo = MatStruct(filename="/elsewhere/old.img")
    for k, n in enumerate(T.REF_POINTS):
        talinfo[n] = np.array([[10.0 + k, 12, 9]])
    talinfo.vol2view = np.eye(4)
    s = _state(volfile, talInfo=talinfo)
    out = []
    tool = T.set_tal_xform(s, on_done=out.append)
    assert np.array_equal(tool.points["PPC"], [14, 12, 9])
    assert tool.filename == volfile                        # talInfo.filename = volumePath
    tool.ok_pressed()
    assert out[0].filename == volfile
    # from vol2tal: the points pinv(vol2tal)*talPoints, as rows; OK works (MATLAB's columns fail)
    vol2tal = np.array([[1.0, 0, 0, -12], [0, 1.0, 0, -14], [0, 0, 1.0, -10], [0, 0, 0, 1]])
    f2 = _write(tmp_path / "v2.nii", _volume())
    s2 = _state(f2, vol2tal=vol2tal)
    out2 = []
    tool = T.set_tal_xform(s2, on_done=out2.append)
    assert np.allclose(tool.points["AC"], [12, 14, 10]) and np.allclose(tool.points["PC"],
                                                                        [12, -10, 10])
    tool.ok_pressed()
    assert np.allclose(s2.vol_base.vol2tal, vol2tal, atol=1e-9)
    assert out2[0].fieldnames == [*T.REF_POINTS, "filename", "vol2view"]
    assert os.path.isfile(str(tmp_path / "v2.mat"))


def test_set_tal_xform_refuses_and_cancels(volfile, tmp_path, headless_ui):
    s = _state(volfile, read_only=True)
    out = []
    assert T.set_tal_xform(s, on_done=out.append) is None and out == [None]
    assert "Read-only mode" in headless_ui.warnings[-1]
    assert not os.path.exists(os.path.splitext(volfile)[0] + ".mat")
    s = _state(volfile)
    tool = T.set_tal_xform(s, on_done=out.append)
    tool.cancel()
    assert out[-1] is None and not os.path.exists(os.path.splitext(volfile)[0] + ".mat")
    assert not s.gui.menu_enabled["exportTal2Session"]
    s = new_state()
    assert T.set_tal_xform(s) is None
    # read-only switched on while the tool is open: nothing written either
    s = _state(volfile)
    tool = T.set_tal_xform(s)
    s.read_only = True
    tool.ok_pressed()
    assert not os.path.exists(os.path.splitext(volfile)[0] + ".mat")


def test_set_tal_xform_path_with_blanks(tmp_path):
    d = tmp_path / "my data"
    d.mkdir()
    f = _write(d / "vol 1.nii", _volume())
    s = _state(f)
    tool = T.set_tal_xform(s)
    tool.ok_pressed()
    assert os.path.isfile(str(d / "vol 1.mat"))


def _file_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def test_set_tal_xform_destination_changed(volfile, tmp_path, headless_ui):
    """The tool is modeless: Load Destination can replace the volume while it is open. OK then
    stores and saves nothing -- neither the first volume's .mat nor the new one's is touched, the
    new base stays as it was loaded, Export Talairach stays off -- where MATLAB (its callback
    waiting in uiwait while mrAlign's other callbacks run) stores the first volume's points as
    the new destination's vol2tal / talInfo and saves them into the new volume's .mat. (Before
    the fix the port wrote the new volume's base, with the first volume's points, into the first
    volume's .mat.)"""
    s = _state(volfile)
    out = []
    tool = T.set_tal_xform(s, on_done=out.append)
    tool.edit(setPoint="AC")
    tool.edit(PC=[12, 4, 10])
    mat1 = os.path.splitext(volfile)[0] + ".mat"
    f2 = _write(tmp_path / "other.nii", _volume(seed=4))
    mat2 = str(tmp_path / "other.mat")
    b2 = _base(f2)
    on_disk = b2.copy(deep=False)
    on_disk.data = None
    matfile.savemat(mat2, {"base": on_disk})              # the new destination has a .mat
    before2 = _file_bytes(mat2)
    # File > Load Destination (align/fileops.py mr_align_load_vol commits these two)
    s.volume_path = f2
    s.vol_base = b2
    fields = {k: b2[k] for k in b2.fieldnames}
    menus = dict(s.gui.menu_enabled)
    tool.ok_pressed()
    assert tool.ended and T.current_tool() is None
    assert out == [None]
    assert headless_ui.warnings[-1] == T.DESTINATION_CHANGED_WARNING
    assert not os.path.exists(mat1)
    assert _file_bytes(mat2) == before2
    assert s.vol_base is b2 and s.volume_path == f2
    assert b2.fieldnames == list(fields) and all(b2[k] is v for k, v in fields.items())
    assert s.gui.menu_enabled == menus and not s.gui.menu_enabled["exportTal2Session"]


def test_set_tal_xform_same_destination_loaded_again(volfile):
    """The same destination loaded again (a new base object, the same path) -- or its base
    replaced by Set Base Coordinate Frame -- while the tool is open: OK stores the points in the
    base the state holds then and saves it, as MATLAB."""
    s = _state(volfile)
    out = []
    tool = T.set_tal_xform(s, on_done=out.append)
    tool.edit(setPoint="AC")
    reloaded = _base(volfile, vol2mag=np.diag([2.0, 2.0, 2.0, 1.0]))
    s.vol_base = reloaded
    tool.ok_pressed()
    assert out and out[0] is not None
    saved = matfile.loadmat(os.path.splitext(volfile)[0] + ".mat")["base"]
    assert np.allclose(saved.vol2mag, np.diag([2.0, 2.0, 2.0, 1.0]))      # the base held then
    assert np.allclose(saved.vol2tal, T.points_to_vol2tal(out[0]))
    assert np.allclose(s.vol_base.vol2tal, saved.vol2tal) and s.vol_base is not reloaded
    assert s.gui.menu_enabled["exportTal2Session"]


def test_cancel_current_tool(volfile, headless_ui):
    """cancel_current_tool(): the open tool ends as its Cancel (for a command that loads another
    destination); nothing is stored or saved."""
    assert T.cancel_current_tool() is False
    s = _state(volfile)
    out = []
    tool = T.set_tal_xform(s, on_done=out.append)
    tool.edit(setPoint="AC")
    reason = "(mrAlignGUI) A new destination was loaded: the Talairach tool is cancelled"
    assert T.cancel_current_tool(reason) is True
    assert headless_ui.messages[-1] == reason
    assert tool.ended and out == [None] and T.current_tool() is None
    assert all(h.closed for h in tool.handles)
    assert not os.path.exists(os.path.splitext(volfile)[0] + ".mat")
    assert "talInfo" not in s.vol_base or is_empty(s.vol_base.talInfo)
    assert not s.gui.menu_enabled["exportTal2Session"]
    assert T.cancel_current_tool() is False
    # a tool opened with talairach() directly is cancelled the same way
    tool2, done2 = _open(volfile)
    assert T.cancel_current_tool() is True and done2 == [None] and tool2.ended


def _canonical_volume():
    """The example subject's canonical volume, the one *_mprage_pp.img of its surfRelax folder
    (MRPY_TEST_SURFRELAX: tests/_example_data.py): (folder, file name without extension), or
    None."""
    d = _example_data.data_path("MRPY_TEST_SURFRELAX")
    hits = sorted(glob.glob(os.path.join(glob.escape(d), "*_mprage_pp.img"))) if d else []
    if len(hits) != 1:
        return None
    return d, os.path.splitext(os.path.basename(hits[0]))[0]


def test_real_volume_on_a_copy(tmp_path):
    found = _canonical_volume()
    if found is None:
        pytest.skip("the example subject's surfRelax not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    src, stem = found
    for ext in ("img", "hdr", "mat"):
        shutil.copy(os.path.join(src, stem + "." + ext), tmp_path)
    path = str(tmp_path / (stem + ".img"))
    s = new_state()
    s.volume_path = path
    base = matfile.loadmat(str(tmp_path / (stem + ".mat")))["base"]
    base.data = None
    s.vol_base = base
    out = []
    tool = T.set_tal_xform(s, on_done=out.append)
    assert tool.dim == (176, 256, 256) and tool.pos == [88, 128, 128]
    assert [im.shape for im in tool.images] == [(256, 256), (256, 176), (256, 176)]
    assert tool.view_ticks(2)["xtick"] == [20, 40, 60, 80, 100, 120, 140, 160]
    tool.edit(setPoint="AC")
    tool.edit(PC=[88, 104, 120], SAC=[88, 128, 200])
    tool.edit(straighten="AC-PC")
    assert tool.vol2view.shape == (4, 4) and np.isnan(tool.view_vol).any()
    tool.ok_pressed()
    saved = matfile.loadmat(str(tmp_path / (stem + ".mat")))["base"]
    assert np.allclose(saved.vol2tal, T.points_to_vol2tal(out[0]))
    assert np.allclose(saved.vol2mag, base.vol2mag)
    assert np.allclose(saved.talInfo.vol2view, out[0].vol2view)
