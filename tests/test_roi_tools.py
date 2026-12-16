"""Tests for roi/tools.py (the drawing-tool state machine) and its use with draw_roi."""

import numpy as np
import pytest

from mrpytools.roi.tools import HINTS, RoiTool

from test_interrogators import sess  # noqa: F401  (fixture used by rv)
from test_roi import DIMS, rv, set_slice, vox  # noqa: F401  (fixtures/helpers)
from mrpytools.core.view import view_get
from mrpytools.roi import draw, ops


def test_rectangle_two_clicks_and_preview():
    t = RoiTool("rectangle", 1)
    assert t.hint == HINTS["rectangle"] and not t.finished and t.preview() == []
    t.press(2, 3)
    t.move(5, 6)
    (pts, closed), = t.preview()
    assert closed and pts.tolist() == [[2, 3], [5, 3], [5, 6], [2, 6]]
    t.press(5.2, 6.1)
    assert t.done and t.result == {"region": [(2.0, 3.0), (5.2, 6.1)]}
    t.press(1, 1)                                   # ignored once finished
    assert t.result["region"][1] == (5.2, 6.1)


def test_rectangle_drag():
    t = RoiTool("rectangle", 0)
    t.press(2, 3)
    t.move(4, 5)
    t.release(4, 5)
    assert t.done and t.result == {"region": [(2.0, 3.0), (4.0, 5.0)]}
    t = RoiTool("rectangle", 1)
    t.press(2, 3)
    t.release(2.1, 3.0)                              # a click, not a drag: waits for the second corner
    assert not t.done
    t.press(4, 4)
    assert t.done
    t = RoiTool("rectangle", 1)                      # right-click does nothing
    t.press(2, 3, button=2)
    assert not t._pts


def test_polygon_getpts_semantics():
    t = RoiTool("polygon", 1)
    for p in ((1, 1), (5, 1), (5, 5)):
        t.press(*p)
    t.move(1, 5)
    (pts, closed), = t.preview()
    assert pts.shape == (4, 2) and closed            # rubber band to the cursor, closed polygon
    t.key("backspace")
    assert len(t._pts) == 2
    t.press(5, 5)
    t.key("enter")                                   # Enter: no final point
    assert t.done and t.result["points"] == [(1.0, 1.0), (5.0, 1.0), (5.0, 5.0)]
    t = RoiTool("polygon", 1)
    t.press(1, 1); t.press(3, 1)
    t.press(3, 3, button=2)                          # right click adds a final point and ends
    assert t.result["points"][-1] == (3.0, 3.0) and len(t.result["points"]) == 3
    t = RoiTool("line", 1)
    t.press(1, 1); t.press(3, 3, shift=True)
    assert t.done and len(t.result["points"]) == 2
    t = RoiTool("line", 1)
    t.press(1, 1); t.press(4, 4)
    t.double_click(4, 4)                             # the first click of the double click already added it
    assert t.done and len(t.result["points"]) == 2
    assert not RoiTool("line").preview()


def test_escape_cancels_every_tool():
    for d in HINTS:
        t = RoiTool(d, 1)
        t.key("escape")
        assert t.cancelled and t.finished and not t.done and t.result is None


def test_single_voxels_toggle_and_finish():
    t = RoiTool("single voxels", 1)
    t.press(2.2, 3.4)                                # -> voxel (2, 3)
    t.press(4, 1)
    t.press(2.4, 2.6)                                # same voxel again: removed
    assert len(t.preview()) == 1
    t.press(1, 1)
    t.press(9, 9, alt=True)                          # finishing click is not used
    assert t.done and t.result == {"selected": [(4.0, 1.0), (1.0, 1.0)]}
    t = RoiTool("single voxels", 0)
    t.press(1, 1)
    t.press(3, 3, button=2)
    assert t.result == {"selected": [(1.0, 1.0)]}
    t = RoiTool("single voxels", 1)
    t.press(1, 1)
    t.key("return")
    assert t.result == {"selected": [(1.0, 1.0)]}


def test_contiguous_click_and_modifier():
    t = RoiTool("contiguous", 1)
    t.press(2.6, 3.4, button=2)
    assert not t.finished
    t.press(2.6, 3.4)                                # x = column 3, y = row 3 (round half away)
    assert t.result == {"seed": (3, 3), "across_volume": False}
    t = RoiTool("contiguous", 1)
    t.press(2, 3, alt=True)
    assert t.result == {"seed": (3, 2), "across_volume": True}


def test_invalid_descriptor():
    with pytest.raises(ValueError):
        RoiTool("lasso")


def test_tool_result_drives_draw_roi(rv):  # noqa: F811
    v = rv
    ops.new_roi(v)
    t = RoiTool("rectangle", 1)
    t.press(2, 1); t.press(3, 2)
    assert draw.draw_roi(v, t.descriptor, t.sgn, **t.result)
    assert vox(v) == {(r, c, 2) for r in (1, 2) for c in (2, 3)}
    t = RoiTool("single voxels", 0)
    t.press(2, 1); t.press(3, 2); t.key("enter")
    assert draw.draw_roi(v, t.descriptor, t.sgn, **t.result)
    assert vox(v) == {(1, 3, 2), (2, 2, 2)}
    t = RoiTool("polygon", 1)
    for p in ((3.5, 3.5), (5.5, 3.5), (5.5, 4.5), (3.5, 4.5)):
        t.press(*p)
    t.key("enter")
    draw.draw_roi(v, t.descriptor, t.sgn, **t.result)
    assert {(4, 4, 2), (4, 5, 2)} <= vox(v)


def test_surface_polygon_tool():
    t = RoiTool("surface polygon", 1)
    assert t.draw_descriptor == "polygon" and "inside the boundary" in t.hint
    t.press_vertex(5); t.press_vertex(9); t.press_vertex(-1); t.press_vertex(12)
    assert t.vertices == [5, 9, 12] and not t.finished
    t.key("backspace")
    assert t.vertices == [5, 9]
    t.press_vertex(12); t.press_vertex(20)
    t.press_vertex(7, alt=True)                         # finishing click: the vertex inside
    assert t.done and t.result == {"vertices": [5, 9, 12, 20, 7]}
    t.press_vertex(1)
    assert t.result["vertices"][-1] == 7
    t = RoiTool("surface polygon", 0)
    t.press_vertex(3, button=2)
    assert t.done and t.result == {"vertices": [3]}
    t = RoiTool("polygon", 1)
    t.press_vertex(3)                                   # ignored by the image tools
    assert not t.vertices


def test_flat_mask_space_rounds_the_xform_as_matlab(monkeypatch):
    """getNewSpaceOverlay.m:30-31 rounds the base-to-scan xform to the 7th decimal with MATLAB's
    round, halves away from zero: translations of 2.5e-7, 0.5e-7 and -4.5e-7 become 3e-7, 1e-7
    and -5e-7, where numpy's round-half-even made them 2e-7, 0 and -4e-7 (roi/draw.py until
    2026-12-16; plot/roibaseoverlay.py rounds the same line with mlab.mround). The flat map's
    coordinates reach interp3 through the rounded xform."""
    from mrpytools.io.matfile import MatStruct
    from mrpytools.mlab import mround
    coords = np.zeros((2, 3, 1, 3, 1))                  # rows x cols x 1 x (x, y, z) x depths
    coords[..., 0, 0], coords[..., 1, 0], coords[..., 2, 0] = 1.0, 2.0, 1.0
    xform = np.eye(4)
    xform[:3, 3] = [2.5e-7, 0.5e-7, -4.5e-7]
    values = {"rotate": 0, "baseCoordMap": MatStruct(coords=coords), "base2scan": xform}
    monkeypatch.setattr(draw, "view_get", lambda v, what, *a: values[what])
    monkeypatch.setattr("mrpytools.core.prefs.get_pref", lambda name: 1)   # (one depth bin)
    seen = []

    def interp3(m, y, x, z, method, extrap):
        seen.append((np.array(x), np.array(y), np.array(z)))
        return np.zeros(np.size(x))
    monkeypatch.setattr("mrpytools.render.imgproc.interp3", interp3)
    draw._flat_mask_space(None, np.zeros((3, 3, 3)), 1, 1)
    want = mround(xform / 1e-7) * 1e-7
    assert not np.array_equal(want, np.round(xform / 1e-7) * 1e-7)
    x, y, z = seen[0]
    np.testing.assert_array_equal(x, 1.0 + want[0, 3])
    np.testing.assert_array_equal(y, 2.0 + want[1, 3])
    np.testing.assert_array_equal(z, 1.0 + want[2, 3])
