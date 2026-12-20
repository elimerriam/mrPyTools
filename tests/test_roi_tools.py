"""Tests for roi/tools.py (the drawing-tool state machine) and its use with draw_roi."""

import numpy as np
import pytest

from mrpytools.roi.tools import HINTS, METHODS, RoiTool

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


# ----------------------------------------------------------------------------------------------
# editing a polygon / line before it is accepted (roi/tools.py, "Editing": a click does what
# getpts does, a drag edits)
# ----------------------------------------------------------------------------------------------
def _editable(descriptor="polygon", method="getpts", scale=(10.0, 10.0)):
    """A tool as the window runs it: with the screen's pixels per axes unit (10: a corner is
    taken within 0.6 units of it, an edge within 0.4; 0.5 units make a drag)."""
    t = RoiTool(descriptor, 1, method=method)
    t.scale = scale
    return t


def _click(t, x, y, **kw):
    t.press(x, y, **kw)
    t.release(x, y)


def _drag(t, start, *path):
    """A press at ``start``, moves with the button held along ``path``, the release at its end."""
    t.press(*start)
    for p in path:
        t.move(*p, down=True)
    t.release(*path[-1])


def _double(t, x, y, x2=None, y2=None):
    """A double click as Qt sends it: press, release, the second press ('double'), release."""
    t.press(x, y)
    t.release(x, y)
    x2, y2 = (x if x2 is None else x2), (y if y2 is None else y2)
    t.double_click(x2, y2)
    t.release(x2, y2)


TRIANGLE = [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0)]


def _triangle(t):
    for p in TRIANGLE:
        _click(t, *p)
    return t


def _closed_triangle(method="getpts"):
    t = _triangle(_editable(method=method))
    _click(t, 10, 10)
    assert t.closed and t.points == TRIANGLE
    return t


def test_a_tool_without_scale_is_getpts_alone():
    """No scale (a script's tool): a press on a corner adds another point, nothing is held, a
    double click ends at its press; a scale that is no pair of positive numbers is none."""
    t = RoiTool("polygon", 1)
    assert not t.editable and t.handles() is None and t.hint == HINTS["polygon"]
    t.press(10, 10); t.press(10, 10); t.move(20, 20, down=True)
    assert t.points == [(10.0, 10.0), (10.0, 10.0)] and not t.dragging and t.hot_corner is None
    assert t.handles() is None                          # ... with points too
    (pts, closed), = t.preview()
    assert pts.shape == (3, 2)                          # the rubber band, whatever is under the pointer
    t.release(20, 20); t.leave()
    assert t.points == [(10.0, 10.0), (10.0, 10.0)]
    for bad in (None, (0.0, 10.0), (10.0, 0.0), (10.0,), (10.0, -1.0), 10.0, "ab", (1.0, 2.0, 3.0),
                (np.nan, 1.0), (1.0, np.nan), (np.inf, 1.0), (1.0, np.inf)):
        t = RoiTool("polygon", 1)
        t.scale = bad
        assert not t.editable and t.hint == HINTS["polygon"]
        t.press(10, 10); t.press(10, 10); t.release(10, 10)
        assert len(t.points) == 2 and not t.dragging
        t.double_click(10, 10)
        assert t.done and len(t.result["points"]) == 2
    for d in ("polygon", "line"):                       # the old double click, whatever came before it
        t = RoiTool(d, 1)
        t.double_click(3, 3)
        assert t.done and t.result["points"] == []
        t = RoiTool(d, 1)
        t.press(1, 1); t.press(2, 2); t.key("backspace"); t.double_click(2, 2)
        assert t.done and t.result["points"] == [(1.0, 1.0)]
    t = RoiTool("rectangle", 1)
    t.scale = (10.0, 10.0)                              # only polygons and lines have corners to hold
    t.press(10, 10); t.move(10.1, 10.1)
    assert not t.editable and t.handles() is None and t.hot_corner is None and not t.dragging
    assert RoiTool("line", 1).hint == HINTS["line"]
    for d in ("rectangle", "single voxels", "contiguous", "surface polygon"):
        t = RoiTool(d, 1)
        t.scale = (10.0, 10.0)
        t.double_click(3, 3); t.leave()                 # a double click is the polygon's and the line's
        assert not t.finished and not t.dragging


def test_a_dragged_corner_follows_the_pointer():
    from mrpytools.roi.tools import CLICK_PX, EDGE_PX, PICK_PX
    assert (PICK_PX, EDGE_PX, CLICK_PX) == (6.0, 4.0, 5.0)
    t = _triangle(_editable())
    assert t.points == TRIANGLE and not t.dragging
    t.move(30.3, 10.2)                                  # 3.6 pixels from corner 2: on it
    assert t.hot_corner == 1 and t.handles()["hot"] == 1 and t.handles()["insert"] is None
    (pts, closed), = t.preview()
    assert pts.tolist() == [[10, 10], [30, 10], [30, 30]] and closed      # no rubber band on a corner
    t.press(30.3, 10.2)
    assert t.dragging and t.hot_corner == 1 and t.points == TRIANGLE      # held, nothing added
    t.move(35.3, 12.2, down=True)
    assert t.points[1] == pytest.approx((35.0, 12.0))   # it keeps its place under the pointer
    assert t.hot_corner == 1 and len(t.preview()[0][0]) == 3
    t.move(36.3, 13.2)                                  # (a move that does not say: it follows)
    assert t.points[1] == pytest.approx((36.0, 13.0))
    t.release(40.3, 20.2)
    assert not t.dragging and t.points[1] == pytest.approx((40.0, 20.0)) and not t.finished
    assert t.hot_corner == 1                            # the corner let go is under the pointer:
    t.key("backspace")                                  # Backspace takes it, not the last one
    assert t.points == [(10.0, 10.0), (30.0, 30.0)]
    t.move(50, 50, down=True)                           # nothing is held any more
    assert t.points == [(10.0, 10.0), (30.0, 30.0)] and t.hot_corner is None
    (pts, closed), = t.preview()
    assert pts.shape == (3, 2) and pts[-1].tolist() == [50, 50]           # the rubber band is back
    t.key("x")                                          # (a key that is no tool's: nothing)
    assert t.points == [(10.0, 10.0), (30.0, 30.0)] and not t.finished
    t.key("return")
    assert t.done and t.result["points"] == [(10.0, 10.0), (30.0, 30.0)]
    t.move(60, 60)
    (pts, closed), = t.preview()
    assert len(pts) == 2                                # finished: no rubber band


def test_a_click_moves_nothing_and_a_corner_can_be_placed_by_dragging():
    """What is held starts to move CLICK_PX from the press: the pointer's jitter during a click
    moves nothing. The corner a press adds is held too."""
    t = _editable()
    t.press(10, 10)
    assert t.dragging and t.hot_corner == 0
    t.move(10.4, 10.2, down=True)                       # 4.5 pixels
    t.release(10.4, 10.2)
    assert t.points == [(10.0, 10.0)] and not t.dragging
    _drag(t, (30, 10), (32, 14), (33, 15))              # a new corner, placed by dragging
    assert t.points == [(10.0, 10.0), (33.0, 15.0)]
    t.press(50, 50); t.release(50.6, 50)                # a release 6 pixels away, no move between
    assert t.points[2] == (50.6, 50.0)
    t.press(70, 70); t.release(70.4, 70)                # ... 4 pixels away: a click
    assert t.points[3] == (70.0, 70.0)
    # the three distances count up to and including their limit (a pixel per unit here)
    t = _editable(scale=(1.0, 1.0))
    _click(t, 10, 10); _click(t, 40, 10)
    t.move(10, 16)
    assert t.hot_corner == 0                            # 6 pixels: on the corner
    t.move(10, 16.01)
    assert t.hot_corner is None
    t.move(25, 14)
    assert t.handles()["insert"] == (25.0, 10.0)        # 4 pixels: on the edge
    t.move(25, 14.01)
    assert t.handles()["insert"] is None
    t.press(40, 10); t.move(44.99, 10, down=True)
    assert t.points[1] == (40.0, 10.0)
    t.move(45, 10, down=True)                           # 5 pixels: a drag
    assert t.points[1] == (45.0, 10.0)


def test_a_move_without_the_button_makes_up_for_a_release_not_seen():
    """The button came up outside the window: the first move that says it is up lets go, as the
    release would have; so does the next press, before it does its own work."""
    t = _triangle(_editable())
    t.press(30, 30)
    t.move(40, 40, down=True)
    assert t.dragging and t.points[2] == (40.0, 40.0)
    t.move(60, 60, down=False)
    assert not t.dragging and t.points[2] == (40.0, 40.0)
    t.move(70, 70, down=True)
    assert t.points[2] == (40.0, 40.0)
    t.release(70, 70)                                   # a late release: nothing
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (40.0, 40.0)] and not t.closed
    t.press(60, 10)                                     # a press while one is held starts afresh
    t.press(80, 10)
    t.move(81, 15, down=True)
    assert t.points[3:] == [(60.0, 10.0), (81.0, 15.0)]
    # a click whose release was not seen is still the click: on the first corner it closes ...
    t = _triangle(_editable())
    t.press(10, 10)
    t.move(50, 50, down=False)
    assert t.closed and not t.dragging
    # ... and on an edge it adds its corner at the end
    t = _triangle(_editable())
    t.press(20, 10.2)
    assert len(t.points) == 3
    t.press(50, 50)
    assert t.points[3:] == [(20.0, 10.2), (50.0, 50.0)]


def test_a_dragged_edge_gives_a_corner_and_a_clicked_edge_one_at_the_end():
    t = _triangle(_editable())
    t.move(20, 10.3)                                    # 3 pixels from the edge between corners 1 and 2
    h = t.handles()
    assert h["hot"] is None and h["insert"] == pytest.approx((20.0, 10.0))
    (pts, closed), = t.preview()
    assert pts.shape == (4, 2) and pts[-1].tolist() == [20, 10.3]         # a click here adds at the end
    t.move(20, 10.5)                                    # 5 pixels: off the edge
    assert t.handles()["insert"] is None
    t.press(20, 10.3)                                   # the edge is held; nothing is added yet
    assert t.dragging and t.hot_corner is None and t.points == TRIANGLE
    assert t.handles()["insert"] == pytest.approx((20.0, 10.0)) and len(t.preview()[0][0]) == 3
    t.move(20, 10.6, down=True)                         # 3 pixels: not a drag yet
    assert t.points == TRIANGLE
    t.move(20, 5.3, down=True)                          # dragged: a corner of the edge follows
    assert t.points == [(10.0, 10.0), pytest.approx((20.0, 5.0)), (30.0, 10.0), (30.0, 30.0)]
    assert t.hot_corner == 1 and t.handles()["insert"] is None
    t.release(22, 4.3)
    assert t.points[1] == pytest.approx((22.0, 4.0)) and len(t.points) == 4 and not t.dragging
    # clicked, the edge adds its corner at the end, where it was clicked: getpts' point
    t = _triangle(_editable())
    _click(t, 20, 10.3)
    assert t.points == TRIANGLE + [(20.0, 10.3)]
    # the nearer of two edges in reach; beyond an edge's ends its line is not the edge
    t = _editable()
    for p in ((10, 10), (30, 10), (10, 11)):            # a sharp corner at (30, 10)
        _click(t, *p)
    t.move(15, 10.36)                                   # 3.6 pixels from the first edge, 3.9 from the second
    assert t._hot[:2] == ("edge", 0)
    t.move(15, 10.38)                                   # 3.8 and 3.7 pixels
    assert t._hot[:2] == ("edge", 1)
    t = _editable()
    _click(t, 10, 10); _click(t, 30, 10)
    for x in (0, 40):
        t.move(x, 10)
        assert t.handles()["insert"] is None and t.hot_corner is None
    # two corners at one place: the edge between them has no length, and is not an edge to hold;
    # a press there takes the later of the two
    t.press(50, 50); t.release(30, 10)                  # dragged exactly onto the second corner
    assert t.points[1] == t.points[2] == (30.0, 10.0)
    t.move(60, 60)
    assert t.handles()["insert"] is None
    t.move(30, 10)
    assert t.hot_corner == 2
    _drag(t, (30, 10), (35, 15))
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (35.0, 15.0)]


def test_backspace_removes_the_corner_under_the_pointer_else_the_last():
    t = _triangle(_editable())
    _click(t, 10, 30)
    t.move(30, 10)
    t.key("backspace")                                  # corner 2, under the pointer
    assert t.points == [(10.0, 10.0), (30.0, 30.0), (10.0, 30.0)]
    assert t.hot_corner is None and t.handles()["hot"] is None            # (found afresh: none there now)
    t.key("delete")                                     # ... so the last one (getpts)
    assert t.points == [(10.0, 10.0), (30.0, 30.0)]
    t.press(30, 30)                                     # a corner that is dragged
    t.move(35, 35, down=True)
    t.key("backspace")
    assert t.points == [(10.0, 10.0)] and not t.dragging
    t.release(35, 35)
    assert t.points == [(10.0, 10.0)]
    t.move(10, 10)
    t.key("backspace"); t.key("backspace")              # none left: nothing to remove
    assert t.points == [] and t.handles() is None and not t.finished
    # the last corner, when it is in reach of the pointer too (getpts' Backspace)
    t = _editable(scale=(1.0, 1.0))
    for p in ((10, 10), (30, 10), (30, 30), (12, 10)):
        _click(t, *p)
    t.move(10.5, 10)                                    # 0.5 pixels from the first, 1.5 from the last
    assert t.hot_corner == 0
    t.key("backspace")
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0)]
    # a click still held (its release not seen yet) is done first, then Backspace does its work:
    # on an edge the corner the click adds goes again; on an older corner that corner goes; on
    # the first corner the outline closes and opens again
    t = _triangle(_editable())
    t.press(20, 10.2)
    t.key("backspace")
    assert t.points == TRIANGLE and not t.dragging
    t.release(20, 10.2)                                 # (the click is done already)
    assert t.points == TRIANGLE
    t.press(30, 10)
    t.key("backspace")
    assert t.points == [(10.0, 10.0), (30.0, 30.0)]
    t = _triangle(_editable())
    t.press(10, 10)
    t.key("backspace")
    assert t.points == TRIANGLE and not t.closed and not t.dragging


def test_a_click_on_the_first_corner_closes_the_outline():
    t = _editable()
    _click(t, 10, 10); _click(t, 30, 10)
    _click(t, 10, 10)                                   # two corners: nothing to close
    assert not t.closed and t.points == [(10.0, 10.0), (30.0, 10.0)]
    _click(t, 30, 30)
    _drag(t, (10, 10), (12, 14))                        # the first corner dragged: not a click
    assert not t.closed and t.points[0] == (12.0, 14.0)
    _click(t, 30, 10)                                   # a click on another corner: nothing at all
    assert not t.closed and len(t.points) == 3
    assert t.hint.startswith("Click the polygon corners; Return, a double-click or a right-click finishes")
    assert "a click on the first corner closes the outline" in t.hint
    _click(t, 12, 14)
    assert t.closed and not t.finished
    assert t.hint.startswith("Outline closed: Return, a right-click or a double-click away from it applies it")
    t.key("backspace")                                  # right after the click that closed it (the pointer
    assert not t.closed and len(t.points) == 3          # still on the first corner): open again
    _click(t, 12, 14)
    assert t.closed
    t.move(50, 50)
    (pts, closed), = t.preview()
    assert pts.tolist() == [[12, 14], [30, 10], [30, 30]] and closed      # no rubber band any more
    t.move(30, 10)                                      # over a corner, then a click away from the outline:
    _click(t, 50, 50)
    assert len(t.points) == 3 and t.closed              # nothing is added,
    assert t.hot_corner is None                         # and nothing is under the pointer there
    t.move(21, 22)                                      # a closed outline's edges take a corner at a click:
    assert t.handles()["insert"] == pytest.approx((21.0, 22.0))           # the closing edge,
    _click(t, 21, 22)
    assert t.points[3] == pytest.approx((21.0, 22.0)) and len(t.points) == 4 and t.closed
    _click(t, 30, 20.2)                                 # ... and the others
    assert t.points[2] == pytest.approx((30.0, 20.2)) and len(t.points) == 5
    t.move(30, 10)
    t.key("backspace")                                  # the corner under the pointer: still closed
    assert len(t.points) == 4 and t.closed
    t.move(12, 14)                                      # (no longer right after the closing click:
    t.key("backspace")                                  #  the first corner goes like any other)
    assert len(t.points) == 3 and t.closed and t.points[0] == (30.0, 20.2)
    t.move(50, 50)
    t.key("backspace")                                  # away from the corners: the outline opens again
    assert len(t.points) == 3 and not t.closed and t.hint.startswith("Click the polygon corners")
    _click(t, 60, 60)
    assert len(t.points) == 4 and t.points[-1] == (60.0, 60.0)
    _click(t, 30, 20.2)                                 # closed once more; with two corners left it opens
    assert t.closed
    for p in ((60, 60), (21, 22)):
        t.move(*p)
        t.key("backspace")
    assert len(t.points) == 2 and not t.closed
    t.key("enter")
    assert t.done and len(t.result["points"]) == 2


@pytest.mark.parametrize("method", ["getpts", "roipoly", "getptsNoDoubleClick"])
def test_a_closed_outline_is_adjusted_by_dragging(method):
    """Closed, a corner still follows a drag, and the corner a press on an edge adds follows too."""
    t = _closed_triangle(method)
    _drag(t, (30, 10), (33, 8))
    assert t.points == [(10.0, 10.0), (33.0, 8.0), (30.0, 30.0)] and t.closed and not t.finished
    t = _closed_triangle(method)
    t.press(20, 10.1)
    assert len(t.points) == 4 and t.dragging and t.hot_corner == 1
    t.move(20, 5.1, down=True)
    assert t.points == [(10.0, 10.0), pytest.approx((20.0, 5.0)), (30.0, 10.0), (30.0, 30.0)]
    t.release(21, 4.1)
    assert t.points[1] == pytest.approx((21.0, 4.0)) and t.closed and len(t.points) == 4
    _drag(t, (20, 20), (15, 25))                        # the closing edge: the corner goes to the end
    assert t.points[4] == pytest.approx((15.0, 25.0)) and len(t.points) == 5 and t.points[0] == (10.0, 10.0)


def test_getpts_ends_as_before():
    """roiPolygonMethod 'getpts' (MATLAB's default): a right-click or shift-click adds a final
    point and finishes, a double click finishes -- with the corners edited too."""
    t = _triangle(_editable())
    t.press(10, 30, button=2)                           # a final point
    assert t.done and t.result["points"] == TRIANGLE + [(10.0, 30.0)]
    t = _triangle(_editable())
    t.press(30, 30.2, shift=True)                       # on a corner: it is the final point
    assert t.done and t.result["points"] == TRIANGLE
    t = _triangle(_editable())
    t.press(20, 10.1, button=2)                         # on an edge: a point at the click, at the end
    assert t.done and t.result["points"] == TRIANGLE + [(20.0, 10.1)]
    # closed: a right- or shift-click applies the outline as it is -- wherever it is --; so does a
    # double click away from it, at its press
    for where in ((50, 50), (30, 30), (20, 10)):
        for how in ("right", "shift"):
            t = _closed_triangle()
            t.press(*where, button=2 if how == "right" else 1, shift=how == "shift")
            assert t.done and t.result["points"] == TRIANGLE
    t = _closed_triangle()
    t.press(50, 50); t.release(50, 50); t.double_click(50, 50)
    assert t.done and t.result["points"] == TRIANGLE
    # 'away': more than twice the reach of a corner (12 pixels) and of an edge (8): a double click
    # that just misses one applies nothing, nor does one on a corner or an edge
    for p, more in (((30, 31.1), 0), ((20, 9.3), 0), ((30, 30), 0), ((20, 10), 1)):
        t = _closed_triangle()
        _double(t, *p)
        assert not t.finished and t.closed and len(t.points) == 3 + more
    for p in ((31.3, 30), (20, 9.1)):                   # 13 pixels from a corner, 9 from an edge
        t = _closed_triangle()
        t.press(*p); t.release(*p); t.double_click(*p)
        assert t.done and t.result["points"] == TRIANGLE
    t = RoiTool("polygon", 1, method="nonsense")        # drawROI's else branch
    assert t.method == "getpts"
    assert RoiTool("line", 1, method="roipoly").method == "getpts"        # its line always calls getpts


def test_a_double_click_ends_at_its_release_unless_the_corner_is_dragged():
    """A click that places a corner and a press on it at once come from Qt as a double click:
    with getpts the corner under the second press is held, and the selection ends at the release
    unless the corner was dragged. (Without a scale the double click ends at its press:
    test_polygon_getpts_semantics.)"""
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    assert t.dragging and t.hot_corner == 3 and not t.finished            # held ...
    t.release(10, 30)
    assert t.done and t.result["points"] == TRIANGLE + [(10.0, 30.0)]     # ... the release ends
    t.move(50, 50, down=True); t.press(1, 1); t.key("backspace")          # ignored once finished
    assert len(t.result["points"]) == 4 and t.points == t.result["points"] and t.handles() is None
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30)                  # a corner placed ...
    t.double_click(10.1, 30)                            # ... and taken at once
    t.move(5.1, 35, down=True)
    t.release(5.1, 35)
    assert not t.finished and not t.dragging and t.points[3] == pytest.approx((5.0, 35.0))
    t.press(50, 50); t.release(50, 50)                  # a double click with 4 pixels of jitter: the end
    t.double_click(50, 50); t.move(50.4, 50, down=True); t.release(50.4, 50)
    assert t.done and t.result["points"][-1] == (50.0, 50.0) and len(t.result["points"]) == 5
    # the second release not seen: the next move without the button ends the selection ...
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    t.move(40, 40, down=False)
    assert t.done and len(t.result["points"]) == 4
    # ... or the next press, which adds nothing and holds nothing
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    t.press(50, 50)
    assert t.done and t.points == t.result["points"] == TRIANGLE + [(10.0, 30.0)]
    assert not t.dragging and t.hot_corner is None
    # dragged, then the release not seen: only moved
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    t.move(5, 35, down=True); t.move(40, 40, down=False)
    assert not t.finished and t.points[3] == (5.0, 35.0)
    # Backspace takes the corner the second press holds: nothing ends
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    t.key("backspace"); t.release(10, 30)
    assert not t.finished and t.points == TRIANGLE
    # a second press that is on no corner (the pointer went on 7 pixels): the end, at the press
    t = _triangle(_editable())
    t.press(10, 30); t.release(10, 30); t.double_click(10.7, 30)
    assert t.done and len(t.result["points"]) == 4
    # a second press while the first click is still held does that click first
    t = _triangle(_editable())
    t.press(10, 30)
    t.double_click(10, 30)
    assert t.points == TRIANGLE + [(10.0, 30.0)] and t.dragging and not t.finished
    t.release(10, 30)
    assert t.done and len(t.result["points"]) == 4


def test_a_polygons_double_click_ends_only_where_getpts_would_be_meant_to():
    """Its first click added a corner at the end on free ground, was on the last corner, or
    closed the outline (or there was none): the end. On an older corner or an edge, and after a
    drag, the double click is two clicks."""
    t = _triangle(_editable())
    _double(t, 30, 30)                                  # the last corner
    assert t.done and t.result["points"] == TRIANGLE
    t = _editable()
    _click(t, 10, 10)
    _double(t, 10, 10)                                  # (one corner: the first is the last)
    assert t.done and t.result["points"] == [(10.0, 10.0)]
    t = _triangle(_editable())
    t.press(10, 10); t.release(10, 10)                  # the first corner: closed ...
    assert t.closed
    t.double_click(10, 10)
    assert not t.finished
    t.release(10, 10)                                   # ... and ended
    assert t.done and t.result["points"] == TRIANGLE
    t = _triangle(_editable())
    _double(t, 30, 10)                                  # an older corner: two clicks on it
    assert not t.finished and not t.closed and t.points == TRIANGLE
    t.press(30, 10); t.release(30, 10); t.double_click(30, 10)            # ... the second can drag it
    t.move(35, 5, down=True); t.release(35, 5)
    assert not t.finished and t.points[1] == (35.0, 5.0)
    t = _editable()
    _click(t, 10, 10); _click(t, 30, 10)
    _double(t, 10, 10)                                  # the first of two corners: nothing to close
    assert not t.finished and not t.closed and len(t.points) == 2
    t = _triangle(_editable())
    _double(t, 20, 10.2)                                # an edge: the click's corner at the end, no more
    assert not t.finished and t.points == TRIANGLE + [(20.0, 10.2)]
    t = _triangle(_editable())
    t.press(10, 30); t.move(10.6, 30, down=True); t.release(10.6, 30)     # a corner placed by a 6-pixel drag
    t.double_click(10.6, 30); t.release(10.6, 30)       # and pressed again at once: not getpts' double click
    assert not t.finished and t.points == TRIANGLE + [(10.6, 30.0)]
    t = _triangle(_editable())
    _click(t, 10, 30)
    t.press(30, 10); t.move(30.6, 10, down=True); t.release(30.6, 10)     # an older corner nudged ...
    t.double_click(30.6, 10); t.move(31.2, 10, down=True); t.release(31.2, 10)   # ... twice
    assert not t.finished and t.points[1] == pytest.approx((31.2, 10.0)) and len(t.points) == 4
    t = _triangle(_editable())
    _click(t, 10, 30)
    t.press(30, 10); t.release(30, 10)                  # an older corner, then a second press off it
    t.double_click(30.65, 10); t.release(30.65, 10)
    assert not t.finished and len(t.points) == 4 and t.hot_corner is None
    (pts, closed), = t.preview()
    assert pts[-1].tolist() == [30.65, 10.0]            # (the rubber band runs to the second press)
    # whatever was done before it, a click on free ground is the double click's first click
    t = _triangle(_editable())
    _drag(t, (30, 30), (32, 32))
    _double(t, 50, 50)
    assert t.done and t.result["points"][-1] == (50.0, 50.0) and len(t.result["points"]) == 4
    t = _triangle(_editable())
    _click(t, 30, 10)
    _double(t, 50, 50)
    assert t.done and len(t.result["points"]) == 4
    # Backspace forgets what the last click did: the double press that follows ends, as getpts'
    t = _triangle(_editable())
    _click(t, 10, 30)
    _click(t, 30, 10)
    t.move(60, 60)
    t.key("backspace")
    t.double_click(60, 60)
    assert t.done and t.result["points"] == TRIANGLE


def test_roipoly_closes_the_outline_and_waits():
    """roiPolygonMethod 'roipoly': a double click or a right-click closes the outline, which stays
    to be adjusted; Return, or a double click away from the outline, accepts it."""
    t = _triangle(_editable(method="roipoly"))
    assert "a double-click or right-click closes the outline, Return applies it" in t.hint
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    assert t.closed and not t.finished and len(t.points) == 4
    assert t.hint.startswith("Outline closed: Return or a double-click away from it applies it")
    assert t.dragging                                   # the corner under the second press is held
    t.move(5, 35, down=True)
    t.release(5, 35)
    assert t.points[3] == (5.0, 35.0) and t.closed and not t.finished
    _double(t, 30, 30)                                  # a double click on a corner
    assert not t.finished and len(t.points) == 4
    _double(t, 20, 10.1)                                # ... on an edge: a corner there
    assert not t.finished and len(t.points) == 5 and t.points[1] == pytest.approx((20.0, 10.0))
    _double(t, 30, 31.1)                                # ... 11 pixels from a corner: a near miss
    assert not t.finished and len(t.points) == 5
    t.press(60, 60); t.release(60, 60); t.double_click(60, 60)            # away from the outline
    assert t.done and len(t.result["points"]) == 5
    # the double click closes where getpts' would end: not on an older corner, not on an edge
    # (two clicks), not after a drag -- two quick nudges of a corner close nothing
    t = _triangle(_editable(method="roipoly"))
    _click(t, 10, 30)
    _double(t, 30, 10)
    _double(t, 20, 10.2)
    t.press(10, 30); t.move(10.6, 30, down=True); t.release(10.6, 30)
    t.double_click(10.6, 30); t.release(10.6, 30)
    assert not t.closed and not t.finished and len(t.points) == 5
    _double(t, 20, 10.2)                                # the last corner (the edge's click added it): closed
    assert t.closed and len(t.points) == 5
    # a right-click closes without a new corner (roipoly's); closed, the right button does
    # nothing -- also not its double click, which the window passes as presses --; a shift-click
    # is a click
    t = _triangle(_editable(method="roipoly"))
    t.press(10, 30, shift=True); t.release(10, 30)
    assert not t.closed and len(t.points) == 4
    t.press(60, 60, button=2)
    assert t.closed and not t.finished and len(t.points) == 4 and not t.dragging
    for p in ((60, 60), (30, 30), (20, 10)):
        t.press(*p, button=2); t.release(*p); t.press(*p, button=2); t.release(*p)
    assert not t.finished and len(t.points) == 4 and not t.dragging
    t.key("return")
    assert t.done and len(t.result["points"]) == 4
    # fewer than three corners: nothing to close
    t = _editable(method="roipoly")
    _click(t, 10, 10)
    _double(t, 30, 10)
    t.press(60, 60, button=2)
    assert not t.closed and not t.finished and t.points == [(10.0, 10.0), (30.0, 10.0)]
    _double(t, 30, 30)                                  # the third: closed
    assert t.closed and len(t.points) == 3
    # a click on the first corner closes; a double press that follows it at once does not accept
    # -- wherever it lands
    t = _triangle(_editable(method="roipoly"))
    t.press(10, 10); t.release(10, 10)
    assert t.closed
    t.double_click(60, 60); t.release(60, 60)
    assert t.closed and not t.finished
    t.press(60, 60); t.release(60, 60); t.double_click(60, 60)            # a double click of its own does
    assert t.done
    # without a scale: closing and accepting work, nothing is held
    t = RoiTool("polygon", 1, method="roipoly")
    for p in TRIANGLE:
        t.press(*p)
    t.double_click(30, 30)
    assert t.closed and not t.finished and not t.dragging
    assert t.hint == "Outline closed: Return or a double-click applies it, Esc cancels"
    t.press(50, 50)
    assert len(t.points) == 3
    t.double_click(50, 50)
    assert t.done and len(t.result["points"]) == 3


def test_getptsnodoubleclick_ends_with_return_only():
    """roiPolygonMethod 'getptsNoDoubleClick': every click is a single click
    (getptsNoDoubleClick.m:263-265), Return ends."""
    t = _triangle(_editable(method="getptsNoDoubleClick"))
    assert t.hint.startswith("Click the polygon corners; Return finishes, Esc cancels")
    t.press(10, 30); t.release(10, 30); t.double_click(10, 30)
    assert t.dragging and t.hot_corner == 3             # the second press is a press: on the corner,
    t.move(12, 32, down=True); t.release(12, 32)        # which it can drag
    assert not t.finished and t.points == TRIANGLE + [(12.0, 32.0)]       # (no second point)
    t.press(50, 50, button=2); t.release(50, 50)
    t.press(60, 40, shift=True); t.release(60, 40)
    assert not t.finished and t.points[-2:] == [(50.0, 50.0), (60.0, 40.0)]
    _click(t, 10, 10)                                   # the first corner: closed, as with every method
    assert t.closed and t.hint.startswith("Outline closed: Return applies it, Esc cancels")
    _double(t, 80, 80)
    t.press(80, 80, button=2)
    assert not t.finished
    t.key("return")
    assert t.done and len(t.result["points"]) == 6
    t = RoiTool("polygon", 1, method="getptsNoDoubleClick")           # no scale: MATLAB's two points
    t.press(10, 10); t.double_click(10, 10)
    assert t.points == [(10.0, 10.0), (10.0, 10.0)] and not t.finished
    assert t.hint == "Click the polygon corners; Enter finishes, Backspace removes the last point, Esc cancels"


def test_a_line_takes_every_click_as_getpts_and_its_drags_edit():
    """The line tool, which also picks Calculate Distance's points: a click adds a point at the
    click wherever it is -- on a point (a path may come back to one) and on a segment too --, so
    the points clicked are getpts' points; a drag moves a point or takes a new one out of a
    segment."""
    t = _editable("line")
    assert t.hint.startswith("Click the points of the line; Return, a double-click or a right-click finishes")
    assert "drag a point to move it or a segment to add one" in t.hint
    clicks = [(10, 10), (30, 10), (30, 30), (10, 10), (20, 10), (30.2, 29.9)]    # back to the start, on a
    for p in clicks:                                                             # segment, near a point
        _click(t, *p)
    assert t.points == [(float(x), float(y)) for x, y in clicks] and not t.closed
    t.move(30, 10)                                      # on a point: the line still runs on to the pointer
    (pts, closed), = t.preview()
    assert pts.shape == (7, 2) and not closed and t.hot_corner is not None
    t = _editable("line")
    for p in TRIANGLE:
        _click(t, *p)
    _drag(t, (20, 10.2), (20, 15.2))                    # a point taken out of the first segment
    assert t.points == [(10.0, 10.0), pytest.approx((20.0, 15.0)), (30.0, 10.0), (30.0, 30.0)]
    _drag(t, (30, 30), (35, 35))                        # a point moved
    assert t.points[3] == (35.0, 35.0) and len(t.points) == 4
    t.press(10, 10, button=2)                           # a right-click on a point: the final point
    assert t.done and t.result["points"][-1] == (10.0, 10.0) and len(t.result["points"]) == 5
    # Backspace where the path came back to a point takes the point just added (getpts: the last)
    t = _editable("line", scale=(2.5, 2.5))
    for p in ((10, 10), (30, 10), (30, 30), (10, 10)):
        _click(t, *p)
    t.key("backspace")
    assert t.points == TRIANGLE
    # Return while a click is still held adds its point first; Backspace then takes it again
    for d in ("line", "polygon"):
        t = _triangle(_editable(d))
        t.press(20, 10)                                 # (on a segment / an edge)
        t.key("return")
        assert t.done and t.result["points"] == TRIANGLE + [(20.0, 10.0)]
    t = _triangle(_editable("line"))
    t.press(10, 10)                                     # on the first point
    t.key("backspace")
    assert t.points == TRIANGLE and not t.dragging
    # a line's double click ends the selection wherever it is (getpts): at its release
    t = _triangle(_editable("line"))
    t.press(60, 60); t.release(60, 60); t.double_click(60, 60)
    assert not t.finished
    t.release(60, 60)
    assert t.done and t.result["points"] == TRIANGLE + [(60.0, 60.0)]
    t = _triangle(_editable("line"))
    _double(t, 30, 10)                                  # on an older point
    assert t.done and t.result["points"] == TRIANGLE + [(30.0, 10.0)]
    t = _triangle(_editable("line"))
    _double(t, 20, 10)                                  # on a segment
    assert t.done and t.result["points"] == TRIANGLE + [(20.0, 10.0)]
    t = _triangle(_editable("line"))
    t.press(50, 50); t.release(50.6, 50)                # its first click slipped 6 pixels (the point dragged)
    t.double_click(50.6, 50); t.release(50.6, 50)
    assert t.done and t.result["points"] == TRIANGLE + [(50.6, 50.0)]
    # a star measured from one point (2.5 pixels per unit): six points, as getpts gives
    t = _editable("line", scale=(2.5, 2.5))
    for p in ((100, 100), (160, 100), (100, 100), (100, 160), (100, 100)):
        _click(t, *p)
    _double(t, 40, 100)
    assert t.done and t.result["points"] == [(100.0, 100.0), (160.0, 100.0), (100.0, 100.0), (100.0, 160.0),
                                             (100.0, 100.0), (40.0, 100.0)]


@pytest.mark.parametrize("descriptor", ["line", "polygon"])
@pytest.mark.parametrize("end", ["none", "double", "right"])
def test_clicks_alone_give_the_points_getpts_gives(descriptor, end):
    """Whatever is under them, clicks alone (no drag, no key; the pointer moving in between) end
    with the points clicked, in their order -- for a line every one of them, for a polygon those
    not on a corner (a click on the first corner closes the outline: its test). ``end``: the last
    click is a double click on free ground, or a right-click."""
    rng = np.random.default_rng(7)
    for _ in range(150):
        sx, sy = (float(v) for v in rng.choice([0.7, 2.5, 10.0], 2))
        t = _editable(descriptor, scale=(sx, sy))
        want = []
        for _ in range(int(rng.integers(1, 12))):
            if want and rng.random() < 0.5:             # near a point clicked before, or on a segment
                k = int(rng.integers(len(want)))
                a, b = want[k], want[(k + 1) % len(want)]
                f = rng.choice([0.0, 0.0, 0.3, 0.5])
                x, y = a[0] + f * (b[0] - a[0]) + rng.normal(0, 0.3), a[1] + f * (b[1] - a[1]) + rng.normal(0, 0.3)
            else:
                x, y = rng.uniform(0, 60, 2)
            x, y = float(x), float(y)
            on_corner = any(np.hypot((x - q[0]) * sx, (y - q[1]) * sy) <= 6.0 for q in want)
            t.move(x, y, down=False)
            _click(t, x, y)
            if t.closed:
                break
            if descriptor == "line" or not on_corner:
                want.append((x, y))
        if t.closed:
            continue
        assert t.points == want and not t.dragging and not t.finished
        if end == "double":
            _double(t, 200.0, 200.0)
            assert t.done and t.result["points"] == want + [(200.0, 200.0)]
        elif end == "right":
            t.press(200.0, 200.0, button=2)
            assert t.done and t.result["points"] == want + [(200.0, 200.0)]


def test_corners_are_picked_by_their_distance_on_the_screen():
    """An image drawn 10 pixels per unit across and 1 down: 2 units across are 20 pixels (off the
    corner), 2 units down are 2 pixels (on it)."""
    t = _editable(scale=(10.0, 1.0))
    _click(t, 10, 10)
    t.move(12, 10)
    assert t.hot_corner is None
    t.move(10, 12)
    assert t.hot_corner == 0
    t.move(10, 17)
    assert t.hot_corner is None
    _click(t, 30, 30)
    t.move(20, 23)                                      # the edge passes (20, 20): 3 pixels below it
    assert t.handles()["insert"] is not None
    # a press 5 pixels from a corner takes it; 7 pixels from it, it adds one
    t = _editable()
    _click(t, 10, 10)
    _drag(t, (10.5, 10), (10.5, 10.9))                  # held: dragged, not added
    assert t.points == [pytest.approx((10.0, 10.9))]
    _click(t, 10.7, 10.9)
    assert len(t.points) == 2
    t = _editable(scale=(1.0, 1.0))                     # the nearest of two corners both in reach
    _click(t, 10, 10); _click(t, 20, 10)
    t.move(15.5, 10.5)                                  # 5.5 and 4.5 pixels
    assert t.hot_corner == 1
    t.move(14.5, 10.5)
    assert t.hot_corner == 0


def test_a_dragged_corner_stays_inside_the_bounds():
    """The window gives the image's extent: a corner dragged past it stops at it (outside the
    canvas it could not be taken hold of again); a click outside is where it was clicked."""
    t = _editable()
    t.bounds = (5.5, 2.5, 40.5, 30.5)
    _click(t, 10, 10); _click(t, 30, 10)
    _drag(t, (30, 10), (60, -20))
    assert t.points[1] == (40.5, 2.5)
    _drag(t, (10, 10), (0, 20))
    assert t.points[0] == (5.5, 20.0)
    _drag(t, (23, 11.25), (23, 99))                     # a corner out of the edge as well
    assert t.points[1] == pytest.approx((23.0, 30.5)) and len(t.points) == 3
    _click(t, 50, 50)
    assert t.points[-1] == (50.0, 50.0)
    _drag(t, (60, 60), (61, 70))                        # a new corner placed by dragging
    assert t.points[-1] == (40.5, 30.5)


def test_the_pointer_leaving_the_image_is_on_nothing():
    t = _triangle(_editable())
    _click(t, 10, 30)
    t.move(30, 10)
    assert t.hot_corner == 1
    t.leave()
    assert t.hot_corner is None and t.handles()["hot"] is None
    (pts, closed), = t.preview()
    assert pts.shape == (4, 2)                          # no rubber band to where it left
    t.key("backspace")                                  # the last corner, not the one it was on
    assert t.points == TRIANGLE
    t.press(30, 30); t.move(35, 35, down=True)
    t.leave()                                           # (a held corner stays held, the pointer where it is)
    assert t.dragging
    t.release(36, 36)
    assert t.points[2] == (36.0, 36.0)
    t = _triangle(_editable())
    _click(t, 10, 30)
    t.press(30, 30); t.move(30.1, 30.1, down=True)
    t.leave()
    t.key("backspace")                                  # a click still held is done, then the corner
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (10.0, 30.0)]         # under the pointer goes
    (pts, closed), = t.preview()
    assert len(pts) == 4                                # ... and the rubber band runs to the pointer
    t = RoiTool("rectangle", 1)
    t.press(2, 3); t.move(5, 6); t.leave()
    assert t.preview() == [] and not t.finished
    t.press(5, 6)
    assert t.done


def test_escape_undoes_a_press_that_holds_else_cancels():
    """Esc while a press holds something puts things back as they were before the press -- a
    dragged corner at its place, the corner of an edge or the one the press added gone --; with
    nothing held it cancels the tool."""
    t = _triangle(_editable())
    t.press(30, 30)
    t.move(35, 35, down=True)
    t.key("escape")
    assert not t.finished and not t.dragging and t.points == TRIANGLE
    t.release(35, 35)                                   # (the release finds nothing held)
    assert t.points == TRIANGLE
    t.press(20, 10.2); t.move(20, 5, down=True)         # a corner dragged out of an edge
    assert len(t.points) == 4
    t.key("escape")
    assert t.points == TRIANGLE and not t.dragging
    t.press(50, 50); t.move(55, 55, down=True)          # the corner a press added
    t.key("escape")
    assert t.points == TRIANGLE
    t.press(10, 10)                                     # a click on the first corner, not released yet
    t.key("escape")
    t.release(10, 10)
    assert not t.closed and t.points == TRIANGLE
    t = _closed_triangle()
    t.press(20, 10.1); t.move(20, 5, down=True)         # closed: the corner a press on an edge added
    assert len(t.points) == 4
    t.key("escape")
    assert t.points == TRIANGLE and t.closed and not t.finished
    t.key("escape")
    assert t.cancelled and not t.dragging and t.handles() is None and t.result is None
    t = _triangle(_editable())                          # Return with a corner dragged: where it is
    t.press(30, 30); t.move(35, 35, down=True)
    t.key("enter")
    assert t.done and not t.dragging and t.handles() is None
    t.move(50, 50, down=True); t.double_click(30, 30); t.leave(); t.key("escape")
    assert t.result["points"] == TRIANGLE[:2] + [(35.0, 35.0)] and not t.dragging and t.hot_corner is None
    assert not t.cancelled


def _closed_square(scale=(10.0, 10.0), bounds=None):
    """A closed outline (10, 10) - (30, 10) - (30, 30) - (10, 30), the pointer away from it."""
    t = _editable(scale=scale)
    t.bounds = bounds
    for p in ((10, 10), (30, 10), (30, 30), (10, 30), (10, 10)):
        _click(t, *p)
    assert t.closed and t.points == [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]
    t.move(50, 50, down=False)
    return t


def test_a_drag_inside_a_closed_outline_moves_it_all():
    t = _closed_square()
    assert not t.hot_inside and "drag inside it to move it all" in t.hint
    t.move(20, 20, down=False)
    assert t.hot_inside and t.hot_corner is None and not t.moving      # the pointer inside: a drag would move it
    t.move(10.2, 20, down=False)
    assert not t.hot_inside and t.handles()["insert"] is not None      # on an edge: the edge's
    t.move(9, 20, down=False)
    assert not t.hot_inside                                            # outside
    # a press inside holds the whole outline; less than a drag moves nothing
    t.press(20, 20)
    assert t.dragging and t.moving and t.hot_inside and t.hot_corner is None
    assert t.handles()["insert"] is None and t.handles()["hot"] is None
    t.move(20.4, 20, down=True)
    assert t.points[0] == (10.0, 10.0)
    t.move(25, 22, down=True)                                          # dragged: every corner by (5, 2)
    assert t.points == [(15.0, 12.0), (35.0, 12.0), (35.0, 32.0), (15.0, 32.0)] and t.closed
    t.key("backspace")                                                 # (no corner is meant: nothing)
    assert t.moving and len(t.points) == 4 and t.closed
    t.move(18, 20, down=True)                                          # from where it was pressed, not step by step
    assert t.points == [(8.0, 10.0), (28.0, 10.0), (28.0, 30.0), (8.0, 30.0)]
    t.release(18, 20)
    assert not t.dragging and not t.moving and t.closed and t.points[0] == (8.0, 10.0)
    assert t.hot_inside                                                # (the pointer is still inside)
    # a click inside does nothing
    _click(t, 18, 20)
    assert t.points[0] == (8.0, 10.0) and t.closed and not t.finished
    # Esc during the drag puts the outline back
    t.press(18, 20)
    t.move(40, 40, down=True)
    assert t.points[0] == (30.0, 30.0)
    t.key("escape")
    assert not t.dragging and not t.finished and t.closed and t.points[0] == (8.0, 10.0)
    # Return during the drag accepts it where it is
    t.press(18, 20)
    t.move(19, 21, down=True)
    t.key("enter")
    assert t.done and t.result["points"] == [(9.0, 11.0), (29.0, 11.0), (29.0, 31.0), (9.0, 31.0)]
    # a double click inside, away from the corners and edges, applies the outline, as before
    t = _closed_square()
    _click(t, 20, 20)
    t.double_click(20, 20)
    assert t.done and t.result["points"][0] == (10.0, 10.0)


def test_the_whole_outline_stays_inside_the_bounds():
    t = _closed_square(bounds=(0.5, 0.5, 40.5, 35.5))
    t.press(20, 20)
    t.move(60, 60, down=True)                                          # as far as its last corner goes: its
    assert t.points == [(20.5, 15.5), (40.5, 15.5), (40.5, 35.5), (20.5, 35.5)]     # shape is kept
    t.move(-60, 21, down=True)
    assert t.points == [(0.5, 11.0), (20.5, 11.0), (20.5, 31.0), (0.5, 31.0)]
    t.release(-60, 21)
    # an outline with a corner beyond the bounds (clicked in the margin) is brought in when moved;
    # one larger than the bounds does not move that way
    t = _editable()
    for p in ((-3, 10), (30, 10), (30, 30), (-3, 10)):
        _click(t, *p)
    assert t.closed
    t.bounds = (0.5, 0.5, 40.5, 40.5)
    t.press(20, 15)
    t.move(20, 16, down=True)
    assert t.points == [(0.5, 11.0), (33.5, 11.0), (33.5, 31.0)]
    t.release(20, 16)
    t.bounds = (5.0, 0.5, 20.0, 40.5)                                  # narrower than the outline
    t.press(20, 16)
    t.move(27, 19, down=True)
    assert t.points == [(0.5, 14.0), (33.5, 14.0), (33.5, 34.0)]


def test_only_a_closed_editable_polygon_is_moved_by_a_drag_inside():
    # while the outline is drawn a press inside it adds a corner, as anywhere (getpts)
    t = _editable()
    for p in ((10, 10), (30, 10), (30, 30), (10, 30)):
        _click(t, *p)
    t.move(20, 20, down=False)
    assert not t.hot_inside
    t.press(20, 20)
    t.move(25, 25, down=True)
    assert not t.moving and len(t.points) == 5 and t.points[4] == (25.0, 25.0) and t.points[0] == (10.0, 10.0)
    # outside a closed outline: nothing is held
    t = _closed_square()
    t.press(50, 50)
    assert not t.dragging
    t.move(60, 60, down=True)
    t.release(60, 60)
    assert t.points[0] == (10.0, 10.0)
    # a tool without a scale (a script, the tests before the editing): nothing is held
    t = RoiTool("polygon", 1, method="roipoly")
    for p in ((10, 10), (30, 10), (30, 30)):
        t.press(*p)
    t.double_click(30, 30)
    assert t.closed and not t.editable
    t.press(20, 15)
    assert not t.dragging and not t.hot_inside
    # inside by the even-odd rule: the notch of a concave outline is outside
    t = _editable()
    for p in ((0, 0), (40, 0), (40, 40), (20, 10), (0, 40), (0, 0)):
        _click(t, *p)
    assert t.closed and len(t.points) == 5
    t.move(20, 30, down=False)
    assert not t.hot_inside                                            # in the notch
    t.move(20, 5, down=False)
    assert t.hot_inside
    t.move(5, 30, down=False)
    assert t.hot_inside


def test_arrow_keys_move_the_corner_under_the_pointer_or_the_whole_outline():
    t = _editable()                                                    # 10 screen pixels a unit: a pixel is 0.1
    assert "the arrow keys move the corner under the pointer, else all" in t.hint
    for p in ((10, 10), (30, 10), (30, 30)):
        _click(t, *p)
    t.move(30.2, 10.1, down=False)
    assert t.hot_corner == 1
    assert t.nudge(1, 0) and t.points == [(10.0, 10.0), (30.1, 10.0), (30.0, 30.0)]
    for _ in range(9):                                                 # the same corner, though it leaves the
        t.key("right")                                                 # pointer's reach (6 pixels)
    assert t.points[1] == pytest.approx((31.0, 10.0)) and t.points[0] == (10.0, 10.0) and t.hot_corner == 1
    t.key("Up")
    t.key("shift+down")
    assert t.points[1] == pytest.approx((31.0, 10.9))
    t.move(30.3, 10.1, down=False)                                     # the pointer moved: what is under it now
    assert t.hot_corner is None
    t.key("left")                                                      # nothing: the whole outline
    assert t.points == [pytest.approx(q) for q in ((9.9, 10.0), (30.9, 10.9), (29.9, 30.0))]
    t.key("shift+down")
    assert t.points == [pytest.approx(q) for q in ((9.9, 11.0), (30.9, 11.9), (29.9, 31.0))]
    assert not t.finished and not t.closed and len(t.preview()[0][0]) == 4     # (the rubber band is still there)
    # a closed outline: the same
    t = _closed_square()
    t.key("right")
    assert t.points == [pytest.approx(q) for q in ((10.1, 10.0), (30.1, 10.0), (30.1, 30.0), (10.1, 30.0))]
    t.move(30.1, 30.0, down=False)
    t.key("shift+right")
    assert t.points == [pytest.approx(q) for q in ((10.1, 10.0), (30.1, 10.0), (31.1, 30.0), (10.1, 30.0))]
    assert t.closed and t.hot_corner == 2
    # a press ends it: the corner under it now is another
    t.press(10.1, 30.0)
    t.release(10.1, 30.0)
    t.key("down")
    assert t.points[3] == pytest.approx((10.1, 30.1)) and t.points[2] == pytest.approx((31.1, 30.0))


def test_arrow_keys_while_a_press_holds_something():
    # a corner held: it moves, stays moved when the drag goes on, and the click is no click any more
    t = _closed_square()
    t.press(10.2, 10.1)                                                # on the first corner (a click: nothing)
    t.key("shift+right")
    assert t.points[0] == pytest.approx((11.0, 10.0)) and t.dragging and t.hot_corner == 0
    t.move(12.2, 10.1, down=True)                                      # 2 units on: the corner too, from where it is
    assert t.points[0] == pytest.approx((13.0, 10.0))
    t.release(12.2, 10.1)
    assert t.points[0] == pytest.approx((13.0, 10.0)) and t.closed
    # an edge held while the outline is drawn: the arrows take its corner out
    t = _editable()
    for p in ((10, 10), (30, 10), (30, 30)):
        _click(t, *p)
    t.press(20, 10.1)
    assert t.dragging and t.hot_corner is None and len(t.points) == 3
    t.key("down")
    assert len(t.points) == 4 and t.points[1] == pytest.approx((20.0, 10.1)) and t.hot_corner == 1
    t.release(20, 10.1)
    assert len(t.points) == 4                                          # (not a click: no corner at the end)
    # the whole outline held
    t = _closed_square()
    t.press(20, 20)
    t.key("shift+up")
    assert t.moving and t.points[0] == pytest.approx((10.0, 9.0))
    t.move(23, 20, down=True)
    assert t.points[0] == pytest.approx((13.0, 9.0))
    t.release(23, 20)
    assert t.points == [pytest.approx(q) for q in ((13.0, 9.0), (33.0, 9.0), (33.0, 29.0), (13.0, 29.0))]


def test_arrow_keys_keep_to_the_bounds_and_to_polygons_and_lines():
    t = _closed_square(bounds=(0.5, 0.5, 30.5, 40.5))
    for _ in range(3):
        t.key("shift+right")                                           # the whole outline: half a unit is left
    assert t.points == [pytest.approx(q) for q in ((10.5, 10.0), (30.5, 10.0), (30.5, 30.0), (10.5, 30.0))]
    assert not t.nudge(1, 0) and t.nudge(0, 1)
    t.move(30.5, 30.1, down=False)
    assert t.hot_corner == 2
    t.key("shift+right")                                               # a corner: no further than the image
    assert t.points[2] == pytest.approx((30.5, 30.1))
    # the line tool, as the polygon
    t = _editable("line")
    for p in ((10, 10), (30, 10)):
        _click(t, *p)
    t.move(20, 20, down=False)
    t.key("down")
    assert t.points == [pytest.approx(q) for q in ((10.0, 10.1), (30.0, 10.1))]
    # nothing to move: no corner yet, another tool, a tool without a scale, a finished one
    assert not _editable().nudge(1, 0)
    r = RoiTool("rectangle", 1)
    r.scale = (10.0, 10.0)
    r.press(2, 3)
    r.key("right")
    assert r._pts == [(2.0, 3.0)] and not r.nudge(1, 0)
    t = RoiTool("polygon", 1)
    t.press(10, 10)
    t.press(20, 10)
    t.key("right")
    assert t.points == [(10.0, 10.0), (20.0, 10.0)] and not t.nudge(1, 1)
    t = _closed_square()
    t.key("enter")
    t.key("shift+left")
    assert t.done and t.result["points"][0] == (10.0, 10.0) and t.hot_corner is None
    t = _closed_square()
    assert not t.nudge(float("nan"), 0) and not t.nudge(0, 0) and t.points[0] == (10.0, 10.0)
    # with other pixels per unit across than down, a pixel is a pixel each way
    t = _closed_square(scale=(4.0, 20.0))
    t.nudge(2, 2)
    assert t.points[0] == pytest.approx((10.5, 10.1))


@pytest.mark.parametrize("descriptor,method", [("polygon", "getpts"), ("polygon", "roipoly"),
                                               ("polygon", "getptsNoDoubleClick"), ("line", "getpts")])
def test_random_events_keep_the_tool_sound(descriptor, method):
    """Random presses, moves, releases, double presses and keys -- near the corners and edges
    and away from them, with and without the button's state, releases missing: nothing raises,
    and after every event the tool's state holds together."""
    rng = np.random.default_rng(11)
    for trial in range(150):
        t = _editable(descriptor, method, scale=tuple(rng.choice([0.4, 3.0, 10.0, 40.0], 2)))
        if trial % 3 == 0:
            t.bounds = (0.5, 2.5, 60.5, 58.5)
        frozen = None
        for _ in range(60):
            if t._pts and rng.random() < 0.6:
                q = t._pts[int(rng.integers(len(t._pts)))]
                x, y = q[0] + rng.normal(0, 0.5), q[1] + rng.normal(0, 0.5)
            else:
                x, y = rng.uniform(-5, 65, 2)
            what = rng.choice(["press", "press", "move", "move", "release", "release", "double", "key", "leave",
                               "arrow"])
            if what == "press":
                t.press(x, y, button=int(rng.choice([1, 1, 1, 2])), shift=bool(rng.random() < 0.1))
            elif what == "move":
                t.move(x, y, down=[True, False, None][int(rng.integers(3))])
            elif what == "release":
                t.release(x, y)
            elif what == "double":
                t.double_click(x, y)
            elif what == "leave":
                t.leave()
            elif what == "arrow":
                were, held = list(t._pts), t._drag
                edge = held is not None and held["k"] is None and held.get("whole") is None
                t.key(str(rng.choice(["left", "right", "up", "down", "shift+left", "Shift+Right", "shift+up",
                                      "shift+down"])))
                assert len(t._pts) == len(were) + edge  # (an edge held gives its corner; else none comes or goes)
                if t.bounds is not None and were and all(
                        t.bounds[0] <= q[0] <= t.bounds[2] and t.bounds[1] <= q[1] <= t.bounds[3] for q in were):
                    assert all(t.bounds[0] <= q[0] <= t.bounds[2] and t.bounds[1] <= q[1] <= t.bounds[3]
                               for q in t._pts)         # the arrows take nothing off the image
            else:
                t.key(str(rng.choice(["backspace", "backspace", "delete", "enter", "escape", "escape", "x"])))
            n = len(t._pts)
            assert all(isinstance(c, float) and np.isfinite(c) for q in t._pts for c in q)
            assert not t.closed or (descriptor == "polygon" and n >= 3)
            assert t.hot_corner is None or 0 <= t.hot_corner < n
            g = t._drag
            whole = g is not None and g.get("whole") is not None
            assert t.moving == whole and (not whole or (t.closed and len(g["whole"]) == n and g["k"] is None))
            if g is not None and g["k"] is None and not whole:      # an edge held, not dragged yet: an edge of
                assert 0 <= g["edge"] < n - 1 and not t.closed and not g["moved"]     # the open outline
            assert isinstance(t.hint, str) and t.hint.startswith("Outline closed") == t.closed
            h = t.handles()
            assert (h is None) == (t.finished or not n)
            if h is not None:
                assert h["points"].shape == (n, 2) and h["hot"] == t.hot_corner
                assert (h["insert"] is not None) == ((g is not None and g["k"] is None and not whole)
                                                     or (g is None and t._hot is not None and t._hot[0] == "edge"))
            if n:
                (pts, closed), = t.preview()
                on_corner = descriptor == "polygon" and t._hot is not None and t._hot[0] == "node"
                band = (t._cursor is not None and not t.finished and not t.closed and g is None and not on_corner)
                assert len(pts) == n + band and np.all(np.isfinite(pts))
                assert closed == (descriptor == "polygon" and len(pts) > 2)
            else:
                assert t.preview() == []
            if not t.finished and g is None and t._cursor is not None:      # what is under the pointer is never stale
                inside = ("inside",) if t.closed and t._contains(*t._cursor) else None
                assert t._hot == (t._hit(*t._cursor) or inside)
                assert t.hot_inside == (t._hot == ("inside",))
            if t.finished:
                assert not t.dragging and t.hot_corner is None
                state = (t.done, t.cancelled, list(t._pts), None if t.result is None else list(t.result["points"]))
                assert frozen is None or state == frozen
                frozen = state
                assert not t.done or t.result["points"] == t._pts


def _naming_base_coords(shape):
    """Base coordinates that name their pixel: (row, column, 1) at pixel (row, column)."""
    r, c = np.mgrid[1:shape[0] + 1, 1:shape[1] + 1]
    return np.dstack([r, c, np.ones(shape)]).astype(float)


def _named_pixels(coords):
    """The (row, column) pairs in 4 x N coords read from _naming_base_coords."""
    return set(zip(coords[0].astype(int).tolist(), coords[1].astype(int).tolist()))


def _mask_pixels(mask):
    return set(zip(*(np.nonzero(mask)[k] + 1 for k in (0, 1))))


def test_pixel_mask_is_what_draw_roi_takes(monkeypatch):
    """The window's picture of the pixels a tool would take is the geometry draw_roi applies:
    for random rectangles, polygons, lines and toggled voxels -- some reaching beyond the image
    -- the mask's pixels are exactly those whose base coordinates rectangle_coords,
    polygon_coords, line_coords and single_voxel_coords read."""
    monkeypatch.setattr(draw.mlr, "warn", lambda m: None)
    rng = np.random.default_rng(12)
    seen = {"rectangle": 0, "refused": 0, "polygon": 0, "line": 0, "single voxels": 0}
    for shape in ((20, 30), (61, 47), (5, 5)):
        base = _naming_base_coords(shape)
        rows, cols = shape

        def point():
            return (float(rng.uniform(-2, cols + 3)), float(rng.uniform(-2, rows + 3)))
        for _ in range(80):
            region = [point(), point()]
            if rng.random() < 0.6:                              # (mostly inside: a rectangle beyond is refused)
                region = [(min(max(x, 1), cols), min(max(y, 1), rows)) for x, y in region]
            coords = draw.rectangle_coords(base, region)
            mask = draw.pixel_mask(shape, "rectangle", region=region)
            assert mask.shape == shape and mask.dtype == bool
            if coords is None:
                assert not mask.any()
                seen["refused"] += 1
            else:
                assert _mask_pixels(mask) == _named_pixels(coords) and mask.sum() == coords.shape[1]
                seen["rectangle"] += 1
            pts = [point() for _ in range(int(rng.integers(3, 8)))]
            if rng.random() < 0.3:                              # corners on pixel centres too
                pts = [(float(round(x)), float(round(y))) for x, y in pts]
            coords = draw.polygon_coords(base, pts)
            mask = draw.pixel_mask(shape, "polygon", points=pts)
            assert _mask_pixels(mask) == _named_pixels(coords) and mask.sum() == coords.shape[1]
            seen["polygon"] += bool(mask.any())
            pts = [point() for _ in range(int(rng.integers(2, 6)))]
            if rng.random() < 0.3:
                pts.append(pts[-1])                             # (the same point twice)
            coords = draw.line_coords(base, pts)
            mask = draw.pixel_mask(shape, "line", points=pts)
            assert _mask_pixels(mask) == _named_pixels(coords)  # (a line may take a pixel twice)
            seen["line"] += bool(mask.any())
            sel = [(float(round(x)), float(round(y))) for x, y in (point() for _ in range(int(rng.integers(1, 9))))]
            coords = draw.single_voxel_coords(base, sel)
            mask = draw.pixel_mask(shape, "single voxels", selected=sel)
            assert _mask_pixels(mask) == _named_pixels(coords)
            seen["single voxels"] += bool(mask.any())
    assert min(seen.values()) > 20, seen
    # what takes nothing gives an empty mask
    for kind, kw in (("polygon", {"points": [(2, 2), (8, 8)]}), ("line", {"points": [(3, 3)]}),
                     ("line", {"points": [(3, 3), (3, 3)]}), ("single voxels", {"selected": []}),
                     ("rectangle", {}), ("polygon", {}), ("contiguous", {}), ("single voxels", {})):
        mask = draw.pixel_mask((9, 9), kind, **kw)
        assert mask.shape == (9, 9) and not mask.any()
    # the polygon's mask is poly_mask
    pts = np.array([(2.2, 3.1), (17.5, 4.0), (9.3, 15.8)])
    assert np.array_equal(draw.pixel_mask((20, 30), "polygon", points=pts), draw.poly_mask((20, 30), pts[:, 0], pts[:, 1]))


def test_pending_is_what_the_tool_would_give_draw_roi():
    t = RoiTool("rectangle", 1)
    assert t.pending() is None
    t.press(2, 3)
    assert t.pending() == {"region": [(2.0, 3.0), (2.0, 3.0)]}
    t.move(5, 6)
    assert t.pending() == {"region": [(2.0, 3.0), (5.0, 6.0)]}  # to the pointer: what a click there gives
    t.press(5, 6)
    assert t.done and t.result == {"region": [(2.0, 3.0), (5.0, 6.0)]} and t.pending() is None
    # a polygon: its corners, from the third on, without the rubber band; a line: from the second
    for descriptor, least in (("polygon", 3), ("line", 2)):
        t = _editable(descriptor)
        for k, p in enumerate(((10, 10), (30, 10), (30, 30), (10, 30)), start=1):
            _click(t, *p)
            t.move(50, 50, down=False)
            assert t.pending() == (None if k < least else {"points": t.points})
        t.press(30, 30)
        t.move(33, 34, down=True)                               # a corner dragged: as it is now
        assert t.pending()["points"][2] == (33.0, 34.0)
        before = t.pending()
        t.key("enter")
        assert t.done and t.result == before and t.pending() is None
    t = _editable()
    for p in TRIANGLE:
        _click(t, *p)
    t.key("escape")
    assert t.cancelled and t.pending() is None
    # the voxels toggled
    t = RoiTool("single voxels", 1)
    assert t.pending() is None
    t.press(3.4, 4.6)
    t.press(7, 7)
    assert t.pending() == {"selected": [(3.0, 5.0), (7.0, 7.0)]}
    t.press(3.2, 5.1)
    assert t.pending() == {"selected": [(7.0, 7.0)]}
    t.press(7, 7)
    assert t.pending() is None
    # tools whose click decides
    assert RoiTool("contiguous", 1).pending() is None
    s = RoiTool("surface polygon", 1)
    s.press_vertex(5)
    s.press_vertex(9)
    assert s.pending() is None


def _circle(n, cx=30.0, cy=30.0, r=12.0, turns=1.0):
    a = np.linspace(0, 2 * np.pi * turns, n, endpoint=False)
    return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in a]


def _trace(t, points):
    """Press at the first point, the button held through the others, release at the last."""
    t.press(*points[0])
    for p in points[1:-1]:
        t.move(*p, down=True)
    t.release(*points[-1])


def test_simplify_keeps_the_polyline_within_the_tolerance():
    from mrpytools.roi.tools import simplify
    line = [(0, 0), (1, 0.01), (2, -0.01), (3, 0), (4, 5), (5, 5.01), (6, 5)]
    assert simplify(line, 0.1) == [(0.0, 0.0), (3.0, 0.0), (4.0, 5.0), (6.0, 5.0)]
    assert simplify(line, 0.0) == [tuple(map(float, p)) for p in line]             # nothing is within nothing
    assert simplify(line, 100) == [(0.0, 0.0), (6.0, 5.0)]
    assert simplify([], 1) == [] and simplify([(2, 3)], 1) == [(2.0, 3.0)]
    assert simplify([(2, 3), (4, 5)], 1) == [(2.0, 3.0), (4.0, 5.0)]
    # the scale: distances are the screen's -- a bump of 0.2 units is 2 pixels across, 0.2 down
    bump = [(0, 0), (0.2, 5), (0, 10)]
    assert len(simplify(bump, 1.0, scale=(10.0, 1.0))) == 3 and len(simplify(bump, 1.0, scale=(1.0, 10.0))) == 2
    # every point of the original lies within the tolerance of what is kept (random walks)
    rng = np.random.default_rng(13)
    for _ in range(30):
        pts = np.cumsum(rng.normal(0, 1, (200, 2)), axis=0)
        tol = float(rng.uniform(0.2, 3))
        kept = np.array(simplify(pts, tol))
        assert tuple(kept[0]) == tuple(pts[0]) and tuple(kept[-1]) == tuple(pts[-1]) and len(kept) < len(pts)
        a, b = kept[:-1], kept[1:]
        seg = b - a
        for p in pts:
            t = np.clip(np.einsum("ij,ij->i", p - a, seg) / np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-30), 0, 1)
            assert np.min(np.hypot(*(p - a - t[:, None] * seg).T)) <= tol + 1e-9
    # a trace back and forth on one line, and one of a single place
    assert simplify([(0, 0), (5, 0), (2, 0), (7, 0)], 0.5) == [(0.0, 0.0), (7.0, 0.0)]
    assert simplify([(1, 1)] * 5, 0.5) == [(1.0, 1.0), (1.0, 1.0)]


def test_a_freehand_trace_becomes_a_closed_polygon_to_adjust():
    from mrpytools.roi.tools import SIMPLIFY_PX, simplify
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    assert t.outline is None and not t.editable and t.draw_descriptor == "polygon"
    assert t.hint == HINTS["freehand"] and t.preview() == [] and t.pending() is None and t.handles() is None
    circle = _circle(120)
    t.press(*circle[0])
    assert not t.dragging and t.outline is None
    for p in circle[1:60]:
        t.move(*p, down=True)
    (pts, closed), = t.preview()                                # the trace so far, closed as a release would leave it
    assert closed and len(pts) == 60 and t.pending() == {"points": [tuple(p) for p in pts.tolist()]}
    for p in circle[60:]:
        t.move(*p, down=True)
    t.release(*circle[-1])
    # the outline: closed, a polygon's, within 1.5 screen pixels (0.15 units) of the trace, far fewer points
    assert t.outline == "polygon" and t.closed and t.editable and not t.finished
    assert 8 <= len(t.points) < 40 and t.points == simplify(circle, SIMPLIFY_PX, (10.0, 10.0))
    radii = np.hypot(*(np.array(t.points) - (30.0, 30.0)).T)
    assert np.allclose(radii, 12.0, atol=1e-9)                  # (its corners are points of the trace)
    assert t.hint.startswith("Outline closed: Return, a right-click or a double-click away from it applies it")
    assert t.pending() == {"points": t.points} and len(t.handles()["points"]) == len(t.points)
    # ... and from here on it is the polygon tool: a corner dragged, the whole moved, Return
    k, corner = 3, t.points[3]
    t.press(*corner)
    t.move(corner[0] + 2, corner[1] + 1, down=True)
    t.release(corner[0] + 2, corner[1] + 1)
    assert t.points[k] == (corner[0] + 2, corner[1] + 1)
    t.move(30, 30, down=False)
    assert t.hot_inside
    n, first = len(t.points), t.points[0]
    t.press(30, 30)
    t.move(33, 30, down=True)
    t.release(33, 30)
    assert t.points[0] == pytest.approx((first[0] + 3, first[1])) and len(t.points) == n
    t.key("right")
    assert t.points[0] == pytest.approx((first[0] + 3.1, first[1]))
    t.key("enter")
    assert t.done and list(t.result) == ["points"] and len(t.result["points"]) == n


def test_freehand_traces_that_are_none_and_keys_during_a_trace():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    _click(t, 20, 20)                                           # a click: no outline, the tool waits
    assert t.outline is None and not t.finished and t.preview() == []
    _trace(t, [(20, 20), (20.2, 20.1), (20.3, 20.2)])           # less than a drag (5 pixels)
    assert t.outline is None
    _trace(t, [(20, 20), (25, 20), (30, 20), (40, 20)])         # a straight stroke encloses nothing
    assert t.outline is None and not t.finished
    t.key("enter")                                              # nothing to accept yet
    t.key("backspace")
    assert not t.finished and t.outline is None
    t.press(20, 20, button=2)                                   # the right button starts nothing
    t.move(30, 30, down=True)
    assert t.preview() == [] and t.outline is None
    # Escape during a trace drops the trace; again, it cancels
    t.press(20, 20)
    t.move(30, 20, down=True)
    t.move(30, 30, down=True)
    assert len(t.preview()[0][0]) == 3
    t.key("escape")
    assert not t.finished and t.preview() == [] and t.outline is None
    t.release(30, 30)                                           # (the button's release after it: nothing)
    assert t.outline is None
    t.key("escape")
    assert t.cancelled
    # Return during a trace takes the trace as it is
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.press(20, 20)
    for p in ((30, 20), (30, 30), (20, 30)):
        t.move(*p, down=True)
    t.key("enter")
    assert t.done and t.result["points"] == [(20.0, 20.0), (30.0, 20.0), (30.0, 30.0), (20.0, 30.0)]
    # a release that was not seen: a move without the button ends the trace, and so does a press
    for end in ("move", "press"):
        t = RoiTool("freehand", 1)
        t.scale = (10.0, 10.0)
        t.press(20, 20)
        for p in ((30, 20), (30, 30), (20, 30)):
            t.move(*p, down=True)
        if end == "move":
            t.move(50, 50, down=False)
        else:
            t.press(50, 50)                                     # ... a press on the closed outline's outside
        assert t.outline == "polygon" and t.closed and len(t.points) == 4 and not t.dragging
    # a double click's second press starts a trace as a press does
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    _click(t, 20, 20)
    t.double_click(20, 20)
    for p in ((30, 20), (30, 30), (20, 30)):
        t.move(*p, down=True)
    t.release(20, 30)
    assert t.outline == "polygon" and len(t.points) == 4


def test_a_freehand_trace_keeps_to_the_bounds_and_takes_points_by_the_screen():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.bounds = (0.5, 0.5, 40.5, 40.5)
    _trace(t, [(10, 10), (60, 10), (60, 60), (10, 60), (10, 12)])
    assert t.outline == "polygon"
    assert t.points == [(10.0, 10.0), (40.5, 10.0), (40.5, 40.5), (10.0, 40.5), (10.0, 12.0)]
    # points closer than 2 screen pixels to the last one taken are not taken: 400 moves of 0.5 pixels
    # give a point every 4 or 5 moves
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    path = [(10 + 0.05 * k, 10.0) for k in range(200)] + [(20.0, 10 + 0.05 * k) for k in range(200)]
    t.press(*path[0])
    for p in path[1:]:
        t.move(*p, down=True)
    assert 78 < len(t.preview()[0][0]) < 104                    # 20 units = 200 pixels of path
    t.release(15, 22)                                           # an L, the way to the release, the closing edge
    assert t.outline == "polygon" and len(t.points) == 4 and t.points[0] == (10.0, 10.0)
    assert t.points[1] == pytest.approx((20.0, 10.0), abs=0.06) and t.points[2] == pytest.approx((20.0, 20.0), abs=0.2)
    assert t.points[3] == (15.0, 22.0)
    # the trace that comes back to its start has one corner there
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    _trace(t, [(10, 10), (30, 10), (30, 30), (10, 30), (10.05, 10.05)])
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]
    # the roiPolygonMethod's ways to end hold for the closed outline
    t = RoiTool("freehand", 1, method="getptsNoDoubleClick")
    assert t.method == "getptsNoDoubleClick"
    t.scale = (10.0, 10.0)
    _trace(t, [(10, 10), (30, 10), (30, 30), (10, 30)])
    t.press(50, 50, button=2)                                   # (no right-click ending with it)
    t.release(50, 50)
    assert not t.finished and t.hint.startswith("Outline closed: Return applies it")
    # without a scale (a script): every move is a point, none is thinned away but those on a line
    t = RoiTool("freehand", 1)
    _trace(t, [(10, 10), (20, 10), (30, 10), (30, 30), (10, 30)])
    assert t.outline == "polygon" and t.closed and not t.editable
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]
    assert t.hint == "Outline closed: Return or a double-click applies it, Esc cancels"
    t.key("return")
    assert t.done and len(t.result["points"]) == 4


def _disc(cx, cy, r):
    """The pixels whose centres are within r of (cx, cy)."""
    return {(float(x), float(y)) for x in range(int(cx - r) - 1, int(cx + r) + 2)
            for y in range(int(cy - r) - 1, int(cy + r) + 2) if (x - cx) ** 2 + (y - cy) ** 2 <= r * r + 1e-9}


def test_the_brush_paints_the_pixels_within_its_radius_of_the_path():
    from mrpytools.roi.tools import BRUSH_RADII, BRUSH_RADIUS
    t = RoiTool("brush", 1)
    assert t.radius == BRUSH_RADIUS == 1.5 and t.draw_descriptor == "single voxels" and t.outline is None
    assert t.hint.startswith("Brush, radius 1.5 pixels: paint with the mouse button held")
    assert t.pending() is None and t.preview() == []
    t.move(10.2, 10.4, down=False)
    (ring, closed), = t.preview()                               # the brush's reach around the pointer
    assert closed and np.allclose(np.hypot(*(ring - (10.2, 10.4)).T), 1.5) and t.pending() is None
    _click(t, 10.2, 10.4)                                       # a dab
    assert set(t.pending()["selected"]) == _disc(10.2, 10.4, 1.5) and len(t.pending()["selected"]) == 7
    # a stroke: the pixels within the radius of each piece of the path
    t.press(20, 20)
    t.move(26, 20, down=True)
    assert len(t.pending()["selected"]) > 7                     # (the stroke under way counts)
    t.release(26, 23)
    path = set()
    for (x0, y0), (x1, y1) in (((20, 20), (26, 20)), ((26, 20), (26, 23))):
        for x in range(15, 32):
            for y in range(15, 28):
                tt = min(max(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0), 1)
                if (x - x0 - tt * (x1 - x0)) ** 2 + (y - y0 - tt * (y1 - y0)) ** 2 <= 1.5 ** 2 + 1e-9:
                    path.add((float(x), float(y)))
    assert set(t.pending()["selected"]) == _disc(10.2, 10.4, 1.5) | path
    assert t.pending()["selected"] == sorted(t.pending()["selected"])
    # Backspace takes back the last stroke; with Alt / Command held a stroke unpaints
    t.key("backspace")
    assert set(t.pending()["selected"]) == _disc(10.2, 10.4, 1.5)
    t.press(11, 10, alt=True)
    t.release(11, 10)
    assert set(t.pending()["selected"]) == _disc(10.2, 10.4, 1.5) - _disc(11, 10, 1.5) != set()
    t.key("backspace")
    assert set(t.pending()["selected"]) == _disc(10.2, 10.4, 1.5)
    t.key("backspace")
    t.key("backspace")
    assert t.pending() is None and not t.finished
    # [ and ] step the radius through its list, and stop at its ends
    for _ in range(20):
        t.key("[")
    assert t.radius == BRUSH_RADII[0] == 0.71 and t.hint.startswith("Brush, radius 0.71 pixels")
    for x, y in ((10.49, 10.49), (10.5, 10.5), (10.0, 10.0), (9.51, 10.49)):
        b = RoiTool("brush", 1)
        b.radius = BRUSH_RADII[0]
        _click(b, x, y)                                         # the smallest reaches the pixel under the pointer
        assert (float(round(x - 1e-9)), float(round(y - 1e-9))) in b.pending()["selected"] or (x, y) == (10.5, 10.5)
        assert b.pending() is not None
    t.key("]")
    assert t.radius == 1.0 and t.hint.startswith("Brush, radius 1 pixel:")
    for _ in range(20):
        t.key("]")
    assert t.radius == BRUSH_RADII[-1] == 24.0
    _click(t, 50, 50)
    assert set(t.pending()["selected"]) == _disc(50, 50, 24)
    # Return gives the pixels painted, as 'single voxels' takes them
    before = t.pending()
    t.key("enter")
    assert t.done and t.result == before and t.pending() is None and t.preview() == []


def test_brush_strokes_keep_to_the_bounds_and_end_as_the_other_tools():
    t = RoiTool("brush", 1)
    t.bounds = (0.5, 0.5, 20.4999, 10.4999)                     # an image of 10 rows, 20 columns
    t.radius = 3.0
    t.press(-5, 5)
    t.move(30, 5, down=True)
    t.release(18, 14)
    sel = t.pending()["selected"]
    assert min(x for x, y in sel) == 1 and max(x for x, y in sel) == 20
    assert min(y for x, y in sel) == 2 and max(y for x, y in sel) == 10
    _click(t, 100, 100)                                         # all of it beyond the image: no stroke
    assert t.pending()["selected"] == sel and len(t._strokes) == 1
    # a right-click ends, and is not a dab; Escape during a stroke drops the stroke, else cancels
    t.press(10, 5, button=2)
    assert t.done and t.result == {"selected": sel}
    t = RoiTool("brush", 1)
    _click(t, 10, 10)
    t.press(20, 20)
    t.move(25, 20, down=True)
    t.key("escape")
    assert not t.finished and set(t.pending()["selected"]) == _disc(10, 10, 1.5)
    t.release(25, 20)                                           # (the button's release after it: nothing)
    assert set(t.pending()["selected"]) == _disc(10, 10, 1.5)
    t.press(20, 20)
    t.key("backspace")                                          # Backspace during a stroke: that stroke
    assert set(t.pending()["selected"]) == _disc(10, 10, 1.5)
    t.key("escape")
    assert t.cancelled and t.pending() is None
    # a release that was not seen: a move without the button ends the stroke where it was
    t = RoiTool("brush", 1)
    t.press(10, 10)
    t.move(14, 10, down=True)
    t.move(40, 40, down=False)
    assert t._stroke is None and max(x for x, y in t.pending()["selected"]) == 15
    t.press(30, 30)                                             # and a press starts the next
    t.double_click(30, 30)                                      # (a double click's second press: a dab too --
    t.release(30, 30)                                           #  one that paints nothing new is no stroke)
    assert len(t._strokes) == 2
    t.double_click(34, 30)
    t.release(34, 30)
    assert len(t._strokes) == 3
    # Return while a stroke is under way takes the stroke too
    t = RoiTool("brush", 0)
    t.press(10, 10)
    t.key("return")
    assert t.done and set(t.result["selected"]) == _disc(10, 10, 1.5) and t.sgn == 0
    # the brush drives draw_roi's 'single voxels'
    base = _naming_base_coords((30, 30))
    assert _named_pixels(draw.single_voxel_coords(base, t.result["selected"])) == \
        {(int(y), int(x)) for x, y in _disc(10, 10, 1.5)}
    assert _mask_pixels(draw.pixel_mask((30, 30), t.draw_descriptor, **t.result)) == \
        {(int(y), int(x)) for x, y in _disc(10, 10, 1.5)}


@pytest.mark.parametrize("descriptor", ["freehand", "brush"])
def test_random_events_keep_the_freehand_and_brush_tools_sound(descriptor):
    """Random presses, moves, releases, double presses and keys, with and without a scale and
    bounds, releases missing: nothing raises; what the tool shows and would give draw_roi holds
    together; a freehand tool that has its outline is a polygon tool; what is painted or traced
    keeps to the bounds; a finished tool stays as it finished."""
    from mrpytools.roi.tools import BRUSH_RADII
    rng = np.random.default_rng(14)
    for trial in range(150):
        t = RoiTool(descriptor, trial % 2, method=str(rng.choice(METHODS)))
        if trial % 4:
            t.scale = tuple(rng.choice([0.4, 3.0, 10.0, 40.0], 2))
        b = t.bounds = (0.5, 0.5, 40.4999, 30.4999) if trial % 3 == 0 else None
        frozen = None
        for _ in range(80):
            x, y = (rng.uniform(-5, 50, 2) if rng.random() < 0.5 or t._cursor is None
                    else np.array(t._cursor) + rng.normal(0, 1.0, 2))
            what = rng.choice(["press", "move", "move", "move", "move", "release", "release", "double", "key", "leave"])
            if what == "press":
                t.press(x, y, button=int(rng.choice([1, 1, 1, 1, 2])), alt=bool(rng.random() < 0.2),
                        shift=bool(rng.random() < 0.1))
            elif what == "move":
                t.move(x, y, down=[True, True, False, None][int(rng.integers(4))])
            elif what == "release":
                t.release(x, y)
            elif what == "double":
                t.double_click(x, y)
            elif what == "leave":
                t.leave()
            else:
                t.key(str(rng.choice(["backspace", "delete", "enter", "escape", "[", "]", "]", "left", "shift+down", "x"])))
            assert isinstance(t.hint, str) and t.hint
            for pts, closed in t.preview():
                assert np.asarray(pts).ndim == 2 and np.all(np.isfinite(pts))
            p = t.pending()
            assert p is None or (list(p) == [("selected" if descriptor == "brush" else "points")] and len(p[list(p)[0]]))
            assert t.draw_descriptor == ("single voxels" if descriptor == "brush" else "polygon")
            if descriptor == "brush":
                assert t.outline is None and t.radius in BRUSH_RADII and t.handles() is None
                assert t.hint.startswith("Brush, radius %g pixel" % t.radius)
                if p is not None:
                    sel = p["selected"]
                    assert sel == sorted(set(sel)) and all(float(v).is_integer() for q in sel for v in q)
                    assert b is None or all(1 <= q[0] <= 40 and 1 <= q[1] <= 30 for q in sel)
            else:
                assert t.outline in (None, "polygon") and (t._trace is None or t.outline is None)
                if t.outline is None:
                    assert t._pts == [] and not t.closed and not t.dragging and t.handles() is None
                    assert t.hint == HINTS["freehand"]
                    assert b is None or all(b[0] <= q[0] <= b[2] and b[1] <= q[1] <= b[3] for q in t._trace or [])
                elif not t.finished:
                    assert t.hint.startswith("Outline closed") == t.closed
                    assert t.closed == (len(t._pts) >= 3) or not t.closed       # (Backspace may open it)
                    assert (t.handles() is None) == (not t.editable or not t._pts)
            if t.finished:
                state = (t.done, t.cancelled, t.result)
                assert frozen is None or state == frozen
                frozen = state
                assert p is None and t._trace is None and t._stroke is None and not t.dragging
                if t.done:
                    assert list(t.result) == ["selected" if descriptor == "brush" else "points"]


def test_a_surface_boundary_vertex_is_picked_up_and_put_down():
    """The polygon tool on a surface: a boundary vertex picked up (the window's M key says which)
    goes with the pointer until a click puts it down; Esc puts it back, Backspace removes it; the
    tool's clicks are otherwise what they were."""
    t = RoiTool("surface polygon", 1)
    assert "M picks up the point nearest the pointer" in t.hint and t.hint == HINTS["surface polygon"]
    assert t.held_vertex is None and t.hover is None
    for v in (5, 9, 12):
        t.press_vertex(v)
    assert not t.hover_vertex(30) and t.hover == 30 and t.vertices == [5, 9, 12]     # nothing carried: nothing moves
    assert not t.pick_up(3) and not t.pick_up(-1)
    assert t.pick_up(1) and t.held_vertex == 1 and t.vertices == [5, 30, 12]          # it comes to the pointer
    assert t.hint.startswith("Point picked up: click where it goes")
    assert not t.pick_up(0)                                                           # one at a time
    assert t.hover_vertex(31) and t.vertices == [5, 31, 12] and not t.hover_vertex(31)
    assert not t.hover_vertex(-1) and t.vertices == [5, 31, 12] and t.hover is None   # off the surface: it waits
    t.press_vertex(40, alt=True)                                                      # put down, whatever the keys:
    assert t.vertices == [5, 40, 12] and t.held_vertex is None and not t.finished     # no vertex added, no ending
    assert t.hint == HINTS["surface polygon"]
    # Esc puts the vertex carried back -- and cancels only with none carried
    t.hover_vertex(41)
    assert t.pick_up(2) and t.vertices == [5, 40, 41]
    t.hover_vertex(42)
    t.key("escape")
    assert t.vertices == [5, 40, 12] and t.held_vertex is None and not t.finished
    # Backspace removes the vertex carried, else the last one
    assert t.pick_up(0) and t.vertices == [42, 40, 12]
    t.key("backspace")
    assert t.vertices == [40, 12] and t.held_vertex is None
    t.key("backspace")
    assert t.vertices == [40]
    t.key("escape")
    assert t.cancelled
    # picked up before the pointer was on the surface: it stays where it is until the pointer comes
    t = RoiTool("surface polygon", 1)
    t.press_vertex(5)
    t.press_vertex(9)
    assert t.pick_up(0) and t.vertices == [5, 9]
    assert t.hover_vertex(7) and t.vertices == [7, 9]
    t.press_vertex(7)
    t.press_vertex(20)
    t.press_vertex(3, alt=True)                                                       # the ending click, as before
    assert t.done and t.result == {"vertices": [7, 9, 20, 3]} and not t.pick_up(0) and not t.hover_vertex(1)
    # an ending while a vertex is carried cannot be: Return is the image tools'
    t = RoiTool("surface polygon", 1)
    t.press_vertex(5)
    t.pick_up(0)
    t.key("enter")
    assert not t.finished and t.held_vertex == 0
    # the image tools know nothing of it
    p = RoiTool("polygon", 1)
    p.press(1, 1)
    assert not p.pick_up(0) and not p.hover_vertex(3) and p.held_vertex is None and p.hover is None


def test_edited_polygon_drives_draw_roi(rv):  # noqa: F811
    """What the window passes to draw_roi after the corners were moved: the polygon as it stands."""
    v = rv
    ops.new_roi(v)
    t = _editable(scale=(40.0, 40.0))
    for p in ((1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)):
        _click(t, *p)                                   # around pixel (row 2, column 2)
    _drag(t, (2.5, 2.5), (4.5, 3.5))                    # ... its corner pulled out to (4.5, 3.5)
    t.key("return")
    assert draw.draw_roi(v, t.descriptor, t.sgn, **t.result)
    edited = vox(v)
    ops.new_roi(v)
    plain = RoiTool("polygon", 1)
    for p in ((1.5, 1.5), (2.5, 1.5), (4.5, 3.5), (1.5, 2.5)):
        plain.press(*p)
    plain.key("return")
    draw.draw_roi(v, plain.descriptor, plain.sgn, **plain.result)
    assert edited == vox(v) and (2, 2, 2) in edited and len(edited) > 1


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
