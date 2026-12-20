"""Edges of the ROI drawing tools (roi/tools.py, roi/draw.py, roi/surface.py): the tests an
independent review of the drawing features proposed (session 22) -- one for each change of the
code that the tests before did not notice (the letters and numbers in their names are the
review's: N the arrow keys, SH and C the whole outline, P ``pending``, F and S the freehand
trace, B the brush, V the surface's vertices, D roi/draw.py, U the path search), and one for
each of its findings (from ``test_alt_held...`` on)."""
import numpy as np
import pytest

from mrpytools.core.view import view_get, view_set
from mrpytools.roi import draw, ops
from mrpytools.roi.surface import MeshGraph, shortest_path
from mrpytools.roi.tools import RoiTool, simplify

from test_interrogators import DIMS, sess  # noqa: F401
from test_roi import Q, rv, set_slice, vox  # noqa: F401
from test_roi_surface import _grid, surf, vid, N  # noqa: F401
from test_roi_tools import _click, _closed_square, _editable, _trace


def test_whole_hold_arrows_keep_to_the_bounds_N13_N5():
    t = _closed_square(bounds=(0.5, 0.5, 30.5, 40.5))
    t.press(20, 20)                                           # the whole outline held
    for _ in range(3):
        t.key("shift+right")                                  # half a unit is left to the right
    assert t.moving and t.points == [pytest.approx(q) for q in ((10.5, 10.0), (30.5, 10.0), (30.5, 30.0), (10.5, 30.0))]
    t.move(20.2, 20.0, down=True)                             # 2 pixels: no drag by itself, but the hold has moved (N5)
    assert t.points[0] == pytest.approx((10.5, 10.0))         # (held at the bound)
    t.move(19.8, 20.0, down=True)
    assert t.points[0] == pytest.approx((10.3, 10.0))         # follows the pointer at once: 0.5 + (19.8 - 20)


def test_outline_as_wide_as_the_bounds_is_brought_in_SH2():
    t = _editable()
    for p in ((-3, 10), (17, 10), (17, 30), (-3, 10)):
        _click(t, *p)
    t.bounds = (0.5, 0.5, 20.5, 40.5)                         # exactly as wide as the outline (20 units)
    t.move(10, 12, down=False)
    t.key("down")
    assert [q[0] for q in t.points] == [pytest.approx(x) for x in (0.5, 20.5, 20.5)]


def test_contains_is_the_even_odd_rule_C4():
    rng = np.random.default_rng(5)
    for _ in range(200):
        pts = [tuple(map(float, p)) for p in rng.uniform(0, 40, (int(rng.integers(3, 8)), 2))]
        t = RoiTool("polygon", 1)
        t._pts = pts
        for x, y in rng.uniform(-2, 42, (30, 2)):
            n, c = len(pts), 0
            for k in range(n):                                # crossings of the ray to the left (the code: to the right)
                (ax, ay), (bx, by) = pts[k], pts[(k + 1) % n]
                if (ay > y) != (by > y) and x > ax + (y - ay) * (bx - ax) / (by - ay):
                    c += 1
            assert t._contains(float(x), float(y)) == bool(c % 2)


def test_arrows_then_a_double_click_is_two_clicks_N8():
    t = _editable()
    for p in ((10, 10), (30, 10), (30, 30)):
        _click(t, *p)                                         # the last click added a corner at the end
    t.move(50, 50, down=False)
    t.key("right")                                            # an edit: a double click now is no getpts ending
    t.double_click(30.1, 30.0)                                # ... on the last corner
    t.release(30.1, 30.0)
    assert not t.finished


def test_nudge_on_a_finished_tool_N14():
    t = _closed_square()
    t.key("enter")
    assert not t.nudge(1, 0) and t.points[0] == (10.0, 10.0) and t.result["points"][0] == (10.0, 10.0)


def test_a_move_to_the_same_place_keeps_the_arrows_corner_N19_and_a_double_click_ends_it_N21():
    t = _editable()
    for p in ((10, 10), (30, 10), (30, 30)):
        _click(t, *p)
    t.move(30.1, 10.1, down=False)
    for _ in range(8):
        t.key("right")                                        # corner 1 has left the pointer's reach
    t.move(30.1, 10.1, down=False)                            # the pointer has not moved
    assert t.hot_corner == 1
    t.key("right")
    assert t.points[1] == pytest.approx((30.9, 10.0)) and t.points[0] == (10.0, 10.0)
    t = _editable(method="roipoly")
    for p in ((10, 10), (30, 10), (30, 30), (10, 30)):
        _click(t, *p)
    t.move(30.1, 10.1, down=False)
    for _ in range(8):
        t.key("up")                                           # corner 1 has left the pointer's reach
    assert t.hot_corner == 1
    t.double_click(30.1, 10.1)                                # a double click's press where the pointer is: nothing
    t.release(30.1, 10.1)                                     # is under it any more
    assert t.hot_corner is None and not t.finished and not t.closed
    before = t.points
    t.key("right")                                            # ... so the arrows move the whole outline
    assert [q[0] - p[0] for q, p in zip(t.points, before)] == [pytest.approx(0.1)] * 4


def test_pending_of_a_two_point_trace_P4_and_rectangle_after_leave_P5():
    t = RoiTool("freehand", 1)
    t.press(10, 10)
    t.move(20, 10, down=True)
    assert t.pending() is None
    t.move(20, 20, down=True)
    assert t.pending() == {"points": [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0)]}
    r = RoiTool("rectangle", 1)
    r.press(2, 3)
    r.leave()
    assert r.pending() is None


def test_the_release_of_a_trace_keeps_to_the_bounds_F4():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.bounds = (0.5, 0.5, 40.5, 40.5)
    _trace(t, [(10, 10), (30, 10), (30, 30), (60, 70)])
    assert t.outline == "polygon" and t.points[-1] == (40.5, 40.5)


def test_without_a_scale_nothing_is_thinned_F5():
    t = RoiTool("freehand", 1)
    _trace(t, [(10, 10), (30, 10), (30.5, 10.5), (30, 30), (10, 30)])       # (30.5, 10.5): 0.5 from the chord
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (30.5, 10.5), (30.0, 30.0), (10.0, 30.0)]


def test_a_small_trace_is_no_outline_F8_F21():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    _trace(t, [(20, 20), (20.3, 20.0), (20.3, 20.3)])         # a corner of 3 pixels: 4.2 pixels across, less than a drag
    assert t.outline is None and not t.finished
    _trace(t, [(20, 20), (20.4, 20.0), (20.4, 20.4)])         # 5.7 pixels across: an outline
    assert t.outline == "polygon" and len(t.points) == 3
    t = RoiTool("freehand", 1)                                # without a scale: axes units, 0.3
    _trace(t, [(20, 20), (20.2, 20.0), (20.2, 20.1)])
    assert t.outline is None
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)                                    # (0.4 units across is 4 pixels: no drag; F21 takes 0.4 > 0.3)
    _trace(t, [(20, 20), (20.25, 20.0), (20.25, 20.25)])
    assert t.outline is None


def test_the_press_that_ends_a_trace_is_a_press_on_the_outline_F13():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.press(10, 10)
    for p in ((30, 10), (30, 30), (10, 30)):
        t.move(*p, down=True)
    t.press(20, 20, button=2)                                 # the release was not seen; a right press: getpts ends
    assert t.done and len(t.result["points"]) == 4
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.press(10, 10)
    for p in ((30, 10), (30, 30), (10, 30)):
        t.move(*p, down=True)
    t.press(20, 20)                                           # a left press inside: it holds the whole outline
    assert t.moving


def test_what_is_under_the_pointer_when_a_trace_ends_F23():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    _trace(t, [(10, 10), (30, 10), (30, 30), (10, 30), (20, 20)])     # released inside ... on its last corner
    assert t.hot_corner == len(t.points) - 1
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.press(10, 10)
    for p in ((30, 10), (30, 30), (10, 30)):
        t.move(*p, down=True)
    t.move(20, 20, down=False)                                # the release was not seen: the pointer is inside
    assert t.outline == "polygon" and t.hot_inside


def test_a_trace_that_ends_exactly_where_it_began_S3():
    assert simplify([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)], 0.5) == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    _trace(t, [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)])
    assert t.points == [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]


def test_the_constants_S9():
    from mrpytools.roi.tools import SIMPLIFY_PX, TRACE_PX
    assert (TRACE_PX, SIMPLIFY_PX) == (2.0, 1.5)


def test_what_is_painted_is_never_stale_B17_B21_B22():
    t = RoiTool("brush", 1)
    t.press(10, 10)
    a = t.pending()["selected"]
    t.move(20, 10, down=True)
    b = t.pending()["selected"]
    assert len(b) > len(a)                                    # the stroke grows between two looks at it (B17)
    t.key("escape")
    assert t.pending() is None                                # (B21)
    t.press(10, 10)
    assert t.pending() is not None
    t.key("backspace")
    assert t.pending() is None                                # (B22)


def test_vertex_zero_is_a_vertex_V9():
    t = RoiTool("surface polygon", 1)
    for v in (5, 9, 12):
        t.press_vertex(v)
    t.pick_up(1)
    assert t.hover_vertex(0) and t.hover == 0 and t.vertices == [5, 0, 12]
    t.press_vertex(0)
    assert t.vertices == [5, 0, 12] and t.held_vertex is None


def test_keep_out_does_not_hold_back_taking_out_D8(rv):  # noqa: F811
    v = rv
    a = ops.new_roi(v, name="A")
    draw.draw_roi(v, "rectangle", 1, region=[(2, 1), (4, 3)])
    ops.new_roi(v, name="B")
    view_set(v, "showROIs", "all")
    draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (5, 4)])                    # without the option: B shares 4 voxels with A
    assert len(vox(v) & vox(v, a)) == 4
    assert draw.draw_roi(v, "rectangle", 0, region=[(1, 1), (5, 4)], keep_out=True)
    assert vox(v) == set()                                                       # the shared ones are taken out too


def test_keep_out_on_a_surface_D9(surf):  # noqa: F811
    v = surf
    a = ops.new_roi(v, name="A")
    assert draw.draw_roi(v, "polygon", 1, vertices=[vid(1, 1), vid(1, 3), vid(3, 3), vid(3, 1), vid(2, 2)])
    held = {(i + 1, j + 1, 2) for i in range(1, 4) for j in range(1, 4)}
    assert vox(v) == held
    ops.new_roi(v, name="B")
    view_set(v, "showROIs", "all")
    key = [vid(1, 1), vid(1, 5), vid(5, 5), vid(5, 1), vid(3, 4)]
    assert draw.draw_roi(v, "polygon", 1, vertices=key, keep_out=True)
    everything = {(i + 1, j + 1, 2) for i in range(1, 6) for j in range(1, 6)}
    assert vox(v) == everything - held and vox(v, a) == held
    assert draw.draw_roi(v, "polygon", 0, vertices=key, keep_out=True) and vox(v) == set()      # (D9b: only B's)
    draw.draw_roi(v, "polygon", 1, vertices=key)
    assert vox(v) == everything
    assert draw.draw_roi(v, "polygon", 0, vertices=key, keep_out=True) and vox(v) == set()      # (D9b)


def test_held_with_negative_coordinates_D12(rv, monkeypatch):  # noqa: F811
    v = rv
    ops.new_roi(v, name="A")
    ops.new_roi(v, name="B")
    view_set(v, "showROIs", "all")
    theirs = np.array([[-1.0, 5.0], [(1 << 21) - 1.0, -3.0], [2.0, 2.0], [1.0, 1.0]])       # (-1, 2^21 - 1, 2) and (5, -3, 2)
    monkeypatch.setattr("mrpytools.render.rois.get_roi_base_coords", lambda v, b, r: theirs)
    q = np.array([[-2.0, 5.0, -1.0], [-1.0, -3.0, 0.0], [2.0, 2.0, 2.0]])
    #  (-2, -1, 2) is not (-1, 2^21 - 1, 2): without the offset their keys are the same
    assert draw.held_by_other_rois(v, q).tolist() == [False, True, False]


def test_a_line_to_the_last_column_D16(rv):  # noqa: F811
    v = rv
    ops.new_roi(v)
    draw.draw_roi(v, "line", 1, points=[(3, 2), (5, 2)])
    assert vox(v) == {(2, 3, 2), (2, 4, 2), (2, 5, 2)}
    assert draw.pixel_mask(DIMS[:2], "line", points=[(3, 2), (5, 2)]).sum() == 3


def test_flat_map_coordinates_are_the_mean_over_the_depths_D18(rv):  # noqa: F811
    v = rv
    ops.new_roi(v)
    bc = np.array(view_get(v, "cursliceBaseCoords"), dtype=float)
    four = np.stack([bc, bc + np.array([0.0, 0.0, 2.0])], axis=3)                # two depths: slices 2 and 4 -> mean 3
    view_set(v, "cursliceBaseCoords", four)
    assert draw.draw_roi(v, "rectangle", 1, region=[(2, 1), (3, 2)])
    assert vox(v) == {(r, c, 3) for r in (1, 2) for c in (2, 3)}
    assert draw.other_rois_mask(v).shape == DIMS[:2]


def test_the_limit_of_shortest_path_U1_U2_U3_U5_U6():
    vtcs, tris = _grid()
    g = MeshGraph(vtcs, tris)
    # the number of vertices settled before the target is the limit that just finds it
    for a, b in ((vid(0, 0), vid(0, 1)), (vid(0, 0), vid(3, 4)), (vid(3, 3), vid(6, 0)), (vid(0, 0), vid(6, 6))):
        full = shortest_path(g, a, b)
        found = [limit for limit in range(0, N * N + 2) if shortest_path(g, a, b, limit=limit)]
        least = found[0]
        assert found == list(range(least, N * N + 2))                         # found from a limit on, always
        assert all(shortest_path(g, a, b, limit=limit) == full for limit in found)
        # an independent count: the vertices nearer than the target are settled before it, those farther are not
        d = _dijkstra_all(g, a)
        nearer = sum(1 for x in d.values() if x < d[b] - 1e-12)
        not_farther = sum(1 for x in d.values() if x <= d[b] + 1e-12) - 1    # (the target itself is not settled)
        assert nearer <= least <= not_farther, (a, b, least, nearer, not_farther)
    assert shortest_path(g, vid(0, 0), vid(0, 1), limit=0) == []              # nothing may be settled: not even the start
    assert shortest_path(g, vid(0, 0), vid(0, 1), limit=1) == [vid(0, 0), vid(0, 1)]
    # a graph where the target is reached first by a longer way: a search cut short must not return that way
    vt = np.array([[0.0, 0, 0], [10, 0, 0], [1, 1, 0], [2, 2, 0], [3, 1, 0], [4, 0.5, 0]])
    tr = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 1], [2, 4, 1]])
    g2 = MeshGraph(vt, tr)
    full = shortest_path(g2, 0, 1)
    for limit in range(0, 8):
        assert shortest_path(g2, 0, 1, limit=limit) in ([], full), limit


def _dijkstra_all(g, a):
    import heapq
    dist, heap, done = {a: 0.0}, [(0.0, a)], set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        nb, w = g.neighbours(u)
        for x, wx in zip(nb.tolist(), w.tolist()):
            if d + wx < dist.get(x, np.inf):
                dist[x] = d + wx
                heapq.heappush(heap, (d + wx, x))
    return dist


def test_a_click_off_the_surface_does_not_put_the_carried_vertex_down_V16():
    t = RoiTool("surface polygon", 1)
    for v in (5, 9, 12):
        t.press_vertex(v)
    t.hover_vertex(30)
    t.pick_up(1)
    t.press_vertex(-1)                                        # a click beside the surface: the vertex is still carried
    assert t.held_vertex == 1 and t.vertices == [5, 30, 12]
    t.press_vertex(-1, alt=True)
    assert t.held_vertex == 1 and not t.finished


def test_keep_out_with_the_group_shown(rv):  # noqa: F811
    """ROI > Show 'group' / 'group perimeter': viewGet visibleROIs is viewGet roiGroup (numbers, or None)."""
    v = rv
    a = ops.new_roi(v, name="A")
    draw.draw_roi(v, "rectangle", 1, region=[(2, 1), (4, 3)])                    # 9 voxels
    ops.new_roi(v, name="C")
    draw.draw_roi(v, "rectangle", 1, region=[(5, 4), (5, 4)])                    # 1 voxel
    ops.new_roi(v, name="B")                                                     # the current ROI
    for show in ("group", "group perimeter"):
        view_set(v, "showROIs", show)
        for group, held in ((["A"], 9), (["A", "C"], 10), (["B"], 0), (["C"], 1), ([], 0), (["no such ROI"], 0),
                            (["A", "B"], 9)):
            view_set(v, "roiGroup", group)
            assert draw.other_rois_mask(v).sum() == held, (show, group)
    view_set(v, "roiGroup", ["A"])                                               # B itself is not in the group
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (5, 4)], keep_out=True)
    assert not (vox(v) & vox(v, a)) and len(vox(v)) == 20 - 9


# ---- the findings: these fail on the reviewed code ----------------------------------------------
def test_alt_held_at_a_double_clicks_second_press_unpaints():
    t = RoiTool("brush", 1)
    t.press(10, 10)
    t.move(20, 10, down=True)
    t.release(20, 10)
    painted = len(t.pending()["selected"])
    t.press(15, 10, alt=True)                                 # Alt held: a dab unpaints
    t.release(15, 10)
    left = len(t.pending()["selected"])
    assert left < painted
    t.double_click(15, 10, alt=True)                          # a quick second dab reaches the tool as a double click
    t.release(15, 10)
    assert len(t.pending()["selected"]) == left               # (the reviewed code: painted again)


def test_backspace_takes_the_corner_the_arrows_moved():
    t = _editable()
    for p in ((10, 10), (30, 10), (30, 30), (10, 30)):
        _click(t, *p)
    t.move(10.1, 10.1, down=False)                            # on the first corner
    for _ in range(8):
        t.key("right")                                        # it leaves the pointer's reach, and stays the hot one
    assert t.hot_corner == 0
    t.key("backspace")
    assert t.points == [(30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]        # (the reviewed code: the last corner goes)
    t = _closed_square()
    t.move(10.1, 10.1, down=False)
    for _ in range(8):
        t.key("right")
    t.key("backspace")
    assert t.closed and t.points == [(30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]   # (the reviewed code: it opens)


@pytest.mark.parametrize("method", ["getpts", "roipoly"])
def test_a_second_drag_of_the_whole_outline_right_after_the_first_does_not_apply_it(method):
    t = _editable(method=method)
    for p in ((10, 10), (30, 10), (30, 30), (10, 30), (10, 10)):
        _click(t, *p)
    t.press(20, 20)
    t.move(20.6, 20, down=True)                               # 6 pixels: the outline moved
    t.release(20.6, 20)
    t.double_click(20.3, 20)                                  # the next press, 3 pixels from the first: Qt's double click
    assert not t.finished and t.moving                        # (the reviewed code: the outline is applied)
    t.move(25.3, 20, down=True)
    t.release(25.3, 20)
    assert t.points[0] == pytest.approx((15.6, 10.0))
    # a double click of its own, inside and away from the outline, still applies it
    _click(t, 25, 20)
    t.double_click(25, 20)
    assert t.done


def test_the_whole_outline_never_passes_the_windows_bounds():
    """gui/mainwindow.py _tool_scale: the far bounds are just under the last pixel's far edge."""
    bounds = (0.5, 0.5, float(np.nextafter(100.5, 0)), float(np.nextafter(80.5, 0)))
    t = _editable(scale=(4.0, 4.0))
    t.bounds = bounds
    for q in ((6.9, 10), (16.9, 10), (16.9, 20), (6.9, 20), (6.9, 10)):
        _click(t, *q)
    t.press(11.9, 15)
    t.move(400, 15, down=True)
    t.release(400, 15)
    assert max(x for x, y in t.points) <= bounds[2]          # (the reviewed code: 100.5)


def test_a_stroke_out_and_back_is_no_outline():
    t = RoiTool("freehand", 1)
    t.scale = (10.0, 10.0)
    t.press(20, 20)
    for x in np.arange(20.3, 30.01, 0.3):
        t.move(float(x), 20.0, down=True)
    for x in np.arange(30.0, 20.0, -0.3):
        t.move(float(x), 20.02, down=True)
    t.release(20.05, 20.02)
    assert t.outline is None and not t.finished               # (the reviewed code: a closed outline of no pixel)
