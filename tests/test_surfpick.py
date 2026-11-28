import numpy as np

from mrpytools.gui.surfpick import pick_vertex


def test_pick_nearest_vertex_of_the_hit_triangle():
    xy = np.array([[0.0, 0], [10, 0], [0, 10], [10, 10]])
    tris = np.array([[0, 1, 2], [1, 3, 2]])
    assert pick_vertex(xy, tris, (1, 1)) == 0
    assert pick_vertex(xy, tris, (9, 2)) == 1
    assert pick_vertex(xy, tris, (8, 8)) == 3
    assert pick_vertex(xy, tris, (11, 5)) is None
    assert pick_vertex(xy, tris, (-1, -1)) is None


def test_front_most_triangle_wins():
    xy = np.array([[0.0, 0], [10, 0], [0, 10], [0, 0], [10, 0], [0, 10]])       # two overlapping triangles
    tris = np.array([[0, 1, 2], [3, 4, 5]])
    depth = np.array([5.0, 5, 5, 1, 1, 1])
    assert pick_vertex(xy, tris, (1, 1), depth) == 3
    assert pick_vertex(xy, tris, (1, 1), depth, front_is_min=False) == 0


def test_degenerate_triangles_are_ignored():
    xy = np.array([[0.0, 0], [5, 5], [10, 10], [0, 10]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])                # first is collinear
    assert pick_vertex(xy, tris, (2, 8)) == 3


def _old_pick_vertex(screen_xy, tris, point, depth=None, front_is_min=True):
    """pick_vertex as it was before the face boxes (2026-11-28): the reference result."""
    sxy = np.asarray(screen_xy, dtype=float)
    tris = np.asarray(tris, dtype=np.int64)
    px, py = float(point[0]), float(point[1])
    a, b, c = sxy[tris[:, 0]], sxy[tris[:, 1]], sxy[tris[:, 2]]
    lo_x = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])
    hi_x = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])
    lo_y = np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1])
    hi_y = np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1])
    cand = np.flatnonzero((lo_x <= px) & (px <= hi_x) & (lo_y <= py) & (py <= hi_y))
    if cand.size == 0:
        return None
    a, b, c = a[cand], b[cand], c[cand]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / d
        l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / d
        l3 = 1 - l1 - l2
        inside = ok & (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
    hit = cand[inside]
    if hit.size == 0:
        return None
    if depth is not None:
        dz = np.asarray(depth, dtype=float)[tris[hit]].mean(axis=1)
        hit = hit[np.argmin(dz) if front_is_min else np.argmax(dz)]
    else:
        hit = hit[0]
    tri = tris[int(hit)]
    return int(tri[int(np.argmin(np.hypot(sxy[tri, 0] - px, sxy[tri, 1] - py)))])


def test_face_boxes_hold_every_exact_box():
    """face_boxes: per triangle x min, x max, y min, y max (4 x F float32), each a float32 step
    outside the exact float64 value -- never inside it; non-finite corners give boxes no point
    is in."""
    from mrpytools.gui.surfpick import face_boxes
    rng = np.random.default_rng(3)
    xy = rng.uniform(-500, 1500, (400, 2)) + rng.uniform(0, 1e-3, (400, 2))
    tris = rng.integers(0, 400, (900, 3))
    b = face_boxes(xy, tris)
    assert b.shape == (4, 900) and b.dtype == np.float32
    c = xy[tris]                                              # F x 3 x 2
    exact = (c[:, :, 0].min(1), c[:, :, 0].max(1), c[:, :, 1].min(1), c[:, :, 1].max(1))
    assert np.all(b[0] < exact[0]) and np.all(b[1] > exact[1])
    assert np.all(b[2] < exact[2]) and np.all(b[3] > exact[3])
    assert np.all(exact[0] - b[0] < 1e-3) and np.all(b[1] - exact[1] < 1e-3)   # (one step)
    odd = face_boxes(np.array([[0.0, 0], [np.nan, 1], [1e39, 2]]), [[0, 1, 2]])
    assert not np.any((odd[0] <= 0.5) & (0.5 <= odd[1]) & (odd[2] <= 0.5) & (0.5 <= odd[3]))
    assert face_boxes(xy, np.zeros((0, 3), int)).shape == (4, 0)


def test_picking_with_face_boxes_is_the_same_as_without():
    """A projected, folded random surface (overlapping triangles, depths): pick_vertex with the
    boxes computed beforehand gives the vertex the old full scan gives, at random points and at
    the vertices and edge midpoints themselves (where boxes meet)."""
    from mrpytools.gui.surfpick import face_boxes
    rng = np.random.default_rng(7)
    n = 3000
    t = rng.uniform(0, 4 * np.pi, n)
    xyz = np.column_stack([np.cos(t) * (50 + t), np.sin(t) * 40, rng.uniform(-30, 30, n)])
    xy = xyz[:, :2] * 3.1 + 400 + rng.normal(0, 0.01, (n, 2))
    depth = xyz[:, 2]
    tris = np.array([rng.choice(n, 3, replace=False) for _ in range(6000)])
    tris = tris[np.abs(np.ptp(xy[tris][:, :, 0], axis=1)) < 60]          # local triangles
    boxes = face_boxes(xy, tris)
    pts = np.vstack([rng.uniform(xy.min(0) - 5, xy.max(0) + 5, (1500, 2)), xy[:300],
                     (xy[tris[:200, 0]] + xy[tris[:200, 1]]) / 2])
    hits = 0
    for p in pts:
        for front in (True, False):
            old = _old_pick_vertex(xy, tris, p, depth, front_is_min=front)
            assert pick_vertex(xy, tris, p, depth, front_is_min=front, boxes=boxes) == old
            assert pick_vertex(xy, tris, p, depth, front_is_min=front) == old
            hits += old is not None
    assert hits > 500                                          # (most points are on it)


# ------------------------- what the main window draws over its displays (scene items, polylines)
def test_surface_marks_are_depth_tested_dots_toward_the_viewer():
    """An interrogator's marks on a surface: one Points item at the marked vertices (numbers past
    the surface left out), depth-tested and drawn half its size toward the viewer; nothing for no
    marks or 2-D points only."""
    from mrpytools.gui.surfpick import MARK_TAG, surface_mark_items
    from mrpytools.plot.mainimage import ImageMarks
    from mrpytools.plot.scene3d import Points
    vt = np.arange(30.0).reshape(10, 3)
    (p,) = surface_mark_items(vt, ImageMarks(vertices=(5, 10 ** 9, 2), color=(1.0, 0, 0),
                                             size=12.0))
    assert isinstance(p, Points) and p.tag == MARK_TAG
    np.testing.assert_array_equal(p.points, vt[[5, 2]])
    assert not p.on_top and p.toward_viewer == 6.0 and p.size == 12.0 and p.color == (1, 0, 0)
    assert surface_mark_items(vt, None) == []
    assert surface_mark_items(vt, ImageMarks(points=np.array([[1.0, 2.0]]))) == []
    assert surface_mark_items(vt, ImageMarks(vertices=(-1, 10))) == []


def test_surface_roi_tool_preview_items_are_drawn_on_top():
    """The surface polygon tool's feedback: a white line strip per path (2 px), white dots at the
    clicked vertices (8 px), all on top; a one-vertex path is left out."""
    from mrpytools.gui.surfpick import PREVIEW_TAG, surface_preview_items
    from mrpytools.plot.scene3d import Lines, Points, draw_states, Scene
    vt = np.arange(30.0).reshape(10, 3)
    items = surface_preview_items(vt, [[0, 1, 2], [2], [2, 3]], [0, 2, 3])
    assert [type(it) for it in items] == [Lines, Lines, Points]
    np.testing.assert_array_equal(items[0].points, vt[[0, 1, 2]])
    assert items[0].connect == "strip" and items[0].width == 2.0 and items[0].on_top
    assert items[0].tag == PREVIEW_TAG and items[2].tag == PREVIEW_TAG + ":vertices"
    np.testing.assert_array_equal(items[2].points, vt[[0, 2, 3]])
    assert items[2].size == 8.0 and items[2].on_top and items[2].color == (1.0, 1.0, 1.0)
    assert all(not s.depth_test for s in draw_states(Scene("s", items)))
    assert surface_preview_items(vt, [], []) == []
    assert [type(it) for it in surface_preview_items(vt, [], [4])] == [Points]


def test_polylines_are_batched_by_colour_and_placed_as_roi_lines():
    """Surface contours over a 2-D image: placed at ((x - 0.5) * sx, (y - 0.5) * sy) as the ROI
    lines, one batch per colour (in the order the colours appear) with a connect array that ends
    each polyline; polylines of one point are left out."""
    from mrpytools.gui.surfpick import polyline_batches
    wm, gm = (0.9, 0.4, 0.9), (0.4, 0.7, 0.9)
    lines = [(np.array([[1.0, 1], [2, 1], [2, 2]]), wm), (np.array([[5.0, 5], [6, 6]]), gm),
             (np.array([[3.0, 4]]), wm), (np.array([[7.0, 7], [8, 7]]), np.array(wm))]
    out = polyline_batches(lines, sx=2.0, sy=1.0)
    assert [rgb for _, _, rgb in out] == [wm, gm]
    pos, connect, _ = out[0]
    assert pos.dtype == np.float32 and pos.shape == (5, 2)
    np.testing.assert_allclose(pos, [[1, 0.5], [3, 0.5], [3, 1.5], [13, 6.5], [15, 6.5]])
    assert connect.tolist() == [True, True, False, True, False]
    pos, connect, _ = out[1]
    np.testing.assert_allclose(pos, [[9, 4.5], [11, 5.5]])
    assert connect.tolist() == [True, False]
    assert polyline_batches([]) == [] and polyline_batches(None) == []
