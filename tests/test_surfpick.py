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
