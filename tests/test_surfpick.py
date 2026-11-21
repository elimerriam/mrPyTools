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
