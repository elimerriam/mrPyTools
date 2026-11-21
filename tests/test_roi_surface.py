"""Tests for roi/surface.py (polygon ROIs on a surface) on a flat grid 'surface' whose vertex (i, j)
is the voxel (i + 1, j + 1, 2) of the scan grid."""

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isbase
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.roi import draw, ops
from mrpytools.roi.surface import MeshGraph, shortest_path, surface_polygon_vertices

from test_interrogators import sess  # noqa: F401
from test_roi import DIMS, Q, vox

N = 7


def vid(i, j):
    return i * N + j


def _grid():
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    vtcs = np.column_stack([jj.ravel(), ii.ravel(), np.zeros(N * N)]).astype(float)    # display: x = col, y = row
    tris = []
    for i in range(N - 1):
        for j in range(N - 1):
            a, b, c, d = vid(i, j), vid(i, j + 1), vid(i + 1, j), vid(i + 1, j + 1)
            tris += [[a, b, d], [a, d, c]]
    return vtcs, np.array(tris)


@pytest.fixture
def surf(sess):  # noqa: F811
    v, _ = sess
    vtcs, tris = _grid()
    coords = np.zeros((1, N * N, 1, 3))
    for i in range(N):
        for j in range(N):
            coords[0, vid(i, j), 0] = [i + 1, j + 1, 2]          # voxel (i+1, j+1, 2)
    cm = MatStruct(path="/nonexistent", innerSurfaceFileName="in.off", innerCoordsFileName="in.off",
                   outerSurfaceFileName="out.off", outerCoordsFileName="out.off", curvFileName="c.vff",
                   anatFileName="a.hdr", innerCoords=coords, outerCoords=coords.copy(),
                   innerVtcs=vtcs.copy(), outerVtcs=vtcs.copy(), tris=(tris + 1).astype(float), coords=coords,
                   dims=np.array([[float(DIMS[0]), float(DIMS[1]), float(DIMS[2])]]))
    hdr = MatStruct(sform44=Q, qform44=Q.copy(), sform_code=1.0,
                    pixdim=np.array([[1.0], [2.0], [2.0], [3.0], [1], [0], [0], [0]]))
    b = isbase(MatStruct(data=np.ones((1, N * N)), hdr=hdr, name="surf", permutationMatrix=np.eye(3),
                         coordMap=cm, type=2.0, curCorticalDepth=np.array([[0.5, 0.5]])))[1]
    v.s.baseVolumes = MatStructArray([b])
    v.s.curBase = 1.0
    return v


def test_graph_and_shortest_path():
    vtcs, tris = _grid()
    g = MeshGraph(vtcs, tris)
    assert shortest_path(g, vid(1, 1), vid(1, 5)) == [vid(1, j) for j in range(1, 6)]     # straight along the row
    assert shortest_path(g, vid(0, 0), vid(0, 0)) == [vid(0, 0)]
    p = shortest_path(g, vid(0, 0), vid(3, 3))                                           # the diagonal is shorter
    assert p == [vid(k, k) for k in range(4)]
    assert shortest_path(MeshGraph(np.array([[0., 0, 0], [1, 0, 0], [5, 5, 5]]), np.array([[0, 1, 1]])), 0, 2) == []


def test_polygon_vertices_fill_and_boundary(monkeypatch):
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    vtcs, tris = _grid()
    g = MeshGraph(vtcs, tris)
    key = [vid(1, 1), vid(1, 5), vid(5, 5), vid(5, 1), vid(3, 3)]
    got = surface_polygon_vertices(g, tris, key)
    assert set(got.tolist()) == {vid(i, j) for i in range(1, 6) for j in range(1, 6)}
    assert surface_polygon_vertices(g, tris, key[:3]) is None                            # needs >= 4 vertices


def test_polygon_vertices_warn_when_too_few(monkeypatch):
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    vtcs, tris = _grid()
    assert surface_polygon_vertices(MeshGraph(vtcs, tris), tris, [0, 1, 2]) is None
    assert "at least 4" in warned[0]


def test_draw_surface_polygon_roi(surf):
    v = surf
    ops.new_roi(v)
    key = [vid(1, 1), vid(1, 5), vid(5, 5), vid(5, 1), vid(3, 3)]
    assert draw.draw_roi(v, "polygon", 1, vertices=key)
    assert vox(v) == {(i + 1, j + 1, 2) for i in range(1, 6) for j in range(1, 6)}
    assert draw.draw_roi(v, "polygon", 0, vertices=[vid(2, 2), vid(2, 4), vid(4, 4), vid(4, 2), vid(3, 3)])
    assert vox(v) == {(i + 1, j + 1, 2) for i in range(1, 6) for j in range(1, 6)
                      if not (2 <= i <= 4 and 2 <= j <= 4)}
    assert ops.undo_roi(v) and len(vox(v)) == 25
    assert not draw.draw_roi(v, "polygon", 1, vertices=[1, 2])
    assert not draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])                # other tools: not for surfaces


def test_surface_mouse_coords(surf):
    from mrpytools.gui import logic as L
    v = surf
    c = L.surface_mouse_coords(v, vid(2, 3))
    np.testing.assert_array_equal(c["base"], [3, 4, 2])
    assert c["vertex"] == vid(2, 3)
    np.testing.assert_array_equal(c["scan"], [3, 4, 2])               # base grid == scan grid
    assert L.surface_mouse_coords(v, N * N) is None and L.surface_mouse_coords(v, -1) is None
