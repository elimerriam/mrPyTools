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
    # limit: the search gives up once that many vertices are settled -- a path is the same or none
    far = shortest_path(g, vid(0, 0), vid(6, 6))
    assert far == [vid(k, k) for k in range(7)]
    assert shortest_path(g, vid(0, 0), vid(6, 6), limit=N * N) == far
    assert shortest_path(g, vid(0, 0), vid(6, 6), limit=10) == []
    assert shortest_path(g, vid(1, 1), vid(1, 3), limit=10) == [vid(1, 1), vid(1, 2), vid(1, 3)]
    assert shortest_path(g, vid(2, 2), vid(2, 2), limit=0) == [vid(2, 2)]
    for limit in range(1, N * N + 1):
        p = shortest_path(g, vid(0, 0), vid(3, 4), limit=limit)
        assert p in ([], shortest_path(g, vid(0, 0), vid(3, 4)))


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


@pytest.fixture
def plane(sess):  # noqa: F811
    """The synthetic session with a 4 x 5 x 3 volume base on the scan's grid, every voxel's value
    its own (1 to 60), and the plane base mlrAnatomy's Make plane makes from it, current."""
    from mrpytools.plugins.mlrAnatomy import make_plane_base
    v, _ = sess
    hdr = MatStruct(sform44=Q, qform44=Q.copy(), sform_code=1.0,
                    pixdim=np.array([[1.0], [2.0], [2.0], [3.0], [1], [0], [0], [0]]))
    data = np.arange(1.0, 61.0).reshape(DIMS, order="F")
    vol = isbase(MatStruct(data=data, hdr=hdr, name="vol", permutationMatrix=np.eye(3),
                           curCoords=np.array([[2.0, 3.0, 2.0]]), sliceOrientation=3.0,
                           curCorticalDepth=np.array([[0.5, 0.5]])))[1]
    v.s.baseVolumes = MatStructArray([vol])
    v.s.curBase = 1.0
    view_set(v, "newBase", make_plane_base(view_get(v, "baseVolume", 1)))
    view_set(v, "curBase", 2)
    return v, data


def test_a_plane_base(plane, headless_ui, monkeypatch):
    """A plane base (Make plane) is type 2 like a surface, but its coordMap.dims is the canonical
    volume's size as it is (mlrAnatomyPlugin.m:557), which its coordinates index
    (calcPlaneCoords). viewGet baseSurfaceDims swaps every type-2 base's dims (viewGet.m:1910):
    [5 4 3] for this 4 x 5 x 3 canonical -- the port gives [4 5 3]
    (core.viewget_base_roi.MATLAB_PLANE_SURFACE_DIMS = True gives MATLAB's). MATLAB's
    drawSurfaceROI (:155), searchForVoxel (:372) and mlrGetMouseCoords (:106) assign it and never
    read it; they, and the port's readout, searchForVoxel and surface ROIs, read coordMap.coords:
    every vertex reads the canonical voxel its value was resliced from -- those with y = 5,
    beyond the canonical's first dimension, too --, searchForVoxel finds such a voxel's vertex
    and an ROI drawn over the plane holds all its 20 voxels."""
    from mrpytools.core import viewget_base_roi as VB
    from mrpytools.gui import logic as L
    from mrpytools.plot import searchvoxel as SV
    v, data = plane
    assert view_get(v, "baseType") == 2 and view_get(v, "baseName") == "volPlane"
    cm = view_get(v, "baseCoordMap")
    assert np.ravel(cm.dims).tolist() == [4, 5, 3]
    assert view_get(v, "baseSurfaceDims").tolist() == [[4, 5, 3]]
    with monkeypatch.context() as m:
        m.setattr(VB, "MATLAB_PLANE_SURFACE_DIMS", True)
        assert view_get(v, "baseSurfaceDims").tolist() == [[5, 4, 3]]
    # the readout
    values = np.ravel(view_get(v, "baseVolume").data)
    coords = np.asarray(cm.innerCoords, dtype=float).reshape(-1, 3)    # (a plane: every depth)
    assert coords.shape == (20, 3)
    seen = set()
    for k in range(coords.shape[0]):
        c = L.surface_mouse_coords(v, k)
        x, y, s = (int(t) for t in np.ravel(c["base"]))
        assert values[k] == data[x - 1, y - 1, s - 1]
        np.testing.assert_array_equal(c["scan"], c["base"])      # (base grid == scan grid)
        seen.add((x, y, s))
    assert seen == {(x, y, 2) for x in range(1, 5) for y in range(1, 6)}
    # searchForVoxel
    k = int(np.flatnonzero((coords == [4, 5, 2]).all(axis=1))[0])
    assert SV.nearest_vertex(v, [4, 5, 2]) == (k, 0.0)
    _, defaults, _ = SV.search_params_info(v, 4, 5, 2)
    res = SV.search_for_voxel_apply(v, dict(defaults, baseName="volPlane"))
    assert res.marked and res.vertex == k and res.distance == 0.0
    # drawSurfaceROI: the plane's corners, then a vertex inside (vertex (x, y): (x-1)*5 + y-1)
    ops.new_roi(v)
    corner = lambda x, y: (x - 1) * 5 + (y - 1)            # noqa: E731
    assert draw.draw_roi(v, "polygon", 1, vertices=[corner(1, 1), corner(1, 5), corner(4, 5),
                                                    corner(4, 1), corner(2, 3)])
    assert vox(v) == seen
