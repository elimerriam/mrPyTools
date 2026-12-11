"""Tests for render/surfcontours.py: computeIntersection and displaySurfaceOnVolume
(refreshMLRDisplay.m:1013-1217) -- synthetic meshes with known intersections, the chaining's
MATLAB semantics against a literal transcription of the MATLAB code (written here, statement by
statement, unlike the port's vectorised code), the rotations against the display's own image
rotation, and the example session's left surface on anat01_mr_0050."""

import os
import time

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.validate import isbase
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list
from mrpytools.render import surfcontours as SC
from mrpytools.render.base import get_base_slice

DIMS = (20, 24, 16)
CENTRE = (10.0, 12.0, 8.0)


# ----------------------------------------------------------------------------------------------
# a literal transcription of computeIntersection (refreshMLRDisplay.m:1093-1217)
# ----------------------------------------------------------------------------------------------
def _ismember_row(row, rows):
    """``[~,loc] = ismember(row, rows, 'rows')``: the first (1-based) row equal to ``row`` under
    ``==`` (NaN never equal, -0 equal to 0), 0 if none."""
    if rows.shape[0] == 0:
        return 0
    hits = np.flatnonzero(np.all(rows == row, axis=1))
    return int(hits[0]) + 1 if hits.size else 0


def _matlab_chain(first, second):
    """The chaining loop of computeIntersection (:1183-1217), statement by statement: rows deleted
    from both lists, ismember over what remains."""
    first = np.array(first, dtype=float)
    second = np.array(second, dtype=float)
    contours = []
    while first.shape[0] > 0:
        contour = [first[0].copy(), second[0].copy()]
        first = np.delete(first, 0, axis=0)
        second = np.delete(second, 0, axis=0)
        nxt = _ismember_row(contour[-1], first)
        if not nxt:
            nxt = _ismember_row(contour[-1], second)
            found_in_first = False
        else:
            found_in_first = True
        while nxt:
            if found_in_first:
                contour.append(second[nxt - 1].copy())
            else:
                contour.append(first[nxt - 1].copy())
            first = np.delete(first, nxt - 1, axis=0)
            second = np.delete(second, nxt - 1, axis=0)
            nxt = _ismember_row(contour[-1], first)
            if not nxt:
                nxt = _ismember_row(contour[-1], second)
                found_in_first = False
            else:
                found_in_first = True
        contours.append(np.array(contour))
    return contours


def matlab_compute_intersection(triangles, vertices, currentSlice, sliceIndex, rotate,
                                sliceDims, chain=True):
    """computeIntersection transcribed: MATLAB's column-major indexing of vertices(triangles,...)
    and of the transposed triangle matrix, its switch statements, then its chaining."""
    triangles = np.asarray(triangles, dtype=float)
    vertices = np.asarray(vertices, dtype=float)
    axes2D = [a for a in (1, 2, 3) if a != sliceIndex][::-1]
    sliceDims = [float(x) for x in np.ravel(sliceDims)]
    m = np.mod(rotate, 360)
    if m in (-180, 0, 180):
        sliceDims = sliceDims[::-1]

    def V(rows, col):                       # vertices(rows, col), rows 1-based
        return vertices[np.asarray(rows, dtype=np.int64).ravel() - 1, col - 1]

    ntri = triangles.shape[0]
    lin = triangles.ravel(order="F")
    g = np.column_stack([V(lin, axes2D[0]), V(lin, axes2D[1])])
    w = g.reshape((ntri, 3, 2), order="F")
    isWithinSlice = np.any((w[:, :, 0] > 0.5) & (w[:, :, 0] < sliceDims[0] + 0.5) &
                           (w[:, :, 1] > 0.5) & (w[:, :, 1] < sliceDims[1] + 0.5), axis=1)
    triangles = triangles[isWithinSlice, :]
    ntri = triangles.shape[0]
    isAbove = V(triangles.ravel(order="F"), sliceIndex).reshape((ntri, 3), order="F") > currentSlice
    keep = np.flatnonzero(np.any(isAbove, axis=1) & ~np.all(isAbove, axis=1))
    triangles = triangles[keep, :]
    isAbove = isAbove[keep, :]
    a1, a2, a3 = isAbove[:, 0], isAbove[:, 1], isAbove[:, 2]
    lone = np.column_stack([(a1 != a2) & (a1 != a3), (a2 != a1) & (a2 != a3),
                            (a3 != a1) & (a3 != a2)]).T
    tT = triangles.T
    pairVertices = tT.ravel(order="F")[~lone.ravel(order="F")].reshape(
        (2, tT.shape[1]), order="F").T
    loneVertices = tT.ravel(order="F")[lone.ravel(order="F")]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (currentSlice - V(loneVertices, sliceIndex)) / \
            (V(pairVertices[:, 0], sliceIndex) - V(loneVertices, sliceIndex))
        first = np.zeros((len(a), 2))
        first[:, 0] = V(loneVertices, axes2D[0]) + a * (V(pairVertices[:, 0], axes2D[0]) -
                                                        V(loneVertices, axes2D[0]))
        first[:, 1] = V(loneVertices, axes2D[1]) + a * (V(pairVertices[:, 0], axes2D[1]) -
                                                        V(loneVertices, axes2D[1]))
        b = (currentSlice - V(loneVertices, sliceIndex)) / \
            (V(pairVertices[:, 1], sliceIndex) - V(loneVertices, sliceIndex))
        second = np.zeros((len(b), 2))
        second[:, 0] = V(loneVertices, axes2D[0]) + b * (V(pairVertices[:, 1], axes2D[0]) -
                                                         V(loneVertices, axes2D[0]))
        second[:, 1] = V(loneVertices, axes2D[1]) + b * (V(pairVertices[:, 1], axes2D[1]) -
                                                         V(loneVertices, axes2D[1]))
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    if m == 0:
        pass
    elif m in (90, -270):
        first[:, 0] = sliceDims[0] + 1 - first[:, 0]
        second[:, 0] = sliceDims[0] + 1 - second[:, 0]
        first = first @ P
        second = second @ P
    elif m in (180, -180):
        first[:, 0] = sliceDims[0] + 1 - first[:, 0]
        first[:, 1] = sliceDims[1] + 1 - first[:, 1]
        second[:, 0] = sliceDims[0] + 1 - second[:, 0]
        second[:, 1] = sliceDims[1] + 1 - second[:, 1]
    elif m in (270, -90):
        first[:, 1] = sliceDims[1] + 1 - first[:, 1]
        second[:, 1] = sliceDims[1] + 1 - second[:, 1]
        first = first @ P
        second = second @ P
    else:
        rotateRad = rotate / 180 * np.pi
        xform = np.eye(3)
        xform[0:2, 0:2] = [[np.cos(rotateRad), -np.sin(rotateRad)],
                           [np.sin(rotateRad), np.cos(rotateRad)]]
        first = (xform @ np.column_stack([first, np.ones(first.shape[0])]).T).T
        second = (xform @ np.column_stack([second, np.ones(second.shape[0])]).T).T
        first[:, 0] = sliceDims[0] / 2 + first[:, 0]
        first[:, 1] = sliceDims[1] / 2 + first[:, 1]
        second[:, 0] = sliceDims[0] / 2 + second[:, 0]
        second[:, 1] = sliceDims[1] / 2 + second[:, 1]
    if not chain:
        return first, second
    return _matlab_chain(first, second)


def _same_cells(ours, theirs, tol=0.0):
    assert len(ours) == len(theirs), f"{len(ours)} cells vs {len(theirs)}"
    for k, (a, b) in enumerate(zip(ours, theirs)):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, f"cell {k}: {a.shape} vs {b.shape}"
        if tol:
            np.testing.assert_allclose(a, b, rtol=0, atol=tol, err_msg=f"cell {k}")
        else:
            np.testing.assert_array_equal(a, b, err_msg=f"cell {k}")


# ----------------------------------------------------------------------------------------------
# synthetic meshes
# ----------------------------------------------------------------------------------------------
def octahedron(centre=CENTRE, radius=4.0):
    """Vertices (n x 3) and 1-based triangles of an octahedron: +x, -x, +y, -y, +z, -z."""
    c = np.asarray(centre, dtype=float)
    vtcs = np.array([c + radius * e for e in (np.eye(3)[0], -np.eye(3)[0], np.eye(3)[1],
                                               -np.eye(3)[1], np.eye(3)[2], -np.eye(3)[2])])
    tris = []
    for ix in (1, 2):
        for iy in (3, 4):
            for iz in (5, 6):
                tris.append([ix, iy, iz])
    return vtcs, np.array(tris, dtype=float)


def uv_sphere(centre=CENTRE, radius=6.0, n_lat=12, n_lon=18):
    c = np.asarray(centre, dtype=float)
    vtcs = [c + [0, 0, radius]]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            vtcs.append(c + radius * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                                               np.cos(th)]))
    vtcs.append(c - [0, 0, radius])
    vtcs = np.array(vtcs)
    ring = lambda i, j: 1 + (i - 1) * n_lon + (j % n_lon)         # noqa: E731  (0-based)
    tris = []
    for j in range(n_lon):
        tris.append([0, ring(1, j), ring(1, j + 1)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b, cc, d = ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)
            tris += [[a, b, d], [a, d, cc]]
    last = len(vtcs) - 1
    for j in range(n_lon):
        tris.append([ring(n_lat - 1, j), last, ring(n_lat - 1, j + 1)])
    return vtcs, np.array(tris, dtype=float) + 1


def _image_dims(slice_index, rotate, dims=DIMS):
    rows, cols = [d for k, d in enumerate(dims) if k != slice_index - 1]
    return (cols, rows) if rotate in (90, 270) else (rows, cols)


# ----------------------------------------------------------------------------------------------
# compute_intersection on synthetic meshes
# ----------------------------------------------------------------------------------------------
def test_octahedron_axial_slice_is_one_closed_square():
    vtcs, tris = octahedron(radius=4.0)
    c = compute = SC.compute_intersection(tris, vtcs, CENTRE[2] + 1, 3, 0, (DIMS[0], DIMS[1]))
    assert len(compute) == 1
    pts = c[0]
    # four segments joined into one loop that ends where it starts
    assert pts.shape == (5, 2)
    np.testing.assert_array_equal(pts[0], pts[-1])
    # x = image column = dim 2, y = image row = dim 1; the square's corners are 3 voxels out
    expect = {(12.0, 13.0), (12.0, 7.0), (15.0, 10.0), (9.0, 10.0)}
    assert {tuple(p) for p in pts[:-1]} == expect


def test_octahedron_through_a_vertex_and_outside():
    vtcs, tris = octahedron(radius=4.0)
    # the slice through the top vertex (z = 12): no vertex is above, nothing crosses
    assert SC.compute_intersection(tris, vtcs, CENTRE[2] + 4, 3, 0, (20, 24)) == []
    # a slice well below
    assert SC.compute_intersection(tris, vtcs, 1, 3, 0, (20, 24)) == []
    # no triangle with a vertex inside the image: nothing (the in-plane test)
    assert SC.compute_intersection(tris, vtcs + [100, 100, 0], CENTRE[2] + 1, 3, 0, (20, 24)) == []
    # an empty mesh
    assert SC.compute_intersection(np.zeros((0, 3)), vtcs, 9, 3, 0, (20, 24)) == []


@pytest.mark.parametrize("slice_index", [1, 2, 3])
@pytest.mark.parametrize("rotate", [0, 90, 180, 270, -90, 450])
def test_every_orientation_and_rotation_matches_the_literal_transcription(slice_index, rotate):
    for mesh in (octahedron(radius=4.0), uv_sphere(radius=6.0)):
        vtcs, tris = mesh
        for offset in (-2.5, 0.0, 1.0, 3.3):
            sl = CENTRE[slice_index - 1] + offset
            dims = _image_dims(slice_index, rotate % 360)
            ours = SC.compute_intersection(tris, vtcs, sl, slice_index, rotate, dims)
            theirs = matlab_compute_intersection(tris, vtcs, sl, slice_index, rotate, dims)
            _same_cells(ours, theirs)


def test_rotation_not_a_multiple_of_90_keeps_matlabs_untested_branch():
    vtcs, tris = uv_sphere(radius=6.0)
    ours = SC.compute_intersection(tris, vtcs, 8.5, 3, 45, (20, 24))
    theirs = matlab_compute_intersection(tris, vtcs, 8.5, 3, 45, (20, 24))
    assert ours and all(c.shape[1] == 3 for c in ours)           # the homogeneous column stays
    _same_cells(ours, theirs, tol=1e-12)


@pytest.mark.parametrize("slice_index", [1, 2, 3])
@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_contour_points_land_on_their_voxels_in_the_displayed_slice(synth, slice_index, rotate):
    """The contour of the octahedron (corners on whole voxels) in the coordinates of the slice
    image the display builds (get_base_slice: mrImRotate of the coordinate maps): the pixel under
    each contour point is the voxel the point is at."""
    v = synth
    vtcs, tris = octahedron(radius=4.0)
    sl = CENTRE[slice_index - 1] + 1
    im, coords, _ = get_base_slice(v, sl, slice_index, float(rotate), 1, 0)
    contours = SC.compute_intersection(tris, vtcs, sl, slice_index, rotate, im.shape)
    assert len(contours) == 1
    inplane = [k for k in range(3) if k != slice_index - 1]
    for x, y in contours[0]:
        assert x == int(x) and y == int(y)
        voxel = coords[int(y) - 1, int(x) - 1, :, 0]               # row y, column x
        assert voxel[slice_index - 1] == sl
        # the point is one of the octahedron's crossing points: 3 voxels out in plane
        d = voxel - np.asarray(CENTRE)
        assert sorted(abs(d[k]) for k in inplane) == [0.0, 3.0]


def test_pair_order_and_lone_vertex_follow_the_triangle():
    """firstIntersection is on the edge to the first non-lone vertex (in triangle order),
    secondIntersection on the edge to the second."""
    vtcs = np.array([[5.0, 5.0, 10.0], [9.0, 5.0, 6.0], [5.0, 9.0, 6.0]])
    for order in ([1, 2, 3], [2, 3, 1], [3, 1, 2], [1, 3, 2]):
        tri = np.array([order], dtype=float)
        f, s = SC.intersection_segments(tri, vtcs, 8.0, 3, 0, (20, 24))
        others = [k for k in order if k != 1]                   # vertex 1 is alone above
        mid = lambda k: (vtcs[0] + vtcs[k - 1]) / 2              # noqa: E731  (z 8 halfway)
        np.testing.assert_array_equal(f[0], mid(others[0])[[1, 0]])
        np.testing.assert_array_equal(s[0], mid(others[1])[[1, 0]])


def test_chaining_breaks_where_matlab_computes_a_shared_edge_from_both_ends():
    """Two triangles of a quad on opposite sides of their shared edge compute its crossing from
    opposite ends; when the two doubles differ, MATLAB's ismember finds no match and the contour
    breaks into two cells -- reproduced (and found the same way by the transcription)."""
    rng = np.random.default_rng(3)
    for _ in range(2000):
        z = rng.uniform(0.0, 1.0, 4) * 3 + 6.2
        vt = np.array([[5.0, 5.0, z[0]], [5.0, 9.0, z[1]], [9.0, 5.0, z[2]], [9.0, 9.0, z[3]]])
        vt[:, :2] += rng.uniform(-0.5, 0.5, (4, 2))
        # the quad 1-2-4-3 as triangles (1,2,4) and (1,4,3), sharing the edge 1-4. With 1 and 4
        # on opposite sides of the slice and 2 and 3 on opposite sides too, one triangle has 1
        # alone on its side and the other 4: each computes the edge's crossing from its own
        # lone vertex, i.e. from opposite ends
        tris = np.array([[1, 2, 4], [1, 4, 3]], dtype=float)
        sl = 7.7
        above = vt[:, 2] > sl
        if above[0] == above[3] or above[1] == above[2]:
            continue
        f, s = SC.intersection_segments(tris, vt, sl, 3, 0, (20, 24))
        ours = SC.compute_intersection(tris, vt, sl, 3, 0, (20, 24))
        theirs = matlab_compute_intersection(tris, vt, sl, 3, 0, (20, 24))
        _same_cells(ours, theirs)
        shared_equal = any(np.array_equal(p, q) for p in (f[0], s[0]) for q in (f[1], s[1]))
        if not shared_equal:
            assert len(ours) == 2
            break
    else:
        pytest.fail("no quad found whose shared crossing differs between its two triangles")


def test_chain_segments_matches_matlabs_ismember_semantics():
    """Random segments on a coarse grid (many shared and repeated points, both orientations), and
    -0 / NaN: the chaining equals the literal loop."""
    rng = np.random.default_rng(11)
    for trial in range(60):
        n = int(rng.integers(1, 40))
        pts = rng.integers(0, 6, (n, 2, 2)).astype(float)
        f, s = pts[:, 0], pts[:, 1]
        if trial % 5 == 0:
            f[rng.integers(0, n)] = [np.nan, 1.0]
        if trial % 7 == 0:
            f = np.where(f == 0, -0.0, f)
        _same_cells(SC.chain_segments(f, s), _matlab_chain(f, s))
    assert SC.chain_segments(np.zeros((0, 2)), np.zeros((0, 2))) == []


def test_chain_segments_first_in_first_then_in_second():
    # segment 1 ends at (1,1); segment 3 starts there (first intersection) and segment 2 ends
    # there (second intersection): the first intersections are searched first
    f = np.array([[0.0, 0.0], [5.0, 5.0], [1.0, 1.0]])
    s = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    c = SC.chain_segments(f, s)
    np.testing.assert_array_equal(c[0], [[0, 0], [1, 1], [2, 2]])
    np.testing.assert_array_equal(c[1], [[5, 5], [1, 1]])
    # found in the second intersections: that segment's first intersection is appended
    f = np.array([[0.0, 0.0], [3.0, 3.0], [4.0, 4.0]])
    s = np.array([[1.0, 1.0], [1.0, 1.0], [9.0, 9.0]])
    c = SC.chain_segments(f, s)
    np.testing.assert_array_equal(c[0], [[0, 0], [1, 1], [3, 3]])
    np.testing.assert_array_equal(c[1], [[4, 4], [9, 9]])
    # among several matches the first remaining row
    f = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    s = np.array([[1.0, 1.0], [8.0, 8.0], [9.0, 9.0]])
    np.testing.assert_array_equal(SC.chain_segments(f, s)[0], [[0, 0], [1, 1], [8, 8]])


def test_sphere_contours_lie_on_the_mesh():
    """The crossings lie on the sphere's facets: inside the slice's circle, and no nearer to the
    centre than the facets come (each facet's points are within 5% of the radius)."""
    vtcs, tris = uv_sphere(radius=6.0)
    for sl in (3.5, 6.0, 8.0, 11.25):
        h = sl - CENTRE[2]
        contours = SC.compute_intersection(tris, vtcs, sl, 3, 0, (20, 24))
        assert contours
        for c in contours:
            r = np.hypot(c[:, 0] - CENTRE[1], c[:, 1] - CENTRE[0])
            assert np.all(r <= np.sqrt(36 - h ** 2) + 1e-9)
            assert np.all(r >= np.sqrt(max((0.95 * 6) ** 2 - h ** 2, 0)) - 1e-9)


# ----------------------------------------------------------------------------------------------
# surface_contours on a synthetic view
# ----------------------------------------------------------------------------------------------
def _hdr(sform, vox=(1.0, 1.0, 1.0)):
    pd = np.ones((8, 1))
    pd[1:4, 0] = vox
    s = np.asarray(sform, dtype=float)
    return MatStruct(sform44=s, qform44=s.copy(), sform_code=1.0, qform_code=1.0, pixdim=pd)


def volume_base(name="vol", dims=DIMS, sform=np.eye(4), vox=(1.0, 1.0, 1.0)):
    data = np.arange(float(np.prod(dims))).reshape(dims)
    return isbase(MatStruct(data=data, hdr=_hdr(sform, vox), name=name,
                            permutationMatrix=np.eye(3), type=0.0))[1]


def surface_base(name, inner, outer, tris, sform=np.eye(4), vox=(1.0, 1.0, 1.0),
                 inner_vtcs=None, outer_vtcs=None):
    n = len(inner)
    ic = np.asarray(inner, dtype=float).reshape(1, n, 1, 3)
    oc = np.asarray(outer, dtype=float).reshape(1, n, 1, 3)
    iv = np.asarray(inner if inner_vtcs is None else inner_vtcs, dtype=float)
    ov = np.asarray(outer if outer_vtcs is None else outer_vtcs, dtype=float)
    cm = MatStruct(path="/nonexistent", innerSurfaceFileName="in.off",
                   innerCoordsFileName="in.off", outerSurfaceFileName="out.off",
                   outerCoordsFileName="out.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=ic, outerCoords=oc, innerVtcs=iv, outerVtcs=ov,
                   tris=np.asarray(tris, dtype=float), coords=ic,
                   dims=np.array([[float(DIMS[0]), float(DIMS[1]), float(DIMS[2])]]))
    data = np.linspace(-1, 1, n).reshape(1, n)
    return isbase(MatStruct(data=data, hdr=_hdr(sform, vox), name=name,
                            permutationMatrix=np.eye(3), coordMap=cm, type=2.0,
                            curCorticalDepth=np.array([[0.5, 0.5]])))[1]


@pytest.fixture
def synth(tmp_path):
    """A view on a synthetic session: base 1 a 20 x 24 x 16 volume, base 2 a surface whose WM is
    an octahedron of radius 4 and whose GM one of radius 6 about voxel (10, 12, 8), in the same
    frame (base2base the identity), with baseMultiDisplayContours set."""
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    view_set(v, "newBase", volume_base())
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    view_set(v, "newBase", surface_base("surf", wm, gm, tris))
    view_set(v, "baseMultiDisplayContours", 1, 2)
    view_set(v, "curBase", 1)
    yield v
    close_session()


def test_surface_contours_colours_and_order(synth):
    v = synth
    lines = SC.surface_contours(v, 1, CENTRE[2] + 1, 3, 0.0, (20, 24))
    assert [rgb for _, rgb in lines] == [(0.9, 0.4, 0.9), (0.4, 0.7, 0.9)]
    wm, gm = (c for c, _ in lines)
    assert {tuple(p) for p in wm} == {(12.0, 13.0), (12.0, 7.0), (15.0, 10.0), (9.0, 10.0)}
    # the GM octahedron (radius 6): corners 5 voxels out
    assert {tuple(p) for p in gm} == {(12.0, 15.0), (12.0, 5.0), (17.0, 10.0), (7.0, 10.0)}
    # without the flag nothing is drawn
    view_set(v, "baseMultiDisplayContours", 0, 2)
    assert SC.surface_contours(v, 1, CENTRE[2] + 1, 3, 0.0, (20, 24)) == []


def test_two_contour_surfaces_in_base_order_with_one_colour_pair(synth):
    """Two surfaces with baseMultiDisplayContours, drawn in base order -- each its WM/GM lines,
    then its GM/CSF lines -- and, with numberDifferentColors = 1 (refreshMLRDisplay.m:1023),
    both in the first pair of colours. A surface base without the flag, or a volume, adds
    nothing; a surface whose WM contours are empty adds nothing either (:1073)."""
    v = synth
    wm, tris = octahedron((10.0, 12.0, 8.0), radius=2.0)                # inside the first one
    gm, _ = octahedron((10.0, 12.0, 8.0), radius=3.0)
    view_set(v, "newBase", surface_base("inner", wm, gm, tris))          # base 3
    view_set(v, "newBase", volume_base("vol2"))                          # base 4: a volume
    far, _ = octahedron((10.0, 12.0, 30.0), radius=2.0)                  # never on slice 9
    view_set(v, "newBase", surface_base("far", far, far + [0, 0, 1], tris))  # base 5
    for b in (3, 4, 5):
        view_set(v, "baseMultiDisplayContours", 1, b)
    view_set(v, "curBase", 1)
    lines = SC.surface_contours(v, 1, CENTRE[2] + 1, 3, 0.0, (20, 24))
    inner_rgb, outer_rgb = (0.9, 0.4, 0.9), (0.4, 0.7, 0.9)
    assert [rgb for _, rgb in lines] == [inner_rgb, outer_rgb, inner_rgb, outer_rgb]
    assert SC.NUMBER_DIFFERENT_COLORS == 1
    # which line is which: corners 3 and 5 voxels out (base 2: radius 4 and 6), then 1 and 2
    # (base 3: radius 2 and 3), one slice above the centre
    for (c, _), d in zip(lines, (3.0, 5.0, 1.0, 2.0)):
        assert {tuple(p) for p in c[:-1]} == {(12.0, 10.0 + d), (12.0, 10.0 - d),
                                               (12.0 + d, 10.0), (12.0 - d, 10.0)}
    # base 2's flag off: base 3 is the first contour surface, in the same colours
    view_set(v, "baseMultiDisplayContours", 0, 2)
    lines = SC.surface_contours(v, 1, CENTRE[2] + 1, 3, 0.0, (20, 24))
    assert [rgb for _, rgb in lines] == [inner_rgb, outer_rgb]
    assert [max(abs(c[:, 0] - 12.0).max(), abs(c[:, 1] - 10.0).max()) for c, _ in lines] == \
        [1.0, 2.0]


def test_gm_contours_need_wm_contours_matlab_quirk(synth):
    """refreshMLRDisplay.m:1073 tests contoursWM before drawing contoursGM: a slice that cuts only
    the outer boundary shows nothing (kept); gm_requires_wm=False draws it."""
    v = synth
    sl = CENTRE[2] + 5                       # above the WM octahedron, inside the GM one
    s = SC.surface_slice(v, 1, sl, 3, 0.0, (20, 24), 2)
    assert s.contoursWM == [] and len(s.contoursGM) == 1
    assert SC.surface_contours(v, 1, sl, 3, 0.0, (20, 24)) == []
    lines = SC.surface_contours(v, 1, sl, 3, 0.0, (20, 24), gm_requires_wm=False)
    assert len(lines) == 1 and lines[0][1] == (0.4, 0.7, 0.9)
    np.testing.assert_array_equal(lines[0][0], s.contoursGM[0])


def test_surface_contours_warnings(synth, headless_ui):
    v = synth
    assert SC.surface_contours(v, 1, 9, 3, 45.0, (20, 24)) == []
    assert headless_ui.warnings[-1] == SC.WARN_ROTATION
    n = len(headless_ui.warnings)
    assert SC.surface_contours(v, 1, 9, 3, 270.0, (24, 20))            # multiples of 90 draw
    assert len(headless_ui.warnings) == n
    # no base2mag for the displayed base (sform_code 0 and no qform)
    b = view_get(v, "baseVolume", 1).copy(deep=False)
    b.hdr = MatStruct(sform44=np.eye(4), sform_code=0.0, qform44=None, pixdim=b.hdr.pixdim)
    v.s.baseVolumes[0] = b
    assert view_get(v, "base2mag") is None
    assert SC.surface_contours(v, 1, 9, 3, 0.0, (20, 24)) == []
    assert headless_ui.warnings[-1] == SC.WARN_NO_BASE2MAG


def test_surface_contours_are_memoised(synth, monkeypatch):
    v = synth
    calls = []
    real = SC.intersection_segments
    monkeypatch.setattr(SC, "intersection_segments",
                        lambda *a, **k: calls.append(a[2]) or real(*a, **k))
    a = SC.surface_contours(v, 1, 9, 3, 0.0, (20, 24))
    assert len(calls) == 2                                            # WM and GM
    b = SC.surface_contours(v, 1, 9, 3, 0.0, (20, 24))
    assert len(calls) == 2 and all(x[0] is y[0] for x, y in zip(a, b))
    SC.surface_contours(v, 1, 10, 3, 0.0, (20, 24))                   # another slice
    assert len(calls) == 4
    SC.surface_contours(v, 1, 9, 3, 0.0, (20, 24))                    # the first, still cached
    assert len(calls) == 4
    # a new base2base (the surface's sform changed) recomputes
    s = view_get(v, "baseVolume", 2).copy(deep=False)
    sform = np.eye(4)
    sform[0, 3] = 1.0
    s.hdr = _hdr(sform)
    v.s.baseVolumes[1] = s
    moved = SC.surface_contours(v, 1, 9, 3, 0.0, (20, 24))
    assert len(calls) == 6
    np.testing.assert_allclose(moved[0][0][:, 1], a[0][0][:, 1] + 1)   # rows = dim 1, shifted


def test_surface_contours_take_the_surface_into_the_displayed_base(tmp_path):
    """A surface base with 2 mm voxels on a 1 mm volume: base2base maps surface voxel p to volume
    voxel 2p - 1 (shiftOriginXform), and the contours are those of the mapped octahedron."""
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    try:
        view_set(v, "newBase", volume_base())
        wm, tris = octahedron(radius=4.0)
        gm, _ = octahedron(radius=6.0)
        sform = np.diag([2.0, 2.0, 2.0, 1.0])
        view_set(v, "newBase", surface_base("surf2", (wm + 1) / 2, (gm + 1) / 2, tris,
                                            sform=sform, vox=(2.0, 2.0, 2.0)))
        view_set(v, "baseMultiDisplayContours", 1, 2)
        view_set(v, "curBase", 1)
        lines = SC.surface_contours(v, 1, CENTRE[2] + 1, 3, 0.0, (20, 24))
        direct = SC.compute_intersection(tris, wm, CENTRE[2] + 1, 3, 0, (20, 24))
        _same_cells([lines[0][0]], direct, tol=1e-12)
    finally:
        close_session()


# ----------------------------------------------------------------------------------------------
# the example session: the left surface on anat01_mr_0050
# ----------------------------------------------------------------------------------------------
@pytest.fixture
def anat_view(session_dir, monkeypatch):
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    load_anat(v, "anat01_mr_0050.nii", os.path.join(session_dir, "Anatomy"))
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    # the left white-matter surface (the base whose name ends with _left_WM)
    left = [b for b in as_list(lv["view"].baseVolumes) if str(b.name).endswith("_left_WM")]
    assert len(left) == 1, [str(b.name) for b in left]
    view_set(v, "newBase", left[0])
    view_set(v, "baseMultiDisplayContours", 1)
    view_set(v, "curBase", 1)
    yield v
    close_session()


def _left_vertices(v, which="innerCoords"):
    cm = view_get(v, "baseVolume", 2).coordMap
    b2s = view_get(v, "base2base", 2)
    xyz = np.transpose(np.asarray(cm[which], dtype=float), (1, 3, 0, 2))[:, :, 0, 0]
    return cm.tris, np.linalg.solve(b2s, np.column_stack([xyz, np.ones(len(xyz))]).T).T


@pytest.mark.parametrize("case", [(1, 0.5, 0), (2, 0.4, 0), (3, 0.5, 0), (3, 0.62, 90),
                                  (1, 0.45, 180), (2, 0.55, 270)])
def test_left_surface_matches_the_literal_transcription(anat_view, case):
    """Geometry within 1e-12 and the same cells as the statement-by-statement transcription, on
    the real left hemisphere (281,322 triangles) for slices in each orientation and rotation."""
    v = anat_view
    slice_index, frac, rotate = case
    dims = [int(d) for d in np.ravel(view_get(v, "baseDims", 1))]
    sl = round(dims[slice_index - 1] * frac)
    im, _, _ = get_base_slice(v, sl, slice_index, float(rotate), 1, 0)
    for which in ("innerCoords", "outerCoords"):
        tris, verts = _left_vertices(v, which)
        ours = SC.compute_intersection(tris, verts, sl, slice_index, rotate, im.shape)
        theirs = matlab_compute_intersection(tris, verts, sl, slice_index, rotate, im.shape)
        assert len(ours) >= 1
        _same_cells(ours, theirs, tol=1e-12)
        _same_cells(ours, theirs)                                     # in fact bit for bit


def test_left_surface_timing_and_memo(anat_view):
    """The intersection is vectorised and the chaining linear: a new slice of both boundaries
    of the 281k-triangle hemisphere takes ~12 ms in the sandbox (bound generous here), a redraw
    of the same slice is a memo lookup."""
    v = anat_view
    dims = (224, 320)
    SC.surface_contours(v, 1, 150, 3, 0.0, dims)                      # (vertex transforms)
    t = time.perf_counter()
    lines = SC.surface_contours(v, 1, 151, 3, 0.0, dims)
    new_slice = time.perf_counter() - t
    t = time.perf_counter()
    again = SC.surface_contours(v, 1, 151, 3, 0.0, dims)
    cached = time.perf_counter() - t
    assert lines and all(a[0] is b[0] for a, b in zip(lines, again))
    assert new_slice < 1.0 and cached < 0.05
    for c, rgb in lines:
        assert c.shape[1] == 2 and rgb in ((0.9, 0.4, 0.9), (0.4, 0.7, 0.9))
        # (x = column within the 320 columns, y = row within the 224 rows)
        assert np.all((c[:, 0] > 0.5) | (c[:, 1] > 0.5))


def test_left_surface_gm_only_slice_draws_nothing(anat_view):
    """Near the top of the brain a slice cuts the pial (GM) surface but not the WM: MATLAB's
    :1073 typo hides the GM line there."""
    v = anat_view
    dims = [int(d) for d in np.ravel(view_get(v, "baseDims", 1))]
    tris, wm = _left_vertices(v, "innerCoords")
    _, gm = _left_vertices(v, "outerCoords")
    top_wm, top_gm = int(np.floor(wm[:, 2].max())), int(np.floor(gm[:, 2].max()))
    assert top_gm > top_wm
    sl = top_wm + 1                                                   # above every WM vertex
    s = SC.surface_slice(v, 1, sl, 3, 0.0, (dims[0], dims[1]), 2)
    assert s.contoursWM == [] and s.contoursGM
    assert SC.surface_contours(v, 1, sl, 3, 0.0, (dims[0], dims[1])) == []
    assert len(SC.surface_contours(v, 1, sl, 3, 0.0, (dims[0], dims[1]),
                                   gm_requires_wm=False)) == len(s.contoursGM)
