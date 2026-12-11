"""mrFlatMesh (src/mrpytools/flatmesh): the helpers, Dijkstra, the sparse solver and
flattenSurfaceMFM.

Synthetic tests always run: MATLAB built-ins (unique 'rows', linspace, shift), the graph helpers
against brute force, BiCGSTAB against a dense solve, and the flattening of a spherical cap (an
icosphere), where Tutte's theorem guarantees an embedding with no flipped triangle and the
perimeter lies on the circle.

The real-data tests rerun the flattening behind MATLAB-made flat patches and compare with the
files MATLAB wrote (skip unless local copies are reachable: MRPY_TEST_SURFRELAX for the example
subject's surfRelax folder, MRPY_TEST_FREESURFER for the 7T subject; tests/_example_data.py).
Measured on 2026-11-24 with every one of the 20 patches there (all made by makeFlat/mrFlatMesh:
z = 0, the perimeter exactly on the circle of the radius, the patch's perimeter vertices last):

* the patch's vertex set and order (patch2parent) and the triangles: identical for all 20;
* the float32 flat coordinates: identical (the file byte for byte, but for the
  #parent_surface line, which holds the path on the machine that made it) for all 12 of the
  example subject's patches and 7 of the 7T subject's 8; one value of the 8th (203_73_111) is one
  float32 ulp (2.3e-10) away;
* four of the example subject's patches, made before its canonical volume's header
  (*_mprage_pp.hdr) was rewritten with pixdim(6:8) = 0 where it had 1, need the centre one voxel
  lower on each axis: makeFlat's centre (the x/y/z in the name) is in the array coordinates of
  the header's pixdim(6:8) (analysis/makeflat.py);
* BiCGSTAB (relative residual 1e-14, then iterative refinement to ~1e-15) agrees with a dense
  direct solve to 1.9e-13 mm on a 7828-unknown patch (the example subject's
  *_left_WM_Flat_77_44_114_Rad45; 6.8e-9 mm stopped at 1e-12).
"""

import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools.flatmesh import flatten as FL
from mrpytools.flatmesh import mesh as M
from mrpytools.flatmesh.sparse import CSRMatrix, bicgstab
from mrpytools.io.matfile import MatStruct
from mrpytools.io.surface import load_surf_off

from test_freesurfer_import import _fs_subject
from test_surface_import import _surfrelax


# ----------------------------------------------------------------------------- synthetic meshes
def icosphere(subdivisions=3, radius=1.0, center=(0.0, 0.0, 0.0)):
    """A triangulated sphere: the icosahedron, each face split in four ``subdivisions`` times,
    vertices pushed onto the sphere. Faces counterclockwise seen from outside (0-based)."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]],
                 dtype=float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
                  [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
                  [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]])
    verts = [tuple(x) for x in v / np.linalg.norm(v, axis=1, keepdims=True)]
    for _ in range(subdivisions):
        cache = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = (np.array(verts[a]) + np.array(verts[b])) / 2
                verts.append(tuple(p / np.linalg.norm(p)))
                cache[key] = len(verts) - 1
            return cache[key]
        new = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = np.array(new)
    return np.array(verts) * radius + np.asarray(center, dtype=float), f


def tube(n_around=24, n_along=10, radius=5.0, length=20.0):
    """An open cylinder (two boundary loops)."""
    a = np.arange(n_around) * 2 * np.pi / n_around
    v = np.array([[radius * np.cos(t), radius * np.sin(t), z]
                  for z in np.linspace(0, length, n_along) for t in a])
    f = []
    for j in range(n_along - 1):
        for i in range(n_around):
            p, q = j * n_around + i, j * n_around + (i + 1) % n_around
            f += [[p, q, p + n_around], [q, q + n_around, p + n_around]]
    return v, np.array(f)


def _mesh(v, f):
    uv, ia, ic = M.unique_rows(v)
    faces = M.find_unique_face_index_list(ic, f)
    return M.Mesh(vertices=uv, faces=faces, conn=M.find_connection_matrix(uv.shape[0], faces))


# ----------------------------------------------------------------------------- MATLAB built-ins
def test_unique_rows_is_matlabs():
    a = np.array([[3, 1, 2], [1, 2, 3], [3, 1, 2], [1, 2, 2], [0, 5, 5], [1, 2, 3]], dtype=float)
    c, ia, ic = M.unique_rows(a)
    assert c.tolist() == [[0, 5, 5], [1, 2, 2], [1, 2, 3], [3, 1, 2]]       # sortrows order
    assert ia.tolist() == [4, 3, 1, 0]                                      # first occurrences
    assert np.array_equal(c[ic], a)
    c, ia, ic = M.unique_rows(np.array([[0.0, 1.0], [-0.0, 1.0]]))          # -0 == 0, as MATLAB
    assert c.shape == (1, 2) and ia.tolist() == [0] and ic.tolist() == [0, 0]


def test_linspace_and_shift_are_matlabs():
    y = M.matlab_linspace(0.0, 2 * np.pi, 7)
    k = np.arange(7, dtype=float)
    assert np.array_equal(y[1:-1], ((k * (2 * np.pi)) / 6)[1:-1])          # (k*(d2-d1))/n1
    assert y[0] == 0.0 and y[-1] == 2 * np.pi
    assert M.matlab_linspace(1.0, 3.0, 1).tolist() == [3.0]
    assert M.shift(np.arange(5), -2).tolist() == [2, 3, 4, 0, 1]           # RES(p) = MTX(p+2)
    assert M.shift(np.arange(5), 1).tolist() == [4, 0, 1, 2, 3]


# ----------------------------------------------------------------------------- graph helpers
def test_connection_matrix_and_edge_lengths():
    v = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0], [3, 4, 0], [3, 0, 0.0]])
    f = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3]])        # vertex 4 sits on vertex 1
    conn = M.find_connection_matrix(5, f)
    dense = conn.toarray()
    assert np.array_equal(dense, dense.T) and dense[0, 1] == 1 and dense[0, 3] == 0
    d = M.find_3d_neighbour_dists(conn, v, [0.5, 2.0, 1.0])
    full = d.toarray()
    xs, ys = v[:, 0] * 0.5, v[:, 1] * 2.0
    want = np.sqrt((xs[2] - xs[1]) ** 2 + (ys[2] - ys[1]) ** 2 + 0.0)
    assert full[1, 2] == want and full[2, 1] == want                        # bit for bit
    assert full[1, 4] == 0 and d.nnz == conn.nnz - 2                        # zero length: no arc


def test_dijkstra_is_the_fixed_point_and_starts_at_eps():
    v, f = icosphere(2, radius=10.0)
    m = _mesh(v, f)
    g = M.find_3d_neighbour_dists(m.conn, m.vertices)
    d = M.dijkstra(g, 7)
    assert d[7] == M.DBL_EPS
    # Bellman-Ford with the same arithmetic (D[v] = min_u D[u] + w) reaches the same numbers
    bf = np.full(m.n, np.inf)
    bf[7] = M.DBL_EPS
    rows = g.row_of_entry()
    while True:
        cand = bf[rows] + g.data
        new = bf.copy()
        np.minimum.at(new, g.indices, cand)
        if np.array_equal(new, bf):
            break
        bf = new
    assert np.array_equal(d, bf)
    # an isolated piece is unreachable
    g2 = CSRMatrix.from_coo([0, 1], [1, 0], [1.0, 1.0], (3, 3))
    assert M.dijkstra(g2, 0).tolist() == [M.DBL_EPS, 1.0 + M.DBL_EPS, np.inf]


def test_assign_to_nearest_is_the_mex_file():
    to = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [5, 5, 5.0]])
    near, d2 = M.assign_to_nearest(to, np.array([[0.9, 0, 0], [4, 4, 4], [0.5, 0, 0]]))
    assert near.tolist() == [1, 3, 0] and d2[0] == (1 - 0.9) ** 2      # ties: the first
    near, d2 = M.assign_to_nearest(to, [1e4, 0, 0])            # nothing nearer than 9999999
    assert near.tolist() == [0] and d2.tolist() == [9999999.0]


def test_group_perimeter_of_a_tube_has_two_loops():
    v, f = tube()
    m = _mesh(v, f)
    pe, euler = M.find_group_perimeter(m, np.arange(m.n))
    assert len(pe) == 48 and euler == 0                                  # two loops of 24
    perims, sizes, biggest = M.order_mesh_perimeter_points_all(m.n, pe)
    assert sorted(sizes) == [24, 24] and biggest == 0
    for p in perims:                                                     # consecutive = edges
        dense = m.conn.toarray()
        assert all(dense[a, b] for a, b in zip(p[:-1], p[1:])) and dense[p[-1], p[0]]
    # MATLAB's start: the first entry of find(edgeConMat), column-major: the smallest node with an
    # edge (column) and its smallest neighbour (row); the walk ends back at that column node
    c0 = int(pe.min())
    assert perims[0][0] == min(int(b if a == c0 else a) for a, b in pe if c0 in (a, b))
    assert perims[0][-1] == c0


def test_closed_mesh_has_no_perimeter_and_bad_nodes_fail_like_matlab():
    v, f = icosphere(1)
    m = _mesh(v, f)
    pe, euler = M.find_group_perimeter(m, np.arange(m.n))
    assert pe.shape == (0, 2) and euler is None
    with pytest.raises(RuntimeError, match="no perimeter"):
        M.find_bad_perim_nodes(m.n, pe)


def test_bad_perimeter_nodes_are_grown_away():
    """A bow tie -- two triangles of a hexagonal fan that share only the centre -- has the centre
    on four perimeter edges; correctBadNodes adds the centre's neighbours."""
    ring = [(np.cos(a), np.sin(a), 0.0) for a in np.arange(6) * np.pi / 3]
    v = np.array([(0.0, 0.0, 0.0)] + ring)
    f = np.array([[0, k, k % 6 + 1] for k in range(1, 7)])
    uv, ia, ic = M.unique_rows(v)
    m = M.Mesh(vertices=uv, faces=M.find_unique_face_index_list(ic, f),
               conn=M.find_connection_matrix(uv.shape[0], M.find_unique_face_index_list(ic, f)))
    group = ic[[0, 1, 2, 4, 5]]
    pe, _ = M.find_group_perimeter(m, group)
    bad = M.find_bad_perim_nodes(m.n, pe)
    assert bad.tolist() == [ic[0]]
    assert sorted(M.correct_bad_nodes(m, group, bad).tolist()) == list(range(7))
    # findLegalPerimeters grows the group until no perimeter node is bad
    m.dist = np.where(np.isin(np.arange(7), group), 0.0, 5.0)
    pe2, euler = M.find_legal_perimeters(m, 1.0)
    assert euler == 1 and len(pe2) == 6 and M.find_bad_perim_nodes(m.n, pe2).size == 0


def _grid_mesh(n=41):
    """A planar n x n grid, each square split along the same diagonal; vertex (i, j) is i*n+j."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v = np.column_stack([i.ravel(), j.ravel(), np.zeros(n * n)]).astype(float)
    f = []
    for a in range(n - 1):
        for b in range(n - 1):
            p = a * n + b
            f += [[p, p + n, p + n + 1], [p, p + n + 1, p + 1]]
    conn = M.find_connection_matrix(n * n, np.array(f))
    return M.Mesh(vertices=v, faces=np.array(f), conn=conn)


def test_flood_fill_stops_at_the_perimeter_or_redoes_a_leak():
    """floodFillFindPerim: walled in by a closed perimeter it fills exactly the inside; through a
    gap it runs on until a ring lies beyond perimDist, says so, and -- the ring's mean distance
    being over 105% of it -- fills again stopping at the first ring whose mean reaches it."""
    n, c = 41, 20
    m = _grid_mesh(n)
    di, dj = m.vertices[:, 0] - c, m.vertices[:, 1] - c
    m.dist = np.hypot(di, dj)
    cheb = np.maximum(np.abs(di), np.abs(dj))
    wall = np.flatnonzero(cheb == 10)
    perim_dist = float(m.dist[wall].max())
    msgs = []
    inside, info = M.flood_fill_find_perim(m, perim_dist, c * n + c, blocked=wall,
                                           disp=msgs.append)
    assert np.array_equal(inside, np.flatnonzero(cheb < 10)) and not msgs
    assert info["avDist"][2] < info["avDist"][3]       # rings grow outwards (ring 2: start again)
    leaky = wall[wall != (c + 10) * n + c]                # one wall node missing
    inside, info = M.flood_fill_find_perim(m, perim_dist, c * n + c, blocked=leaky,
                                           disp=msgs.append)
    assert any("went beyond perimeter" in s for s in msgs)
    assert any("Recomputing" in s for s in msgs) and any("new max average" in s for s in msgs)
    assert info["avDist"][-1] >= perim_dist > info["avDist"][-2]
    # (rings leaking through the gap are lopsided: the mean criterion stops before the last
    # interior corners, as in MATLAB, and long before the whole grid)
    interior = set(np.flatnonzero(cheb < 10).tolist())
    assert len(interior & set(inside.tolist())) > 0.95 * len(interior)
    assert inside.size < 0.5 * n * n


def test_scaled_connection_matrix_rows_sum_to_one():
    v, f = icosphere(2, radius=3.0)
    m = _mesh(v, f)
    d = M.find_3d_neighbour_dists(m.conn, m.vertices)
    n = M.scale_connection_matrix_to_dist(d.with_data(np.sqrt(d.data)))
    assert np.allclose(n.row_sums(), 1.0, rtol=0, atol=4e-15)
    i, j = 5, int(d.indices[d.indptr[5]])
    dd = np.sqrt(d.data)
    s = dd[d.indptr[5]:d.indptr[6]].sum()                               # in column order
    want = (s - dd[d.indptr[5]]) * (1.0 / ((d.row_counts()[5] - 1) * s))
    assert n.toarray()[i, j] == want


def test_perimeter_positions_are_matlabs_circle():
    verts = np.array([[0, 1, 0], [0, 5, 0], [0, 3, 0], [0, 5, 0], [0, 2, 0.0]])
    x0 = M.assign_perimeter_positions(10.0, verts, np.arange(5))
    angles = M.shift(M.matlab_linspace(0, 2 * np.pi, 5), -2)            # max y: position 2
    assert np.array_equal(x0[:, 0], 10.0 * np.cos(angles))
    assert np.array_equal(x0[:, 1], 10.0 * np.sin(angles))
    # linspace(0, 2*pi, n) puts two perimeter nodes (here the 3rd and 4th) on the same point
    assert x0[3].tolist() == [10.0, 0.0] and np.allclose(x0[2], x0[3], atol=1e-14)


def test_face_area_is_matlabs_heron_with_sqrt_sides():
    v = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 0.0]])
    a = M.find_face_area(v, np.array([[0, 1, 2], [0, 1, 3]]))
    s = np.sqrt([4.0, 4.0, np.sqrt(32)])                                 # sqrt of the lengths
    p = s.sum() / 2
    assert a[0] == pytest.approx(np.sqrt(p * (p - s[0]) * (p - s[1]) * (p - s[2])))
    assert a[1] == 0.0                                                   # two vertices coincide


# ----------------------------------------------------------------------------- the solver
def _laplacian_system(n=400, seed=1):
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    for i in range(n):
        nb = rng.choice(np.delete(np.arange(n), i), size=6, replace=False)
        w = rng.uniform(0.5, 1.5, 6)
        w = 0.97 * w / w.sum()                    # rows of N sum to < 1: I - N an M-matrix
        rows += [i] * 6
        cols += nb.tolist()
        vals += w.tolist()
    return CSRMatrix.from_coo(rows, cols, vals, (n, n)), rng.normal(size=n)


def test_bicgstab_agrees_with_a_dense_solve():
    n_mat, b = _laplacian_system()
    x, info = bicgstab(lambda x: x - n_mat.matvec(x), b, rtol=1e-14)
    dense = np.linalg.solve(np.eye(b.size) - n_mat.toarray(), b)
    assert info.converged and info.relres < 1e-14
    assert np.abs(x - dense).max() < 1e-12 * np.abs(dense).max()


def test_bicgstab_can_be_cancelled():
    from mrpytools.core.jobs import Cancelled
    n_mat, b = _laplacian_system()
    with pytest.raises(Cancelled):
        bicgstab(lambda x: x - n_mat.matvec(x), b, cancelled=lambda: True, check_every=1)


def test_csr_matvec_submatrix_and_row_sums():
    rng = np.random.default_rng(4)
    a = (rng.random((30, 30)) < 0.2) * rng.normal(size=(30, 30))
    r, c = np.nonzero(a)
    m = CSRMatrix.from_coo(r, c, a[r, c], a.shape)
    x = rng.normal(size=30)
    assert np.allclose(m.matvec(x), a @ x, rtol=0, atol=1e-13)
    assert np.allclose(m.matvec(np.stack([x, 2 * x], 1)), np.stack([a @ x, 2 * (a @ x)], 1))
    rows, cols = np.array([5, 2, 9]), np.array([7, 1, 2, 20])
    assert np.array_equal(m.submatrix(rows, cols).toarray(), a[np.ix_(rows, cols)])
    assert np.allclose(m.row_sums(), a.sum(axis=1), rtol=0, atol=1e-13)
    dup = CSRMatrix.from_coo([0, 0, 1], [1, 1, 0], [2.0, -2.0, 3.0], (2, 2))
    assert dup.nnz == 1 and dup.toarray().tolist() == [[0, 0], [3, 0]]   # summed, zero dropped


# ----------------------------------------------------------------------------- flattening
def test_flattening_a_spherical_cap():
    v, f = icosphere(4, radius=20.0, center=(32, 32, 32))
    start = v[100] * 1.02 - np.array([32, 32, 32]) * 0.02                 # just off the sphere
    msgs = []
    s = FL.flatten_surface_mfm(v, f, start, 15.0, [1.0, 1.0, 1.0], disp=msgs.append)
    assert "Initial mesh is closed." in msgs
    uv = s.uniqueVertices
    assert np.array_equal(uv, v[s.patch2parent])
    # the patch: the nodes within reach of the start node, its perimeter on the circle (last)
    n_perim = s.orderedUniquePerimeterPoints.size
    assert np.array_equal(s.orderedUniquePerimeterPoints, np.arange(uv.shape[0] - n_perim,
                                                                     uv.shape[0]))
    r = np.hypot(s.locs2d[:, 0], s.locs2d[:, 1])
    assert np.allclose(r[s.orderedUniquePerimeterPoints], 15.0)
    assert r[s.internalNodes].max() < 15.0
    # interior nodes first, in the unique (sorted) order of the whole mesh
    interior = s.insideNodes[:uv.shape[0] - n_perim]
    assert np.all(np.diff(interior) > 0)
    # Tutte: with positive weights and a convex boundary no triangle is flipped -- except that
    # MATLAB's circle puts the first and last perimeter nodes on one point (angles 0 and 2*pi),
    # flattening the one triangle on that perimeter edge. (Each face lists its vertices sorted,
    # findUniqueFaceIndexList, so compare with the same face's orientation on the sphere.)
    fl = s.uniqueFaceIndexList
    p = s.locs2d[fl]
    cross = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
             - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]))
    q = uv[fl] - 32.0
    outward = np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q.sum(1))
    flat = np.abs(cross) < 1e-9
    agree = np.sign(cross[~flat]) * np.sign(outward[~flat])
    assert flat.sum() <= 1 and (np.all(agree > 0) or np.all(agree < 0))
    # a disc: V - E + F = 1
    e = np.unique(np.sort(np.concatenate([s.uniqueFaceIndexList[:, [0, 1]],
                                          s.uniqueFaceIndexList[:, [1, 2]],
                                          s.uniqueFaceIndexList[:, [0, 2]]]), axis=1), axis=0)
    assert uv.shape[0] - len(e) + len(s.uniqueFaceIndexList) == 1
    # every patch vertex is within reach; the solve converged
    assert all(i.relres < 1e-13 for i in s.solve)


def test_flattening_solution_matches_a_dense_solve(monkeypatch):
    captured = {}
    real = FL.solve_flat_positions

    def capture(n_mat, p_mat, x_zero, **kw):
        captured.update(n=n_mat, p=p_mat, x0=x_zero)
        return real(n_mat, p_mat, x_zero, **kw)
    monkeypatch.setattr(FL, "solve_flat_positions", capture)
    v, f = icosphere(4, radius=20.0)
    s = FL.flatten_surface_mfm(v, f, v[0], 12.0, [0.7, 0.7, 0.7])
    n_mat, p_mat, x0 = captured["n"], captured["p"], captured["x0"]
    dense = np.linalg.solve(np.eye(n_mat.shape[0]) - n_mat.toarray(), p_mat.toarray() @ x0)
    assert np.abs(s.locs2d[s.internalNodes] - dense).max() < 1e-11


def test_flattening_messages_and_cancel():
    from mrpytools.core.jobs import Cancelled
    v, f = icosphere(3, radius=20.0)
    polls = []
    with pytest.raises(Cancelled):
        FL.flatten_surface_mfm(v, f, v[0], 10.0, cancelled=lambda: polls.append(1) or True)
    assert len(polls) == 1                       # the first stage boundary
    with pytest.raises(ValueError, match="3 start coords"):
        FL.flatten_surface_mfm(v, f, [1, 2], 10.0)


def test_open_mesh_is_reported_but_flattened():
    v, f = tube(n_around=30, n_along=30, radius=10.0, length=60.0)
    msgs = []
    s = FL.flatten_surface_mfm(v, f, v[15 * 30], 12.0, disp=msgs.append)
    assert any("initial mesh is not closed" in m for m in msgs)
    assert np.allclose(np.hypot(*s.locs2d[s.orderedUniquePerimeterPoints].T), 12.0)


# ----------------------------------------------------------------------------- MATLAB's patches
def _surfrelax_or_skip():
    p = _surfrelax()
    if p is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    return p


def _rerun(path, name, out_dir, shift=0.0):
    """makeFlat's flattening for MATLAB's patch ``name`` (surfaces, centre and radius from its
    name and directory), written to ``out_dir``. Returns (ours, ref, flat)."""
    from mrpytools.analysis import makeflat as MF
    subj, rest = name.lstrip("x").split("_left_" if "_left_" in name else "_right_")
    hemi = "left" if "_left_" in name else "right"
    x, y, z, rad = name.split("_Flat_")[1].replace(".off", "").split("_")
    anat = [a for a in os.listdir(path) if a.startswith(subj + "_mprage_pp")
            and a.endswith((".hdr", ".nii"))][0]
    p = MatStruct(path=path, flatFileName=name, innerCoordsFileName=f"{subj}_{hemi}_WM.off",
                  outerCoordsFileName=f"{subj}_{hemi}_GM.off", anatFileName=anat,
                  radius=float(rad[3:]), x=float(x) + shift, y=float(y) + shift,
                  z=float(z) + shift)
    surf = MF.load_surf_handler(p)
    q = p.copy(deep=False)
    q.path = str(out_dir)                         # never write next to the real surfaces
    surf, flat, _ = MF.run_mr_flat_mesh(q, surf)
    return (load_surf_off(os.path.join(str(out_dir), name)),
            load_surf_off(os.path.join(path, name)), flat)


def _assert_same_patch(ours, ref, path, out_dir, name, max_ulps_differing=0):
    assert np.array_equal(ours.patch2parent, ref.patch2parent)
    assert np.array_equal(ours.tris, ref.tris)
    assert ours.vtcs.dtype == ref.vtcs.dtype
    differ = np.flatnonzero(ours.vtcs != ref.vtcs)
    assert differ.size <= max_ulps_differing
    if differ.size:
        a, b = np.float32(ours.vtcs.flat[differ]), np.float32(ref.vtcs.flat[differ])
        assert np.all(np.abs(a - b) <= np.spacing(np.maximum(np.abs(a), np.abs(b))))
    else:                                         # the files: identical but for the parent path
        mine = open(os.path.join(str(out_dir), name), "rb").read().split(b"\n", 2)
        theirs = open(os.path.join(path, name), "rb").read().split(b"\n", 2)
        assert mine[0] == theirs[0] and mine[2] == theirs[2]
        assert mine[1].startswith(b"#parent_surface=") and mine[1].endswith(b".off")


@pytest.mark.parametrize("flat", ["left_WM_Flat_77_44_114_Rad45",
                                  "right_WM_Flat_114_53_118_Rad45"])
def test_reproduces_matlabs_patches(flat, tmp_path):
    path = _surfrelax_or_skip()
    name = _example_data.find_name(path, f"*_{flat}.off")     # the example subject's patch
    ours, ref, _ = _rerun(path, name, tmp_path)
    # measured: byte-identical; allow a few last-bit flips from another BLAS
    _assert_same_patch(ours, ref, path, tmp_path, name, max_ulps_differing=3)


def test_older_patch_used_the_old_header(tmp_path):
    """The example subject's canonical volume header (*_mprage_pp.hdr) was rewritten after some
    of its patches were made (pixdim(6:8) 1 -> 0); patches made before have their centre one
    voxel up in today's coordinates."""
    path = _surfrelax_or_skip()
    name = _example_data.find_name(path, "*_left_WM_Flat_83_49_122_Rad45.off")
    ours, ref, _ = _rerun(path, name, tmp_path)
    assert not np.array_equal(ours.patch2parent, ref.patch2parent)
    ours, ref, _ = _rerun(path, name, tmp_path, shift=-1.0)
    _assert_same_patch(ours, ref, path, tmp_path, name, max_ulps_differing=3)


def test_solver_matches_a_dense_solve_on_real_data(tmp_path, monkeypatch):
    """A 25 mm patch of the example subject (about 2700 unknowns): BiCGSTAB against
    numpy.linalg.solve."""
    from mrpytools.analysis import makeflat as MF
    path = _surfrelax_or_skip()
    find = lambda pattern: _example_data.find_name(path, pattern)    # noqa: E731
    captured = {}
    real = FL.solve_flat_positions

    def capture(n_mat, p_mat, x_zero, **kw):
        captured.update(n=n_mat, p=p_mat, x0=x_zero)
        return real(n_mat, p_mat, x_zero, **kw)
    monkeypatch.setattr(FL, "solve_flat_positions", capture)
    # (the new patch, written to tmp_path, is named as the left Rad45 one with radius 25)
    p = MatStruct(path=path,
                  flatFileName=find("*_left_WM_Flat_77_44_114_Rad45.off").replace("_Rad45.",
                                                                                 "_Rad25."),
                  innerCoordsFileName=find("*_left_WM.off"),
                  outerCoordsFileName=find("*_left_GM.off"), anatFileName=find("*_mprage_pp.hdr"),
                  radius=25.0, x=77.0, y=44.0, z=114.0)
    surf = MF.load_surf_handler(p)
    q = p.copy(deep=False)
    q.path = str(tmp_path)
    surf, flat, flipped = MF.run_mr_flat_mesh(q, surf)
    n_mat, p_mat, x0 = captured["n"], captured["p"], captured["x0"]
    assert n_mat.shape[0] > 1500
    dense = np.linalg.solve(np.eye(n_mat.shape[0]) - n_mat.toarray(), p_mat.toarray() @ x0)
    locs = flat.locs2d[:, ::-1] if flipped else flat.locs2d
    assert np.abs(locs[flat.internalNodes] - dense).max() < 1e-10


def test_reproduces_a_sub_millimetre_freesurfer_patch(tmp_path):
    """The 7T subject (0.7 mm): MATLAB's centre and vertices are in MATLAB's array coordinates,
    i.e. with its FreeSurfer offset (io.surface.freesurfer_offset): load_surf_handler uses the
    header as MATLAB does, so the patch is MATLAB's."""
    subject = _fs_subject()
    if subject is None:
        pytest.skip("the 7T subject not available (MRPY_TEST_FREESURFER: tests/_example_data.py)")
    path = os.path.join(subject, "surfRelax")
    name = _example_data.find_name(path, "*_left_WM_Flat_106_27_84_Rad75.off")
    ours, ref, flat = _rerun(path, name, tmp_path)
    assert ours.patch2parent.shape[0] == 41064
    # measured: byte-identical (and 1 value off by one ulp for 203_73_111)
    _assert_same_patch(ours, ref, path, tmp_path, name, max_ulps_differing=5)
