"""makeFlat's flattening methods (src/mrpytools/flatmesh: cholesky, geodesic, patch, conformal,
distance, distortion, methods).

Synthetic tests always run: the sparse Cholesky against dense solves, face orientation, the
flip time, the rotation fit, geodesic distances (exact on a plane, the unrolled distances on a
rolled sheet, great circles on a sphere), the distortion measures on maps whose distortion is
known, LSCM, the fold repair, the energy's gradient, cancelling, and the validation the owner
asked for:

* a developable surface -- a plane sheet rolled onto a cylinder, cut by mrFlatMesh's cut --
  flattens with no measurable distortion by the conformal and distance-preserving methods,
  where mrFlatMesh, which pins the rim to a circle, has median areal/angular/metric distortion of
  ~0.2/0.8 (log2) and ~15% (measured: |areal| 0.23/0.79, angular 0.78/1.18, metric 15.0%/23.7%,
  median/95th percentile);
* a spherical cap: conformal keeps the angles (angular ~0.01) and changes the areas; the
  distance-preserving map has lower areal and metric distortion than the conformal one
  (measured on a 25 mm cap of a 30 mm sphere: areal 0.10 -> 0.02, metric 3.5% -> 1.6%).

The real-data test (the example subject's left Rad45 patch; MRPY_TEST_SURFRELAX) runs all three
methods through makeFlat's run_flatten with the distortion readout on (makeFlat's
measureDistortion box, off by default): no folds, and the distance-preserving flat's metric
distortion well below the other two (measured: median 7.2% against 22.3% for mrFlatMesh and
26.3% for conformal); and mrFlatMesh's flat with the readout off -- no Patch, no neighbour pairs
-- is byte for byte the same file.
"""

import os
import threading

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools.flatmesh import cholesky as CH
from mrpytools.flatmesh import conformal as CF
from mrpytools.flatmesh import distance as DI
from mrpytools.flatmesh import geodesic as GE
from mrpytools.flatmesh import methods as ME
from mrpytools.flatmesh.distortion import compute_distortion, triangle_singular_values
from mrpytools.flatmesh.flatten import cut_patch_mfm
from mrpytools.flatmesh.patch import (Patch, align_rotation, flip_time, fold_count, orient_faces,
                                      signed_areas)
from mrpytools.flatmesh.sparse import CSRMatrix

from test_flatmesh import icosphere


# ----------------------------------------------------------------------------- synthetic meshes
def disc_mesh(radius=12.0, spacing=1.0, jitter=0.25, seed=1):
    """A jittered grid in the plane, its squares split along random diagonals, cut to a disc
    (the triangles whose vertices are all inside). Returns (xy, faces)."""
    rng = np.random.default_rng(seed)
    m = int(np.ceil(2 * radius / spacing)) + 3
    i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    xy = np.column_stack([i.ravel(), j.ravel()]).astype(float) * spacing
    xy -= xy.mean(0)
    xy += rng.uniform(-jitter, jitter, xy.shape) * spacing
    p = (np.arange(m - 1)[:, None] * m + np.arange(m - 1)[None, :]).ravel()
    diag = rng.random(p.size) < 0.5
    f = np.concatenate([
        np.where(diag[:, None], np.stack([p, p + m, p + m + 1], 1), np.stack([p, p + m, p + 1], 1)),
        np.where(diag[:, None], np.stack([p, p + m + 1, p + 1], 1),
                 np.stack([p + 1, p + m, p + m + 1], 1))])
    inside = np.hypot(xy[:, 0], xy[:, 1]) <= radius
    f = f[inside[f].all(1)]
    keep = np.unique(f.ravel())
    remap = np.full(len(xy), -1)
    remap[keep] = np.arange(keep.size)
    return xy[keep], remap[f]


def rolled(xy, r):
    """The plane rolled onto a cylinder of radius r (x around it): developable."""
    th = xy[:, 0] / r
    return np.column_stack([r * np.sin(th), xy[:, 1], r * (1 - np.cos(th))])


def spherical_cap(sphere_radius=30.0, cap_radius=25.0, subdivisions=4):
    v, f = icosphere(subdivisions, sphere_radius)
    top = np.array([0.0, 0.0, sphere_radius])
    g = sphere_radius * np.arccos(np.clip(v @ top / sphere_radius ** 2, -1, 1))
    inside = g <= cap_radius
    f = f[inside[f].all(1)]
    keep = np.unique(f.ravel())
    remap = np.full(len(v), -1)
    remap[keep] = np.arange(keep.size)
    return v[keep], remap[f]


def _cut_patch(vertices, faces, start, radius):
    """mrFlatMesh's cut (mm coordinates, voxel size 1) as makeFlat hands it to the methods:
    the patch, with mrFlatMesh's own flat as its reference."""
    cut = cut_patch_mfm(vertices, faces, start, radius, [1.0, 1.0, 1.0])
    mfm = ME.FLATTEN_METHODS["mrFlatMesh"](ME.patch_from_cut(cut))
    return ME.patch_from_cut(cut, reference=mfm), mfm


def _summary(patch, xy):
    return compute_distortion(patch.vertices, patch.faces, xy, patch.neighbour_pairs()).summary()


# ----------------------------------------------------------------------------- sparse Cholesky
def _random_spd(n=300, seed=0, complex_=False):
    xy, f = disc_mesh(9.0, 1.0, seed=seed)
    n = len(xy)
    rng = np.random.default_rng(seed)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]])
    w = rng.uniform(0.5, 2.0, len(e))
    if complex_:
        w = w * np.exp(1j * rng.uniform(-0.3, 0.3, len(e)))
    rows = np.concatenate([e[:, 0], e[:, 1], np.arange(n)])
    cols = np.concatenate([e[:, 1], e[:, 0], np.arange(n)])
    deg = np.bincount(e[:, 0], weights=np.abs(w), minlength=n) + \
        np.bincount(e[:, 1], weights=np.abs(w), minlength=n)
    vals = np.concatenate([-w, -np.conj(w), deg + 0.1])    # diagonally dominant: definite
    return CSRMatrix.from_coo(rows, cols, vals, (n, n)), xy


def _dense(a):
    out = np.zeros(a.shape, dtype=a.data.dtype)
    out[a.row_of_entry(), a.indices] = a.data
    return out


@pytest.mark.parametrize("complex_", [False, True])
def test_sparse_cholesky_solves_like_a_dense_solve(complex_):
    a, xy = _random_spd(seed=2, complex_=complex_)
    dense = _dense(a)
    assert np.allclose(dense, dense.conj().T)
    rng = np.random.default_rng(1)
    b = rng.normal(size=(a.shape[0], 2)) + (1j * rng.normal(size=(a.shape[0], 2)) if complex_
                                            else 0)
    for leaf in (8, 64, 10_000):
        ch = CH.SparseCholesky(a, xy, leaf_size=leaf)
        x = ch.solve(b)
        assert np.abs(x - np.linalg.solve(dense, b)).max() < 1e-10
        assert np.abs(ch.solve(b[:, 0]) - x[:, 0]).max() < 1e-12
    order, nodes = CH.nested_dissection(a, xy, leaf_size=16)
    assert np.array_equal(np.sort(order), np.arange(a.shape[0])) and len(nodes) > 3
    x, it, relres = CH.pcg(lambda v: CH.csr_matvec(a, v), b[:, 0], lambda r: r, rtol=1e-10,
                           maxiter=2000)
    assert relres < 1e-10 and np.abs(x - np.linalg.solve(dense, b[:, 0])).max() < 1e-8


def test_sparse_cholesky_refuses_an_indefinite_matrix():
    a, xy = _random_spd(seed=3)
    bad = a.with_data(np.where(a.row_of_entry() == a.indices, -a.data, a.data))
    with pytest.raises(np.linalg.LinAlgError):
        CH.SparseCholesky(bad, xy)


# ----------------------------------------------------------------------------- patch geometry
def test_orient_faces_makes_one_orientation():
    xy, f = disc_mesh(8.0, seed=4)
    rng = np.random.default_rng(0)
    scrambled = np.sort(f, axis=1)                         # as mrFlatMesh lists them
    scrambled = scrambled[rng.permutation(len(f))]
    oriented, conflicts = orient_faces(scrambled)
    assert conflicts == 0
    a = signed_areas(xy, oriented)
    assert np.all(a > 0) or np.all(a < 0)
    assert np.array_equal(np.sort(oriented, 1), np.sort(scrambled, 1))


def test_flip_time_is_when_the_first_triangle_turns_over():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[0, 1, 2], [1, 3, 2]])
    step = np.zeros_like(xy)
    step[2] = [0.0, -2.0]                                  # vertex 2 crosses edge 01 at t = 0.5
    assert flip_time(xy, step, f) == pytest.approx(0.5)
    assert flip_time(xy, -step, f) == np.inf               # moving up turns nothing over
    assert flip_time(xy, np.zeros_like(xy), f) == np.inf
    rng = np.random.default_rng(3)
    pxy, pf = disc_mesh(5.0, seed=5)
    st = rng.normal(size=pxy.shape)
    t = flip_time(pxy, st, pf)
    a0 = signed_areas(pxy, pf)
    assert np.all(np.sign(signed_areas(pxy + 0.999 * t * st, pf)) == np.sign(a0))
    assert np.any(np.sign(signed_areas(pxy + 1.001 * t * st, pf)) != np.sign(a0))


def test_align_rotation_recovers_a_rotation_without_reflecting():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(50, 2))
    th = 2.0
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    moved = (ref - 3.0) @ rot.T
    out, angle = align_rotation(moved, ref)
    assert np.allclose(out, ref, atol=1e-12) and angle == pytest.approx(-th)
    mirrored, _ = align_rotation(ref * [1, -1], ref)       # a mirror image stays one
    assert not np.allclose(mirrored, ref, atol=1e-3)


# ----------------------------------------------------------------------------- geodesics
def test_geodesic_distances_are_exact_on_a_plane_and_a_rolled_sheet():
    xy, f = disc_mesh(12.0, 0.8, seed=6)
    plane = np.column_stack([xy, np.zeros(len(xy))])
    src = np.arange(0, len(xy), 7)
    s, d, ring, dist, bent = GE.geodesic_neighbourhoods(plane, f, 4.0, sources=src)
    eu = np.linalg.norm(xy[s] - xy[d], axis=1)
    rel = (dist - eu) / eu
    inner = np.hypot(*xy[s].T) < 6.0                      # far from the jagged rim
    assert np.abs(rel[inner]).max() < 1e-7                 # (relaxed to 1e-9 of the radius)
    assert np.all(rel > -1e-9) and np.all(ring >= 1) and np.all(dist <= 4.0)
    assert np.allclose(dist[ring == 1], eu[ring == 1], rtol=0, atol=1e-12)  # edges: exact
    assert not bent[inner].any()
    # near the rim some geodesics go round notches: longer than the straight line, and flagged
    assert bent.any() and np.all(rel[~bent] < 0.01) and rel[bent].max() > 0.01
    s2, d2, _, dist2, _ = GE.geodesic_neighbourhoods(rolled(xy, 6.0), f, 4.0, sources=src)
    eu2 = np.linalg.norm(xy[s2] - xy[d2], axis=1)
    inner2 = np.hypot(*xy[s2].T) < 6.0
    assert np.abs((dist2 - eu2) / eu2)[inner2].max() < 0.01   # (chords of the cylinder)


def test_geodesic_distances_on_a_sphere_are_great_circles():
    v, f = icosphere(4, 20.0)
    s, d, ring, dist, bent = GE.geodesic_neighbourhoods(v, f, 5.0, sources=np.arange(0, 2562, 50))
    gc = 20.0 * np.arccos(np.clip(np.sum(v[s] * v[d], 1) / 400.0, -1, 1))
    rel = (dist - gc) / gc
    assert np.abs(rel).max() < 0.03 and abs(np.median(rel)) < 0.005
    assert not bent.any()                                  # a closed surface has no rim


def test_neighbour_pairs_follow_mris_flatten_sampling():
    v, f = icosphere(4, 20.0)
    pairs = GE.neighbour_pairs(v, f, radius=6.0, n_bands=6, per_band=5, source_fraction=0.5)
    ei, ej, _ = GE.mesh_edges(v, f)
    have = set(zip(pairs.i.tolist(), pairs.j.tolist()))
    assert set(zip(ei.tolist(), ej.tolist())) <= have      # every edge
    assert np.all(pairs.i < pairs.j) and np.all(pairs.d <= 6.0) and len(pairs) > len(ei)
    again = GE.neighbour_pairs(v, f, radius=6.0, n_bands=6, per_band=5, source_fraction=0.5)
    assert np.array_equal(pairs.i, again.i) and np.array_equal(pairs.d, again.d)   # determinate
    sources = GE.pick_sources(np.arange(2562), 0.5)
    assert 0.4 < sources.size / 2562 < 0.6
    assert "pairs" in pairs.describe()


# ----------------------------------------------------------------------------- distortion
def test_distortion_measures_on_known_maps():
    xy, f = disc_mesh(8.0, seed=7)
    v = np.column_stack([xy, np.zeros(len(xy))])
    pairs = GE.neighbour_pairs(v, f, radius=3.0, source_fraction=1.0)
    f, _ = orient_faces(f)
    if signed_areas(xy, f).sum() < 0:
        f = f[:, [0, 2, 1]]
    ident = compute_distortion(v, f, xy, pairs)
    assert np.nanmax(np.abs(ident.areal)) < 1e-12 and np.nanmax(ident.angular) < 1e-12
    assert ident.folds == 0
    # (the metric is as exact as the geodesics: to rounding inside, ~0.3% by the jagged rim)
    assert np.nanmedian(ident.metric) < 1e-12 and np.nanmax(ident.metric) < 0.005
    scaled = compute_distortion(v, f, 1.5 * xy, pairs)     # areas normalised: only the metric
    assert np.nanmax(np.abs(scaled.areal)) < 1e-12 and np.nanmax(scaled.angular) < 1e-12
    assert scaled.area_ratio == pytest.approx(2.25)
    rel = pairs.relative_errors(1.5 * xy)
    # (bent pairs: at most 0.5; a few unflagged pairs by the rim carry the geodesics' <1% excess)
    assert np.allclose(rel[~pairs.bent], 0.5, rtol=0, atol=0.015)
    assert np.median(rel) == pytest.approx(0.5) and np.all(rel <= 0.5 + 1e-12)
    assert scaled.summary()["metric95"] == pytest.approx(0.5)
    stretched = compute_distortion(v, f, xy * [2.0, 1.0], pairs)
    assert np.allclose(stretched.angular[np.isfinite(stretched.angular)], 1.0)  # log2(2/1)
    s1, s2 = triangle_singular_values(v, f, xy * [3.0, 0.5])
    assert np.allclose(s1, 3.0) and np.allclose(s2, 0.5)
    mirrored = compute_distortion(v, f, xy * [1.0, -1.0], pairs)   # a mirror image: no folds
    assert mirrored.folds == 0
    folded = xy.copy()
    k = int(np.argmin(np.hypot(*xy.T)))
    folded[k] += 3.0                                        # drag one vertex across its fan
    assert compute_distortion(v, f, folded, pairs).folds > 0
    line = ident.line("conformal", 1.25)
    assert line.startswith("conformal: |areal| 0.00/0.00") and line.endswith("1.2 s")


# ----------------------------------------------------------------------------- the methods
def test_lscm_of_a_plane_is_a_similarity():
    xy, f = disc_mesh(10.0, seed=8)
    patch = Patch.from_mesh(np.column_stack([xy, np.zeros(len(xy))]), f, reference=xy)
    out, info = CF.lscm(patch.vertices, patch.faces, boundary=patch.boundary)
    aligned, _ = align_rotation(out, xy)
    assert np.abs(aligned - xy).max() < 1e-9               # rotation + translation, same area
    assert info["relres"] < 1e-12 and fold_count(out, patch.faces) == 0


def test_developable_surface_flattens_without_distortion():
    """A plane sheet rolled onto a cylinder of radius 8 mm, cut by mrFlatMesh's cut (radius
    20 mm): the conformal and distance-preserving maps unroll it; mrFlatMesh distorts it."""
    xy, f = disc_mesh(30.0, 0.8, seed=3)
    v = rolled(xy, 8.0)
    centre = int(np.argmin(np.hypot(*xy.T)))
    patch, mfm = _cut_patch(v, f, v[centre], 20.0)
    for name in ("conformal", "distance-preserving"):
        out = ME.FLATTEN_METHODS[name](patch)
        s = _summary(patch, out)
        assert fold_count(out, patch.faces) == 0
        assert s["areal95"] < 0.01 and s["angular95"] < 0.01 and s["metric95"] < 0.005, name
        assert abs(s["areaRatio"] - 1) < 0.01
    s = _summary(patch, mfm)
    assert s["arealMedian"] > 0.1 and s["angularMedian"] > 0.5 and s["metricMedian"] > 0.1
    assert fold_count(mfm, patch.faces) == 0


def test_spherical_cap_trade_off():
    """Conformal keeps the angles and not the areas; distance-preserving has lower areal and
    metric distortion than conformal, and no folds."""
    v, f = spherical_cap(30.0, 32.0, 5)
    patch, mfm = _cut_patch(v, f, np.array([0.0, 0.0, 30.0]), 25.0)
    conf = ME.FLATTEN_METHODS["conformal"](patch)
    dist = ME.FLATTEN_METHODS["distance-preserving"](patch)
    sc, sd = _summary(patch, conf), _summary(patch, dist)
    assert sc["angular95"] < 0.03 and sc["arealMedian"] > 0.05
    assert sd["areal95"] < sc["areal95"] and sd["arealMedian"] < 0.5 * sc["arealMedian"]
    assert sd["metricMedian"] < 0.7 * sc["metricMedian"] and sd["metric95"] < sc["metric95"]
    assert sd["angularMedian"] > sc["angularMedian"]      # the price
    assert fold_count(conf, patch.faces) == 0 and fold_count(dist, patch.faces) == 0
    assert isinstance(patch.cache["distance-preserving"], DI.StressResult)


def test_untangle_repairs_a_fold_locally():
    xy, f = disc_mesh(10.0, seed=9)
    patch = Patch.from_mesh(np.column_stack([xy, np.zeros(len(xy))]), f)
    out, _ = CF.lscm(patch.vertices, patch.faces, boundary=patch.boundary)
    k = int(np.argmin(np.hypot(*out.T)))
    tangled = out.copy()
    tangled[k] += [2.5, 0.0]                                 # fold the fan of one vertex
    assert fold_count(tangled, patch.faces) > 0
    held = np.zeros(patch.n, bool)
    held[patch.boundary] = True
    fixed, before, after, moved = CF.untangle(tangled, patch.vertices, patch.faces, held=held)
    assert before > 0 and after == 0 and 0 < moved < patch.n // 4
    far = np.hypot(*(out - out[k]).T) > 6.0
    assert np.array_equal(fixed[far], tangled[far])         # only the neighbourhood moved
    tutte = CF.tutte_embedding(patch.vertices, patch.faces, patch.boundary)
    assert fold_count(tutte, patch.faces) == 0


def test_stress_gradient_and_barrier():
    v, f = spherical_cap(30.0, 20.0, 4)
    patch = Patch.from_mesh(v, f)
    xy, _ = CF.lscm(patch.vertices, patch.faces, boundary=patch.boundary)
    pairs = patch.neighbour_pairs(radius=4.0)
    energy = DI._Energy(patch.n, patch.faces, patch.areas, pairs.i, pairs.j, pairs.d, mu=1.0,
                        s_hat=0.99, bent=pairs.bent)          # barrier active almost everywhere
    e0, g = energy(xy)
    dx = np.random.default_rng(0).normal(size=xy.shape) * 1e-6
    numeric = (energy(xy + dx, grad=False) - energy(xy - dx, grad=False)) / 2
    assert np.sum(g * dx) == pytest.approx(numeric, rel=1e-5)
    k = int(np.argmin(np.hypot(*xy.T)))
    flipped = xy.copy()
    flipped[k] += 20.0
    assert energy(flipped, grad=False) == np.inf           # a turned triangle: infinite


def test_distance_preserving_can_be_cancelled_between_iterations():
    from mrpytools.core.jobs import Cancelled
    v, f = spherical_cap(30.0, 20.0, 4)
    patch = Patch.from_mesh(v, f)
    xy, _ = CF.lscm(patch.vertices, patch.faces, boundary=patch.boundary)
    pairs = patch.neighbour_pairs(radius=4.0)
    polls = []

    def cancelled():
        polls.append(1)
        return len(polls) > 3
    with pytest.raises(Cancelled):
        DI.distance_preserving_map(patch.vertices, patch.faces, xy, pairs, cancelled=cancelled)
    assert len(polls) == 4
    with pytest.raises(ValueError, match="turned over"):
        bad = xy.copy()
        bad[int(np.argmin(np.hypot(*xy.T)))] += 20.0
        DI.distance_preserving_map(patch.vertices, patch.faces, bad, pairs)


def test_methods_run_in_a_thread_without_mlr():
    """Flattening is compute-stage work: no mlr.ui (core/jobs.py)."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.ui import UserInterface

    class _RaisingUI(UserInterface):
        def _record(self, name, *args, **kwargs):
            raise AssertionError(f"the flattening used mlr.ui.{name}")
    v, f = spherical_cap(30.0, 20.0, 4)
    patch, _ = _cut_patch(v, f, np.array([0.0, 0.0, 30.0]), 15.0)
    box = {}
    previous = mlr.install_ui(_RaisingUI())
    try:
        def work():
            try:
                box["xy"] = ME.FLATTEN_METHODS["distance-preserving"](patch, disp=lambda m: None)
            except BaseException as e:  # noqa: BLE001
                box["error"] = e
        t = threading.Thread(target=work)
        t.start()
        t.join(120)
    finally:
        mlr.install_ui(previous)
    assert "error" not in box, box.get("error")
    assert fold_count(box["xy"], patch.faces) == 0


def test_registry():
    assert list(ME.FLATTEN_METHODS)[:3] == ["mrFlatMesh", "conformal", "distance-preserving"]
    assert [m.suffix for m in ME.FLATTEN_METHODS.values()][:3] == ["", "_conformal", "_distance"]
    assert all(m.help for m in ME.FLATTEN_METHODS.values())
    calls = []
    try:
        ME.register_flatten_method("test", lambda patch, **kw: calls.append(patch) or 0,
                                   suffix="_test", help="a test")
        assert ME.FLATTEN_METHODS["test"]("p") == 0 and calls == ["p"]
    finally:
        ME.FLATTEN_METHODS.pop("test", None)


# ----------------------------------------------------------------------------- real data
def test_real_patch_all_methods_fold_free(tmp_path):
    from test_surface_import import _surfrelax
    from mrpytools.analysis import makeflat as MF
    from mrpytools.io.matfile import MatStruct
    path = _surfrelax()
    if path is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    find = lambda pattern: _example_data.find_name(path, pattern)    # noqa: E731
    patch = find("*_left_WM_Flat_77_44_114_Rad45.off")             # MATLAB's patch of this cut
    p = MatStruct(path=str(tmp_path), flatFileName="x.off",
                  innerCoordsFileName=find("*_left_WM.off"),
                  outerCoordsFileName=find("*_left_GM.off"), anatFileName=find("*_mprage_pp.hdr"),
                  radius=45.0, x=77.0, y=44.0, z=114.0)
    q = p.copy(deep=False)
    q.path = path
    surf = MF.load_surf_handler(q)
    out = {}
    matlab = os.path.join(path, patch)
    for name in ME.FLATTEN_METHODS:
        p.flatFileName = MF.method_file_name(patch, name)
        o = MF.run_flatten(p, surf, name, distortion=True)
        assert fold_count(o.summary.locs2d, o.patch.faces) == 0 and o.distortion.folds == 0
        out[name] = o.distortion.summary()
        mine = os.path.join(str(tmp_path), p.flatFileName)
        # writePatchOFF's header, as MATLAB's patch of the same cut has it (but for the path)
        head = [open(f, "rb").read().split(b"OFF BINARY")[0].split(b"\n") for f in (mine, matlab)]
        assert head[0][0] == head[1][0] and head[0][2:] == head[1][2:]
    # the readout off (makeFlat's default): nothing measured, the same file
    p.flatFileName = "plain.off"
    o = MF.run_flatten(p, surf, "mrFlatMesh")
    assert o.distortion is None and o.patch is None and o.line is None
    assert open(os.path.join(str(tmp_path), "plain.off"), "rb").read() == \
        open(os.path.join(str(tmp_path), MF.method_file_name(patch, "mrFlatMesh")), "rb").read()
    m = {k: s["metricMedian"] for k, s in out.items()}
    assert m["distance-preserving"] < 0.5 * min(m["mrFlatMesh"], m["conformal"])
    assert out["conformal"]["angularMedian"] < 0.5 * out["mrFlatMesh"]["angularMedian"]
    assert out["distance-preserving"]["areal95"] < out["mrFlatMesh"]["areal95"]
