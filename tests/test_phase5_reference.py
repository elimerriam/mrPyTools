"""Compare the Phase 5 pieces with MATLAB (validation/phase5_check.m): ``edge`` on binary images and
the flat map's gyrus/sulcus boundary. Skipped until validation/reference_phase5.mat exists. The
patterns and the flat curvature image are stored in the reference, so no session is needed."""

import os

import numpy as np
import pytest

from _phase1 import VALIDATION_DIR
from mrpytools.io import matfile
from mrpytools.io.matfile import as_list
from mrpytools.render.imgproc import edge_sobel

REF = os.path.join(VALIDATION_DIR, "reference_phase5.mat")


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("validation/reference_phase5.mat not found (run validation/phase5_check.m in MATLAB)")
    return matfile.loadmat(REF)["ref"]


def _report(name, got, want):
    got, want = np.asarray(got, bool), np.asarray(want, bool)
    n = int((got != want).sum())
    print(f"{name}: {n} pixels differ (MATLAB {int(want.sum())} edge pixels, Python {int(got.sum())})")
    return n


def test_edge_on_patterns(ref):
    bad = []
    for k, (p, e, ec) in enumerate(zip(as_list(ref.patterns), as_list(ref.edgeOfPattern),
                                       as_list(ref.edgeOfComplement)), start=1):
        p = np.asarray(p, bool)
        if _report(f"pattern {k}", edge_sobel(p), e):
            bad.append(k)
        if _report(f"pattern {k} (complement)", edge_sobel(~p), ec):
            bad.append(-k)
    assert not bad, bad


def test_flat_gyrus_sulcus_boundary(ref):
    if "flatIm" not in ref:
        pytest.skip("no flat map in the reference")
    im = np.asarray(ref.flatIm, dtype=float)
    with np.errstate(invalid="ignore"):
        gt, lt = edge_sobel(im > 0.5), edge_sobel(im < 0.5)
    n = _report("flat edge(im>0.5)", gt, ref.flatEdgeGt) + _report("flat edge(im<0.5)", lt, ref.flatEdgeLt)
    n += _report("flat boundary", gt & lt, ref.flatBoundary)
    assert n == 0


def test_surface_polygon_roi(ref, session_dir, monkeypatch):
    """drawSurfaceROI's vertex/coordinate logic for the key vertices MATLAB recorded."""
    if "surfKey" not in ref:
        pytest.skip("no surface base in the reference")
    if "surfError" in ref:
        pytest.skip("MATLAB could not compute the surface ROI: " + str(ref.surfError))
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import view_get, view_set
    from mrpytools.roi.surface import MeshGraph, shortest_path, surface_polygon_coords
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    try:
        v = mr_open_window(figure=1.0)
        view_set(v, "curBase", int(ref.surfBase))
        np.testing.assert_allclose(np.ravel(view_get(v, "corticalDepth")), np.ravel(ref.surfCorticalDepth))
        key = [int(k) - 1 for k in np.ravel(ref.surfKey)]
        surf = view_get(v, "baseSurface")
        g = MeshGraph(surf.vtcs, np.asarray(surf.tris, np.int64) - 1)
        mine = shortest_path(g, key[0], key[1])
        want = [int(k) - 1 for k in np.ravel(ref.surfPath)]
        d = lambda p: sum(np.linalg.norm(surf.vtcs[a] - surf.vtcs[b]) for a, b in zip(p[:-1], p[1:]))
        assert mine[0] == want[0] and mine[-1] == want[-1]
        assert d(mine) == pytest.approx(d(want), rel=1e-9), "shortest path lengths differ"
        coords = surface_polygon_coords(v, key)
    finally:
        mlr.reset()
    rows = lambda c: {tuple(np.round(r, 6)) for r in np.asarray(c, float).T}
    a, b = rows(coords), rows(ref.surfCoords)
    print("surface ROI voxels: MATLAB", len(b), "Python", len(a), "differ", len(a ^ b))
    assert a == b
