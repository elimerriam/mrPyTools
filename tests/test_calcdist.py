"""Tests for plot/calcdist.py (calcDist, Plots > Calculate Distance > Calculate Distance
(segments)) and flatmesh/geodesic.py's dijkstra_to: on a synthetic grid surface whose edge-path
distances are known in closed form, and on the example session's left flat base with the
example subject's surfaces (MRPY_TEST_SURFRELAX). The MATLAB comparison is
tests/test_plots_reference.py."""

import glob
import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools.core.mlr import mlr, open_session
from mrpytools.flatmesh import mesh as M
from mrpytools.flatmesh.geodesic import dijkstra_to
from mrpytools.io.freesurfer import write_off
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import calcdist as CD
from mrpytools.plugins import registry as R

# (the headless mrWarnDlg is warnings.warn; the tests read headless_ui.warnings instead)
pytestmark = pytest.mark.filterwarnings(r"ignore:\(calcDist\):UserWarning")

NX, NY = 8, 6                       # grid vertices; voxel size 2 x 1 x 1 mm
PIXDIM = np.array([1.0, 2.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0])   # world = (2x, y, z) exactly


def _grid():
    """Vertices at array coordinates (i, j, 5), i < NX, j < NY; each cell split along its
    (i, j)-(i+1, j+1) diagonal."""
    ii, jj = np.meshgrid(np.arange(NX, dtype=float), np.arange(NY, dtype=float), indexing="ij")
    v = np.column_stack([ii.ravel(), jj.ravel(), np.full(ii.size, 5.0)])

    def k(i, j):
        return i * NY + j
    tris = []
    for i in range(NX - 1):
        for j in range(NY - 1):
            tris.append((k(i, j), k(i + 1, j), k(i + 1, j + 1)))
            tris.append((k(i, j), k(i + 1, j + 1), k(i, j + 1)))
    return v, np.array(tris, dtype=float)


def _write_surface(path, array_vtcs, tris0):
    world = array_vtcs * PIXDIM[1:4]                  # array2world: diag(pixdim(2:4)), shift 0
    write_off(MatStruct(vtcs=world, tris=tris0 + 1, Nvtcs=float(len(world)),
                        Ntris=float(len(tris0))), path)


@pytest.fixture
def grid_view(tmp_path, monkeypatch):
    """calcDist's view, faked: a flat base whose inner surface is the grid at z = 5 and the outer
    at z = 7 (so the mesh at depth 0.5 is at z = 6); image pixel (row r, column c) shows base
    voxel (c - 1, r - 1, 6) for the grid's vertices and 0 elsewhere."""
    v, tris = _grid()
    _write_surface(str(tmp_path / "inner.off"), v, tris)
    _write_surface(str(tmp_path / "outer.off"), v + [0, 0, 2.0], tris)
    csb = np.zeros((NY + 2, NX + 2, 3))
    for r in range(1, NY + 1):
        for c in range(1, NX + 1):
            csb[r - 1, c - 1] = (c - 1, r - 1, 6.0)
    values = {"corticalDepth": np.array([[0.5, 0.5]]),
              "baseCoordMap": MatStruct(path=str(tmp_path), innerCoordsFileName="inner.off",
                                        outerCoordsFileName="outer.off"),
              "basehdr": MatStruct(pixdim=PIXDIM.reshape(-1, 1)),
              "cursliceBaseCoords": csb, "viewNum": 1.0}
    monkeypatch.setattr(CD, "view_get", lambda vv, name, *a: values[name])
    monkeypatch.setattr(CD, "view_set", lambda vv, name, val, *a: values.__setitem__(name, val))
    return values


def _px(i, j):
    """The image point (x = column, y = row) showing grid vertex (i, j)."""
    return (i + 1.0, j + 1.0)


# ------------------------------------------------------------------------------- the mapping
def test_points_to_base_coords(headless_ui):
    csb = np.arange(4 * 5 * 3, dtype=float).reshape(4, 5, 3) + 1
    got = CD.points_to_base_coords(csb, [[2.4, 1.0], [2.5, 3.5]])     # MATLAB round: 2.5 -> 3
    np.testing.assert_array_equal(got, [csb[0, 1], csb[3, 2]])
    assert CD.points_to_base_coords(csb, [[1, 1], [6, 1]]) is None     # off the image
    assert "Point 2 (6, 1) is outside the image" in headless_ui.warnings[-1]
    csb[1, 1] = 0
    assert CD.points_to_base_coords(csb, [[2, 2]]) is None             # off the flat patch
    assert "outside the flat patch" in headless_ui.warnings[-1]


def test_dijkstra_to_equals_the_full_run():
    rng = np.random.default_rng(1)
    v, tris = _grid()
    v = v + rng.normal(0, 0.2, v.shape)
    conn = M.find_connection_matrix(len(v), tris.astype(np.int64))
    D = M.find_3d_neighbour_dists(conn, v, (2.0, 1.0, 1.0))
    for start in (0, 17, len(v) - 1):
        full = M.dijkstra(D, start)
        targets = rng.choice(len(v), 5, replace=False)
        part = dijkstra_to(D, start, targets)
        np.testing.assert_array_equal(part[targets], full[targets])      # bit for bit
        assert part[start] == M.DBL_EPS
        assert np.all(part >= full)                                       # the rest: bounds


# ------------------------------------------------------------------------------- calcDist
def test_segments_pairs_roi_on_the_grid(grid_view, headless_ui):
    coords = np.array([[0, 0, 6], [3, 0, 6], [3, 2, 6], [6, 5, 6.0]])
    d, e = CD.calc_dist("view", "segments", coords)
    # edges: 2 mm along x, 1 mm along y, sqrt(5) mm on the diagonals; (3,2)->(6,5) takes three
    want_d = [3 * 2.0, 2 * 1.0, 3 * np.sqrt(5.0)]
    np.testing.assert_allclose(d, want_d, rtol=0, atol=1e-12)
    np.testing.assert_allclose(e, [6.0, 2.0, np.hypot(6.0, 3.0)], rtol=0, atol=1e-12)
    d, e = CD.calc_dist("view", "pairs", coords)
    np.testing.assert_allclose(d, [6.0, 3 * np.sqrt(5.0)], rtol=0, atol=1e-12)
    d, e = CD.calc_dist("view", "pairs", coords[:3])       # an odd last point is ignored
    np.testing.assert_allclose(d, [6.0], rtol=0, atol=1e-12)
    d, e = CD.calc_dist("view", "roi", coords)
    np.testing.assert_allclose(d, [M.DBL_EPS, 6.0, 2 * np.sqrt(5) + 2.0, 5 * np.sqrt(5) + 2.0],
                               rtol=0, atol=1e-12)
    # the euclidean distances from the first point, in mm; MATLAB's are in voxels
    np.testing.assert_allclose(e, [0, 6.0, np.hypot(6, 2), np.hypot(12, 5)], rtol=0, atol=1e-12)
    _, e = CD.calc_dist("view", "roi", coords, matlab_roi_euclidean=True)
    np.testing.assert_allclose(e, [0, 3.0, np.hypot(3, 2), np.hypot(6, 5)], rtol=0, atol=1e-12)
    assert "(calcDist) Computing distance" in headless_ui.messages
    assert "Loading inner.off" in headless_ui.messages


def test_points_far_from_the_surface(grid_view, headless_ui):
    coords = np.array([[0, 0, 6], [3, 0, 8.0]])            # 2 voxels above the mesh
    CD.calc_dist("view", "segments", coords)
    assert headless_ui.messages[-1] == \
        "(calcDist) Point 2 is 2.000000 voxels from the nearest surface vertex"
    # MATLAB: if (distances>1) tests the whole vector, so nothing is said here ...
    n = len(headless_ui.messages)
    CD.calc_dist("view", "segments", coords, matlab_far_points=True)
    assert not any("nearest surface vertex" in m for m in headless_ui.messages[n:])
    # ... and only when every point is far, with the squared distance
    CD.calc_dist("view", "segments", coords + [0, 0, 2.0], matlab_far_points=True)
    assert headless_ui.messages[-2:] == [
        "(calcDist) Point 1 is 4.000000 from the nearest surface vertex",
        "(calcDist) Point 2 is 16.000000 from the nearest surface vertex"]


def test_picking_points_on_the_image(grid_view, headless_ui, monkeypatch):
    # without a GUI getpts is cancelled: nothing is computed
    assert CD.calc_dist("view", "segments") is None
    assert headless_ui.calls_to("get_points")[-1].args == (CD.PROMPT,)
    picked = np.array([_px(0, 0), _px(3, 0), (3.6, 2.6)])           # rounded to (3, 2)
    monkeypatch.setattr(mlr.ui, "get_points", lambda v, prompt="", **k: picked)
    d, e = CD.calc_dist("view", "segments")
    want = CD.calc_dist("view", "segments", np.array([[0, 0, 6], [3, 0, 6], [3, 2, 6.0]]))
    np.testing.assert_allclose(d, [6.0, 2.0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(d, want[0])
    # 'pairs' drops an odd last point before mapping; 'roi' cannot pick (MATLAB then errors)
    d, _ = CD.calc_dist("view", "pairs")
    assert len(d) == 1
    assert CD.calc_dist("view", "roi") is None
    assert "(calcDist) ROI method not implemented" in headless_ui.messages
    # a click off the image or off the patch computes nothing
    monkeypatch.setattr(mlr.ui, "get_points", lambda v, prompt="", **k: np.array([[1, 1], [10, 8]]))
    assert CD.calc_dist("view", "segments") is None
    assert "outside the flat patch" in headless_ui.warnings[-1]


def test_missing_surfaces_and_no_flat(grid_view, headless_ui, tmp_path, monkeypatch):
    grid_view["baseCoordMap"] = MatStruct(path=str(tmp_path / "gone"),
                                          innerCoordsFileName="inner.off",
                                          outerCoordsFileName="outer.off")
    assert CD.calc_dist("view", "segments", np.array([[0, 0, 6], [1, 0, 6.0]])) is None
    assert headless_ui.calls_to("get_directory")                     # asked where they are
    assert "Could not find surface file" in headless_ui.warnings[-1]
    # pointing at the folder finds them, and the base remembers it
    monkeypatch.setattr(mlr.ui, "get_directory", lambda title, start=None, **k: str(tmp_path))
    d, _ = CD.calc_dist("view", "segments", np.array([[0, 0, 6], [1, 0, 6.0]]))
    np.testing.assert_allclose(d, [2.0], rtol=0, atol=1e-12)
    assert grid_view["baseCoordMapPath"] == str(tmp_path)
    grid_view["baseCoordMap"] = None
    assert CD.calc_dist("view", "segments", np.zeros((2, 3))) is None
    assert "unless you are viewing a flatpatch" in headless_ui.warnings[-1]


def test_calc_dist_command_reports_the_distances(grid_view, headless_ui, monkeypatch):
    monkeypatch.setattr(mlr.ui, "get_points",
                        lambda v, prompt="", **k: np.array([_px(0, 0), _px(3, 0)]))
    d, e = CD.calc_dist_command("view")
    text = headless_ui.calls_to("info_dialog")[-1].args[0]
    assert text == ("Dijkstra Distance betwen pts A and B on surface: 6.0000 mm\n"
                    "Euclidian 3D distance betwen pts A and B: 6.0000 mm")
    assert headless_ui.calls_to("info_dialog")[-1].kwargs == {"title": "Calculate Distance"}
    assert "Euclidian 3D distance betwen pts A and B: 6.0000 mm" in headless_ui.messages
    assert headless_ui.calls_to("refresh_display")
    monkeypatch.setattr(mlr.ui, "get_points",
                        lambda v, prompt="", **k: np.array([_px(0, 0), _px(3, 0), _px(3, 2)]))
    CD.calc_dist_command("view")
    text = headless_ui.calls_to("info_dialog")[-1].args[0]
    assert text.splitlines() == [
        "Dijkstra Distance between successive pairs of points on surface (in mm):",
        "   6.0000", "   2.0000",
        "Euclidian 3D distance betwen successive pairs of points (in mm):",
        "   6.0000", "   2.0000"]
    monkeypatch.setattr(mlr.ui, "get_points", lambda v, prompt="", **k: np.array([_px(0, 0)]))
    n = len(headless_ui.calls_to("info_dialog"))
    CD.calc_dist_command("view")
    assert len(headless_ui.calls_to("info_dialog")) == n and "at least two" in headless_ui.warnings[-1]
    monkeypatch.setattr(mlr.ui, "get_points", lambda v, prompt="", **k: None)
    assert CD.calc_dist_command("view") is None                      # cancelled


def test_feedback_after_picking_and_one_point(grid_view, headless_ui, monkeypatch):
    """After getpts MATLAB calls drawnow (the 3-px line shows while the surfaces load); the
    wait cursor covers the computation only -- not the picking, not the folder question; with
    fewer than two points nothing is loaded at all."""
    monkeypatch.setattr(mlr.ui, "get_points",
                        lambda v, prompt="", **k: (headless_ui._record("get_points", prompt),
                                                   np.array([_px(0, 0), _px(3, 0)]))[1])
    CD.calc_dist("view", "segments")
    names = [c.name for c in headless_ui.calls if c.name in ("get_points", "drawnow",
                                                              "wait_cursor", "get_directory")]
    assert names == ["get_points", "drawnow", "wait_cursor"]
    i = next(k for k, c in enumerate(headless_ui.calls) if c.name == "wait_cursor")
    later = [c.args[0] for c in headless_ui.calls[i:] if c.name == "disp"]
    assert later[0] == "Loading inner.off"                         # inside the busy section
    # with the surfaces gone the folder is asked for before the busy cursor goes up
    grid_view["baseCoordMap"] = MatStruct(path="/nowhere", innerCoordsFileName="inner.off",
                                          outerCoordsFileName="outer.off")
    headless_ui.calls.clear()
    CD.calc_dist("view", "segments", np.array([[0, 0, 6], [1, 0, 6.0]]))
    assert [c.name for c in headless_ui.calls if c.name in ("get_directory", "wait_cursor")] == \
        ["get_directory", "wait_cursor"]
    # one point: no surfaces, no question, no busy cursor
    headless_ui.calls.clear()
    monkeypatch.setattr(mlr.ui, "get_points", lambda v, prompt="", **k: np.array([_px(0, 0)]))
    d, e = CD.calc_dist("view", "segments")
    assert d.size == 0 and e.size == 0
    assert not [c for c in headless_ui.calls if c.name in ("get_directory", "wait_cursor")]
    assert not any(m.startswith("Loading") for m in headless_ui.messages)
    d, e = CD.calc_dist("view", "pairs", np.array([[0, 0, 6], [1, 0, 6], [2, 0, 6.0]])[:1])
    assert d.size == 0


def test_registration():
    e = R.menu_entry("calcDistMenuItemSeg")
    assert e.path == "/Plots/Calculate Distance/Calculate Distance (segments)"
    assert e.run == "mrpytools.plot.calcdist:calc_dist_command" and e.concurrent
    assert R.resolve(e.run) is CD.calc_dist_command


# ------------------------------------------------------------------------------- real data
def _surfrelax():
    """The example subject's surfRelax folder (MRPY_TEST_SURFRELAX: tests/_example_data.py) if it
    holds a left white-matter surface (*_left_WM.off), else None."""
    p = _example_data.data_path("MRPY_TEST_SURFRELAX")
    return p if p and len(glob.glob(os.path.join(glob.escape(p), "*_left_WM.off"))) == 1 else None


@pytest.fixture
def flat_view(session_dir, monkeypatch):
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.view import view_get, view_set
    from mrpytools.render.display import refresh_display
    surf = _surfrelax()
    if surf is None:
        pytest.skip("the example subject's surfRelax not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    # the left Rad45 flat base, named as its file in the session's Anatomy
    flat = os.path.splitext(_example_data.find_name(os.path.join(session_dir, "Anatomy"),
                                                    "*_left_WM_Flat_77_44_114_Rad45.hdr"))[0]
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    assert view_get(v, "baseName") == flat
    view_set(v, "baseCoordMapPath", surf)              # (in memory: the stored path is the NFS one)
    refresh_display(v)                                  # cursliceBaseCoords
    yield v
    mlr.reset()


#: image points (x = column, y = row) on the left flat base, used by validation/plots_check.m too
FLAT_POINTS = np.array([[150.0, 180.0], [180.0, 180.0], [200.0, 220.0]])


@pytest.mark.session
def test_example_flat_base(flat_view, headless_ui, monkeypatch):
    from mrpytools.core.view import view_get
    from mrpytools.io.surface import load_surf_off, xform_surface_world2array
    v = flat_view
    coords = CD.points_to_base_coords(view_get(v, "cursliceBaseCoords"), FLAT_POINTS)
    d, e = CD.calc_dist(v, "segments", coords)
    assert np.all(d > e) and np.all((5 < d) & (d < 30))       # along the folded surface: longer
    # bit for bit what a full Dijkstra over the hemisphere gives (flatmesh/mesh.py's MEX port)
    cm, hdr = view_get(v, "baseCoordMap"), view_get(v, "basehdr")
    path = str(cm.path)
    surfs = [xform_surface_world2array(load_surf_off(os.path.join(path, str(cm[f]))), hdr)
             for f in ("innerCoordsFileName", "outerCoordsFileName")]
    vert, faces, conn = CD.surface_mesh(surfs[0], surfs[1], 0.5)
    assert vert.shape == (140663, 3)
    near, _ = M.assign_to_nearest(vert, coords)
    D = M.find_3d_neighbour_dists(conn, vert, np.ravel(hdr.pixdim)[1:4])
    assert d[0] == M.dijkstra(D, near[0])[near[1]] and d[1] == M.dijkstra(D, near[1])[near[2]]
    # picking the same pixels gives the same; the menu entry is enabled on this flat only
    monkeypatch.setattr(mlr.ui, "get_points", lambda vv, prompt="", **k: FLAT_POINTS)
    d2, _ = CD.calc_dist(v, "segments")
    np.testing.assert_array_equal(d2, d)
    from mrpytools.plugins.builtin import flat_base
    from mrpytools.core.view import view_set
    assert R.entry_enabled("calcDistMenuItemSeg", v) and flat_base(v)
    view_set(v, "curBase", 5)                                   # the volume
    assert not R.entry_enabled("calcDistMenuItemSeg", v)
    assert CD.calc_dist(v, "segments", coords) is None          # no baseCoordMap
