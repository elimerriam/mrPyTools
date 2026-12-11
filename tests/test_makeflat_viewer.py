"""makeFlat's 3-D viewer: mrFlatViewer of a patch given by start point and radius (plot/viewers.py
FlatViewer's radius branch, make_flat_from_radius) beside makeFlat's modal dialog 'Set parameters
for flat patch' (analysis/makeflat.py flat_viewer_radius_params).

Qt-free: the dialog is played by :class:`FakeModalUI`, which does what QtUI does with a modal
dialog whose fields have callbacks -- FieldCallbacks calls the edited field's callback with the
dialog's values, ``mlr.ui.params_set`` (mrParamsSet) sets the dialog without a callback -- and a
window is "shown" as HeadlessUI shows it (the scene kept on its handle). Checked: makeFlatFromRadius
against an independent Dijkstra and patch cut; the start vertex, x / y / z and the name; the
callbacks (setFlatRadius without a new Dijkstra, setFlatStartPoint snapping, the automatic name,
mrParamsSet); the views MATLAB's switchToFlat / dispSurface / dispVolume leave (the radius patch
turned, reset by a new radius or start point, seen from above after a new colouring until a slider
moves -- unless the 3-D anatomy was shown, which holds the axes); every colouring; the patch's ROI
overlay made again for a new patch; the window closing with the dialog; makeFlat's params the
same with and without the viewer; the corrected start point and MATLAB's.
"""

import os

import numpy as np
import pytest

import _example_data
from mrpytools import mlab
from mrpytools.analysis import makeflat as MF
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import FieldCallbacks, HeadlessUI, use_ui
from mrpytools.core.view import view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct
from mrpytools.io.surface import load_surf_off
from mrpytools.plot import viewers as VW

from test_makeflat import _subject, _surface_base, _vertex_base_coords, view  # noqa: F401
from test_viewers import FROM_ABOVE_Y_DOWN, FROM_THE_FRONT, _picture, _screen_frame

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


# ----------------------------------------------------------------------------------------------
# a modal dialog with field callbacks, as QtUI runs it (gui/dialogs.py ask_params + _exec_floating)
# ----------------------------------------------------------------------------------------------
class FakeModalUI(HeadlessUI):
    """HeadlessUI that draws (``draws``: makeFlat shows its 3-D view) and plays the modal dialog:
    ``edits`` is a list of ``(field, value)`` typed one after the other (each runs that field's
    callback, core/ui.py FieldCallbacks) or callables ``fn(ui)`` run in between (a turn of the
    view with the mouse); then OK (the values) or, with ``cancel``, Cancel (None)."""

    draws = True

    def __init__(self, edits=(), cancel=False):
        super().__init__()
        self.edits = list(edits)
        self.cancel = cancel
        self.values = None
        self.info = None
        self.seen_scenes = []

    def ask_params(self, title, params_info, default=None):
        self._record("ask_params", title, default)
        if title != VW.RADIUS_DIALOG_TITLE:          # (makeFlat's second dialog: its defaults)
            return default
        self.info = params_info
        self.values = dict(default)
        self._fields = FieldCallbacks(params_info, self.values)
        for item in self.edits:
            if callable(item):
                item(self)
                continue
            field, value = item
            self.values[field] = value
            self._fields(dict(self.values))
            h = self.current_scene(VW.RADIUS_WINDOW)
            self.seen_scenes.append(None if h is None else h.scene)
        return None if self.cancel else dict(self.values)

    def params_set(self, values):
        self._record("params_set", dict(values))
        self.values.update({k: x for k, x in values.items() if k in self.values})
        self._fields.seen(self.values)


def _flat(sr, click, radius=75):
    return {"path": sr, "parentSurfaceName": "s_left_WM.off", "startPoint": np.asarray(click),
            "radius": radius}


def _viewer(v, sr, click, radius=75, **kw):
    fv = VW.mr_flat_viewer(MatStruct(_flat(sr, click, radius)), "s_left_GM.off", "s_left_WM.off",
                           "s_left_Curv.vff", "s_mprage_pp.nii", v, show=False, **kw)
    assert fv is not None and fv.ok
    fv.params = fv.defaults()
    return fv


def _expected_xyz(sr, k):
    """mrFlatViewer: the start vertex's world coordinates rounded, in the cbi header's array
    coordinates, rounded (again) -- MATLAB's round, halves away from zero (mlab.mround; numpy's
    round takes halves to the even neighbour)."""
    hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
    w = mlab.mround(load_surf_off(os.path.join(sr, "s_left_WM.off")).vtcs[k])
    return mlab.mround(np.linalg.solve(MF._array2world(hdr), np.r_[w, 1.0]))[:3]


def _plain_dijkstra(vtcs, tris, start):
    """An independent Dijkstra over the mesh edges (O(n^2), numpy), starting at eps as the MEX
    file does: the distances are the fixed point D(v) = min D(u) + |v - u|."""
    n = len(vtcs)
    t = np.asarray(tris, dtype=np.int64) - 1
    pairs = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]]), axis=1),
                      axis=0)
    nbrs = [[] for _ in range(n)]
    for a, b in pairs:
        d = np.sqrt(np.sum((vtcs[b] - vtcs[a]) ** 2))
        nbrs[a].append((b, d))
        nbrs[b].append((a, d))
    dist = np.full(n, np.inf)
    dist[start] = np.finfo(float).eps
    done = np.zeros(n, dtype=bool)
    for _ in range(n):
        u = int(np.argmin(np.where(done, np.inf, dist)))
        if not np.isfinite(dist[u]):
            break
        done[u] = True
        for w, d in nbrs[u]:
            if dist[u] + d < dist[w]:
                dist[w] = dist[u] + d
    return dist


# ----------------------------------------------------------------------------------------------
# makeFlatFromRadius
# ----------------------------------------------------------------------------------------------
def test_make_flat_from_radius_is_matlabs_cut(tmp_path, monkeypatch):
    """The start vertex is assignToNearest's, the distances the fixed point of the edge lengths
    (an independent Dijkstra), the patch ``distance < radius`` in increasing order, its triangles
    the parent's with three vertices inside (parent order, renumbered), its vertices the
    parent's world coordinates; a radius alone reuses the distances (no Dijkstra); the input is
    left alone."""
    sr = _subject(tmp_path)
    wm = load_surf_off(os.path.join(sr, "s_left_WM.off"))
    point = wm.vtcs[123] + [0.3, -0.2, 0.1]
    flat = MatStruct(path=sr)
    a = VW.make_flat_from_radius(flat, 12, point, "s_left_WM")
    assert set(flat.keys()) == {"path"}                    # not changed
    k = int(np.argmin(np.sum((wm.vtcs - point) ** 2, axis=1)))
    assert a.startVertex == k + 1 and a.parentSurfaceName == "s_left_WM.off"
    np.testing.assert_array_equal(a.startPoint, mlab.mround(wm.vtcs[k]).reshape(1, 3))
    np.testing.assert_array_equal(a.nParent, [[2562, 5120, 0]])
    dist = _plain_dijkstra(wm.vtcs, wm.tris, k)
    np.testing.assert_array_equal(a.distance, dist)       # bit for bit
    inside = np.flatnonzero(dist < 12)
    np.testing.assert_array_equal(a.patch2parent, np.column_stack([np.arange(1, len(inside) + 1),
                                                                  inside + 1]))
    member = np.isin(wm.tris, inside + 1).all(axis=1)
    want = np.searchsorted(inside + 1, wm.tris[member]) + 1
    np.testing.assert_array_equal(a.tris, want)
    np.testing.assert_array_equal(a.vtcs, wm.vtcs[inside])
    assert (a.Nvtcs, a.Ntris, a.Nedges) == (len(inside), member.sum(),
                                           len(inside) + member.sum() - 1)
    np.testing.assert_array_equal(a.nPatch, [[a.Nvtcs, a.Ntris, a.Nedges]])
    # setFlatRadius: the distances kept, no Dijkstra
    import mrpytools.flatmesh.mesh as M
    monkeypatch.setattr(M, "dijkstra", lambda *args: pytest.fail("a radius needs no Dijkstra"))
    b = VW.make_flat_from_radius(a, 6.5)
    assert b.distance is a.distance and b.radius == 6.5 and b.Nvtcs < a.Nvtcs
    np.testing.assert_array_equal(b.patch2parent[:, 1] - 1, np.flatnonzero(dist < 6.5))
    assert a.radius == 12.0                                # (a new struct)
    assert VW.make_flat_from_radius(MatStruct(path=sr), 5, point, "missing_WM") is None


def _heap_dijkstra(vtcs, tris, start):
    """An independent Dijkstra with a binary heap, for a whole hemisphere: the edges of the
    triangles (findConnectionMatrix), their lengths as find3DNeighbourDists computes them --
    ``sqrt((dx.^2 + dy.^2) + dz.^2)`` of ``x_j - x_i``, a length of 0 dropped by the sparse
    arithmetic --, the start at eps as the MEX file starts it, a path's length D(u) + |uv|."""
    import heapq
    t = np.asarray(tris, dtype=np.int64) - 1
    e = np.concatenate([t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]])
    e = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0)
    i, j = e[:, 0], e[:, 1]
    dx, dy, dz = (vtcs[j, c] - vtcs[i, c] for c in range(3))
    w = np.sqrt((dx ** 2 + dy ** 2) + dz ** 2)
    keep = w != 0
    i, j, w = i[keep], j[keep], w[keep]
    n = len(vtcs)
    first = np.searchsorted(i, np.arange(n + 1)).tolist()   # (e is sorted by i)
    jj, ww = j.tolist(), w.tolist()
    dist = [np.inf] * n
    dist[start] = float(np.finfo(float).eps)
    done = [False] * n
    heap = [(dist[start], start)]
    while heap:
        d, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        for k in range(first[u], first[u + 1]):
            v, nd = jj[k], d + ww[k]
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return np.array(dist)


def _cut(dist, tris, radius):
    """makeFlatFromRadius' patch from the distances, written out: the vertices with
    ``distance < radius`` in increasing order, the parent's triangles whose three vertices are
    among them (parent order), renumbered 1-based (a lookup table, where the port searches the
    sorted list)."""
    dist = np.asarray(dist)
    inside = np.array([k for k in range(len(dist)) if dist[k] < radius], dtype=np.int64)
    pos = np.zeros(len(dist), dtype=np.int64)              # 0: not in the patch
    pos[inside] = np.arange(1, len(inside) + 1)
    t = pos[np.asarray(tris, dtype=np.int64) - 1]
    return inside, t[(t > 0).sum(axis=1) == 3].astype(float).reshape(-1, 3)


def test_make_flat_from_radius_on_a_hemisphere():
    """The example subject's left white matter surface (140,663 vertices): the start vertex
    nearest a point near vertex 5000, the distances of every vertex bit for bit against an
    independent heap Dijkstra written here, and the patches for 75 mm, 45 mm and 1 mm from those
    distances (no new Dijkstra), a radius below the start's eps (no vertex) and just above it (the
    start alone)."""
    sr = _example_data.data_path("MRPY_TEST_SURFRELAX")
    if sr is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    wm_file = _example_data.find_one(sr, "*_left_WM.off")
    wm = load_surf_off(wm_file)
    vtcs = np.asarray(wm.vtcs, dtype=float)
    point = vtcs[4999] + [0.3, -0.2, 0.4]
    k = int(np.argmin(((vtcs - point) ** 2).sum(axis=1)))
    a = VW.make_flat_from_radius(MatStruct(path=sr), 75, point,
                                 os.path.splitext(os.path.basename(wm_file))[0])
    assert a.startVertex == k + 1 and a.nParent.tolist() == [[140663, 281322, 0]]
    dist = _heap_dijkstra(vtcs, wm.tris, k)
    np.testing.assert_array_equal(a.distance, dist)       # bit for bit
    flat = a
    for radius in (75, 45, 1, 2.2e-16, 3e-16):
        if radius != 75:
            flat = VW.make_flat_from_radius(flat, radius)
            assert flat.distance is a.distance
        inside, tris = _cut(dist, wm.tris, radius)
        np.testing.assert_array_equal(flat.patch2parent,
                                      np.column_stack([np.arange(1, len(inside) + 1),
                                                       inside + 1]).reshape(-1, 2))
        np.testing.assert_array_equal(flat.tris, tris)
        np.testing.assert_array_equal(flat.vtcs, vtcs[inside].reshape(-1, 3))
        assert (flat.Nvtcs, flat.Ntris) == (len(inside), len(tris)), radius
        assert flat.Nedges == len(inside) + len(tris) - 1
    assert len(_cut(dist, wm.tris, 2.2e-16)[0]) == 0 and len(_cut(dist, wm.tris, 3e-16)[0]) == 1
    assert 4000 < int(VW.make_flat_from_radius(a, 45).Nvtcs) < 20000


# ----------------------------------------------------------------------------------------------
# the viewer of a radius patch
# ----------------------------------------------------------------------------------------------
def test_the_viewer_of_a_radius_patch(view, tmp_path, headless_ui):
    """initHandler's radius branch: start vertex, x / y / z and name as MATLAB's; the file lists;
    the dialog's rows in MATLAB's order (with the sliders' rows); the patch is the parent's cut;
    the title; OK returns the start vertex; it needs a view."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    k = 300
    fv = _viewer(view, sr, _vertex_base_coords(base, k))
    assert fv.radius_flat and fv.flat.startVertex == k + 1
    xyz = _expected_xyz(sr, k)
    assert fv.start_xyz == tuple(xyz)
    assert fv.flat.name == fv.flat_name == "s_left_WM_Flat_%d_%d_%d_Rad75.off" % tuple(xyz)
    assert fv.dialog_title == VW.RADIUS_DIALOG_TITLE == "Set parameters for flat patch"
    assert fv.lists["innerCoordsFileName"] == ["s_left_WM.off", "Find file"]
    assert fv.lists["outerCoordsFileName"] == ["s_left_GM.off", "Find file"]
    assert fv.lists["anatFileName"] == ["s_mprage_pp.nii", "Find file"]
    names = [r[0] for r in fv.params_info()]
    assert names == ["whichSurface", "patchColoring", "displayROIs", "path", "flatFileName",
                     "radius", "x", "y", "z", "outerCoordsFileName", "innerCoordsFileName",
                     "curvFileName", "anatFileName", "rotate", "tilt", "slice"]
    rows = {r[0]: r for r in fv.params_info()}
    assert rows["radius"][1:4] == [75.0, "incdec=[-5 5]", "minmax=[1 inf]"]
    assert rows["x"][1:4] == [xyz[0], "incdec=[-10 10]", "minmax=[1 inf]"]
    assert rows["flatFileName"][2] == "editable=1"
    assert "Current overlay" in fv.coloring_types              # (a view: makeFlat passes it)
    with_cb = {r[0]: r for r in fv.dialog_info()}
    assert "callback" not in with_cb["path"] and "callback" not in with_cb["flatFileName"]
    for name in ("whichSurface", "patchColoring", "displayROIs", "radius", "x", "y", "z",
                 "outerCoordsFileName", "anatFileName", "rotate", "tilt", "slice"):
        i = with_cb[name].index("callback")
        assert with_cb[name][i + 1] == fv.field_changed and with_cb[name][i + 3] == name
    wm = load_surf_off(os.path.join(sr, "s_left_WM.off"))
    np.testing.assert_array_equal(fv.patch_vertices,
                                  np.flatnonzero(np.asarray(fv.flat.distance) < 75))
    np.testing.assert_array_equal(fv.flat.vtcs, wm.vtcs[fv.patch_vertices])
    fv._ok(fv._generation, dict(fv.params))
    assert fv.result["startVertex"] == k + 1.0 and fv.closed
    assert fv.result["flatFileName"] == "s_left_WM_Flat_%d_%d_%d_Rad75.off" % tuple(xyz)
    with pytest.raises(ValueError, match="needs the view"):
        VW.FlatViewer(MatStruct(_flat(sr, [1.0, 2.0, 3.0])), view=None)
    assert not headless_ui.errors


def test_set_flat_radius_and_start_point(view, tmp_path):
    """setFlatRadius: the patch for the new radius from the same distances, an automatic name
    following (mrParamsSet); setFlatStartPoint: x / y / z snapped to the vertex nearest the
    typed point (array2worldXform of the cbi header), Dijkstra from it, the name with the
    snapped coordinates; a typed name is kept."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    wm = load_surf_off(os.path.join(sr, "s_left_WM.off"))
    hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
    a2w = MF._array2world(hdr)
    k2 = 1500
    target = _expected_xyz(sr, k2) + [0.4, -0.3, 0.2]
    held, seen = {}, {}
    ui = FakeModalUI([("radius", 12.0), lambda ui: seen.update(dist=held["fv"].flat.distance),
                      ("x", target[0])])
    with use_ui(ui):
        fv = held["fv"] = _viewer(view, sr, _vertex_base_coords(base, 40))
        dist = fv.flat.distance
        fv.modal = True
        ui.ask_params(VW.RADIUS_DIALOG_TITLE, fv.dialog_info(), dict(fv.params))
    assert seen["dist"] is dist                             # setFlatRadius: no new Dijkstra
    assert fv.flat.radius == 12.0 and fv.flat.distance is not dist
    # after x: the vertex nearest (x typed, y, z as shown), snapped
    xyz0 = _expected_xyz(sr, 40)
    world = (a2w @ np.r_[target[0], xyz0[1], xyz0[2], 1.0])[:3]
    near = int(np.argmin(np.sum((wm.vtcs - world) ** 2, axis=1)))
    assert fv.flat.startVertex == near + 1
    snapped = tuple(_expected_xyz(sr, near))
    assert fv.start_xyz == snapped
    assert (ui.values["x"], ui.values["y"], ui.values["z"]) == snapped
    name = "s_left_WM_Flat_%d_%d_%d_Rad12.off" % snapped
    assert ui.values["flatFileName"] == name == fv.flat.name
    np.testing.assert_array_equal(fv.flat.distance, _plain_dijkstra(wm.vtcs, wm.tris, near))
    sets = [c.args[0] for c in ui.calls_to("params_set")]
    assert {"flatFileName": "s_left_WM_Flat_%d_%d_%d_Rad12.off" % tuple(xyz0)} in sets
    assert dict(zip("xyz", snapped), flatFileName=name) in sets
    # a typed name stays through both callbacks
    ui = FakeModalUI([("flatFileName", "mine"), ("radius", 20.0), ("z", 3.0)])
    with use_ui(ui):
        fv = _viewer(view, sr, _vertex_base_coords(base, 40))
        fv.modal = True
        ui.ask_params(VW.RADIUS_DIALOG_TITLE, fv.dialog_info(), dict(fv.params))
    assert ui.values["flatFileName"] == "mine" and fv.flat.radius == 20.0
    assert fv.flat.name.endswith("_Rad20.off") and fv.flat.name != "mine"
    assert not ui.errors


def test_the_views_switch_to_flat_and_disp_surface_leave(view, tmp_path):
    """The radius patch (whichSurface 4) is turned by the rotate / tilt rows (MATLAB's sliders,
    on for it) and reset to view(0, 0) by switchToFlat -- also after a new radius; a new
    colouring redraws it with dispSurface, whose imagesc(0) leaves it seen from above with y down
    until a slider moves -- unless the 3-D anatomy was shown, whose 'hold on' keeps the view; a
    turn with the mouse moves the sliders, which the dialog shows at its next callback. MATLAB's
    figure went through the same states in flatviewer_check part B (tests/
    test_flatviewer_reference.py compares each): from above after a colouring, View [0 90] with
    YDir 'reverse' and CameraUpVector [0 -1 0] -- imagesc's 2-D view, y increasing downward, the
    picture the port's top view of y-mirrored data is --; after the 3-D anatomy a colouring left
    the turned view as it was."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)

    def turn(ui):                                          # a turn of the view with the mouse
        ui.current_scene(VW.RADIUS_WINDOW).camera_moved(40.0, -10.0)
    ui = FakeModalUI([("whichSurface", "Patch"), ("rotate", 30.0), ("tilt", -20.0),
                      ("radius", 20.0), ("rotate", 45.0), ("patchColoring", "Dorsal in red"),
                      ("tilt", 15.0), turn, ("patchColoring", "Uniform"),
                      ("whichSurface", "3D Anatomy"), ("whichSurface", "Patch"), ("rotate", 10.0),
                      ("patchColoring", "Rostral in red"), turn, ("slice", 20.0)])
    with use_ui(ui):
        p = MF.flat_viewer_radius_params(view, _flat(sr, _vertex_base_coords(base, 9)),
                                         "s_left_GM.off", "s_left_WM.off", "s_left_Curv.vff",
                                         "s_mprage_pp.nii")
    assert p is not None
    cams = [(s.camera.azimuth, s.camera.elevation, s.camera.interactive, s.ydir)
            for s in ui.seen_scenes]
    pictures = [_picture(_screen_frame(s)) for s in ui.seen_scenes]
    assert cams[0] == (0.0, 0.0, True, "normal")            # switchToFlat: view(0, 0)
    assert pictures[0] == FROM_THE_FRONT
    assert cams[1] == (-30.0, 0.0, True, "normal")          # setViewAngle(-hPos, -vPos)
    assert cams[2] == (-30.0, 20.0, True, "normal")
    assert cams[3] == (0.0, 0.0, True, "normal")            # a new radius: switchToFlat again
    assert cams[4] == (-45.0, 0.0, True, "normal")
    assert cams[5] == (0.0, 90.0, False, "reverse")         # dispSurface: from above, y down
    assert pictures[5] == FROM_ABOVE_Y_DOWN
    assert cams[6] == (-45.0, -15.0, True, "normal")        # a slider turns it again
    # the mouse turned it to (40, -10): the sliders follow, shown at the next callback
    assert cams[7] == (0.0, 90.0, False, "reverse")
    assert pictures[7] == FROM_ABOVE_Y_DOWN
    assert {"rotate": -40.0, "tilt": 10.0} in [c.args[0] for c in ui.calls_to("params_set")]
    assert cams[8][:2] == (0.0, 90.0)                       # the 3-D anatomy
    assert cams[9] == (0.0, 0.0, True, "normal")            # switchToFlat
    assert cams[10] == (-10.0, 0.0, True, "normal")
    assert cams[11] == (-10.0, 0.0, True, "normal")         # held: a new colouring keeps it
    assert ui.values["rotate"] == -40.0 and ui.values["tilt"] == 10.0   # (the second turn)
    assert not ui.errors


@pytest.mark.parametrize("matlab_coords", [False, True])
def test_every_colouring_of_a_radius_patch(view, tmp_path, matlab_coords):
    """All of MATLAB's colourings apply to a radius patch, as MATLAB offers them: the areal
    distortions compare the parent's own triangles (the patch is not flat), so their ratios are
    1 but for rounding (MATLAB's arithmetic with ``matlab_coords``); 'Current overlay' without an
    overlay leaves the curvature; the 3-D anatomy shows the patch's nodes."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    fv = _viewer(view, sr, _vertex_base_coords(base, 9), matlab_coords=matlab_coords)
    n = len(fv.patch_vertices)
    for which in VW.FLAT_SURFACE_TYPES:
        for coloring in fv.coloring_types:
            fv.dialog_callback(dict(fv.params, whichSurface=which, patchColoring=coloring))
            co, alpha, title = fv._colors
            assert co.shape == (n, 3), (which, coloring)
            if coloring in ("Compressed areas in red", "Stretched areas in red",
                            "High outer areal distortion in red",
                            "High inner areal distortion in red"):
                assert title.split(":")[0] in ("Compression", "Stretch", "Distortion")
    fv.dialog_callback(dict(fv.params, whichSurface="Patch",
                            patchColoring="High inner areal distortion in red"))
    co, _, title = fv._colors
    np.testing.assert_allclose(co, np.tile([0.0, 1.0, 1.0], (n, 1)), atol=1e-9)   # |log10 1|
    assert title == "Distortion: max=1.00x median=1.00x mean=1.00x"
    scene = fv.scene()
    (mesh,) = scene.items
    assert mesh.vertices.shape == (n, 3) and len(mesh.faces) == int(fv.flat.Ntris)


def test_the_patchs_roi_overlay_follows_a_new_patch(view, tmp_path, monkeypatch):
    """computeROIOverlay of the patch (whichSurface 4) is made again for a new radius or start
    point: MATLAB keeps the first patch's, whose length no longer fits the patch drawn."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    sizes = []

    def fake(v, coords):
        sizes.append(len(coords))
        return np.full((len(coords), 3), 0.5)
    monkeypatch.setattr(VW, "compute_roi_overlay", fake)
    fv = _viewer(view, sr, _vertex_base_coords(base, 9), radius=30)   # (75 mm: all the sphere)
    fv.dialog_callback(dict(fv.params, whichSurface="Patch", displayROIs=1))
    n1 = len(fv.patch_vertices)
    fv.dialog_callback(dict(fv.params, radius=10.0))
    n2 = len(fv.patch_vertices)
    assert n2 < n1 < 2562 and sizes == [n1, n2]
    assert fv.scene().items[0].colors.shape == (n2, 3)
    fv.dialog_callback(dict(fv.params, whichSurface="Outer (Gray matter) surface"))
    fv.dialog_callback(dict(fv.params, radius=14.0))
    assert sizes[2:] == [2562]                               # the surface's: kept


# ----------------------------------------------------------------------------------------------
# makeFlat's dialog
# ----------------------------------------------------------------------------------------------
def test_make_flat_shows_the_viewer_beside_its_dialog(view, tmp_path):
    """With a GUI makeFlat's viewer opens its window before the dialog, each edit redraws it,
    and it closes when the dialog ends -- OK (the params) or Cancel (makeFlat ends)."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)
    ui = FakeModalUI([("radius", 12.0), ("whichSurface", "Inner (White matter) surface")])
    with use_ui(ui):
        job = MF.prepare_make_flat(view, base_coords=click)
    first = ui.calls_to("show_scene")[0]
    assert first.kwargs["window"] == VW.RADIUS_WINDOW
    assert ui.calls.index(first) < ui.calls.index(ui.calls_to("ask_params")[0])
    assert len(ui.calls_to("scene_update")) == 2 and all(h.closed for h in ui.scenes)
    assert first.args[0].name == "mrFlatViewer (makeFlat)"
    assert job.params.radius == 12.0 and job.params.flatFileName.endswith("_Rad12.off")
    assert job.params.startVertex == 10.0
    ui = FakeModalUI([("radius", 12.0)], cancel=True)
    with use_ui(ui):
        assert MF.prepare_make_flat(view, base_coords=click) is None
    assert "(makeFlat) User pressed Cancel." in ui.messages and all(h.closed for h in ui.scenes)
    assert not ui.errors


def test_the_same_params_with_and_without_the_viewer(view, tmp_path, headless_ui):
    """What makeFlat goes on with is the same whether the edits were typed into the dialog beside
    the viewer (each callback in turn) or given as a script's overrides (applied as typed, in the
    dialog's order) -- and edits returned without their callback having run are applied after OK
    (a field typed into and OK clicked)."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)
    target = _expected_xyz(sr, 700)
    script = MF.prepare_make_flat(view, {"radius": 15, "y": target[1]}, base_coords=click).params
    ui = FakeModalUI([("radius", 15.0), ("y", target[1])])
    with use_ui(ui):
        typed = MF.prepare_make_flat(view, base_coords=click).params
    for k in MF.VIEWER_FIELDS + ("path", "startVertex"):
        assert script[k] == typed[k], k
    # OK with a value whose callback did not run: applied after the dialog, as typed

    def late(ui):
        ui.values["x"] = float(target[0])                   # (no callback)
    ui = FakeModalUI([late])
    with use_ui(ui):
        after = MF.prepare_make_flat(view, base_coords=click).params
    again = MF.prepare_make_flat(view, {"x": target[0]}, base_coords=click).params
    assert after.startVertex == again.startVertex and after.flatFileName == again.flatFileName
    assert after.flatFileName != script.flatFileName
    assert not headless_ui.errors


def test_find_file_is_asked_for_when_the_dialog_closes(view, tmp_path):
    """'Find file' in a file popup of makeFlat's dialog asks for the file once the dialog is
    closed with OK -- as the import dialogs ask: the modal dialog's popup cannot take the file
    found as an entry -- and the params name it; a popup changed to a listed file is loaded
    at once (switchFile), its surface shown."""
    import shutil
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    other = tmp_path / "elsewhere"
    other.mkdir()
    shutil.copyfile(os.path.join(sr, "s_left_Curv.vff"), str(other / "mine_Curv.vff"))
    shutil.copyfile(os.path.join(sr, "s_left_GM.off"), os.path.join(sr, "s_left_GMsmooth.off"))
    asked = []

    class UI(FakeModalUI):
        def get_file(self, title, start_path=None, filterspec=None, **kw):
            asked.append((title, self.dialog_open))
            return str(other / "mine_Curv.vff")

        def ask_params(self, title, params_info, default=None):
            self.dialog_open = True
            try:
                return super().ask_params(title, params_info, default)
            finally:
                self.dialog_open = False
    ui = UI([("curvFileName", "Find file"), ("outerCoordsFileName", "s_left_GMsmooth.off")])
    ui.dialog_open = False
    with use_ui(ui):
        job = MF.prepare_make_flat(view, base_coords=_vertex_base_coords(base, 9))
    assert asked == [("Select curvature file", False)]
    assert job.params.curvFileName == os.path.relpath(str(other / "mine_Curv.vff"), sr)
    assert job.params.outerCoordsFileName == "s_left_GMsmooth.off"
    assert ui.seen_scenes[1] is not ui.seen_scenes[0]       # (the 'Find file' edit drew nothing)
    assert ui.seen_scenes[1].items[0].vertices.shape == (2562, 3)
    assert ui.values["whichSurface"] == "Outer (Gray matter) surface"
    assert ui.values["curvFileName"] == "Find file"         # (until OK)
    assert not ui.errors


def test_an_anatomy_from_another_folder_or_one_folder_up(view, tmp_path, monkeypatch):
    """'Find file' in the anatomy popup: a file of another folder is kept by its full path (as
    MATLAB's switchAnatomy keeps it) and makeFlat's loadSurfHandler reads it -- it took a name
    with a directory part relative to the working directory (FileNotFoundError). The list's
    entries one folder up ('../name') and such a name given as the base's anatFileName are taken
    relative to the surfaces' folder too, wherever the working directory is."""
    import shutil
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)
    other = tmp_path / "anatomies"
    other.mkdir()
    shutil.copyfile(os.path.join(sr, "s_mprage_pp.nii"), str(other / "anat.nii"))
    elsewhere = tmp_path / "a" / "b"                      # ('..' from here leads nowhere)
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(str(elsewhere))
    asked = []

    class UI(FakeModalUI):
        def get_file(self, title, start_path=None, filterspec=None, **kw):
            asked.append((title, start_path))
            return str(other / "anat.nii")
    ui = UI([("anatFileName", "Find file")])
    with use_ui(ui):
        job = MF.prepare_make_flat(view, base_coords=click)
    assert asked == [("Select 3D Anatomy File", sr)]
    assert job is not None and job.params.anatFileName == str(other / "anat.nii")
    assert job.surf.anat.hdr is not None and not ui.errors
    # a file of the surfaces' folder found with 'Find file' is kept by its name
    class Here(FakeModalUI):
        def get_file(self, title, start_path=None, filterspec=None, **kw):
            return os.path.join(sr, "s_mprage_pp.nii")
    fv = _viewer(view, sr, click)
    with use_ui(Here()):
        fv.switch_anatomy({"anatFileName": "Find file"})
    assert fv.params["anatFileName"] == "s_mprage_pp.nii"
    assert fv.lists["anatFileName"] == ["s_mprage_pp.nii", "Find file"]
    fv.close()
    # an anatomy one folder up: offered as '../canon.nii' and chosen in the popup
    shutil.copyfile(os.path.join(sr, "s_mprage_pp.nii"), str(tmp_path / "canon.nii"))
    ui = FakeModalUI([("anatFileName", "../canon.nii")])
    with use_ui(ui):
        job = MF.prepare_make_flat(view, base_coords=click)
    assert job.params.anatFileName == "../canon.nii"
    assert os.path.samefile(MF._anatomy_file(job.params), str(tmp_path / "canon.nii"))
    assert job.surf.anat.hdr is not None and not ui.errors
    # the same name given (a base's anatFileName): the start point is converted with it and it
    # heads the popup
    p = MF.flat_viewer_radius_params(view, _flat(sr, click), "s_left_GM.off", "s_left_WM.off",
                                     "s_left_Curv.vff", "../canon.nii")
    assert p is not None and p.anatFileName == "../canon.nii"
    assert MF.load_surf_handler(p).anat.hdr is not None


def test_the_name_is_sprintfs(view, tmp_path):
    """The patch's name is ``sprintf('%s_Flat_%i_%i_%i_Rad%i.off', ...)``: a fraction in %e, and
    Inf / -Inf / NaN as MATLAB writes them -- the radius row's minmax=[1 inf] lets a radius of
    Inf through (MATLAB: '..._RadInf.off'; Python's %e would give 'inf')."""
    assert MF.flat_name("s_left_WM.off", 77.0, 44.0, 114.0, 45.0) == \
        "s_left_WM_Flat_77_44_114_Rad45.off"
    assert MF.flat_name("s_left_WM", 77, 44, 114, np.inf) == "s_left_WM_Flat_77_44_114_RadInf.off"
    assert MF.flat_name("s_left_WM", np.nan, -np.inf, -3.0, 45.5) == \
        "s_left_WM_Flat_NaN_-Inf_-3_Rad4.550000e+01.off"
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    ui = FakeModalUI([("radius", np.inf)])
    with use_ui(ui):
        p = MF.flat_viewer_radius_params(view, _flat(sr, _vertex_base_coords(base, 9)),
                                         "s_left_GM.off", "s_left_WM.off", "s_left_Curv.vff",
                                         "s_mprage_pp.nii")
    assert p.flatFileName.endswith("_RadInf.off") and p.radius == np.inf
    assert ui.values["flatFileName"] == p.flatFileName
    assert not ui.errors


def test_matlabs_anatomy_order_is_a_switch(view, tmp_path):
    """A folder holding two anatomies: by default the anatomy given (the clicked base's, whose
    header converted the start point and gives x / y / z) heads the popup, is loaded and is the
    anatomy loadSurfHandler places the surfaces with; ``matlab_anatomy_order=True`` heads it with
    the last valid anatomy of MATLAB's list, as MATLAB does -- x / y / z, the start vertex and the
    name are the given header's either way, the flattening's grid the other anatomy's."""
    sr = _subject(tmp_path)                                 # (s_mprage_pp.nii: pixdim(6:8) 0)
    pd = np.ones((8, 1))                                    # the same grid, pixdim(6:8) = 1
    q = np.eye(4)
    q[:3, 3] = [-10.0, -20.0, -30.0]
    nifti.write_nifti(os.path.join(sr, "z_other.nii"), np.zeros((64, 64, 64), np.uint8),
                      MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0,
                                sform44=q.copy(), sform_code=1.0), "uint8")
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 300)
    jobs = {}
    for matlab in (False, True):
        with use_ui(FakeModalUI()):
            jobs[matlab] = MF.prepare_make_flat(view, base_coords=click,
                                                matlab_anatomy_order=matlab)
    ours, theirs = jobs[False].params, jobs[True].params
    assert ours.anatFileName == "s_mprage_pp.nii" and theirs.anatFileName == "z_other.nii"
    for k in ("x", "y", "z", "startVertex", "flatFileName"):
        assert ours[k] == theirs[k], k
    pix = [np.ravel(np.asarray(j.surf.anat.hdr.pixdim, dtype=float))[5:8] for j in
           (jobs[False], jobs[True])]
    assert pix[0].tolist() == [0.0, 0.0, 0.0] and pix[1].tolist() == [1.0, 1.0, 1.0]
    shift = jobs[True].surf.inner.vtcs - jobs[False].surf.inner.vtcs
    np.testing.assert_allclose(shift, 1.0, atol=1e-9)       # the other anatomy's array coordinates
    fv = _viewer(view, sr, click, matlab_anatomy_order=True)
    assert fv.lists["anatFileName"][:2] == ["z_other.nii", "s_mprage_pp.nii"]
    assert fv.anat.filename.endswith("z_other.nii")
    fv = _viewer(view, sr, click)
    assert fv.lists["anatFileName"][:2] == ["s_mprage_pp.nii", "z_other.nii"]
    assert fv.anat.filename.endswith("s_mprage_pp.nii")


def test_the_parent_is_read_once_and_ok_draws_nothing(view, tmp_path, monkeypatch):
    """initHandler reads the parent surface once -- makeFlatFromRadius' parent is the inner
    surface the viewer shows --, and the edits applied after OK (a 'Find file' asked for then)
    do not redraw the window that is about to close."""
    import shutil
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    loads = []
    real = VW._load_surface
    monkeypatch.setattr(VW, "_load_surface", lambda p, n: loads.append(os.path.basename(n))
                        or real(p, n))
    shutil.copyfile(os.path.join(sr, "s_left_Curv.vff"), str(tmp_path / "mine_Curv.vff"))

    class UI(FakeModalUI):
        def get_file(self, title, start_path=None, filterspec=None, **kw):
            return str(tmp_path / "mine_Curv.vff")
    ui = UI([("curvFileName", "Find file")])
    with use_ui(ui):
        p = MF.flat_viewer_radius_params(view, _flat(sr, _vertex_base_coords(base, 9)),
                                         "s_left_GM.off", "s_left_WM.off", "s_left_Curv.vff",
                                         "s_mprage_pp.nii")
    assert loads.count("s_left_WM.off") == 1 and loads.count("s_left_GM.off") == 1, loads
    assert p.curvFileName == os.path.relpath(str(tmp_path / "mine_Curv.vff"), sr)
    assert len(ui.calls_to("show_scene")) == 1 and not ui.calls_to("scene_update")
    assert all(h.closed for h in ui.scenes) and not ui.errors


def test_overrides_x_y_z_are_one_start_point(view, tmp_path, headless_ui):
    """A script's x, y and z together are one setFlatStartPoint (the vertex nearest the point
    they make); typed one after the other in the dialog each snaps the start point (MATLAB's
    callbacks), so the last one starts from the snapped others."""
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)
    wm = load_surf_off(os.path.join(sr, "s_left_WM.off"))
    a2w = MF._array2world(nifti.read_header(os.path.join(sr, "s_mprage_pp.nii")))
    target = _expected_xyz(sr, 1200) + [0.4, 0.4, -0.4]
    p = MF.prepare_make_flat(view, dict(zip("xyz", target)), base_coords=click).params
    near = int(np.argmin(np.sum((wm.vtcs - (a2w @ np.r_[target, 1.0])[:3]) ** 2, axis=1)))
    assert p.startVertex == near + 1
    ui = FakeModalUI(list(zip("xyz", target)))
    with use_ui(ui):
        q = MF.prepare_make_flat(view, base_coords=click).params
    snaps = [c.args[0] for c in ui.calls_to("params_set") if "x" in c.args[0]]
    assert len(snaps) == 3                                  # one snap per field typed
    last = (a2w @ np.r_[snaps[1]["x"], snaps[1]["y"], target[2], 1.0])[:3]
    assert q.startVertex == int(np.argmin(np.sum((wm.vtcs - last) ** 2, axis=1))) + 1


@pytest.mark.parametrize("origin", [0.0, 1.0])
def test_the_viewer_lies_where_the_base_has_the_surfaces(view, tmp_path, origin):
    """The x / y / z and the name keep MATLAB's convention (the cbi header's array
    coordinates); the viewer draws the surfaces where the base the user clicked has them
    (``fix_start_point``, the default) -- for a header storing pixdim(6:8) = 0 that is one voxel
    above the x / y / z -- or, with ``fix_start_point=False``, as MATLAB's viewer does."""
    sr = _subject(tmp_path, origin=origin)
    base = _surface_base(view, sr)
    k = 500
    fv = _viewer(view, sr, _vertex_base_coords(base, k))
    inner = np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)
    np.testing.assert_allclose(fv.arrays["inner"].vtcs, inner, atol=1e-9)
    np.testing.assert_allclose(fv.arrays["inner"].vtcs[k] - fv.start_xyz,
                               np.round(inner[k]) - fv.start_xyz, atol=0.51)
    mv = _viewer(view, sr, _vertex_base_coords(base, k), fix_start_point=False,
                 matlab_coords=True)
    raw = np.linalg.inv(MF._array2world(nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))))
    np.testing.assert_allclose(mv.xform, raw, atol=1e-12)
    shift = fv.arrays["inner"].vtcs - mv.arrays["inner"].vtcs
    np.testing.assert_allclose(shift, 1.0 - origin, atol=1e-9)


def test_a_click_on_a_menu_imported_flat_base(tmp_path, monkeypatch):
    """A flat made by MATLAB's File > Import flat keeps the anatomy header's stored
    pixdim(6:8) = 0, so its coordinates lie one voxel below mrTools' placement: the corrected
    conversion takes that into account (where MATLAB's conversion, with that very header, is
    right) -- the viewer then shows the surfaces where that base has them, as Plots > Flat
    Viewer does; a flat made as makeFlat makes it needs nothing."""
    from _session_factory import make_session
    from mrpytools.io import flat as F
    from test_flat_import import _flat_layout, _store_origin
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    try:
        params, info = _flat_layout(tmp_path)
        _store_origin(info, 0.0)
        params.threshold, params.flatRes = 1.0, 2.0
        sr = info["path"]
        hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
        for fix_menu_import, below in ((False, 1.0), (True, 0.0)):
            base = F.import_flat_off(params, fix_menu_import=fix_menu_import, disp=lambda m: None)
            base.name = "menu" if not fix_menu_import else "placed"
            view_set(v, "newBase", base)
            inner = np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)
            click = inner[np.flatnonzero(np.isfinite(inner[:, 0]))[len(inner) // 3]]
            fixed, delta = MF._clicked_world_point(v, click, hdr, sr, True)
            matlab, _ = MF._clicked_world_point(v, click, hdr, sr, False)
            np.testing.assert_allclose(delta, below)
            np.testing.assert_allclose(fixed - matlab, below - 1.0, atol=1e-9)
            flat = MatStruct(_flat(sr, click, 4))
            fv = VW.mr_flat_viewer(flat, "s_left_GM.off", "s_left_WM.off", "s_left_Curv.vff",
                                   "s_mprage_pp.nii", v, show=False)
            np.testing.assert_allclose(fv.arrays["inner"].vtcs,
                                       VW.flat_viewer_command(v).arrays["inner"].vtcs, atol=1e-9)
            VW.close_viewers()
    finally:
        mlr.reset()
