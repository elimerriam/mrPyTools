"""makeFlat (analysis/makeflat.py): the interrogator that cuts, flattens and installs a flat patch.

Synthetic tests always run, on a small surfRelax directory whose white and grey matter surfaces
are concentric spheres (tests/test_flatmesh.py's icosphere): the start point and its conversion
(MATLAB's and the corrected one), the dialogs' seeds and answers, the patch written (compared
with flattenSurfaceMFM run directly), the three stages -- compute in a worker thread without mlr,
the view or a UI, cancel -- and the interrogator plumbing (viewGet 'mouseDownBaseCoords', the job
runner passed to an interrogator that acts). The tests that install the flat base need io/flat.py
(importFlatOFF, ported separately) and skip without it.

Real data (skip unless reachable; MRPY_TEST_SESSION, MRPY_TEST_SURFRELAX, MRPY_TEST_FREESURFER:
tests/_example_data.py):

* a click on the example session's left Rad45 flat base (*_left_WM_Flat_77_44_114_Rad45), with
  the radius and flatRes MATLAB's user typed (45, 4), writes MATLAB's patch byte for byte (but for
  the #parent_surface line) and installs a base whose coordinates are the stored base's; the click
  is one voxel up on each axis from the patch's name (the corrected conversion), or at the name
  with MATLAB's (``fix_start_point=False``);
* on an offset-corrected surface base of the 7T subject (0.7 mm), a click at the name's
  coordinates minus the FreeSurfer offset (0.4286 voxel) gives MATLAB's patch
  *_left_WM_Flat_106_27_84_Rad75 -- the name keeps MATLAB's array coordinates.
"""

import os
import threading

import numpy as np
import pytest

import _example_data
from _session_factory import make_session
from mrpytools.analysis import makeflat as MF
from mrpytools.core.jobs import Cancelled, never_cancelled
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import UserInterface
from mrpytools.core.view import view_get, view_set
from mrpytools.flatmesh import flatten_surface_mfm
from mrpytools.io import freesurfer as fs
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct
from mrpytools.io.surface import import_surface_off, load_surf_off, surf_viewer_params
from mrpytools.plot import interrogators as I
from mrpytools.plugins import registry as R

from test_flatmesh import icosphere
from test_surface_import import _write_off

CENTER = np.array([34.0, 30.0, 28.0])                     # world (SurfRelax) mm


def _subject(root, *, d=1.0, origin=0.0, inside_subject=False, seed=0):
    """A surfRelax directory: s_left_WM.off / s_left_GM.off (spheres of radius 20 and 22 mm about
    CENTER, 2562 vertices), s_left_Curv.vff, s_mprage_pp.nii (64^3, voxel d mm, pixdim(6:8) =
    origin) with its .mat; inside ``<root>/subj/surfRelax`` beside ``surf/`` if
    ``inside_subject``. Returns the directory."""
    sr = os.path.join(str(root), "subj", "surfRelax") if inside_subject else \
        os.path.join(str(root), "plain")
    os.makedirs(sr)
    if inside_subject:
        os.makedirs(os.path.join(str(root), "subj", "surf"))
    unit, f = icosphere(4)
    _write_off(os.path.join(sr, "s_left_WM.off"), unit * 20 + CENTER, f)
    _write_off(os.path.join(sr, "s_left_GM.off"), unit * 22 + CENTER, f)
    fs.save_vff(os.path.join(sr, "s_left_Curv.vff"),
                np.random.default_rng(seed).uniform(-1, 1, len(unit)))
    pd = np.ones((8, 1))
    pd[1:4, 0] = d
    pd[5:8, 0] = origin
    q = np.diag([d, d, d, 1.0])
    q[:3, 3] = [-10.0, -20.0, -30.0]
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(os.path.join(sr, "s_mprage_pp.nii"), np.zeros((64, 64, 64), np.uint8), h,
                      "uint8")
    matfile.savemat(os.path.join(sr, "s_mprage_pp.mat"), {"base": MatStruct(
        data=None, hdr=None, name="s_mprage_pp", permutationMatrix=np.eye(3), type=0.0,
        vol2mag=np.eye(4), vol2tal=None)})
    return sr


@pytest.fixture
def view(tmp_path, monkeypatch):
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    del mlr.warn                                           # (silenced for mrInit only)
    yield v
    mlr.reset()


def _surface_base(v, sr, name=None, **kw):
    """Install the subject's surface base (importSurfaceOFF), as ``name`` if given, and return
    it."""
    base = import_surface_off(os.path.join(sr, "s_left_WM.off"),
                              params=surf_viewer_params(os.path.join(sr, "s_left_WM.off")), **kw)
    if name is not None:
        base.name = name
    view_set(v, "newBase", base)
    return view_get(v, "base")


def _vertex_base_coords(base, k):
    """The base coordinates of vertex k (inner surface)."""
    return np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)[k]


def _expected_xyz(sr, k):
    """mrFlatViewer: the start vertex's world coordinates rounded, in the cbi header's array
    coordinates, rounded -- MATLAB's round (mlab.mround: halves away from zero)."""
    from mrpytools import mlab
    hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
    w = mlab.mround(load_surf_off(os.path.join(sr, "s_left_WM.off")).vtcs[k])
    return mlab.mround(np.linalg.solve(MF._array2world(hdr), np.r_[w, 1.0]))[:3]


def _need_import():
    return pytest.importorskip("mrpytools.io.flat")


# ----------------------------------------------------------------------------- the interrogator
def test_makeflat_is_registered_as_an_interrogator_that_acts():
    assert I.find_interrogator("makeFlat") is MF.make_flat
    assert I.acts_in_background("makeFlat") and not I.acts_in_background("timecoursePlot")
    assert R.interrogator_names()[:2] == ["timecoursePlot", "makeFlat"]   # mrLoadRet's defaults
    assert R.check_registry() == []


def test_mouse_down_coordinates_and_the_runner(view):
    calls = []

    def plain(v, overlay, scan, x, y, z, roi, shift_down=False):
        calls.append(("plain", x, y, z))

    def acting(v, overlay, scan, x, y, z, roi, shift_down=False, runner=None):
        calls.append(("acting", runner))
        return "done"
    acting.background = True
    R.register_interrogator("plainPlot", plain)
    R.register_interrogator("actingTool", acting)
    assert view_get(view, "mouseDownBaseCoords") is None
    assert I.run_interrogator(view, "plainPlot", [1, 2, 3], [4.5, 5.0, 6.0], runner="R") is None
    assert view_get(view, "mouseDownBaseCoords").tolist() == [[4.5, 5.0, 6.0]]
    assert view_get(view, "mouseDownScanCoords").tolist() == [[1.0, 2.0, 3.0]]
    assert I.run_interrogator(view, "actingTool", [1, 2, 3], [1, 1, 1], runner="R") == "done"
    assert calls == [("plain", 1, 2, 3), ("acting", "R")]
    # a click outside the scan: MATLAB remembers the base point, no interrogator runs
    from mrpytools.gui import logic as L
    assert L.interrogate_coords(view, {"scan": None, "base": np.array([7.0, 8, 9])},
                                "actingTool", runner="R") is None
    assert view_get(view, "mouseDownBaseCoords").tolist() == [[7.0, 8.0, 9.0]]
    assert np.isnan(view_get(view, "mouseDownScanCoords")).all() and len(calls) == 2
    assert L.interrogator_acts("actingTool") and not L.interrogator_acts("plainPlot")


def test_no_click_no_flat(view, headless_ui):
    assert MF.make_flat(view, 1, 1, 1, 1, 1, []) is None
    assert any("No point clicked" in w for w in headless_ui.warnings)


# ----------------------------------------------------------------------------- the start point
@pytest.mark.parametrize("origin", [0.0, 1.0])
def test_start_point_and_dialog_seeds(view, tmp_path, headless_ui, origin):
    """A click on vertex k of the surface base: the start vertex is k, the name and x/y/z are
    in the array coordinates of the anatomy's header (cbiReadNiftiHeader: pixdim(6:8) =
    ``origin``). MATLAB converts the click with that header, which for origin 0 is one voxel off
    the base's coordinates (mlrImageReadNiftiHeader: pixdim(6:8) = 1)."""
    sr = _subject(tmp_path, origin=origin)
    base = _surface_base(view, sr)
    k = 300
    job = MF.prepare_make_flat(view, base_coords=_vertex_base_coords(base, k))
    p = job.params
    assert p.startVertex == k + 1
    assert [p.x, p.y, p.z] == _expected_xyz(sr, k).tolist()
    assert p.flatFileName == "s_left_WM_Flat_%d_%d_%d_Rad75.off" % (p.x, p.y, p.z)
    assert (p.path, p.innerCoordsFileName, p.outerCoordsFileName, p.curvFileName,
            p.anatFileName) == (sr, "s_left_WM.off", "s_left_GM.off", "s_left_Curv.vff",
                                "s_mprage_pp.nii")
    assert (p.radius, p.flatRes, p.threshold, p.flattenMethod) == (75.0, 2.0, 1.0, "mrFlatMesh")
    assert p.measureDistortion == 0.0                      # the readout: off by default
    titles = [c.args[0] for c in headless_ui.calls_to("ask_params")]
    assert titles == ["Set parameters for flat patch", "makeFlat"]
    seed = headless_ui.calls_to("ask_params")[0].args[1]
    assert seed["flatFileName"] == p.flatFileName and seed["x"] == p.x
    matlab = MF.prepare_make_flat(view, base_coords=_vertex_base_coords(base, k),
                                  fix_start_point=False)
    shift = 1.0 - origin                                   # MATLAB's world point is this far up
    vtcs = load_surf_off(os.path.join(sr, "s_left_WM.off")).vtcs
    hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
    click = _vertex_base_coords(base, k)
    fixed, _ = MF._clicked_world_point(view, click, hdr, sr, True)
    theirs, _ = MF._clicked_world_point(view, click, hdr, sr, False)
    assert np.allclose(fixed, vtcs[k], atol=1e-9) and np.allclose(theirs - fixed, shift)
    near, _ = MF.assign_to_nearest(vtcs, vtcs[k] + shift)
    assert matlab.params.startVertex == near[0] + 1


def test_offset_corrected_base_and_volume_base_of_a_freesurfer_subject(view, tmp_path,
                                                                       monkeypatch):
    """0.5 mm in a FreeSurfer subject: import_surface_off removes MATLAB's offset (1/d - 1 = 1
    voxel); makeFlat adds it back to reach MATLAB's coordinates, so the patch is the one MATLAB
    makes when its user clicks the same vertex on its (uncorrected) base."""
    from mrpytools.io.anat import load_anat
    sr = _subject(tmp_path, d=0.5, origin=1.0, inside_subject=True)
    corrected = _surface_base(view, sr)
    assert np.array_equal(corrected.coordMap.offsetCorrection, [[1.0, 1.0, 1.0]])
    k = 1000
    click = _vertex_base_coords(corrected, k)
    job = MF.prepare_make_flat(view, base_coords=click)
    assert job.params.startVertex == k + 1
    # MATLAB's conversion of that click misses by the offset: 0.5 mm per axis in world mm
    hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
    fixed, delta = MF._clicked_world_point(view, click, hdr, sr, True)
    matlab, _ = MF._clicked_world_point(view, click, hdr, sr, False)
    assert delta.tolist() == [1.0, 1.0, 1.0] and np.allclose(fixed - matlab, 0.5, atol=1e-12)
    world_k = load_surf_off(os.path.join(sr, "s_left_WM.off")).vtcs[k]
    assert np.allclose(fixed, world_k, atol=1e-9)
    # the same vertex clicked on MATLAB's (uncorrected) base: the same patch
    uncorrected = _surface_base(view, sr, "s_left_WM_matlab", fix_freesurfer_offset=False)
    other = MF.prepare_make_flat(view, base_coords=_vertex_base_coords(uncorrected, k))
    assert other.params.flatFileName == job.params.flatFileName
    # the volume anatomy: its voxel coordinates are where FreeSurfer has the vertex, MATLAB's
    # surfaces are 1/d - 1 voxels further
    load_anat(view, "s_mprage_pp.nii", sr)
    assert int(view_get(view, "baseType")) == 0
    files = {"Choose inner (WM) OFF file": os.path.join(sr, "s_left_WM.off"),
             "Select 3D Anatomy File": os.path.join(sr, "s_mprage_pp.nii")}
    monkeypatch.setattr(mlr.ui, "get_file", lambda title, *a, **k: files.get(title))
    true_voxel = (world_k + 2) / 0.5 - 1.0
    vol = MF.prepare_make_flat(view, base_coords=true_voxel)
    assert vol.params.flatFileName == job.params.flatFileName
    assert (vol.params.outerCoordsFileName, vol.params.curvFileName) == ("s_left_GM.off",
                                                                         "s_left_Curv.vff")


def test_edited_start_point_snaps_and_renames(view, tmp_path, headless_ui):
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    v_world = load_surf_off(os.path.join(sr, "s_left_WM.off")).vtcs
    k = 50
    target = _expected_xyz(sr, k) + [0.4, -0.3, 0.2]       # near vertex k, off the grid
    job = MF.prepare_make_flat(view, {"x": target[0], "y": target[1], "z": target[2],
                                      "radius": 12}, base_coords=_vertex_base_coords(base, 7))
    p = job.params
    hdr = nifti.read_header(os.path.join(sr, "s_mprage_pp.nii"))
    world = (MF._array2world(hdr) @ np.r_[target, 1.0])[:3]
    near = MF.assign_to_nearest(v_world, world)[0][0]
    assert p.startVertex == near + 1                       # setFlatStartPoint: snapped
    assert [p.x, p.y, p.z] == _expected_xyz(sr, near).tolist()
    assert p.flatFileName == "s_left_WM_Flat_%d_%d_%d_Rad12.off" % (p.x, p.y, p.z)
    job = MF.prepare_make_flat(view, {"flatFileName": "my flat.off", "radius": 12},
                               base_coords=_vertex_base_coords(base, 7))
    assert job.params.flatFileName == "my_flat.off"        # typed name kept (fixBadChars)


def test_cancelled_dialogs_and_other_methods(view, tmp_path, headless_ui):
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 5)
    for answer_first in (None, "ok"):
        n = []

        def ask(title, info, default=None, n=n, answer_first=answer_first):
            n.append(title)
            return None if (len(n) == 1) == (answer_first is None) else default
        mlr.ui.ask_params = ask
        assert MF.make_flat(view, base_coords=click) is None
        assert "(makeFlat) User pressed Cancel." in headless_ui.messages
    del mlr.ui.ask_params
    assert MF.make_flat(view, params={"flattenMethod": "surfRelax"}, base_coords=click) is None
    assert any("surfRelax is not available" in w for w in headless_ui.warnings)
    assert not [f for f in os.listdir(sr) if "_Flat_" in f]


def test_missing_inner_surface_asks_for_it(view, tmp_path, headless_ui):
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    view_set(view, "baseCoordMapPath", str(tmp_path / "nowhere"))
    assert MF.make_flat(view, base_coords=_vertex_base_coords(base, 5)) is None
    assert headless_ui.calls_to("get_file")[0].args[0] == "Choose inner (WM) OFF surface file"


# ----------------------------------------------------------------------------- the patch
def test_the_patch_is_flattenSurfaceMFMs(view, tmp_path):
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    job = MF.prepare_make_flat(view, {"radius": 12}, base_coords=_vertex_base_coords(base, 9))
    surf, flat, flipped = MF.run_mr_flat_mesh(job.params, job.surf)
    written = load_surf_off(os.path.join(sr, job.params.flatFileName))
    inner, outer = job.surf.inner, job.surf.outer
    direct = flatten_surface_mfm(inner.vtcs + 0.5 * (outer.vtcs - inner.vtcs),
                                 inner.tris.astype(int) - 1,
                                 [job.params.x, job.params.y, job.params.z], 12.0, [1, 1, 1])
    assert np.array_equal(written.patch2parent[:, 1] - 1, direct.patch2parent)
    assert np.array_equal(written.tris - 1, direct.uniqueFaceIndexList)
    locs = direct.locs2d[:, ::-1] if flipped else direct.locs2d
    assert np.array_equal(written.vtcs[:, :2], locs.astype(np.float32).astype(float))
    assert np.all(written.vtcs[:, 2] == 0)
    match, mismatch = MF.winding_mismatch(inner.vtcs[direct.patch2parent],
                                          outer.vtcs[direct.patch2parent], locs,
                                          direct.uniqueFaceIndexList)
    assert match >= mismatch                               # after the flip, if any
    head = open(os.path.join(sr, job.params.flatFileName), "rb").read(400).split(b"\n")
    assert head[0] == b"#PATCH"
    assert head[1] == b"#parent_surface=" + os.path.join(sr, "s_left_WM.off").encode()
    assert head[2] == b"#parent_dimensions=2562 5120 1"
    assert head[3] == ("#patch_dimensions=%d %d 1" % (len(written.vtcs),
                                                       len(written.tris))).encode()


def test_winding_mismatch_counts_and_flip():
    tri_in = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    tri_out = tri_in + [0, 0, 1.0]                         # grey matter above: normal point below
    flat = np.array([[0, 0], [1, 0], [0, 1.0]])
    m1 = MF.winding_mismatch(tri_in, tri_out, flat, [[0, 1, 2]])
    m2 = MF.winding_mismatch(tri_in, tri_out, flat[:, ::-1], [[0, 1, 2]])
    assert sorted([m1, m2]) == [(0, 1), (1, 0)]


# ----------------------------------------------------------------------------- the three stages
class _RaisingUI(UserInterface):
    def _record(self, name, *args, **kwargs):
        raise AssertionError(f"compute used mlr.ui.{name}")


class _Forbidden:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise AssertionError(f"compute used {self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"compute called {self._name}")


def test_make_flat_installs_the_flat_base(view, tmp_path, headless_ui):
    _need_import()
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    n_bases = int(view_get(view, "numBase"))
    out = MF.make_flat(view, 1, 1, 2, 2, 2, [], params={"radius": 12},
                       base_coords=_vertex_base_coords(base, 9))
    assert out is not None and int(view_get(view, "numBase")) == n_bases + 1
    assert int(view_get(view, "curBase")) == n_bases + 1 and int(view_get(view, "baseType")) == 1
    name = view_get(view, "baseName")
    assert out.name == name and name.startswith("s_left_WM_Flat_") and name.endswith("_Rad12")
    assert os.path.isfile(os.path.join(sr, name + ".off"))
    assert headless_ui.calls_to("refresh_display")
    assert f"(makeFlat) installing new flat base anatomy: {name}.off" in headless_ui.messages
    assert out.coordMap.flatFileName == name + ".off"
    # the distortion readout is off by default: no summary, nothing stored but the method
    assert out.coordMap.flattenMethod == "mrFlatMesh" and "distortion" not in out.coordMap
    assert not [m for m in headless_ui.messages if "|areal|" in m]
    assert MF.MakeFlatTask("makeFlat", view, None, None, None).done_text(out) == \
        f"Installed flat base {name}"


def test_compute_runs_without_mlr_and_matches_a_script_run(view, tmp_path, monkeypatch):
    _need_import()
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)
    job = MF.prepare_make_flat(view, {"radius": 12}, base_coords=click)
    saved = (mlr.home_dir, mlr.session, mlr.groups, mlr.views)
    box = {}
    with pytest.MonkeyPatch.context() as mp:
        for name in ("mlr", "view_get", "view_set_tf", "get_pref"):
            mp.setattr(MF, name, _Forbidden(f"makeflat.{name}"))
        previous = mlr.install_ui(_RaisingUI())
        mlr.home_dir = mlr.session = mlr.groups = None
        mlr.views = []
        try:
            def work():
                try:
                    box["out"] = MF.compute_make_flat(job, lambda f, t: None, never_cancelled)
                except BaseException as e:  # noqa: BLE001
                    box["error"] = e
            t = threading.Thread(target=work)
            t.start()
            t.join(120)
        finally:
            mlr.home_dir, mlr.session, mlr.groups, mlr.views = saved
            mlr.install_ui(previous)
    assert "error" not in box, box.get("error")
    result = box["out"]
    first = open(result.flat_file, "rb").read()
    job.messages.replay()
    installed = MF.install_make_flat(view, result)
    view_set(view, "deleteBase", view_get(view, "curBase"))
    again = MF.make_flat(view, params={"radius": 12}, base_coords=click)
    assert open(result.flat_file, "rb").read() == first
    for field in ("innerCoords", "outerCoords"):
        assert np.array_equal(np.asarray(installed.coordMap[field]),
                              np.asarray(again.coordMap[field]), equal_nan=True)


def test_cancel_writes_and_installs_nothing(view, tmp_path):
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    job = MF.prepare_make_flat(view, {"radius": 12}, base_coords=_vertex_base_coords(base, 9))
    names = view_get(view, "baseNames")
    with pytest.raises(Cancelled):
        MF.compute_make_flat(job, lambda f, t: None, lambda: True)
    assert not os.path.exists(os.path.join(sr, job.params.flatFileName))
    assert view_get(view, "baseNames") == names


def test_background_job_through_a_runner(view, tmp_path):
    """The interrogator with a job runner returns the started job; the runner installs."""
    _need_import()
    import queue
    from mrpytools.core.jobs import JobRunner, is_background_job
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    posted, states = queue.Queue(), []
    runner = JobRunner(posted.put, on_state=lambda task, state, msg: states.append((state, msg)))
    job = MF.make_flat(view, params={"radius": 12}, base_coords=_vertex_base_coords(base, 9),
                       runner=runner)
    assert is_background_job(job) and runner.busy
    while runner.busy:
        posted.get(timeout=120)()
    assert states[0][0] == "started" and states[-1][0] == "finished"
    assert states[-1][1].startswith("Installed flat base s_left_WM_Flat_")
    assert " -- " not in states[-1][1]                    # (no distortion summary by default)
    assert view_get(view, "baseType") == 1


# ----------------------------------------------------------------------------- flattening methods
def _header(path):
    """The text header of a patch file, up to 'OFF BINARY'."""
    data = open(path, "rb").read()
    return data[:data.index(b"OFF BINARY")].split(b"\n")


def test_dialog_offers_the_methods_and_base_images(view, tmp_path, headless_ui):
    from mrpytools.flatmesh import methods as ME
    info = {row[0]: row for row in MF.extra_params_info()}
    assert list(info) == ["flatRes", "threshold", "flattenMethod", "baseValues",
                          "measureDistortion"]
    assert info["flattenMethod"][1] == ["mrFlatMesh", "conformal", "distance-preserving"]
    assert "mris_flatten" in info["flattenMethod"][-1] and "_conformal" in info["flattenMethod"][-1]
    assert info["baseValues"][1] == ["curvature", "thickness", "areal distortion",
                                     "angular distortion"]
    # the distortion readout: a checkbox, off (the owner's choice, 2026-11-25)
    assert info["measureDistortion"][1:3] == [0, "type=checkbox"]
    assert "baseValues is a distortion map" in info["measureDistortion"][-1]
    try:                                 # a method registered later is offered too
        ME.register_flatten_method("later", lambda patch, **kw: None, suffix="_later")
        assert "later" in {row[0]: row for row in MF.extra_params_info()}["flattenMethod"][1]
        assert MF.method_file_name("a_Rad12.off", "later") == "a_Rad12_later.off"
    finally:
        ME.FLATTEN_METHODS.pop("later", None)
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    job = MF.prepare_make_flat(view, {"radius": 12}, base_coords=_vertex_base_coords(base, 9))
    seed = headless_ui.calls_to("ask_params")[1].args[1]
    assert seed["flattenMethod"] == "mrFlatMesh" and seed["baseValues"] == "curvature"
    assert seed["measureDistortion"] == 0.0 and job.params.measureDistortion == 0.0
    assert not MF.measures_distortion(job.params)
    assert not job.params.flatFileName.endswith(("_conformal.off", "_distance.off"))
    job = MF.prepare_make_flat(view, {"radius": 12, "flattenMethod": "distance-preserving",
                                      "measureDistortion": True},
                               base_coords=_vertex_base_coords(base, 9))
    assert job.params.flatFileName.endswith("_Rad12_distance.off")
    assert job.params.measureDistortion == 1.0 and MF.measures_distortion(job.params)
    for values, on in (("curvature", False), ("thickness", False), ("areal distortion", True),
                       ("angular distortion", True)):
        assert MF.measures_distortion({"baseValues": values, "measureDistortion": 0}) is on
    assert MF.make_flat(view, params={"baseValues": "sulcal depth"},
                        base_coords=_vertex_base_coords(base, 9)) is None
    assert any("baseValues sulcal depth is not available" in w for w in headless_ui.warnings)


def test_distortion_readout_is_off_by_default_and_costs_nothing(view, tmp_path, headless_ui,
                                                                monkeypatch):
    """With the measureDistortion box off nothing only the readout needs is computed: no
    geodesic neighbour pairs (unless the method needs them itself: distance-preserving), no
    distortion measure, for mrFlatMesh not even the Patch -- and the patch written is the same
    either way. A distortion map as baseValues measures it regardless."""
    _need_import()
    from mrpytools.flatmesh import distortion as D
    from mrpytools.flatmesh import geodesic as G
    calls = {"pairs": 0, "distortion": 0, "patch": 0}

    def counted(key, fn):
        def wrapper(*args, **kwargs):
            calls[key] += 1
            return fn(*args, **kwargs)
        return wrapper
    monkeypatch.setattr(G, "neighbour_pairs", counted("pairs", G.neighbour_pairs))
    monkeypatch.setattr(D, "compute_distortion", counted("distortion", D.compute_distortion))
    monkeypatch.setattr(MF, "patch_from_cut", counted("patch", MF.patch_from_cut))
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)

    def run(**params):
        for k in calls:
            calls[k] = 0
        out = MF.make_flat(view, params={"radius": 12, **params}, base_coords=click)
        view_set(view, "deleteBase", view_get(view, "curBase"))
        data = open(os.path.join(sr, out.coordMap.flatFileName), "rb").read()
        return out, dict(calls), data

    off, n, plain = run()
    assert n == {"pairs": 0, "distortion": 0, "patch": 0} and "distortion" not in off.coordMap
    on, n, measured = run(measureDistortion=1)
    assert n == {"pairs": 1, "distortion": 1, "patch": 1} and "distortion" in on.coordMap
    assert on.coordMap.distortion.summary.startswith("mrFlatMesh: |areal|")
    assert measured == plain                               # the readout leaves the flat alone
    off, n, plain = run(flattenMethod="conformal")
    assert n == {"pairs": 0, "distortion": 0, "patch": 1} and "distortion" not in off.coordMap
    on, n, measured = run(flattenMethod="conformal", measureDistortion=1)
    assert n == {"pairs": 1, "distortion": 1, "patch": 1} and measured == plain
    off, n, _ = run(flattenMethod="distance-preserving")  # the method's own pairs, no measure
    assert n["pairs"] == 1 and n["distortion"] == 0 and "distortion" not in off.coordMap
    # a distortion map as the background: measured although the box is off (the map itself is
    # importFlatOFF's -- a second compute_distortion, without pairs)
    mapped, n, _ = run(baseValues="areal distortion")
    assert n == {"pairs": 1, "distortion": 2, "patch": 1} and "distortion" in mapped.coordMap


@pytest.mark.parametrize("method,suffix", [("conformal", "_conformal"),
                                           ("distance-preserving", "_distance")])
def test_other_methods_write_beside_and_install(view, tmp_path, headless_ui, method, suffix):
    """A conformal / distance-preserving flat of the patch mrFlatMesh would cut: its own file,
    in writePatchOFF's format with mrFlatMesh's header (same vertices, same triangles), oriented
    as mrFlatMesh's flat, installed with coordMap.flattenMethod and -- the measureDistortion box
    ticked -- coordMap.distortion."""
    _need_import()
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    click = _vertex_base_coords(base, 9)
    n_bases = int(view_get(view, "numBase"))
    mfm = MF.make_flat(view, params={"radius": 12, "measureDistortion": 1}, base_coords=click)
    out = MF.make_flat(view, params={"radius": 12, "flattenMethod": method,
                                     "measureDistortion": 1}, base_coords=click)
    assert out is not None and out.name == mfm.name + suffix
    assert view_get(view, "baseName") == out.name
    assert int(view_get(view, "numBase")) == n_bases + 2
    mine = os.path.join(sr, out.name + ".off")
    theirs = os.path.join(sr, mfm.name + ".off")
    assert _header(mine) == _header(theirs)               # patch2parent, dimensions, parent
    a, b = load_surf_off(mine), load_surf_off(theirs)
    assert np.array_equal(a.tris, b.tris) and np.array_equal(a.patch2parent, b.patch2parent)
    assert np.all(a.vtcs[:, 2] == 0) and not np.array_equal(a.vtcs, b.vtcs)
    # mrFlatMesh's handedness (its winding check agrees) and rotation (layouts correlate)
    p2p = (a.patch2parent[:, 1] - 1).astype(int)
    inner = load_surf_off(os.path.join(sr, "s_left_WM.off")).vtcs[p2p]
    outer = load_surf_off(os.path.join(sr, "s_left_GM.off")).vtcs[p2p]
    match, mismatch = MF.winding_mismatch(inner, outer, a.vtcs[:, :2], a.tris - 1)
    match_m, mismatch_m = MF.winding_mismatch(inner, outer, b.vtcs[:, :2], b.tris - 1)
    assert (match > mismatch) == (match_m > mismatch_m)
    xa = a.vtcs[:, :2] - a.vtcs[:, :2].mean(0)
    xb = b.vtcs[:, :2] - b.vtcs[:, :2].mean(0)
    assert np.sum(xa * xb) > 0.9 * np.sqrt(np.sum(xa * xa) * np.sum(xb * xb))
    # the summary numbers in the base, the one-liner in the messages and the status bar
    cm = out.coordMap
    assert cm.flattenMethod == method and mfm.coordMap.flattenMethod == "mrFlatMesh"
    d = cm.distortion
    for field in ("arealMedian", "areal95", "angularMedian", "angular95", "metricMedian",
                  "metric95", "metricMean", "folds", "areaRatio", "seconds", "nPairs"):
        assert np.isfinite(float(d[field])), field
    assert d.method == method and d.folds == 0 and d.summary.startswith(method + ": |areal|")
    assert any(m == "(makeFlat) " + d.summary for m in headless_ui.messages)
    task = MF.MakeFlatTask("makeFlat", view, None, None, None)
    assert task.done_text(out) == f"Installed flat base {out.name} -- {d.summary}"
    # conformal keeps the angles better, distance-preserving the distances (a sphere's patch)
    m = mfm.coordMap.distortion
    if method == "conformal":
        assert d.angularMedian < 0.5 * m.angularMedian
    else:
        assert d.metricMedian < m.metricMedian


@pytest.mark.parametrize("which,clip", [("areal distortion", [-1.0, 1.0]),
                                        ("angular distortion", [0.0, 1.0])])
def test_distortion_maps_as_the_flat_background(view, tmp_path, which, clip):
    _need_import()
    from mrpytools.io.flat import import_flat_off
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    out = MF.make_flat(view, params={"radius": 12, "baseValues": which},
                       base_coords=_vertex_base_coords(base, 9))
    data = np.asarray(out.data, dtype=float)
    inside = np.isfinite(data)
    assert inside.mean() > 0.3 and np.asarray(out.clip).tolist() == [clip]
    # a distortion map as the background measures the readout too, the box being off
    assert "distortion" in out.coordMap and out.coordMap.distortion.method == "mrFlatMesh"
    rng = np.asarray(out.range, dtype=float).ravel()
    assert rng[0] <= min(clip[0], np.nanmin(data)) and rng[1] >= max(clip[1], np.nanmax(data))
    assert len(np.unique(data[inside])) > 50              # a map, not a two-tone image
    if which == "angular distortion":
        assert np.nanmin(data) >= 0
    # importFlatOFF offers the same maps for any flat patch (here, the one just made)
    p = MatStruct(path=sr, flatFileName=out.coordMap.flatFileName,
                  innerCoordsFileName="s_left_WM.off", outerCoordsFileName="s_left_GM.off",
                  curvFileName="s_left_Curv.vff", anatFileName="s_mprage_pp.nii",
                  baseValues=which, threshold=1, flatRes=2)
    again = import_flat_off(p)
    assert np.array_equal(np.asarray(again.data), data, equal_nan=True)


def test_cancel_during_the_distance_preserving_minimisation(view, tmp_path):
    sr = _subject(tmp_path)
    base = _surface_base(view, sr)
    job = MF.prepare_make_flat(view, {"radius": 25, "flattenMethod": "distance-preserving"},
                               base_coords=_vertex_base_coords(base, 9))
    texts = []
    polls = []

    def cancelled():                     # cancel once the minimisation has started
        polls.append(1)
        return any("Minimising" in t for t in texts) or len(polls) > 10_000

    with pytest.raises(Cancelled):
        MF.compute_make_flat(job, lambda f, t: texts.append(t or ""), cancelled)
    assert any("Minimising" in t for t in texts)
    assert not os.path.exists(os.path.join(sr, job.params.flatFileName))


# ----------------------------------------------------------------------------- real data
def _link_surfrelax(src, dst, names):
    """Symlinks to the real files, so that makeFlat writes its patch into ``dst``."""
    os.makedirs(dst, exist_ok=True)
    for n in names:
        os.symlink(os.path.join(src, n), os.path.join(dst, n))
    return dst


def _subject_prefix(surfrelax):
    """The subject's prefix in a surfRelax folder's file names: the name of its left white-matter
    surface (*_left_WM.off) without '_left_WM.off' (no subject ID in the repository)."""
    return _example_data.find_name(surfrelax, "*_left_WM.off")[:-len("_left_WM.off")]


def _freesurfer_subject():
    """The 7T subject's FreeSurfer folder (MRPY_TEST_FREESURFER: tests/_example_data.py) if it
    holds surf/ and surfRelax/, else None."""
    p = _example_data.data_path("MRPY_TEST_FREESURFER")
    ok = p is not None and all(os.path.isdir(os.path.join(p, d)) for d in ("surf", "surfRelax"))
    return p if ok else None


@pytest.mark.session
def test_a_click_on_the_example_flat_base_makes_matlabs_patch(session_dir, tmp_path):
    flat_io = _need_import()
    del flat_io
    surfrelax = _example_data.data_path("MRPY_TEST_SURFRELAX")
    if surfrelax is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    from mrpytools.io.anat import load_anat
    prefix = _subject_prefix(surfrelax)
    name = "x" + prefix + "_left_WM_Flat_77_44_114_Rad45"     # (MATLAB's fixBadChars: the x)
    work = _link_surfrelax(surfrelax, str(tmp_path / "surfRelax"), [prefix + s for s in (
        "_left_WM.off", "_left_GM.off", "_left_Inf.off", "_left_Curv.vff", "_mprage_pp.hdr",
        "_mprage_pp.img", "_mprage_pp.mat")])
    open_session(session_dir)
    try:
        v = new_view()
        load_anat(v, name + ".hdr", os.path.join(session_dir, "Anatomy"))
        stored = view_get(v, "base")
        view_set(v, "baseName", "stored")                  # (else newBase asks to rename)
        view_set(v, "baseCoordMapPath", work)
        # what MATLAB's user typed into the two dialogs
        mlr.ui.ask_params = lambda title, info, default=None: {
            **default, **({"radius": 45.0} if "flat patch" in title else {"flatRes": 4.0})}
        out = I.run_interrogator(v, "makeFlat", [10, 10, 10], [78.0, 45.0, 115.0])
        assert out is not None and out.name == name
        mine = open(os.path.join(work, name + ".off"), "rb").read().split(b"\n", 2)
        theirs = open(os.path.join(surfrelax, name + ".off"), "rb").read().split(b"\n", 2)
        assert mine[0] == theirs[0] and mine[2] == theirs[2]
        for field in ("innerCoords", "outerCoords"):
            a = np.asarray(out.coordMap[field], dtype=float)
            b = np.asarray(stored.coordMap[field], dtype=float)
            assert a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-9)
        # with matlabPyrTools' blur (the default, the owner's choice) the image is MATLAB's too
        mine_img = np.squeeze(np.asarray(out.data, dtype=np.float32))
        stored_img = np.squeeze(np.asarray(stored.data, dtype=np.float32))
        assert mine_img.shape == stored_img.shape
        np.testing.assert_array_equal(mine_img, stored_img)
        # MATLAB's own conversion: the same patch from a click at the name's coordinates
        os.remove(os.path.join(work, name + ".off"))
        view_set(v, "curBase", 1)
        job = MF.prepare_make_flat(v, base_coords=[77.0, 44.0, 114.0], fix_start_point=False)
        assert job.params.flatFileName == name + ".off"
    finally:
        mlr.reset()


def test_a_click_on_a_corrected_freesurfer_base_makes_matlabs_patch(view, tmp_path):
    subject = _freesurfer_subject()
    if subject is None:
        pytest.skip("the 7T subject's FreeSurfer folder not available (MRPY_TEST_FREESURFER: "
                    "tests/_example_data.py)")
    sr = os.path.join(subject, "surfRelax")
    prefix = _subject_prefix(sr)
    name = prefix + "_left_WM_Flat_106_27_84_Rad75.off"
    if not os.path.isfile(os.path.join(sr, name)):
        pytest.skip("no *_left_WM_Flat_106_27_84_Rad75.off in the 7T subject's surfRelax")
    work = _link_surfrelax(sr, str(tmp_path / "subj" / "surfRelax"), [prefix + s for s in (
        "_left_WM.off", "_left_GM.off", "_left_Curv.vff", "_mprage_pp.nii", "_mprage_pp.mat")])
    os.makedirs(str(tmp_path / "subj" / "surf"))          # a FreeSurfer subject: corrected
    p = surf_viewer_params(os.path.join(work, prefix + "_left_WM.off"))
    p.outerSurface, p.outerCoords = prefix + "_left_GM.off", "Same as surface"
    base = import_surface_off(os.path.join(work, prefix + "_left_WM.off"), params=p)
    offset = np.ravel(base.coordMap.offsetCorrection)
    assert np.allclose(offset, 1 / 0.7 - 1, atol=1e-6)
    view_set(view, "newBase", base)
    # the name's MATLAB array coordinates, in the corrected base's coordinates
    job = MF.prepare_make_flat(view, {"radius": 75}, base_coords=np.array([106.0, 27, 84])
                               - offset)
    assert job.params.flatFileName == name
    q = job.params.copy(deep=False)
    q.path = str(tmp_path)
    MF.run_mr_flat_mesh(q, job.surf)
    mine = open(os.path.join(str(tmp_path), name), "rb").read().split(b"\n", 2)
    theirs = open(os.path.join(sr, name), "rb").read().split(b"\n", 2)
    assert mine[0] == theirs[0]
    ours, ref = load_surf_off(os.path.join(str(tmp_path), name)), load_surf_off(
        os.path.join(sr, name))
    assert np.array_equal(ours.patch2parent, ref.patch2parent)
    assert np.array_equal(ours.tris, ref.tris)
    assert np.sum(ours.vtcs != ref.vtcs) <= 5            # measured: 0
