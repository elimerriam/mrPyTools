"""Tests for roi/fslabel.py: mrUtilities' mlrGetSurfaceNames, mlrImportFreesurferLabel and
mlrMakeROIFromSurfaceVertices, and File > ROI > Import Freesurfer Label (the mlrAnatomy plugin's
menu item). On the example subject's real surfRelax files (read-only; MRPY_TEST_SURFRELAX:
tests/_example_data.py) the ROIs are compared with a direct computation -- the surfaces read with
loadSurfOFF and taken into the anatomy's voxels with world2array, blended at MATLAB's 0:0.1:1
depths, rounded, and MATLAB's sub2ind / unique / ind2sub transcribed literally. The MATLAB
comparison is tests/test_anatomy_reference.py (validation/anatomy_check.m, section D)."""

import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _session_factory import make_session
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct
from mrpytools.io.mlrimage import read_nifti_header
from mrpytools.io.surface import load_surf_off, world2array
from mrpytools.mlab import hsv, mcolon, mround
from mrpytools.roi import fslabel as F


def _surfrelax():
    return _example_data.data_path("MRPY_TEST_SURFRELAX")


@pytest.fixture(scope="module")
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    return p


@pytest.fixture(scope="module")
def subject(surfrelax):
    """The prefix of the example subject's surfRelax files (<subject>_left_WM.off, ...): the name
    of its left white-matter surface without '_left_WM.off'."""
    return _example_data.find_name(surfrelax, "*_left_WM.off")[:-len("_left_WM.off")]


@pytest.fixture(scope="module")
def names(surfrelax, subject):
    return F.mlr_get_surface_names(surf_path=os.path.join(surfrelax, f"{subject}_left_GM.off"))


@pytest.fixture(scope="module")
def direct(surfrelax, subject):
    """The two hemispheres' WM and GM vertices in the anatomy's voxels, computed directly."""
    hdr = read_nifti_header(os.path.join(surfrelax, f"{subject}_mprage_pp.hdr"))
    xform = world2array(hdr)
    out = {"dims": [int(x) for x in np.ravel(hdr.dim)[1:4]], "hdr": hdr}
    for hemi in ("left", "right"):
        for kind in ("WM", "GM"):
            s = load_surf_off(os.path.join(surfrelax, f"{subject}_{hemi}_{kind}.off"))
            h = np.column_stack([s.vtcs, np.ones(len(s.vtcs))])
            out[hemi, kind] = (xform @ h.T)[:3].T
    return out


def matlab_roi_coords(inner, outer, dims, depths=None):
    """mlrMakeROIFromSurfaceVertices.m:56-71 literally: the rounded blends stacked depth by
    depth, sub2ind (which raises for a subscript out of range), unique, ind2sub. ``dims`` is
    coordMap.dims([2 1 3]): for importSurfaceOFF's dims = hdr.dim([3 2 4]), the anatomy's size."""
    depths = mcolon(0, 0.1, 1).ravel() if depths is None else depths
    coords = np.vstack([mround(d * inner + (1 - d) * outer) for d in depths])
    c = coords.astype(np.int64)
    for k in range(3):
        if np.any(c[:, k] < 1) or np.any(c[:, k] > dims[k]):
            raise MatlabError("Out of range subscript.")
    index = c[:, 0] + (c[:, 1] - 1) * dims[0] + (c[:, 2] - 1) * dims[0] * dims[1]   # 1-based
    u = np.unique(index)
    x, y, z = np.unravel_index(u - 1, dims, order="F")
    return np.column_stack([x + 1, y + 1, z + 1]).astype(float).T


def write_label(path, vno, xyz=None):
    """A FreeSurfer ASCII label (as validation/anatomy_check.m writes one; the header line names
    FreeSurfer's sample subject: the readers skip it)."""
    xyz = np.zeros((len(vno), 3)) if xyz is None else xyz
    with open(path, "w") as f:
        f.write("#!ascii label  , from subject bert vox2ras=TkReg\n")
        f.write(f"{len(vno)}\n")
        for n, p in zip(vno, xyz):
            f.write(f"{int(n)}  {p[0]:.3f}  {p[1]:.3f}  {p[2]:.3f} {0:.10f}\n")
    return path


def region(direct, hemi, centre, radius=10.0):
    """0-based numbers of the GM vertices within ``radius`` mm of vertex ``centre`` (the .off
    coordinates are in mm)."""
    gm = direct[hemi, "GM"]
    d = np.sqrt(((gm - gm[centre]) ** 2).sum(axis=1))
    return np.flatnonzero(d <= radius)


# ----------------------------------------------------------------------------------------------
# mlrGetSurfaceNames
# ----------------------------------------------------------------------------------------------
def test_surface_names(surfrelax, subject, names):
    left, right = names
    s = subject
    assert dict(left) == {"outerSurface": f"{s}_left_Inf.off", "outerCoords": f"{s}_left_GM.off",
                          "innerSurface": f"{s}_left_WM.off", "innerCoords": f"{s}_left_WM.off",
                          "curv": f"{s}_left_Curv.vff", "path": surfrelax,
                          "anatomy": f"{s}_mprage_pp.hdr"}
    assert dict(right) == dict(left, outerSurface=f"{s}_right_Inf.off",
                               outerCoords=f"{s}_right_GM.off",
                               innerSurface=f"{s}_right_WM.off",
                               innerCoords=f"{s}_right_WM.off", curv=f"{s}_right_Curv.vff")
    # any surface of the subject gives the same names (WM / Inf made GM; left / right swapped)
    for f in (f"{s}_left_WM.off", f"{s}_right_Inf.off", f"{s}_right_GM.off"):
        l2, r2 = F.mlr_get_surface_names(surf_path=os.path.join(surfrelax, f))
        assert dict(l2) == dict(left) and dict(r2) == dict(right), f


def test_surface_names_dialogs(surfrelax, subject, tmp_path, headless_ui, monkeypatch):
    from mrpytools.core import prefs
    prefs.set_pref("volumeDirectory", str(tmp_path))
    assert F.mlr_get_surface_names() == (None, None)               # headless: cancelled
    call = headless_ui.calls_to("get_file")[-1]
    assert call.args[0] == F.SURFACE_DIALOG_TITLE == "Choose left gray matter (outer) surface " \
        "for this subject"
    assert call.kwargs["start_path"] == str(tmp_path) and call.kwargs["filterspec"] == "*.off"
    assert "(mlrImportFreesurferLAbel) Choose left gray matter" in headless_ui.messages[-1]
    # several anatomies: chosen in a dialog (a folder of links to the real files plus another)
    d = tmp_path / "sr"
    d.mkdir()
    for f in os.listdir(surfrelax):
        os.symlink(os.path.join(surfrelax, f), d / f)
    (d / "another.nii").write_bytes(b"")
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: str(d / f"{subject}_left_GM.off"))
    left, right = F.mlr_get_surface_names()
    call = headless_ui.calls_to("params_dialog")[-1]
    assert call.args[0] == "Choose anatomy file"
    # headless: the first (sorted)
    assert left.anatomy == f"{subject}_mprage_pp.hdr" == right.anatomy
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: {"anatomyName": "another.nii"})
    assert F.mlr_get_surface_names()[0].anatomy == "another.nii"
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert F.mlr_get_surface_names() == (None, None)
    # no anatomy: MATLAB's message
    e = tmp_path / "empty"
    e.mkdir()
    assert F.mlr_get_surface_names(surf_path=str(e / "x_left_GM.off")) == (None, None)
    assert headless_ui.messages[-1] == f"(mlrGetSurfaceNames) Could not find 3D anatomy in " \
        f"folder: {e}"


# ----------------------------------------------------------------------------------------------
# unique_coords and read_label
# ----------------------------------------------------------------------------------------------
def test_unique_coords_is_matlabs_where_matlab_succeeds():
    rng = np.random.default_rng(0)
    dims = (7, 9, 5)
    inner = rng.uniform(1, [7, 9, 5], size=(40, 3))
    outer = np.clip(inner + rng.normal(0, 1, size=(40, 3)), 1, [7, 9, 5])
    expect = matlab_roi_coords(inner, outer, dims)
    coords = np.vstack([mround(d * inner + (1 - d) * outer) for d in F.CORTICAL_DEPTHS])
    got = F.unique_coords(coords, dims)
    np.testing.assert_array_equal(got.T, expect)                   # the order too
    assert len({tuple(r) for r in got}) == len(got) == len({tuple(r) for r in coords})
    # outside the array: MATLAB raises; the fix keeps the distinct voxels in MATLAB's order
    coords = np.array([[2, 3, 1], [8, 1, 1], [2, 3, 1], [0, 4, 2], [1, 1, 6], [3, 1, 1],
                       [np.nan, 1, 1]], dtype=float)
    with pytest.raises(MatlabError, match="Out of range subscript"):
        F.unique_coords(coords, dims, fix_out_of_range=False)
    got = F.unique_coords(coords, dims)
    assert got.tolist() == [[3, 1, 1], [8, 1, 1], [2, 3, 1], [0, 4, 2], [1, 1, 6]]
    # MATLAB's colon: 0:0.1:1, bit for bit
    np.testing.assert_array_equal(F.CORTICAL_DEPTHS, mcolon(0, 0.1, 1).ravel())
    assert F.CORTICAL_DEPTHS[3] == 0.30000000000000004 and len(F.CORTICAL_DEPTHS) == 11


def test_read_label(tmp_path):
    p = write_label(tmp_path / "lh.x.label", [5, 0, 12], np.array([[1, 2, 3], [4, 5, 6],
                                                                      [-7, 8.5, 9]]))
    rows = F.read_label(p)
    assert rows.shape == (3, 5) and rows[:, 0].tolist() == [5, 0, 12]
    np.testing.assert_array_equal(rows[2, 1:4], [-7, 8.5, 9])
    assert F.read_label(write_label(tmp_path / "e.label", [])).shape == (0, 5)
    (tmp_path / "bad.label").write_text("#!ascii\n3\n1 2 3 4 5\n")
    with pytest.raises(ValueError, match="3 vertices announced, 1 found"):
        F.read_label(tmp_path / "bad.label")


# ----------------------------------------------------------------------------------------------
# mlrMakeROIFromSurfaceVertices / mlrImportFreesurferLabel on the real surfaces
# ----------------------------------------------------------------------------------------------
def _check_roi(roi, direct, hemi, vno, name):
    inner, outer = direct[hemi, "WM"][vno], direct[hemi, "GM"][vno]
    np.testing.assert_array_equal(roi.coords, matlab_roi_coords(inner, outer, direct["dims"]))
    assert roi.name == name and roi.createdBy == "mlrMakeROIFromSurfaceVertices"
    assert "surface" not in roi                      # isroi removes it, in MATLAB too
    assert list(roi.keys()) == ["branchNum", "color", "coords", "createdBy",
                                "createdFromSession", "createdOnBase", "date", "displayOnBase",
                                "name", "notes", "sformCode", "subjectID", "viewType", "vol2mag",
                                "vol2tal", "voxelSize", "xform"]
    np.testing.assert_array_equal(roi.voxelSize, [[1.0, 1.0, 1.0]])
    np.testing.assert_array_equal(roi.xform, direct["hdr"].sform44)
    assert roi.coords.shape[0] == 3


def test_label_import_matches_the_direct_computation(surfrelax, names, direct, tmp_path):
    """Regions as validation/anatomy_check.m picks them: around the vertex whose second
    coordinate is nearest 100 (A) and around the one where it is largest (B, ~208: within the
    anatomy's 256, so MATLAB's sub2ind -- on coordMap.dims([2 1 3]) = [176 256 256] -- does not
    fail), and the whole of FreeSurfer's lh.V1_exvivo label."""
    left, right = names
    c2 = np.maximum(direct["left", "WM"][:, 1], direct["left", "GM"][:, 1])
    centres = [int(np.argmin(np.abs(c2 - 100))), int(np.argmax(c2))]
    assert c2[centres[1]] < 256
    for k, centre in zip("AB", centres):
        vno = region(direct, "left", centre)
        p = write_label(tmp_path / f"lh.anatomyCheck{k}.label", vno, direct["left", "GM"][vno])
        roi = F.mlr_import_freesurfer_label(str(p), left_surface_names=left,
                                            right_surface_names=right)
        _check_roi(roi, direct, "left", vno, f"lh.anatomyCheck{k}.label")
        assert roi.color == "blue"
    v1 = os.path.join(os.path.dirname(surfrelax), "label", "lh.V1_exvivo.label")
    if os.path.isfile(v1):
        roi = F.mlr_import_freesurfer_label(v1, left_surface_names=left, right_surface_names=right)
        vno = F.read_label(v1)[:, 0].astype(int)
        _check_roi(roi, direct, "left", vno, "lh.V1_exvivo.label")
        assert roi.coords.shape[1] > 5000


def test_region_b_needs_no_fix(surfrelax, names, direct, tmp_path):
    """Region B reaches 208 along the second dimension, beyond coordMap.dims(2) = 176 but within
    the anatomy's 256: with the swapped dims (coordMap.dims([2 1 3]), MATLAB's) sub2ind succeeds,
    so fix_out_of_range=False does not raise and gives the default result -- with the unswapped
    dims it would raise here (the fallback of the default would hide that)."""
    left, right = names
    base = F.import_surface_off(None, params=left)
    np.testing.assert_array_equal(np.ravel(base.coordMap.dims), [256, 176, 256])
    c2 = np.maximum(direct["left", "WM"][:, 1], direct["left", "GM"][:, 1])
    vno = region(direct, "left", int(np.argmax(c2)))
    assert c2[vno].max() > 200
    p = write_label(tmp_path / "lh.anatomyCheckB.label", vno, direct["left", "GM"][vno])
    default = F.mlr_import_freesurfer_label(str(p), left_surface_names=left,
                                            right_surface_names=right)
    strict = F.mlr_import_freesurfer_label(str(p), left_surface_names=left,
                                           right_surface_names=right, fix_out_of_range=False)
    np.testing.assert_array_equal(strict.coords, default.coords)
    assert default.coords[1].max() > 176
    with pytest.raises(MatlabError, match="Out of range subscript"):
        F.unique_coords(default.coords.T, [256, 176, 256], fix_out_of_range=False)


def _synthetic_base(inner, outer, anatomy_dims):
    """A surface base as importSurfaceOFF makes one, for an anatomy of ``anatomy_dims``:
    coordMap.dims = hdr.dim([3 2 4]) (the first two swapped), the vertices' coordinates in the
    anatomy's voxels (1 x n x 1 x 3)."""
    d = [float(x) for x in anatomy_dims]
    n = len(inner)
    cm = MatStruct(dims=np.array([[d[1], d[0], d[2]]]), path="/nowhere",
                   innerCoordsFileName="x_left_WM.off",
                   innerVtcs=np.asarray(inner, float), outerVtcs=np.asarray(outer, float),
                   innerCoords=np.asarray(inner, float).reshape(1, n, 1, 3),
                   outerCoords=np.asarray(outer, float).reshape(1, n, 1, 3))
    hdr = MatStruct(pixdim=np.array([[1.0, 2.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]]),
                    sform44=np.diag([2.0, 2.0, 3.0, 1.0]), sform_code=1.0, qform44=np.eye(4))
    return MatStruct(coordMap=cm, hdr=hdr, name="x_left_WM")


def test_roi_voxels_index_the_anatomy_not_coordmap_dims(monkeypatch):
    """mlrMakeROIFromSurfaceVertices indexes with coordMap.dims([2 1 3]) -- the anatomy's size,
    since importSurfaceOFF stores dims as hdr.dim([3 2 4]). For a 5 x 9 x 4 anatomy (coordMap.dims
    [9 5 4]) vertices whose second coordinate is 6..9 lie inside the anatomy but beyond
    coordMap.dims(2): with fix_out_of_range=False the import succeeds and gives the voxels in the
    order of their linear index in the 5 x 9 x 4 array (third coordinate, then second, then
    first) -- MATLAB's sub2ind/unique/ind2sub, transcribed. The unswapped dims raise."""
    inner = np.array([[1.2, 8.6, 1.0], [4.6, 6.2, 3.8], [2.0, 9.0, 2.2], [5.0, 1.0, 4.0],
                      [3.4, 7.7, 1.4]])
    outer = np.array([[1.9, 8.9, 1.6], [4.9, 5.6, 3.1], [2.6, 8.2, 2.9], [4.2, 1.6, 3.4],
                      [3.1, 6.4, 2.2]])
    monkeypatch.setattr(F, "import_surface_off",
                        lambda *a, **k: _synthetic_base(inner, outer, (5, 9, 4)))
    vertex_nums = np.array([1, 1, 0, 1, 1])
    roi = F.mlr_make_roi_from_surface_vertices(vertex_nums, MatStruct(path="/nowhere"),
                                               fix_out_of_range=False)
    sel = np.flatnonzero(vertex_nums)
    expect = matlab_roi_coords(inner[sel], outer[sel], (5, 9, 4))
    np.testing.assert_array_equal(roi.coords, expect)                    # the order too
    assert expect[1].max() > 5                                           # beyond coordMap.dims(2)
    coords = np.vstack([mround(d * inner[sel] + (1 - d) * outer[sel]) for d in F.CORTICAL_DEPTHS])
    with pytest.raises(MatlabError, match="Out of range subscript"):
        matlab_roi_coords(inner[sel], outer[sel], (9, 5, 4))             # the unswapped dims
    with pytest.raises(MatlabError, match="Out of range subscript"):
        F.unique_coords(coords, (9, 5, 4), fix_out_of_range=False)
    # voxelSize and xform the anatomy's (sform: its code is not 0)
    np.testing.assert_array_equal(roi.voxelSize, [[2.0, 2.0, 3.0]])
    np.testing.assert_array_equal(roi.xform, np.diag([2.0, 2.0, 3.0, 1.0]))


def test_label_import_crashes_fixed(surfrelax, subject, names, direct, tmp_path, headless_ui):
    left, right = names
    # one vertex (MATLAB's squeeze makes its coordinates a column and fails)
    p = write_label(tmp_path / "rh.one.label", [1234])
    roi = F.mlr_import_freesurfer_label(str(p), left_surface_names=left, right_surface_names=right)
    _check_roi(roi, direct, "right", [1234], "rh.one.label")
    # no vertex: an ROI without coordinates (MATLAB fails on the unassigned vertex list)
    roi = F.mlr_import_freesurfer_label(str(write_label(tmp_path / "lh.none.label", [])),
                                        left_surface_names=left)
    assert roi.coords.shape == (3, 0)
    assert any("lh.none.label has no vertices" in m for m in headless_ui.messages)
    # a vertex number beyond the surface: MATLAB's message, nothing
    n = int(load_surf_off(os.path.join(surfrelax, f"{subject}_left_GM.off"), True).Nvtcs)
    p = write_label(tmp_path / "lh.far.label", [3, n + 4])
    assert F.mlr_import_freesurfer_label(str(p), left_surface_names=left) is None
    assert headless_ui.messages[-1].startswith(
        f"(mlrMakeROIFromSurfaceVertices) Number of vertices {n + 5} does not match the number "
        "in base")
    assert headless_ui.messages[-1].endswith(f"{subject}_left_WM.off ({n})")
    assert F.mlr_import_freesurfer_label(str(tmp_path / "missing.label")) is None
    assert headless_ui.messages[-1].startswith("(mlrImportFreesurferLabel) Could not find file")


def test_hemisphere_and_surface_dialogs(surfrelax, subject, names, direct, tmp_path, headless_ui,
                                        monkeypatch):
    left, right = names
    vno = [10, 11, 12, 500]
    p = write_label(tmp_path / "V1.label", vno)
    # not lh./rh.: MATLAB asks, 'right' first (headless: right)
    roi = F.mlr_import_freesurfer_label(str(p), left_surface_names=left, right_surface_names=right)
    call = headless_ui.calls_to("params_dialog")[-1]
    assert call.args[0] == f"Which hemisphere is roi {p} for?"
    _check_roi(roi, direct, "right", vno, "V1.label")
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: {"hemisphere": "left"})
    _check_roi(F.mlr_import_freesurfer_label(str(p), left_surface_names=left), direct, "left",
               vno, "V1.label")
    assert F.mlr_import_freesurfer_label(str(p), hemi="rh", right_surface_names=right).coords \
        .shape[1] > 0
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert F.mlr_import_freesurfer_label(str(p), left_surface_names=left) is None
    # no surface names given: mlrGetSurfaceNames' dialog (the right names from the left GM)
    monkeypatch.setattr(mlr.ui, "get_file",
                        lambda *a, **k: os.path.join(surfrelax, f"{subject}_left_GM.off"))
    p = write_label(tmp_path / "rh.x.label", vno)
    _check_roi(F.mlr_import_freesurfer_label(str(p)), direct, "right", vno, "rh.x.label")
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: None)
    assert F.mlr_import_freesurfer_label(str(p)) is None


def test_directory_form_and_save(surfrelax, subject, names, direct, tmp_path, headless_ui,
                                 monkeypatch):
    left, right = names
    d = tmp_path / "labels"
    d.mkdir()
    write_label(d / "rh.b.label", [7, 8])
    write_label(d / "lh.a.label", [100, 101, 102])
    (d / "notes.txt").write_text("x")
    # surface names given (MATLAB's typo, rightSurfaceNAmes, fails here)
    rois = F.mlr_import_freesurfer_label(str(d), left_surface_names=left,
                                         right_surface_names=right, save_dir=str(tmp_path / "out"))
    assert [r.name for r in rois] == ["lh.a.label", "rh.b.label"]
    np.testing.assert_array_equal(rois[0].color, hsv(2)[0:1])
    np.testing.assert_array_equal(rois[1].color, hsv(2)[1:2])
    _check_roi(rois[1], direct, "right", [7, 8], "rh.b.label")
    assert "(mlrImportFreesurferLabel) Importing lh.a.label" in headless_ui.messages
    saved = matfile.loadmat(str(tmp_path / "out" / "lh_a_label.mat"))
    assert list(saved) == ["lh_a_label"] and saved["lh_a_label"].name == "lh.a.label"
    # not given: asked once
    monkeypatch.setattr(mlr.ui, "get_file",
                        lambda *a, **k: os.path.join(surfrelax, f"{subject}_right_WM.off"))
    assert len(F.mlr_import_freesurfer_label(str(d))) == 2
    assert F.mlr_import_freesurfer_label(str(tmp_path / "out")) is None   # no labels there
    assert "Could not find any .label files" in headless_ui.messages[-1]


# ----------------------------------------------------------------------------------------------
# File > ROI > Import Freesurfer Label
# ----------------------------------------------------------------------------------------------
def test_import_command_installs_the_rois(surfrelax, subject, direct, tmp_path, headless_ui,
                                         monkeypatch):
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    try:
        from mrpytools.core import prefs
        prefs.set_pref("volumeDirectory", str(tmp_path))
        assert F.import_freesurfer_label_command(v) is None                # cancelled
        call = headless_ui.calls_to("get_file")[-1]
        assert call.kwargs["multi_select"] and call.kwargs["filterspec"] == "*.label"
        assert call.kwargs["start_path"] == str(tmp_path)
        a = write_label(tmp_path / "lh.a.label", [100, 101, 102])
        b = write_label(tmp_path / "rh.b.label", [7, 8])
        answers = iter([[str(a)], os.path.join(surfrelax, f"{subject}_left_GM.off"),
                        [str(a), str(b)], os.path.join(surfrelax, f"{subject}_left_GM.off")])
        monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: next(answers))
        n = len(headless_ui.calls_to("refresh_display"))
        assert F.import_freesurfer_label_command(v) == ["lh.a.label"]
        assert view_get(v, "roiNames") == ["lh.a.label"] and view_get(v, "currentROI") == 1
        roi = view_get(v, "roi", 1)
        assert "surface" not in roi and roi.coords.shape[0] == 4          # newROI's 4th row
        np.testing.assert_array_equal(roi.coords[:3], matlab_roi_coords(
            direct["left", "WM"][[100, 101, 102]], direct["left", "GM"][[100, 101, 102]],
            direct["dims"]))
        assert len(headless_ui.calls_to("refresh_display")) == n + 1
        # two files: the surfaces asked once, hsv colours; the same name again is refused by
        # newROI's question (headless), the other installed and selected
        with pytest.warns(UserWarning, match="ROI name lh.a.label is not unique"):
            assert F.import_freesurfer_label_command(v) == ["rh.b.label"]
        assert view_get(v, "roiNames") == ["lh.a.label", "rh.b.label"]
        assert view_get(v, "currentROI") == 2
        np.testing.assert_array_equal(view_get(v, "roiColor", 2), hsv(2)[1:2])
    finally:
        close_session()


def test_import_command_selects_as_loadroi_and_names_the_installed_roi(tmp_path, headless_ui,
                                                                      monkeypatch):
    """loadROI's rule (loadROI.m:89-96): after each successful viewSet newROI the last ROI is
    selected -- also after a 'replace' answer in newROI's name dialog, which puts the new ROI in
    the replaced one's place (MATLAB quirk, kept). The names returned (the status bar's) are
    those of the ROIs actually installed: renamed, or the one replaced."""
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    try:
        made = {}
        monkeypatch.setattr(F, "mlr_import_freesurfer_label",
                            lambda f, **k: made[os.path.basename(f)])

        def label(name, voxel):
            made[name] = MatStruct(name=name, voxelSize=np.array([[1.0, 1.0, 1.0]]),
                                   xform=np.eye(4), coords=np.array([voxel], dtype=float).T,
                                   createdBy="mlrMakeROIFromSurfaceVertices")
            return [str(tmp_path / name)]

        def answer(**changes):
            def ask_params(title, info, default):
                asked.append(title)
                return None if changes.get("cancel") else dict(default, **changes)
            monkeypatch.setattr(mlr.ui, "ask_params", ask_params)

        asked = []
        assert F.import_freesurfer_label_command(v, label("lh.a.label", [1, 1, 1])) == \
            ["lh.a.label"]
        assert F.import_freesurfer_label_command(v, label("rh.b.label", [2, 2, 2])) == \
            ["rh.b.label"]
        assert view_get(v, "roiNames") == ["lh.a.label", "rh.b.label"]
        assert view_get(v, "currentROI") == 2
        # the same name again, 'replace' ticked: ROI 1 is replaced in its place, and the last ROI
        # is selected all the same
        view_set(v, "currentROI", 1)
        answer(replace=1)
        assert F.import_freesurfer_label_command(v, label("lh.a.label", [3, 3, 3])) == \
            ["lh.a.label"]
        assert view_get(v, "roiNames") == ["lh.a.label", "rh.b.label"]
        np.testing.assert_array_equal(view_get(v, "roiCoords", 1)[:3, 0], [3, 3, 3])
        assert view_get(v, "currentROI") == 2
        assert asked == ["Non unique ROI name, please change"]
        # renamed in the dialog: added under the new name
        answer(roiName="lh.a2.label")
        assert F.import_freesurfer_label_command(v, label("lh.a.label", [4, 4, 4])) == \
            ["lh.a2.label"]
        assert view_get(v, "roiNames") == ["lh.a.label", "rh.b.label", "lh.a2.label"]
        assert view_get(v, "currentROI") == 3
        # renamed to another ROI's name, 'replace' ticked: that ROI is replaced
        answer(roiName="rh.b.label", replace=1)
        assert F.import_freesurfer_label_command(v, label("lh.a.label", [1, 2, 3])) == \
            ["rh.b.label"]
        assert view_get(v, "roiNames") == ["lh.a.label", "rh.b.label", "lh.a2.label"]
        np.testing.assert_array_equal(view_get(v, "roiCoords", 2)[:3, 0], [1, 2, 3])
        np.testing.assert_array_equal(view_get(v, "roiCoords", 1)[:3, 0], [3, 3, 3])
        assert view_get(v, "currentROI") == 3
        # cancelled: nothing installed, no name
        answer(cancel=True)
        assert F.import_freesurfer_label_command(v, label("lh.a.label", [2, 2, 2])) == []
        assert view_get(v, "roiNames") == ["lh.a.label", "rh.b.label", "lh.a2.label"]
    finally:
        close_session()
