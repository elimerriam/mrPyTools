"""File > Base anatomy > Use current scan and Export surface (edit/baseanatomy.py, io/surfexport.py),
File > ROI > Load from volume directory (roi/ops.py load_roi) and Import (roi/importold.py), and
GLM_v2's Edit > Base Anatomy > Transforms > Copy / Paste sform (edit/objects.py) with viewSet
baseSform's voxel sizes (core/viewset_session.py). The comparison with MATLAB is
tests/test_filemenu_reference.py."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core import prefs, viewset_session
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isbase, isroi
from mrpytools.core.view import view_get, view_set
from mrpytools.edit import baseanatomy as BA
from mrpytools.edit import objects as EO
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct
from mrpytools.io.session import save_roi_file
from mrpytools.io.surfexport import mlr_export_off, obj_text, stl_text
from mrpytools.roi import importold as IO
from mrpytools.roi import ops as ROPS

DIMS = (4, 5, 3)
FRAMES = 6


@pytest.fixture
def sess(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    datas = [rng.normal(100, 5, DIMS + (FRAMES,)).astype(np.float32) for _ in range(2)]
    v = make_session(str(tmp_path / "s"), datas, monkeypatch=monkeypatch)
    yield v, tmp_path / "s", datas
    mlr.reset()


def _hdr(sform, qform=None, code=1.0, vox=(1.0, 1.0, 1.0)):
    pd = np.ones((8, 1))
    pd[1:4, 0] = vox
    s = np.asarray(sform, dtype=float)
    q = s.copy() if qform is None else np.asarray(qform, dtype=float)
    return MatStruct(sform44=s, qform44=q, sform_code=code, qform_code=1.0, pixdim=pd,
                     srow_x=s[0:1].copy(), srow_y=s[1:2].copy(), srow_z=s[2:3].copy())


def _volume_base(name="vol", dims=(10, 12, 8), sform=None, code=1.0, vox=(1.0, 1.0, 1.0)):
    data = np.arange(float(np.prod(dims))).reshape(dims)
    sform = np.diag([*vox, 1.0]) if sform is None else sform
    return isbase(MatStruct(data=data, hdr=_hdr(sform, code=code, vox=vox), name=name,
                            permutationMatrix=np.eye(3), type=0.0))[1]


# ------------------------------------------------------------------------- Use current scan
def test_use_current_scan_loads_the_time_series_as_a_base(sess, headless_ui, monkeypatch):
    v, root, datas = sess
    asked = []
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None:
                        asked.append((q, choices)) or default)
    assert BA.use_current_scan(v) == "run01"
    assert asked[0][0] == "Choose which frame of 4D file. 0 for mean"
    assert asked[0][1][0][3] == f"minmax=[0 {FRAMES}]"
    assert view_get(v, "baseNames") == ["run01"] and view_get(v, "currentBase") == 1
    data = view_get(v, "baseData")
    assert data.shape == DIMS                             # (positive qform: already LPI)
    np.testing.assert_allclose(np.sort(data, axis=None),
                               np.sort(np.mean(datas[0], axis=3, dtype=float), axis=None),
                               rtol=1e-6)
    assert ("refresh_display", (1,), {}) in [tuple(c) for c in headless_ui.calls]
    # a frame chosen: that frame (scan 2 this time)
    view_set(v, "curScan", 2)
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None: {"frameNum": 3})
    assert BA.use_current_scan(v) == "run02"
    np.testing.assert_allclose(np.sort(view_get(v, "baseData"), axis=None),
                               np.sort(datas[1][..., 2], axis=None))
    # cancelled: nothing
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None: None)
    assert BA.use_current_scan(v) is None and view_get(v, "numBase") == 2
    # the file gone (a session read elsewhere): MATLAB's warning
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    os.rename(root / "Raw" / "TSeries" / "run01.nii", root / "Raw" / "TSeries" / "x.nii")
    view_set(v, "curScan", 1)
    assert BA.use_current_scan(v) is None
    assert warned == ["(mrLoadRetGUI) Could not find tSeries "
                      + str(root / "Raw" / "TSeries" / "run01.nii")]


# ------------------------------------------------------------------------- mlrExportOFF
VTCS = np.array([[1.0, 2.0, 3.0], [256.0, 0.5, -1.0], [10.25, 20.0, 30.0], [1.0, 2.0, 3.0]])
TRIS = np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 4.0]])


def test_obj_and_stl_text():
    off = MatStruct(vtcs=VTCS, tris=TRIS)
    assert obj_text(off.vtcs, off.tris) == (
        "v 255.000000 2.000000 3.000000\n"
        "v 0.000000 0.500000 -1.000000\n"
        "v 245.750000 20.000000 30.000000\n"
        "v 255.000000 2.000000 3.000000\n"
        "f 1 2 3\nf 1 3 4\n")
    grey = np.array([[0.0], [0.5], [1.0], [0.25]])
    assert obj_text(VTCS, TRIS, grey).splitlines()[1] == "v 0.000000 0.500000 -1.000000 0.500000"
    rgb = np.array([[0, 0.5, 1], [1, 0, 0], [0.1, 0.2, 0.3], [1 / 3, 2 / 3, 1]])
    assert obj_text(VTCS, TRIS, rgb).splitlines()[3] == \
        "v 255.000000 2.000000 3.000000 0.333333 0.666667 1.000000"
    # an n x 1 x 3 colour image: its dimension 2 is 1, so MATLAB writes the first channel as grey
    assert obj_text(VTCS, TRIS, rgb.reshape(4, 1, 3)).splitlines()[3] == \
        "v 255.000000 2.000000 3.000000 0.333333"
    stl = stl_text(VTCS, TRIS, "surf").splitlines()
    # triangle 1: cross(v2-v1, v3-v2) normalised; triangle 2 is degenerate (v4 = v1): NaN
    v1, v2, v3 = VTCS[0], VTCS[1], VTCS[2]
    n = np.cross(v2 - v1, v3 - v2)
    n = n / np.linalg.norm(n)
    assert stl[0] == "solid surf" and stl[-1] == "endsolid surf"
    assert stl[1] == "facet normal %f %f %f" % tuple(n)
    assert stl[2:7] == ["    outer loop", "        vertex 1.000000 2.000000 3.000000",
                        "        vertex 256.000000 0.500000 -1.000000",
                        "        vertex 10.250000 20.000000 30.000000", "    endloop"]
    assert stl[7] == "endfacet" and stl[8] == "facet normal NaN NaN NaN"
    assert len(stl) == 2 + 7 * 2


def test_mlr_export_off_files_and_refusals(tmp_path, headless_ui):
    off = MatStruct(vtcs=VTCS, tris=TRIS)
    rgb = np.tile([[0.2, 0.4, 0.6]], (4, 1))
    out = mlr_export_off(tmp_path / "a.obj", off, rgb)
    assert out == str(tmp_path / "a.obj")
    assert open(out).read() == obj_text(VTCS, TRIS, rgb)
    # no extension: .obj; an unknown one: refused, no file
    assert mlr_export_off(str(tmp_path / "b"), off) == str(tmp_path / "b.obj")
    assert mlr_export_off(tmp_path / "c.ply", off) is None and not (tmp_path / "c.ply").exists()
    assert headless_ui.messages[-1] == ("(mlrExportOFF) Unrecognized file format ply. Should be "
                                        "stl or obj")
    # STL: the colours ignored with MATLAB's two messages (the second as MATLAB's: size([],1))
    n0 = len(headless_ui.messages)
    out = mlr_export_off(tmp_path / "d.STL", off, rgb)
    assert open(out).read() == stl_text(VTCS, TRIS, "d")
    assert headless_ui.messages[n0:] == [
        "(mlrExportOFF) STL format cannot handle vertex colors. Ignoring",
        "(mlrExportOFF) Vertex colors must have one entry for every vertex. Ignoring"]
    # colours of the wrong size, or of two columns (MATLAB fails writing them): ignored
    for bad in (np.ones((3, 3)), np.ones((4, 2)), np.ones((4, 3, 2))):
        out = mlr_export_off(tmp_path / "e.obj", off, bad)
        assert open(out).read() == obj_text(VTCS, TRIS), bad.shape
    # not a surface / no such file
    assert mlr_export_off(tmp_path / "f.obj", MatStruct(vtcs=VTCS)) is None
    assert mlr_export_off(tmp_path / "f.obj", str(tmp_path / "none.off")) is None
    assert not (tmp_path / "f.obj").exists()
    # a .vff of grey values; a missing .vff writes nothing (MATLAB leaves an empty file)
    from mrpytools.io.freesurfer import save_vff
    save_vff(str(tmp_path / "curv.vff"), np.array([0.5, -0.5, 0.25, 1.0]))
    out = mlr_export_off(tmp_path / "g.obj", off, str(tmp_path / "curv.vff"))
    assert len(open(out).read().splitlines()[0].split()) == 5
    assert mlr_export_off(tmp_path / "h.obj", off, str(tmp_path / "x.vff")) is None
    assert not (tmp_path / "h.obj").exists()


def test_mlr_export_off_reads_an_off_file(tmp_path):
    from mrpytools.io.freesurfer import write_off
    write_off(MatStruct(vtcs=VTCS, tris=TRIS, Nvtcs=4.0, Ntris=2.0, Nedges=0.0),
              str(tmp_path / "s.off"))
    out = mlr_export_off(tmp_path / "s.obj", str(tmp_path / "s.off"))
    assert open(out).read() == obj_text(VTCS, TRIS)


# ------------------------------------------------------------------------- Export surface
def _octahedron(centre=(5.0, 6.0, 4.0), radius=2.0):
    c = np.asarray(centre)
    vtcs = np.array([c + radius * e for e in (np.eye(3)[0], -np.eye(3)[0], np.eye(3)[1],
                                               -np.eye(3)[1], np.eye(3)[2], -np.eye(3)[2])])
    tris = [[ix, iy, iz] for ix in (1, 2) for iy in (3, 4) for iz in (5, 6)]
    return vtcs, np.array(tris, dtype=float)


def _surface_base(name="surf"):
    wm, tris = _octahedron(radius=2.0)
    gm, _ = _octahedron(radius=3.0)
    n = len(wm)
    ic, oc = wm.reshape(1, n, 1, 3), gm.reshape(1, n, 1, 3)
    cm = MatStruct(path="/nonexistent", innerSurfaceFileName="in.off", innerCoordsFileName="in.off",
                   outerSurfaceFileName="out.off", outerCoordsFileName="out.off",
                   curvFileName="c.vff", anatFileName="a.hdr", innerCoords=ic, outerCoords=oc,
                   innerVtcs=wm, outerVtcs=gm, tris=tris, coords=ic,
                   dims=np.array([[10.0, 12.0, 8.0]]))
    data = np.linspace(-1, 1, n).reshape(1, n)
    return isbase(MatStruct(data=data, hdr=_hdr(np.eye(4)), name=name, permutationMatrix=np.eye(3),
                            coordMap=cm, type=2.0, curCorticalDepth=np.array([[0.5, 0.5]])))[1]


def test_export_surface_writes_the_colours_on_screen(sess, headless_ui, monkeypatch, tmp_path):
    from mrpytools.render.display import refresh_display
    v, root, _ = sess
    view_set(v, "newBase", _volume_base())
    assert not BA.surface_base(v)
    view_set(v, "newBase", _surface_base())
    assert BA.surface_base(v) and view_get(v, "baseType") == 2
    # the dialog: MATLAB's title, '<base name>.obj' in the session's folder; cancelled: nothing
    assert BA.mlr_export_surface(v) is None
    call = headless_ui.calls_to("put_file")[-1]
    assert call.args[0] == "Export surface to Wavefront obj file"
    assert call.kwargs["start_path"] == os.path.join(str(root), "surf.obj")
    assert call.kwargs["filterspec"] == "Wavefront obj (*.obj);;STL (*.stl)"
    target = tmp_path / "out" / "surf.obj"
    target.parent.mkdir()
    monkeypatch.setattr(headless_ui, "put_file", lambda *a, **k: str(target))
    assert BA.mlr_export_surface(v) == str(target)
    s = view_get(v, "baseSurface")
    colors = BA.matlab_squeeze(refresh_display(v).img)
    assert colors.shape == (6, 3)
    assert open(target).read() == obj_text(s.vtcs, s.tris, colors)
    # vertices at cortical depth 0.5 between WM and GM, x and y swapped (viewGet baseSurface)
    wm, _ = _octahedron(radius=2.0)
    gm, _ = _octahedron(radius=3.0)
    mid = (wm + gm) / 2
    np.testing.assert_allclose(s.vtcs, mid[:, [1, 0, 2]])
    first = open(target).read().splitlines()[0].split()
    assert float(first[1]) == pytest.approx(256 - mid[0, 1])
    # given a file name, no dialog; an .stl without colours
    n = len(headless_ui.calls_to("put_file"))
    out = BA.mlr_export_surface(v, tmp_path / "out" / "surf.stl")
    assert open(out).read() == stl_text(s.vtcs, s.tris, "surf")
    assert len(headless_ui.calls_to("put_file")) == n


def test_matlab_squeeze():
    assert BA.matlab_squeeze(np.zeros((1, 5, 3))).shape == (5, 3)
    assert BA.matlab_squeeze(np.zeros((1, 1, 3))).shape == (3, 1)
    assert BA.matlab_squeeze(np.zeros((1, 1, 1))).shape == (1, 1)
    assert BA.matlab_squeeze(np.zeros((2, 3))).shape == (2, 3)


# ------------------------------------------------------------------------- loadROI
def _roi(name, coords=None, voxel=(1.0, 1.0, 1.0)):
    coords = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 1.0], [1.0, 1.0]]) if coords is None else coords
    return isroi(MatStruct(name=name, coords=coords, xform=np.eye(4),
                           voxelSize=np.array([list(voxel)]), color="red"))[1]


def test_load_roi_asks_for_files_and_about_names_already_loaded(sess, headless_ui, monkeypatch,
                                                                tmp_path):
    v, root, _ = sess
    folder = tmp_path / "vol"
    folder.mkdir()
    path_a = save_roi_file(_roi("rA"), str(folder))
    path_b = save_roi_file(_roi("rB", coords=np.array([[3.0], [3.0], [2.0], [1.0]])), str(folder))
    # the dialog: cancelled
    assert ROPS.load_roi(v, None, 1, str(folder)) is None
    call = headless_ui.calls_to("get_file")[-1]
    assert call.args[0] == "Choose one or more ROIs" and call.kwargs["multi_select"]
    assert call.kwargs["start_path"] == str(folder) and call.kwargs["filterspec"] == "*.mat"
    # a start folder that is none: the session's
    ROPS.load_roi(v, None, 1, str(tmp_path / "nonexistent"))
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == str(root)
    monkeypatch.setattr(headless_ui, "get_file", lambda *a, **k: [path_a, path_b])
    assert ROPS.load_roi(v, None, 1, str(folder)) == 2
    assert view_get(v, "roiNames") == ["rA", "rB"] and view_get(v, "currentROI") == 2
    # loaded again: MATLAB's one question ('Replace all' replaces them)
    asked = []

    def dialog(title, info, defaults=None, **k):
        asked.append((title, info))
        return {"nameCollision": "Replace all"}
    monkeypatch.setattr(headless_ui, "params_dialog", dialog)
    assert ROPS.load_roi(v, [path_b], 1) == 1
    assert view_get(v, "roiNames") == ["rA", "rB"]
    assert asked[0][0] == "Some ROIs are already loaded"
    assert asked[0][1][0][:3] == ["nameCollision", ["Replace all", "Deal with individually"],
                                  "type=popupmenu"]
    assert asked[0][1][0][3].startswith("ROIs  'rB' are already loaded.")
    # Cancel: nothing; 'Deal with individually': viewSet newROI asks (its default: not added)
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    assert ROPS.load_roi(v, [path_a, path_b], 1) is None
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda *a, **k: {"nameCollision": "Deal with individually"})
    assert ROPS.load_roi(v, [path_a], 1) == 0
    assert view_get(v, "roiNames") == ["rA", "rB"]


def test_load_roi_from_volume_directory(sess, headless_ui, monkeypatch, tmp_path):
    v, root, _ = sess
    folder = tmp_path / "volumes"
    folder.mkdir()
    path = save_roi_file(_roi("rV"), str(folder))
    prefs.set_pref("volumeDirectory", str(folder))
    monkeypatch.setattr(headless_ui, "get_file", lambda *a, **k: headless_ui._record(
        "get_file", *a, **k) or [path])
    assert ROPS.load_roi_from_volume_directory(v) == 1
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == str(folder)
    assert view_get(v, "roiNames") == ["rV"]
    assert headless_ui.calls_to("refresh_display")
    # an empty preference: the session's ROI directory (loadROI's default), the session's folder
    # when that does not exist
    prefs.set_pref("volumeDirectory", "")
    monkeypatch.setattr(headless_ui, "get_file", lambda *a, **k: headless_ui._record(
        "get_file", *a, **k) or None)
    assert ROPS.load_roi_from_volume_directory(v) is None
    roi_dir = view_get(v, "roiDir")
    want = roi_dir if os.path.isdir(roi_dir) else str(root)
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == want


# ------------------------------------------------------------------------- importROI
def _old_roi(path, name, coords, view_type="Inplane", color="g"):
    roi = MatStruct(name=name, color=color, coords=np.asarray(coords, dtype=float))
    if view_type is not None:
        roi.viewType = view_type
    matfile.savemat(str(path), {"ROI": roi})
    return str(path)


def test_import_roi_converts_old_rois(sess, headless_ui, tmp_path):
    v, root, _ = sess
    sform = np.array([[0, -2.0, 0, 30], [2.0, 0, 0, -20], [0, 0, 3, 5], [0, 0, 0, 1]])
    view_set(v, "newBase", _volume_base(dims=(10, 12, 8), sform=sform, vox=(2.0, 2.0, 3.0)))
    old = np.array([[3.0, 4.0, 5.0], [7.0, 8.0, 9.0], [1.0, 2.0, 2.0]])   # 3 x N
    inplane = _old_roi(tmp_path / "inplane.mat", "ipROI", old, "Inplane", "b")
    gray = _old_roi(tmp_path / "gray.mat", "grayROI", old, "Gray", np.array([1.0, 0.0, 0.0]))
    noview = _old_roi(tmp_path / "noview.mat", "nvROI", old, None)
    matfile.savemat(str(tmp_path / "other.mat"), {"x": 1.0})
    view_set(v, "prevROIcoords", np.ones((4, 1)))
    names = IO.import_roi(v, [inplane, gray, noview, str(tmp_path / "other.mat")])
    assert names == ["ipROI", "grayROI", "nvROI"]
    assert headless_ui.messages.count("(importROI) No ROI variable found in mat file") == 1
    assert IO.IMPORT_NOTE in headless_ui.messages             # ('verbose' 'No': printed)
    assert not headless_ui.calls_to("info_dialog")
    r = view_get(v, "roi", 1)
    np.testing.assert_array_equal(r.coords, [[7, 8, 9], [3, 4, 5], [1, 2, 2], [1, 1, 1]])
    assert r.viewType == "Volume" and r.color == "b"
    np.testing.assert_array_equal(r.xform, view_get(v, "baseXform"))
    np.testing.assert_array_equal(r.voxelSize, view_get(v, "baseVoxelSize"))
    assert r.sformCode == 1 and r.createdOnBase == ""           # (isroi's defaults)
    g = view_get(v, "roi", 2)
    # any viewType but Inplane: [c3; ny - c2 + 1; nz - c1 + 1] with the base's dims [10 12 8]
    np.testing.assert_array_equal(g.coords, [[1, 2, 2], [12 - 7 + 1, 12 - 8 + 1, 12 - 9 + 1],
                                             [8 - 3 + 1, 8 - 4 + 1, 8 - 5 + 1], [1, 1, 1]])
    np.testing.assert_array_equal(np.ravel(g.color), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(view_get(v, "roi", 3).coords, r.coords)   # no viewType: Inplane
    assert view_get(v, "currentROI") == 3 and view_get(v, "prevROIcoords") is None
    assert prefs.get_pref("importROIPath") == str(tmp_path)
    assert headless_ui.calls_to("refresh_display")


def test_import_roi_dialog_note_and_refusals(sess, headless_ui, monkeypatch, tmp_path):
    v, root, _ = sess
    prefs.set_pref("verbose", "Yes")
    prefs.set_pref("importROIPath", "")
    assert IO.import_roi(v) is None                    # cancelled: 'No ROI selected'
    assert headless_ui.calls_to("info_dialog")[-1].args[0] == IO.IMPORT_NOTE
    assert headless_ui.messages[-1] == "No ROI selected"
    call = headless_ui.calls_to("get_file")[-1]
    assert call.args[0] == "Choose roi files to import" and call.kwargs["multi_select"]
    assert call.kwargs["start_path"] == str(root)       # (no Inplane/ROIs: the session's)
    (root / "Inplane" / "ROIs").mkdir(parents=True)
    IO.import_roi(v)
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == \
        str(root / "Inplane" / "ROIs")
    prefs.set_pref("importROIPath", str(tmp_path))
    IO.import_roi(v)
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == str(tmp_path)
    path = _old_roi(tmp_path / "a.mat", "a", [[1.0], [2.0], [3.0]])
    with pytest.raises(RuntimeError, match="Load the anatomy"):
        IO.import_roi(v, path)                         # no base (a text path is one file)


def test_import_roi_renamed_keeps_matlabs_selection(sess, headless_ui, monkeypatch, tmp_path):
    """viewSet newROI renames a duplicate ('Non unique ROI name'): MATLAB then selects by the old
    name -- the ROI that had it."""
    v, root, _ = sess
    view_set(v, "newBase", _volume_base())
    view_set(v, "newROI", _roi("dup"))
    view_set(v, "newROI", _roi("other"))
    path = _old_roi(tmp_path / "d.mat", "dup", [[1.0], [2.0], [3.0]])
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None:
                        {"roiName": "dup2", "replace": 0})
    assert IO.import_roi(v, [path]) == ["dup"]
    assert view_get(v, "roiNames") == ["dup", "other", "dup2"]
    assert view_get(v, "currentROI") == 1


# ------------------------------------------------------------------------- Copy / Paste sform
def test_copy_and_paste_sform(sess, headless_ui):
    v, root, _ = sess
    a = np.array([[-0.9, 0, 0, 90], [0, 0.9, 0, -120], [0, 0, 0.9, -60], [0, 0, 0, 1]])
    b = np.array([[1.0, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
    view_set(v, "newBase", _volume_base("A", sform=a, vox=(0.9, 0.9, 0.9)))
    view_set(v, "newBase", _volume_base("B", sform=b))
    view_set(v, "curBase", 1)
    m = EO.copy_base_sform(v)
    np.testing.assert_array_equal(m, a)
    assert len(mlr.clipboard) == 1 and mlr.clipboard[0] is not view_get(v, "baseSform")
    view_set(v, "curBase", 2)
    assert EO.paste_base_sform(v)
    h = v.s.baseVolumes[1].hdr
    np.testing.assert_array_equal(h.sform44, a)
    np.testing.assert_array_equal(np.vstack([h.srow_x, h.srow_y, h.srow_z]), a[:3])
    assert h.sform_code == 1.0
    # the voxel size reset from the sform: |diag(R)| (MATLAB: QR's signs, -0.9 for this x flip)
    np.testing.assert_allclose(view_get(v, "baseVoxelSize"), [[0.9, 0.9, 0.9]])
    np.testing.assert_array_equal(view_get(v, "baseXform"), a)
    assert headless_ui.calls_to("refresh_display")
    assert any("(viewSet:baseSform) The implied pixel dims are being reset to [0.90 0.90 0.90]"
               == m for m in headless_ui.messages)
    # MATLAB_PIXDIM_SIGNS reproduces MATLAB's
    viewset_session.MATLAB_PIXDIM_SIGNS = True
    try:
        EO.paste_base_sform(v)
        np.testing.assert_allclose(view_get(v, "baseVoxelSize"), [[-0.9, 0.9, 0.9]])
    finally:
        viewset_session.MATLAB_PIXDIM_SIGNS = False
    # a clipboard without a 4 x 4 matrix: MATLAB's error, nothing changed
    for clip in ([], [view_get(v, "base")], [np.eye(3)], [a, a]):
        mlr.clipboard = clip
        with pytest.raises(RuntimeError, match="Clipboard does not contain a valid transformation"):
            EO.paste_base_sform(v)
    # a base whose sform was never set (sform_code 0) keeps 0, and so its qform (as MATLAB)
    q = np.diag([2.0, 2.0, 2.0, 1.0])
    view_set(v, "newBase", _volume_base("C", sform=np.zeros((4, 4)), code=0.0))
    v.s.baseVolumes[2].hdr.qform44 = q
    mlr.clipboard = [a]
    EO.paste_base_sform(v)
    assert view_get(v, "baseSformCode") == 0
    np.testing.assert_array_equal(view_get(v, "baseSform"), a)
    np.testing.assert_array_equal(view_get(v, "baseXform"), q)
    # Copy sform without a base: viewGet's placeholder eye(4)
    while view_get(v, "numBase"):
        view_set(v, "deleteBase", 1)
    np.testing.assert_array_equal(EO.copy_base_sform(v), np.eye(4))
    EO.paste_base_sform(v)                              # (no base: nothing to set)


def test_other_pastes_refuse_a_copied_sform(sess):
    v, root, _ = sess
    view_set(v, "newBase", _volume_base())
    EO.copy_base_sform(v)
    with pytest.raises(RuntimeError, match="valid base anatomy"):
        EO.paste_base(v)
    with pytest.raises(RuntimeError, match="valid analysis"):
        EO.paste_analysis(v)
    assert ROPS.paste_rois(v) == 0
