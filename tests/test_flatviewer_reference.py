"""makeFlat's 3-D viewer against MATLAB (validation/flatviewer_check.m ->
validation/reference_flatviewer.mat).

A. makeFlatFromRadius -- mrFlatViewer.m's subfunction, called by the script on s0017b's surfaces
   -- against plot/viewers.py make_flat_from_radius, chained as MATLAB chained the calls (a new
   radius alone reuses the distances): the start vertex, the start point, patch2parent, the
   triangles, the counts, and the distances of every vertex from the start vertex, bit for bit.
B. mrFlatViewer itself, called as makeFlat calls it on a view of the example session (Averages
   scan 1 with its corAnal in memory, ROI lV1; the left flat base, then the left surface base, as
   the current base), driven through its dialog's callbacks by a timer: after each step the
   port's FlatViewer -- in MATLAB's coordinates (``matlab_coords=True``) and with MATLAB's start
   point conversion (``fix_start_point=False``), its dialog played by the field callbacks as
   QtUI plays them -- has the same fields (snapped x / y / z, the automatic name, the radius),
   the same patch, the same view (setViewAngle's turned views, dispSurface's view from above
   with YDir 'reverse' and CameraUpVector [0 1 0] after a new colouring, the held axes after the
   3-D anatomy), the same title and the same colours (the curvature with the patch colouring,
   the ROI overlay, the 3-D anatomy's dots).
C. mrFlatViewer of a real flat (s0017b's x0017b_left_WM_Flat_77_44_114_Rad45, the patch alone):
   View, YDir and CameraUpVector after Patch, 3D Anatomy, Inner, Patch and a colouring -- the
   view-state model's prediction for a real flat seen after the 3-D anatomy (y up), which no
   MATLAB run has checked yet.
"""

import os

import numpy as np
import pytest

import _reference
from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import FieldCallbacks
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.plot import viewers as VW

from test_surface_import import _surfrelax

pytestmark = [pytest.mark.matlab_reference("flatviewer"),
              pytest.mark.filterwarnings("ignore::UserWarning")]

FLAT = "x0017b_left_WM_Flat_77_44_114_Rad45.hdr"
FILES = ("0017b_left_GM.off", "0017b_left_WM.off", "0017b_left_Curv.vff", "0017b_mprage_pp.hdr")


@pytest.fixture(scope="module")
def ref():
    if "flatviewer" not in _reference.active_suites():
        pytest.skip("the suite 'flatviewer' is not registered in tests/_reference.py yet")
    return reference("flatviewer")


@pytest.fixture
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("s0017b/surfRelax not available (set MRPY_TEST_SURFRELAX)")
    return p


def _part(x, *path):
    """A part of the reference; skip if MATLAB recorded an error for it or did not get there."""
    for p in path:
        if not isinstance(x, MatStruct) or p not in x:
            pytest.skip(f"flatviewer_check did not record {'.'.join(path)}")
        x = x[p]
    err = x.get("error") if isinstance(x, MatStruct) else None
    if not is_empty(err):
        pytest.skip(f"flatviewer_check's {'.'.join(path)} failed in MATLAB: {err}")
    return x


def _arr(x):
    return np.asarray(x, dtype=float)


def _num(x):
    return float(np.ravel(_arr(x))[0])


def _str(x):
    return "" if is_empty(x) else str(x)


# ==============================================================================================
# A. makeFlatFromRadius
# ==============================================================================================
def test_make_flat_from_radius_is_matlabs(ref, surfrelax):
    a = _part(ref, "a")
    points, radii = as_list(a.points), np.ravel(_arr(a.radii))
    cases = as_list(a.cases)
    flat = None
    for k, (point, radius) in enumerate(zip(points, radii)):
        c = cases[k]
        if not is_empty(c.get("error")):
            pytest.fail(f"MATLAB's makeFlatFromRadius failed in case {k + 1}: {c.error}")
        if k == 0:
            flat = VW.make_flat_from_radius(MatStruct(path=surfrelax), radius, _arr(point),
                                            "0017b_left_WM")
        elif k == 5:
            flat = VW.make_flat_from_radius(MatStruct(path=surfrelax), radius, _arr(point),
                                            "0017b_right_WM")
        elif is_empty(point):
            flat = VW.make_flat_from_radius(flat, radius)
        else:
            flat = VW.make_flat_from_radius(flat, radius, _arr(point))
        label = f"case {k + 1} (radius {radius:g})"
        assert flat.startVertex == _num(c.startVertex), label
        np.testing.assert_array_equal(np.ravel(flat.startPoint), np.ravel(_arr(c.startPoint)),
                                      err_msg=label)
        assert flat.radius == _num(c.radius) and flat.parentSurfaceName == str(c.parentSurfaceName)
        np.testing.assert_array_equal(np.ravel(flat.nParent), np.ravel(_arr(c.nParent)))
        np.testing.assert_array_equal(flat.patch2parent, _arr(c.patch2parent).reshape(-1, 2),
                                      err_msg=label)
        np.testing.assert_array_equal(flat.tris, _arr(c.tris).reshape(-1, 3), err_msg=label)
        assert (flat.Nvtcs, flat.Ntris, flat.Nedges) == (_num(c.Nvtcs), _num(c.Ntris),
                                                         _num(c.Nedges)), label
        np.testing.assert_array_equal(np.ravel(flat.nPatch), np.ravel(_arr(c.nPatch)))
        np.testing.assert_array_equal(flat.vtcs[:5], _arr(c.vtcsFirst).reshape(-1, 3))
        if "distance" in c:
            np.testing.assert_array_equal(np.ravel(flat.distance), np.ravel(_arr(c.distance)),
                                          err_msg="the distances from the start vertex")


# ==============================================================================================
# B. mrFlatViewer through its dialog
# ==============================================================================================
class _Dialog:
    """The dialog 'Set parameters for flat patch' as QtUI plays it: an edit runs the field's
    callback (core/ui.py FieldCallbacks), mrParamsSet sets it without one."""

    def __init__(self, viewer):
        self.viewer = viewer
        viewer.params = viewer.defaults()
        viewer.modal = True
        self.values = dict(viewer.params)
        self.fields = FieldCallbacks(viewer.dialog_info(), self.values)
        mlr.ui.params_set = self.params_set

    def params_set(self, values):
        self.values.update({k: x for k, x in values.items() if k in self.values})
        self.fields.seen(self.values)

    def step(self, action, name, value):
        """MATLAB's step: a field typed / a popup chosen / a checkbox ticked, or the figure's
        horizontal (vertical) slider -- here the rotate (tilt) row."""
        if action == "slider":
            name = "rotate" if name == "h" else "tilt"
        if isinstance(value, str):
            self.values[name] = value
        else:
            self.values[name] = _num(value)
        self.fields(dict(self.values))


@pytest.fixture
def mview(ref, session_dir, surfrelax, monkeypatch):
    """The view flatviewer_check builds: Averages scan 1 with its corAnal (in memory, overlay
    co), lV1 of mrLastView.mat, the left flat base and mrLastView.mat's left surface base."""
    from mrpytools.io.session import load_analysis_file
    b = _part(ref, "b")
    for name, value in ref.prefs.items():
        if not is_empty(value) and name in ("selectedROIColor", "interpMethod", "colorBlending"):
            prefs.set_pref(name, value)
    path = os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")
    if os.path.getsize(path) != int(_num(b.corAnalFile.bytes)):
        pytest.skip("Averages/corAnal/corAnal.mat is not the file flatviewer_check read")
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(path))
    view_set(v, "curOverlay", 1)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    view_set(v, "currentROI", 1)
    view_set(v, "showROIs", "all")
    load_anat(v, FLAT, os.path.join(session_dir, "Anatomy"))
    bases = {"flat": int(view_get(v, "currentBase"))}
    surf = [s for s in as_list(lv["view"].baseVolumes) if str(s.name) == "0017b_left_WM"][0]
    view_set(v, "newBase", surf)
    bases["surf"] = int(view_get(v, "currentBase"))
    yield v, bases, b
    close_session()


def _viewer(v, surfrelax, start_point, *, fix_start_point=False):
    flat = MatStruct(path=surfrelax, parentSurfaceName="0017b_left_WM.off",
                     startPoint=np.ravel(_arr(start_point)), radius=75.0)
    fv = VW.mr_flat_viewer(flat, *FILES, v, show=False, fix_start_point=fix_start_point,
                           matlab_coords=not fix_start_point)
    assert fv is not None and fv.ok
    return fv


def _check_fields(fv, dlg, st, label):
    p = st.params
    for k in ("flatFileName", "whichSurface", "patchColoring"):
        assert dlg.values[k] == str(p[k]), (label, k, dlg.values[k], p[k])
    for k in ("radius", "x", "y", "z"):
        assert dlg.values[k] == _num(p[k]), (label, k, dlg.values[k], p[k])
    if "displayROIs" in p:
        assert float(dlg.values["displayROIs"]) == _num(p.displayROIs), label
    f = st.flat
    assert fv.flat.startVertex == _num(f.startVertex), label
    assert fv.flat.radius == _num(f.radius) and fv.flat.name == str(f.name), label
    np.testing.assert_array_equal(fv.patch_vertices + 1, np.ravel(_arr(f.patchVertices)),
                                  err_msg=label)
    assert fv.which == int(_num(st.whichSurface)), label
    assert fv.patch_coloring == int(_num(st.patchColoring)), label


def _check_view(fv, st, label):
    """MATLAB's axes after the step against the port's camera: a turned view is
    view(-hPos, -vPos) (camup, YDir 'normal'); a view from above is View [0 90] with the YDir
    imagesc(0) or the earlier setViewAngle / dispVolume left, and the CameraUpVector of a plain
    2-D view, [0 1 0], which is how the port draws it (the 3-D anatomy too, with imagesc's YDir
    'reverse' in its geometry). A degenerate up vector there -- [0 0 +-1], camup's of an earlier
    setViewAngle, kept by axes that imagesc(0) did not reset -- would mean MATLAB shows that view
    otherwise than the port's model assumes (docs/differences.md, 'Flat Viewer and Surface
    Viewer': the view-state model)."""
    scene = fv.scene()
    view = np.ravel(_arr(st.axes.view))
    up = np.ravel(_arr(st.axes.cameraUpVector))
    mode = _str(st.axes.get("cameraUpVectorMode"))
    cam = scene.camera
    top_up = ("MATLAB's CameraUpVector %s (mode %s) in a view from above: the port draws a plain "
              "2-D view (up +y)" % (up.tolist(), mode or "?"))
    if fv.which == 3:                        # the 3-D anatomy: imagesc, view([0 90])
        np.testing.assert_allclose(view, [0, 90], atol=1e-9, err_msg=label)
        assert str(st.axes.ydir) == "reverse", (label, str(st.axes.ydir))
        assert np.allclose(up, [0.0, 1.0, 0.0], atol=1e-9), (label, top_up)
        return
    if cam.is_top_view:
        np.testing.assert_allclose(view, [0, 90], atol=1e-9, err_msg=label)
        assert str(st.axes.ydir) == scene.ydir, (label, str(st.axes.ydir), scene.ydir)
        assert np.allclose(up, [0.0, 1.0, 0.0], atol=1e-9), (label, top_up)
    else:
        np.testing.assert_allclose(view, [cam.azimuth, cam.elevation], atol=1e-9,
                                   err_msg=label)
        assert str(st.axes.ydir) == "normal" == scene.ydir, label
        assert np.sign(up[2]) == np.sign(cam.up[2]), label
    if fv.which in (1, 2) or (fv.which == 4 and fv.radius_flat):
        if not cam.is_top_view:
            assert (fv.h_pos, fv.v_pos) == (_num(st.sliders.h.value), _num(st.sliders.v.value)), \
                label


def _main_and_roi(st):
    patches = as_list(st.patches) if not is_empty(st.patches) else []
    main = [q for q in patches if _num(q.faceAlpha) == 1.0]
    roi = [q for q in patches if _num(q.faceAlpha) != 1.0]
    return (main[0] if main else None), (roi[0] if roi else None)


def _check_colours(fv, st, label):
    """dispSurface's combinedOverlay (the curvature in gray, the patch colours over it at their
    alpha) and the ROI overlay (MATLAB's second patch, FaceAlpha 0.4)."""
    fv.scene()
    co, alpha, title = fv._colors
    assert _str(st.axes.title) == title, (label, _str(st.axes.title), title)
    main, roi = _main_and_roi(st)
    assert main is not None, label
    p = fv.patch_vertices
    curv = np.asarray(fv.curv, dtype=float).ravel()
    if fv.which <= 2:
        overlay = np.full((len(curv), 3), np.nan)
        overlay[p] = co
        mine = fv._combined(curv, overlay, alpha)[p]
        np.testing.assert_allclose(mine, _arr(main.cdataPatch).reshape(-1, 3), atol=1e-12,
                                   err_msg=label)
        n_first = len(_arr(main.cdataFirst).reshape(-1, 3))
        np.testing.assert_allclose(fv._combined(curv, overlay, alpha)[:n_first],
                                   _arr(main.cdataFirst).reshape(-1, 3), atol=1e-12,
                                   err_msg=label)
    elif fv.which == 4:
        mine = fv._combined(curv[p], co, alpha)
        np.testing.assert_allclose(mine, _arr(main.cdata).reshape(-1, 3), atol=1e-12,
                                   err_msg=label)
        mesh = fv.scene().items[0]
        np.testing.assert_allclose(mesh.vertices, _arr(main.vertices).reshape(-1, 3), atol=1e-9,
                                   err_msg=label)
        np.testing.assert_array_equal(mesh.faces + 1, _arr(main.faces).reshape(-1, 3))
    if fv.display_rois and fv.which != 3:
        assert roi is not None, label
        mine = fv.roi_overlay(fv.which)
        theirs = _arr(roi.cdata if "cdata" in roi else roi.cdataPatch).reshape(-1, 3)
        rows = mine if "cdata" in roi else mine[p]
        if "cdata" in roi and len(theirs) != int(_num(roi.nVertices)):
            # MATLAB's patch view keeps the first patch's ROI overlay after a new radius or start
            # point (its length no longer fits the patch drawn); the port's is made again
            assert fv.which == 4 and len(rows) == len(p), label
            return
        np.testing.assert_array_equal(np.isnan(rows), np.isnan(theirs), err_msg=label)
        np.testing.assert_allclose(rows[~np.isnan(rows)], theirs[~np.isnan(theirs)],
                                   atol=1e-12, err_msg=label)
    else:
        assert roi is None, label


def _check_volume(fv, st, label):
    """dispVolume: the white and gray matter nodes on the slice (MATLAB plots x = column 2,
    y = column 1 of the array coordinates), the patch's nodes in one colour when uniform."""
    scene = fv.scene()
    lines = as_list(st.lines)
    points = [it for it in scene.items if type(it).__name__ == "Points"]
    for k in (0, 1):
        x, y = np.ravel(_arr(lines[k].x)), np.ravel(_arr(lines[k].y))
        np.testing.assert_allclose(points[k].points[:, 0], x, atol=1e-9, err_msg=label)
        np.testing.assert_allclose(-points[k].points[:, 1], y, atol=1e-9, err_msg=label)


def test_mrflatviewer_on_the_flat_base(ref, mview, surfrelax, headless_ui):
    v, bases, b = mview
    r = _part(b, "flatCase")
    if not is_empty(r.get("timerError")):
        pytest.fail(f"flatviewer_check's timer: {r.timerError}")
    view_set(v, "curBase", bases["flat"])
    fv = _viewer(v, surfrelax, r.startPoint)
    dlg = _Dialog(fv)
    _check_fields(fv, dlg, r.initial, "initial")
    _check_view(fv, r.initial, "initial")
    _check_colours(fv, r.initial, "initial")
    checked = 0
    for k, st in enumerate(as_list(r.steps)):
        label = f"step {k + 1} ({st.action} {st.name} {st.value})"
        if not is_empty(st.get("error")):
            stale = (fv.display_rois and fv.which == 4 and str(st.action) == "edit"
                     and str(st.name) in ("radius", "x", "y", "z"))
            if not stale:
                pytest.fail(f"{label} failed in MATLAB: {st.error}")
            # MATLAB drew the new patch with the first patch's ROI overlay (its length no longer
            # fits) and failed there; the port makes the overlay again
            dlg.step(str(st.action), str(st.name), st.value)
            assert len(fv.roi_overlay(4)) == len(fv.patch_vertices), label
            checked += 1
            continue
        if str(st.action) == "slidertext":
            # editHandler in the radius patch's view: MATLAB draws anatomy slice hPos there; the
            # port's rotate row turns the patch, as the slider does (docs/differences.md)
            images = as_list(st.images) if not is_empty(st.images) else []
            assert int(_num(st.whichSurface)) == 4 and len(images) == 1, label
            assert not [q for q in (as_list(st.patches) if not is_empty(st.patches) else [])], \
                label
            dlg.step("slider", str(st.name), st.value)
            assert fv.which == 4 and not fv.scene().camera.is_top_view
            checked += 1
            continue
        dlg.step(str(st.action), str(st.name), st.value if not isinstance(st.value, str)
                 else str(st.value))
        _check_fields(fv, dlg, st, label)
        _check_view(fv, st, label)
        if fv.which == 3:
            _check_volume(fv, st, label)
        else:
            _check_colours(fv, st, label)
        checked += 1
    assert checked == len(as_list(r.stepList))
    assert not headless_ui.errors


def test_mrflatviewer_on_the_surface_base(ref, mview, surfrelax, headless_ui):
    """The surface base, clicked at vertex 5000's base coordinates: MATLAB's conversion (the
    anatomy header's stored pixdim(6:8)) lands on another vertex -- the port's MATLAB mode on the
    same one -- while the corrected conversion lands on vertex 5000 itself."""
    v, bases, b = mview
    r = _part(b, "surfCase")
    view_set(v, "curBase", bases["surf"])
    fv = _viewer(v, surfrelax, r.startPoint)
    dlg = _Dialog(fv)
    _check_fields(fv, dlg, r.initial, "initial")
    for k, st in enumerate(as_list(r.steps)):
        dlg.step(str(st.action), str(st.name), str(st.value))
        _check_fields(fv, dlg, st, f"step {k + 1}")
        _check_colours(fv, st, f"step {k + 1}")
    fixed = _viewer(v, surfrelax, r.startPoint, fix_start_point=True)
    assert fixed.flat.startVertex == 5000.0
    assert not headless_ui.errors


# ==============================================================================================
# C. a real flat's views
# ==============================================================================================
REAL_FLAT = "x0017b_left_WM_Flat_77_44_114_Rad45.off"


def test_a_real_flats_views(ref, surfrelax, headless_ui):
    """mrFlatViewer of a real flat (the patch alone, as importFlatOFF calls it): whichSurface
    Patch, 3D Anatomy, Inner (White matter) surface, Patch, then a colouring -- MATLAB's View,
    YDir and CameraUpVector after each against the views the port models: the patch from above
    with y down, and after the 3-D anatomy (whose 'hold on' imagesc(0) is modelled to respect)
    from above with the YDir setViewAngle left, y up (tests/test_viewers.py
    test_a_real_flats_views_as_modelled)."""
    c = _part(ref, "c")
    r = _part(c, "realFlat")
    if not is_empty(r.get("timerError")):
        pytest.fail(f"flatviewer_check's timer: {r.timerError}")
    if not bool(_num(r.ready)):
        pytest.fail("flatviewer_check: the real flat's dialog did not come up")
    fv = VW.mr_flat_viewer(os.path.join(surfrelax, REAL_FLAT), show=False, matlab_coords=True)
    assert fv is not None and fv.ok and not fv.radius_flat
    dlg = _Dialog(fv)
    _check_view(fv, r.initial, "initial")
    steps = as_list(r.steps)
    assert len(steps) == len(as_list(r.stepList))
    for k, st in enumerate(steps):
        label = f"step {k + 1} ({st.action} {st.name} {st.value})"
        if not is_empty(st.get("error")):
            pytest.fail(f"{label} failed in MATLAB: {st.error}")
        dlg.step(str(st.action), str(st.name), str(st.value))
        assert fv.which == int(_num(st.whichSurface)), label
        assert fv.patch_coloring == int(_num(st.patchColoring)), label
        _check_view(fv, st, label)
    assert not headless_ui.errors
