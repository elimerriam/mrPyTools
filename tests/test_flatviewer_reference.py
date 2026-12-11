"""makeFlat's 3-D viewer against MATLAB (validation/flatviewer_check.m ->
validation/reference_flatviewer.mat).

A. makeFlatFromRadius -- mrFlatViewer.m's subfunction, called by the script on the example
   subject's surfaces -- against plot/viewers.py make_flat_from_radius, chained as MATLAB chained
   the calls (a new radius alone reuses the distances): the start vertex, the start point,
   patch2parent, the triangles, the counts, and the distances of every vertex from the start
   vertex, bit for bit.
B. mrFlatViewer itself, called as makeFlat calls it on a view of the example session (Averages
   scan 1 with its corAnal in memory, ROI lV1; the left flat base, then the left surface base, as
   the current base), driven through its dialog's callbacks by a timer: after each step the
   port's FlatViewer -- in MATLAB's coordinates (``matlab_coords=True``) and with MATLAB's start
   point conversion (``fix_start_point=False``), its dialog played by the field callbacks as
   QtUI plays them -- has the same fields (snapped x / y / z, the automatic name, the radius),
   the same patch, the same picture on the screen (:func:`_check_view`: setViewAngle's turned
   views; dispSurface's view from above after a new colouring -- View [0 90], YDir 'reverse',
   CameraUpVector [0 -1 0], imagesc's 2-D view with y increasing downward --; the held axes
   after the 3-D anatomy), the same title and the same colours (the curvature with the patch
   colouring, the ROI overlay, the 3-D anatomy's dots).
C. mrFlatViewer of a real flat (the example subject's *_left_WM_Flat_77_44_114_Rad45, the patch
   alone):
   the picture after Patch, 3D Anatomy, Inner, Patch and a colouring -- from above with y down,
   the anatomy, the surface from the front, then from above with y up (the axes held since the
   anatomy: view([0 90]) leaves YDir 'normal' and CameraUpVector [0 1 0]) --, and the same
   sequence through Plots > Flat Viewer on the session's flat base (the same FlatViewer).

The view: MATLAB's camera properties are data coordinates -- CameraPosition, CameraTarget and
CameraUpVector, which imagesc's own 2-D view reads as [0 -1 0] with YDir 'reverse' (y increasing
downward, as YDir 'reverse' is defined) -- and a reversed axis is mirrored before the camera looks
at the data. The port's window mirrors the data the same way (scene3d.mirror_points) and looks at
it with MATLAB's view(az, el) / camup, a 2-D view up +y in the mirrored coordinates: [0 -1 0] in
the data for YDir 'reverse'. :func:`_matlab_frame` and test_viewers.py's ``_screen_frame`` turn
both into the screen directions of the data axes, which are compared at every step.
"""

import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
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
from test_viewers import _picture, _screen_frame

pytestmark = [pytest.mark.matlab_reference("flatviewer"),
              pytest.mark.filterwarnings("ignore::UserWarning")]

#: the example session's left Rad45 flat base, found in its Anatomy folder by this pattern
FLAT_PATTERN = "*_left_WM_Flat_77_44_114_Rad45.hdr"
#: mrFlatViewer's outer, inner, curvature and anatomy files, found in the example subject's
#: surfRelax folder by these patterns
FILE_PATTERNS = ("*_left_GM.off", "*_left_WM.off", "*_left_Curv.vff", "*_mprage_pp.hdr")


@pytest.fixture(scope="module")
def ref():
    if "flatviewer" not in _reference.active_suites():
        pytest.skip("the suite 'flatviewer' is not registered in tests/_reference.py yet")
    return reference("flatviewer")


@pytest.fixture
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    return p


def _surface_name(surfrelax, hemi):
    """The example subject's white-matter surface of hemisphere ``hemi`` ('left', 'right'): its
    file name in the surfRelax folder without '.off'."""
    return os.path.splitext(_example_data.find_name(surfrelax, f"*_{hemi}_WM.off"))[0]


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
                                            _surface_name(surfrelax, "left"))
        elif k == 5:
            flat = VW.make_flat_from_radius(MatStruct(path=surfrelax), radius, _arr(point),
                                            _surface_name(surfrelax, "right"))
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
    anatomy = os.path.join(session_dir, "Anatomy")
    flat_file = _example_data.find_name(anatomy, FLAT_PATTERN)
    # the left surface base, named as its file in Anatomy
    left_wm = os.path.splitext(_example_data.find_name(anatomy, "*_left_WM.hdr"))[0]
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
    load_anat(v, flat_file, anatomy)
    bases = {"flat": int(view_get(v, "currentBase"))}
    surf = [s for s in as_list(lv["view"].baseVolumes) if str(s.name) == left_wm][0]
    view_set(v, "newBase", surf)
    bases["surf"] = int(view_get(v, "currentBase"))
    yield v, bases, b
    close_session()


def _viewer(v, surfrelax, start_point, *, fix_start_point=False):
    flat = MatStruct(path=surfrelax, parentSurfaceName=_surface_name(surfrelax, "left") + ".off",
                     startPoint=np.ravel(_arr(start_point)), radius=75.0)
    files = [_example_data.find_name(surfrelax, pattern) for pattern in FILE_PATTERNS]
    fv = VW.mr_flat_viewer(flat, *files, v, show=False, fix_start_point=fix_start_point,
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


def _dir_signs(ax):
    return np.array([-1.0 if str(ax[d]) == "reverse" else 1.0 for d in ("xdir", "ydir", "zdir")])


def _matlab_frame(ax):
    """What MATLAB's axes ``ax`` (a harvest's st.axes) show, up to zoom and centre, as
    test_viewers.py's ``_screen_frame`` gives the port's: row i holds data axis i's (right, up,
    toward the viewer) components on the screen. The camera properties are data coordinates; the
    axes mirror a reversed axis before the camera looks (YDir 'reverse': the data's y negated), so
    the camera's frame is made in the mirrored coordinates -- forward from CameraPosition to
    CameraTarget (the real camera; View can differ from it by a hair when the target is manual),
    right = forward x up, up = right x forward -- and mirrored back."""
    s = _dir_signs(ax)
    position, target, up = (np.ravel(_arr(ax[k])) for k in
                            ("cameraPosition", "cameraTarget", "cameraUpVector"))
    forward = s * (target - position)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, s * up)
    right /= np.linalg.norm(right)
    return np.column_stack([right * s, np.cross(right, forward) * s, -forward * s])


def _check_view(fv, st, label):
    """MATLAB's axes after the step against the port's window: the same picture (the data axes'
    directions on the screen, from the camera as MATLAB recorded it and as the port's scene
    asks for it; zoom and centre aside) -- and, property by property, the same View, YDir, XDir /
    ZDir and CameraUpVector (in data coordinates: a view from above is [0 -1 0] with YDir
    'reverse', imagesc's 2-D view, and [0 1 0] with 'normal'; a turned view setViewAngle's camup),
    NextPlot 'add' exactly when the port models the axes as held (dispVolume's 'hold on'), and the
    sliders (the rotate / tilt rows; the slice row in the 3-D anatomy, where MATLAB's horizontal
    slider is the slice). CameraUpVectorMode is 'auto' only after dispVolume's ``cla reset``: in
    a patch view it is 'manual', dispSurface's camup('manual') having frozen what imagesc(0) or
    setViewAngle left -- the mode says who set the vector, not where it points."""
    scene = fv.scene()
    ax = st.axes
    anatomy = fv.which == 3
    theirs, mine = _matlab_frame(ax), _screen_frame(scene, anatomy=anatomy)
    assert np.allclose(mine, theirs, atol=0.01), (
        label, f"MATLAB shows {_picture(theirs)}; the port {_picture(mine)}")
    view = np.ravel(_arr(ax.view))
    up = np.ravel(_arr(ax.cameraUpVector))
    cam = scene.camera
    assert (str(ax.xdir), str(ax.zdir)) == (scene.xdir, scene.zdir) == ("normal", "normal"), label
    if cam.is_top_view or anatomy:
        np.testing.assert_allclose(view, [0, 90], atol=1e-9, err_msg=label)
        ydir = fv._ydir if anatomy else scene.ydir        # (the anatomy's geometry is mirrored)
        assert str(ax.ydir) == ydir, (label, str(ax.ydir), ydir)
        np.testing.assert_allclose(up, [0.0, -1.0 if ydir == "reverse" else 1.0, 0.0],
                                   atol=1e-9, err_msg=label)
    else:
        np.testing.assert_allclose(view, [cam.azimuth, cam.elevation], atol=1e-9,
                                   err_msg=label)
        assert str(ax.ydir) == "normal" == scene.ydir, label
        np.testing.assert_allclose(up, cam.up, atol=1e-9, err_msg=label)
    assert (str(ax.nextPlot) == "add") == fv._held, (
        label, f"MATLAB's axes NextPlot '{ax.nextPlot}' ('add': held since dispVolume's 'hold "
               f"on'); the port models them {'held' if fv._held else 'not held'}")
    h, v = _num(st.sliders.h.value), _num(st.sliders.v.value)
    if anatomy:
        assert fv.slice == h, (label, fv.slice, h)
    elif fv.which in (1, 2) or fv.radius_flat:
        assert (fv.h_pos, fv.v_pos) == (h, v), (label, (fv.h_pos, fv.v_pos), (h, v))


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
    _check_view(fv, r.initial, "initial")
    for k, st in enumerate(as_list(r.steps)):
        dlg.step(str(st.action), str(st.name), str(st.value))
        _check_fields(fv, dlg, st, f"step {k + 1}")
        _check_view(fv, st, f"step {k + 1}")
        _check_colours(fv, st, f"step {k + 1}")
    fixed = _viewer(v, surfrelax, r.startPoint, fix_start_point=True)
    assert fixed.flat.startVertex == 5000.0
    assert not headless_ui.errors


# ==============================================================================================
# C. a real flat's views
# ==============================================================================================
#: the example subject's left Rad45 patch, found in its surfRelax folder by this pattern
REAL_FLAT_PATTERN = "*_left_WM_Flat_77_44_114_Rad45.off"


def test_a_real_flats_views(ref, surfrelax, headless_ui):
    """mrFlatViewer of a real flat (the patch alone, as importFlatOFF calls it): whichSurface
    Patch, 3D Anatomy, Inner (White matter) surface, Patch, then a colouring -- the picture MATLAB
    showed after each against the port's: the patch from above with y down (View [0 90], YDir
    'reverse', CameraUpVector [0 -1 0]: imagesc's 2-D view), the anatomy, the surface from the
    front, and after the 3-D anatomy (held axes: imagesc(0) leaves YDir 'normal', view([0 90])
    turns the up vector to [0 1 0]) the patch from above with y up, also after the colouring
    (tests/test_viewers.py test_a_real_flats_views_are_matlabs)."""
    c = _part(ref, "c")
    r = _part(c, "realFlat")
    if not is_empty(r.get("timerError")):
        pytest.fail(f"flatviewer_check's timer: {r.timerError}")
    if not bool(_num(r.ready)):
        pytest.fail("flatviewer_check: the real flat's dialog did not come up")
    fv = VW.mr_flat_viewer(_example_data.find_one(surfrelax, REAL_FLAT_PATTERN), show=False,
                           matlab_coords=True)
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


def test_plots_flat_viewer_shows_a_real_flat_as_matlab(ref, session_dir, surfrelax, headless_ui,
                                                        monkeypatch):
    """Plots > Flat Viewer (flatViewerMenuItem_Callback) on the session's left Rad45 flat base
    (*_left_WM_Flat_77_44_114_Rad45) -- the same FlatViewer, given the base's files and the
    view -- through part C's sequence in its modeless dialog: after each step the picture MATLAB
    showed in part C. Part C called mrFlatViewer with the patch alone (as importFlatOFF does);
    the menu passes the base's files and the view, which add the 'Current overlay' colourings and
    the ROI box, while what decides the view -- switchToSurface / switchToVolume / switchToFlat,
    dispSurface, dispVolume -- is the same code."""
    from mrpytools.io.anat import load_anat
    c = _part(ref, "c")
    r = _part(c, "realFlat")
    if not is_empty(r.get("timerError")) or not bool(_num(r.ready)):
        pytest.skip("flatviewer_check's part C did not run its steps")
    flat_file = _example_data.find_name(os.path.join(session_dir, "Anatomy"), FLAT_PATTERN)
    # the flat's name: its patch's file name in surfRelax
    patch_name = os.path.splitext(_example_data.find_name(surfrelax, REAL_FLAT_PATTERN))[0]
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    try:
        v = new_view()
        load_anat(v, flat_file, os.path.join(session_dir, "Anatomy"))
        view_set(v, "baseCoordMapPath", surfrelax)          # (the stored path is the NFS mount's)
        fv = VW.flat_viewer_command(v)
        assert isinstance(fv, VW.FlatViewer) and fv.ok and not fv.radius_flat
        assert fv.flat_name == patch_name and fv.view is v
        _check_view(fv, r.initial, "initial")
        for k, st in enumerate(as_list(r.steps)):
            label = f"step {k + 1} ({st.action} {st.name} {st.value})"
            fv.dialog_callback(dict(fv.params, **{str(st.name): str(st.value)}))
            assert fv.which == int(_num(st.whichSurface)), label
            assert fv.patch_coloring == int(_num(st.patchColoring)), label
            _check_view(fv, st, label)
            assert headless_ui.scenes[-1].scene.camera == fv.scene().camera, label   # as drawn
        fv.close()
    finally:
        close_session()
    assert not headless_ui.errors
