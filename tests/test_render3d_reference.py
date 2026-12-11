"""Plots > 3D Viewer (plot/render3d.py) against MATLAB's own renderIn3D, using
validation/reference_render3d.mat.

Run ``render3d_check`` in MATLAB first (validation/render3d_check.m); every test here skips while
the reference file is absent (suite 'render3d' of tests/_reference.py), and a part that failed in
MATLAB skips with MATLAB's error message. The reference holds what renderIn3D's figure held on
the example session -- ROI patches, the overlay patch, base slices or surfaces, lights, axes,
and the arrays it keeps in the figure -- after each of its controls was used. The same view is
built here and the same controls are used (renderIn3D's own colour scaling -- the default,
``colors='matlab'`` -- and ``fix_outside_voxels=False``: its voxel removal); the geometry is
compared in MATLAB's order (renderIn3D's unique/setdiff rows: the port sorts the same way), and
as sets where an order is not part of what is drawn. (If this MATLAB rejects renderIn3D's
``lighting phong``, render3d_check ran it as 'gouraud' -- ref.probe -- which changes nothing
recorded here.)

Differences checked to be deliberate (docs/differences.md, "3D Viewer (renderIn3D)"): a flat's
base image is drawn with its pixels centred on the flat's voxels (MATLAB's surface puts them half
a pixel off, without its last row and column); unticked, Show Base stays off when the view turns
(MATLAB's slices come back); the azimuth box works (MATLAB's fails in recent MATLAB).
"""

import os

import numpy as np
import pytest

import _example_data
from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.roi_coords import get_roi_coordinates
from mrpytools.core.validate import isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.plot import render3d as R
from mrpytools.plot import voxelmesh as VM
from mrpytools.plot.scene3d import ImagePlane, plane_corners

pytestmark = pytest.mark.matlab_reference("render3d")

#: the left Rad45 flat in the example session's Anatomy (found by the part of its name that is not
#: the subject's ID: tests/_example_data.py)
FLAT = "*_left_WM_Flat_77_44_114_Rad45.hdr"
ANAT = "anat01_mr_0050.nii"
TOL = 1e-6


@pytest.fixture(scope="module")
def ref():
    return reference("render3d")


def _part(x, *path):
    """A part of the reference; skip if MATLAB recorded an error for it or did not get there."""
    for p in path:
        if not isinstance(x, MatStruct) or p not in x:
            pytest.skip(f"render3d_check did not record {'.'.join(path)}")
        x = x[p]
    err = x.get("error") if isinstance(x, MatStruct) else None
    if not is_empty(err):
        pytest.skip(f"render3d_check's {'.'.join(path)} failed in MATLAB: {err}")
    return x


def _err(x, name):
    e = x.get(name) if isinstance(x, MatStruct) else None
    return "" if is_empty(e) else str(e)


@pytest.fixture
def mview(ref, session_dir, monkeypatch):
    """The view render3d_check builds: Averages scan 1 with its corAnal (in memory), lV1 of
    mrLastView.mat and MATLAB's three synthetic ROIs, and the bases anat01_mr_0050, the left flat
    (rotated by 30) and mrLastView.mat's left surface."""
    from mrpytools.io.session import load_analysis_file
    for name, value in ref.prefs.items():
        if not is_empty(value) and name != "graphWindow":
            prefs.set_pref(name, value)
    path = os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")
    if os.path.getsize(path) != int(ref.corAnalFile.bytes):
        pytest.skip("Averages/corAnal/corAnal.mat is not the file render3d_check read (its size "
                    "changed): run render3d_check again")
    flat_file = _example_data.find_name(os.path.join(session_dir, "Anatomy"), FLAT)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(path))
    view_set(v, "curOverlay", 1)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    for roi in as_list(ref.syntheticROIs):
        view_set(v, "newROI", isroi(roi)[1])
    view_set(v, "currentROI", 1)
    view_set(v, "showROIs", "all")
    bases = {}
    load_anat(v, ANAT, os.path.join(session_dir, "Anatomy"))
    bases["vol"] = int(view_get(v, "currentBase"))
    load_anat(v, flat_file, os.path.join(session_dir, "Anatomy"))
    bases["flat"] = int(view_get(v, "currentBase"))
    view_set(v, "rotate", 30)
    view_set(v, "newBase", as_list(lv["view"].baseVolumes)[0])
    bases["surf"] = int(view_get(v, "currentBase"))
    yield v, bases
    R._OPEN.clear()
    close_session()


def _same_numbers(a, b) -> bool:
    if is_empty(a) or is_empty(b):
        return is_empty(a) and is_empty(b)
    return bool(np.allclose(np.ravel(np.asarray(a, dtype=float)),
                            np.ravel(np.asarray(b, dtype=float))))


def _figure(v, info):
    """renderIn3D on the view, after checking that the view is the one MATLAB had."""
    assert str(view_get(v, "baseName")) == str(info.baseName)
    assert _same_numbers(view_get(v, "corticalDepth"), info.corticalDepth)
    assert _same_numbers(view_get(v, "rotate"), info.rotate)
    b2s = view_get(v, "base2scan")
    if not is_empty(info.base2scan) and int(np.ravel(info.baseType)[0]) != 1:
        assert np.allclose(b2s, info.base2scan, atol=1e-9)
    fig = R.render_in_3d(v, show=True, fix_outside_voxels=False)
    assert fig is not None
    assert [int(r.number) for r in fig.d.rois] == [int(x) for x in np.ravel(info.visibleROIs)]
    return fig


# ----------------------------------------------------------------------------------------------
# comparisons
# ----------------------------------------------------------------------------------------------
def _segments(x, y, z) -> np.ndarray:
    """MATLAB's 2 x n edge patch data as n x 2 x 3 point pairs."""
    x, y, z = (np.asarray(a, dtype=float).reshape(2, -1, order="F") for a in (x, y, z))
    return np.stack([np.stack([x[0], y[0], z[0]], axis=1), np.stack([x[1], y[1], z[1]], axis=1)],
                    axis=1)


def _quads(x, y, z) -> np.ndarray:
    """MATLAB's 4 x n face patch data as n x 4 x 3 corners."""
    x, y, z = (np.asarray(a, dtype=float).reshape(4, -1, order="F") for a in (x, y, z))
    return np.stack([x.T, y.T, z.T], axis=2)


def _same_rows(a, b, what, tol=TOL):
    """``a`` and ``b`` (n x ...) equal in order; on failure, say how many rows differ and
    whether they are the same set."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{what}: shape {a.shape} (Python) vs {b.shape} (MATLAB)"
    if not np.allclose(a, b, atol=tol, rtol=0, equal_nan=True):
        bad = ~np.all(np.isclose(a, b, atol=tol, rtol=0, equal_nan=True).reshape(len(a), -1),
                      axis=1)
        ka = {tuple(np.round(r.ravel(), 6)) for r in a}
        kb = {tuple(np.round(r.ravel(), 6)) for r in b}
        first = int(np.flatnonzero(bad)[0])
        pytest.fail(f"{what}: {int(bad.sum())} of {len(a)} rows differ (first at {first}); "
                    f"as sets: {len(ka - kb)} only in Python, {len(kb - ka)} only in MATLAB")


def _check_rois(fig, harvest, mode, what):
    """Each ROI patch's data against the ROI's Perimeter / Grid edges or Opaque faces."""
    x, y, z = as_list(harvest.x), as_list(harvest.y), as_list(harvest.z)
    assert len(x) == len(fig.d.rois), what
    for k, roi in enumerate(fig.d.rois):
        if roi.empty:
            continue
        if mode == "Opaque":
            ours, theirs = roi.faces, _quads(x[k], y[k], z[k])
            _same_rows(ours, theirs, f"{what} {roi.name} faces")
            owners_vox = VM.voxel_face_owners(roi.coords, VM.make_cube_faces(roi.coords,
                                                                               opaque=True)[0])
            inside = VM.convert_to_base(owners_vox, fig.d.base2scan)
            for q in (ours, theirs):
                vol = VM.enclosed_volume(q, VM.outward_normals(q, inside))
                det = 1.0 if fig.d.base2scan is None else abs(np.linalg.det(
                    np.linalg.inv(fig.d.base2scan)[:3, :3]))
                assert vol == pytest.approx(roi.coords.shape[1] * det, rel=1e-9)
            assert VM.quad_areas(ours).sum() == pytest.approx(VM.quad_areas(theirs).sum(),
                                                              rel=1e-12)
        else:
            pts = roi.perimeter if mode == "Perimeter" else roi.grid
            _same_rows(pts.reshape(-1, 2, 3), _segments(x[k], y[k], z[k]),
                       f"{what} {roi.name} {mode}")


def _check_overlay(fig, harvest, what):
    """The overlay patch: its faces' corners, colours and alphas (in MATLAB's order), and the
    arrays behind it."""
    corners, rgb, alphas = fig.cubes
    if "vertices" not in harvest or is_empty(harvest.get("vertices")):
        assert len(corners) == 0, f"{what}: MATLAB drew no overlay cube, Python {len(corners)}"
        return
    verts = np.asarray(harvest.vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(harvest.faces, dtype=np.int64).reshape(-1, 4) - 1
    theirs = verts[faces]
    _same_rows(corners, theirs, f"{what} cube faces")
    _same_rows(rgb, np.asarray(harvest.cdata, dtype=float).reshape(-1, 3),
               f"{what} cube colours", tol=1e-12)
    assert np.allclose(alphas, np.ravel(np.asarray(harvest.alpha, dtype=float)), atol=1e-12), \
        f"{what}: cube alphas"


def _check_overlay_arrays(fig, harvest, what):
    ov = fig.d.overlay
    d = harvest.d
    n = ov.n
    _same_rows(ov.scan_coords.T, np.asarray(d.overlayScanCoords, dtype=float).reshape(3, -1).T,
               f"{what} overlayScanCoords", tol=0)
    data = np.asarray(d.overlayData, dtype=float).reshape(len(ov.data), -1, order="F")[:, :n]
    assert np.allclose(ov.data, data, atol=1e-12, equal_nan=True), f"{what}: overlayData"
    rgb = np.asarray(d.overlayRGB, dtype=float).reshape(len(ov.data), 3, -1, order="F")[:, :, :n]
    assert np.allclose(ov.rgb, rgb, atol=1e-12, equal_nan=True), f"{what}: overlayRGB"
    assert np.array_equal(ov.all_rois_index + 1, np.ravel(np.asarray(d.overlayAllRoisIndex)))
    for k, idx in enumerate(as_list(d.overlayRoiIndex)):
        assert np.array_equal(ov.roi_index[k] + 1, np.ravel(np.asarray(idx, dtype=np.int64))), \
            f"{what}: overlayRoiIndex{{{k + 1}}}"
    clip = np.asarray(d.overlayClip, dtype=float).reshape(n, 2)
    assert np.allclose(ov.clip, clip, atol=0), f"{what}: overlayClip"


def _visible_slices(harvest):
    out = {}
    for b in as_list(harvest.slices):
        if int(b.valid):
            out[(int(b.dim), int(b.side))] = str(b.visible) == "on"
    return out


def _our_slices(fig):
    shown = {it.tag for it in fig.scene().items if isinstance(it, ImagePlane)}
    return {k: f"base:{k[0]}:{k[1]}" in shown for k in fig.d.planes}


# ----------------------------------------------------------------------------------------------
# the view
# ----------------------------------------------------------------------------------------------
def test_roi_scan_coordinates_and_visible_rois(ref, mview):
    """The four ROIs' scan voxels (getROICoordinates) and the visible ROIs' order."""
    v, _ = mview
    assert [str(n) for n in as_list(ref.roiNames)] == list(view_get(v, "roiNames"))
    for r, coords in enumerate(as_list(ref.roiScanCoords), 1):
        ours = get_roi_coordinates(v, r)[0]
        assert np.array_equal(ours, np.asarray(coords, dtype=float).reshape(3, -1)), r
    assert [int(x) for x in np.ravel(view_get(v, "visibleROIs"))] == \
        [int(x) for x in np.ravel(ref.visibleROIs)]


# ----------------------------------------------------------------------------------------------
# A: the volume base
# ----------------------------------------------------------------------------------------------
def test_volume_rois_perimeter_grid_opaque(ref, mview):
    """Each ROI's Perimeter and Grid edges and Opaque faces, in base coordinates, in MATLAB's
    order; the faces enclose the ROI's voxels (times |det| of the transform)."""
    v, bases = mview
    A = _part(ref, "volume")
    view_set(v, "curBase", bases["vol"])
    fig = _figure(v, A)
    _check_rois(fig, _part(A, "initial", "rois"), "Perimeter", "volume")
    _check_rois(fig, _part(A, "grid"), "Grid", "volume")
    _check_rois(fig, _part(A, "opaque"), "Opaque", "volume")


def test_volume_overlay_and_its_controls(ref, mview):
    """The overlay cubes at the start ('Show all voxels', alpha 1: opaque), restricted to all
    ROIs, to the ROIs chosen in the list (1 and 3), with alpha 0.5 (shared faces once: the first,
    the lower alpha) and with the min clip at 0.4 -- and renderIn3D's arrays."""
    v, bases = mview
    A = _part(ref, "volume")
    view_set(v, "curBase", bases["vol"])
    fig = _figure(v, A)
    _check_overlay_arrays(fig, _part(A, "initial", "overlay"), "volume")
    _check_overlay(fig, _part(A, "initial", "overlay"), "volume initial")
    fig.dialog_callback(dict(fig.params, overlayRoiMode="Restrict to all ROIs"))
    _check_overlay(fig, _part(A, "allRois"), "volume all ROIs")
    chosen = [1, 3]                     # render3d_check: set(d.hRoiList, 'Value', [1 3])
    off = {label: 0 for k, label in enumerate(fig.roi_labels) if k + 1 not in chosen}
    fig.dialog_callback(dict(fig.params, **off))
    vis = [str(s) for s in as_list(_part(A, "roiList").visible)]
    assert vis == ["on" if k + 1 in chosen else "off" for k in range(len(fig.d.rois))]
    assert [k + 1 for k, on in enumerate(fig.roi_selected) if on] == chosen
    fig.dialog_callback(dict(fig.params, overlayRoiMode="Restrict to selected ROIs"))
    _check_overlay(fig, _part(A, "selectedRois"), "volume selected ROIs")
    fig.dialog_callback(dict(fig.params, **{label: 1 for label in fig.roi_labels}))
    fig.dialog_callback(dict(fig.params, overlayRoiMode="Show all voxels"))
    fig.dialog_callback(dict(fig.params, overlayAlpha=0.5))
    _check_overlay(fig, _part(A, "alpha"), "volume alpha 0.5")
    fig.dialog_callback(dict(fig.params, overlayAlpha=1.0))
    fig.dialog_callback(dict(fig.params, overlayMin=0.4))
    _check_overlay(fig, _part(A, "clip"), "volume min 0.4")


def test_volume_base_slices_axes_and_lights(ref, mview):
    """The six slices (their colours: MATLAB's CData without its added row and column; their
    corners: its surface's), which are shown at the start, after a turn of the view and after
    Reverse X Axis; the axes (daspect, XDir, view(3), axis tight limits), the figure's name and
    the two camlights' directions."""
    v, bases = mview
    A = _part(ref, "volume")
    view_set(v, "curBase", bases["vol"])
    fig = _figure(v, A)
    h = _part(A, "initial", "axes")
    for b in as_list(h.slices):
        p = fig.d.planes[(int(b.dim), int(b.side))]
        cdata = np.asarray(b.cdata, dtype=float)
        assert np.array_equal(p.rgb, cdata[:-1, :-1]), (b.dim, b.side)
        x, y, z = (np.asarray(a, dtype=float) for a in (b.x, b.y, b.z))
        theirs = np.array([[a[0, 0], a[0, -1], a[-1, -1], a[-1, 0]] for a in (x, y, z)]).T
        ours = plane_corners(ImagePlane(p.rgb, transform=p.transform))
        assert {tuple(np.round(c, 9)) for c in ours} == {tuple(np.round(c, 9)) for c in theirs}
    assert _our_slices(fig) == _visible_slices(h)
    assert np.allclose(np.ravel(h.view), [-37.5, 30]) and str(h.xdir) == "reverse"
    dar = np.ravel(np.asarray(h.daspect, dtype=float))
    assert np.allclose(dar / dar[0], np.asarray(fig._aspect()) / fig._aspect()[0])
    lim = np.array([np.ravel(h.xlim), np.ravel(h.ylim), np.ravel(h.zlim)])
    assert np.allclose(np.asarray(fig.limits), lim, atol=1e-6)
    assert str(h.name).startswith("RenderRois3D - ") and str(h.name).endswith(" - corAnal")
    assert fig.d.name.endswith(" - corAnal")
    # the lights: their directions from the target, in the window's frame (scaled, x mirrored)
    pos = np.asarray(h.lightPositions, dtype=float).reshape(-1, 3)
    target = np.ravel(np.asarray(h.cameraTarget, dtype=float))
    theirs = [((p - target) / dar) * [-1, 1, 1] for p in pos]
    theirs = [t / np.linalg.norm(t) for t in theirs]
    for ours in fig._lights:
        assert min(np.linalg.norm(ours - t) for t in theirs) < 1e-6, (ours, theirs)
    # a turn of the view as rotate3d makes it, then Reverse X Axis
    fig.handle.camera_moved(50.4, -20.6)
    turned = _part(A, "turn")
    assert np.allclose(np.ravel(turned.sliders), [50, -21])
    assert (fig.params["azimuth"], fig.params["elevation"]) == (50.0, -21.0)
    assert _our_slices(fig) == _visible_slices(turned)
    fig.dialog_callback(dict(fig.params, reverseX=0))
    rev = _part(A, "reverse")
    assert str(rev.xdir) == "normal" and _our_slices(fig) == _visible_slices(rev)
    # Show Base off: MATLAB's next turn shows slices again (setBaseVisibility ignores the box);
    # the port keeps them hidden (docs/differences.md)
    fig.dialog_callback(dict(fig.params, showBase=0))
    assert not any(_visible_slices(_part(A, "hideBase")).values())
    assert not any(_our_slices(fig).values())
    fig.handle.camera_moved(120, 10)
    sides = R.base_visibility(120, 10, False)
    assert _visible_slices(_part(A, "hideTurn")) == {k: sides[k[0]] == k[1] for k in fig.d.planes}
    assert not any(_our_slices(fig).values())
    # MATLAB's azimuth box (a uicontrol) fails in recent MATLAB: changeView tests isnumeric
    if _err(A, "azimuthBoxError"):
        fig.dialog_callback(dict(fig.params, azimuth=10.0))
        assert fig.camera.azimuth == 10.0


# ----------------------------------------------------------------------------------------------
# B: two overlays blended; C: an alpha overlay
# ----------------------------------------------------------------------------------------------
def test_two_overlays_blended(ref, mview):
    """co and ph: the premultiplied blend, then alpha 0.5, then ph alone (chosen in the list)."""
    v, bases = mview
    B = _part(ref, "blend")
    view_set(v, "curBase", bases["vol"])
    view_set(v, "curOverlay", [1, 3])
    fig = _figure(v, B)
    _check_overlay_arrays(fig, _part(B, "initial"), "blend")
    _check_overlay(fig, _part(B, "initial"), "blend initial")
    fig.dialog_callback(dict(fig.params, overlayAlpha=0.5))
    _check_overlay(fig, _part(B, "alpha"), "blend alpha 0.5")
    fig.dialog_callback(dict(fig.params, **{fig.overlay_labels[0]: 0}))
    _check_overlay(fig, _part(B, "second"), "blend ph only")


def test_alpha_overlay(ref, mview):
    """co with ph as its alpha overlay (scaled by ph's clip, renderIn3D's): the cubes with their
    alphas, 'Use Alpha Overlay' off, and the alpha overlay's min clip at 3."""
    v, bases = mview
    C = _part(ref, "alphaOverlay")
    view_set(v, "curBase", bases["vol"])
    view_set(v, "alphaOverlay", 3, 1)
    assert str(view_get(v, "alphaOverlay", 1)) == str(C.alphaOverlay)
    fig = _figure(v, C)
    ini = _part(C, "initial")
    _check_overlay_arrays(fig, ini, "alpha overlay")
    alpha = np.asarray(ini.d.overlayAlpha, dtype=float).reshape(len(fig.d.overlay.data), -1,
                                                                order="F")[:, :1]
    assert np.allclose(fig.d.overlay.alpha, alpha, atol=1e-12)
    _check_overlay(fig, ini, "alpha overlay initial")
    if "noAlpha" in C:
        fig.dialog_callback(dict(fig.params, useAlphaOverlay=0))
        _check_overlay(fig, _part(C, "noAlpha"), "alpha overlay unused")
        fig.dialog_callback(dict(fig.params, useAlphaOverlay=1))
    if "alphaClip" in C:
        fig.dialog_callback(dict(fig.params, alphaOverlayMin=3.0))
        _check_overlay(fig, _part(C, "alphaClip"), "alpha overlay min 3")


def test_set_range_to_max_alpha_overlay(ref, mview):
    """co with amp -- made setRangeToMax -- as its alpha overlay (render3d_check's part D), on the
    anatomy and on the flat: renderIn3D narrows amp's range to its values over the whole scan
    (the whole flat map at the depth shown) before it keeps the box's voxels -- the alphas of
    the voxels kept, and the cubes."""
    from mrpytools.core.viewset_analysis import _set_overlay_field
    v, bases = mview
    D = _part(ref, "rangeToMax")
    view_set(v, "alphaOverlay", 2, 1)
    _set_overlay_field(v, view_get(v, "currentAnalysis"), 2, "colormapType", "setRangeToMax")
    assert str(view_get(v, "alphaOverlay", 1)) == str(D.alphaOverlay)
    assert str(view_get(v, "overlayCtype", 2)) == str(D.alphaOverlayCtype) == "setRangeToMax"
    compared = []
    for what, base, part in (("volume", "vol", D), ("flat", "flat", D.get("flat"))):
        # (a flat's figure is drawn whole before renderIn3D fails in setBaseVisibility: look at
        # what was recorded, not at that error)
        ini = part.get("initial") if isinstance(part, MatStruct) else None
        if not isinstance(ini, MatStruct) or not is_empty(ini.get("error")) or "d" not in ini:
            continue
        view_set(v, "curBase", bases[base])
        fig = _figure(v, part)
        _check_overlay_arrays(fig, ini, f"setRangeToMax alpha overlay ({what})")
        alpha = np.asarray(ini.d.overlayAlpha, dtype=float).reshape(len(fig.d.overlay.data), -1,
                                                                    order="F")[:, :1]
        assert np.allclose(fig.d.overlay.alpha, alpha, atol=1e-12), what
        _check_overlay(fig, ini, f"setRangeToMax alpha overlay ({what})")
        fig.close()
        compared.append(what)
    if not compared:
        pytest.skip("render3d_check recorded no setRangeToMax alpha-overlay figure")


# ----------------------------------------------------------------------------------------------
# F: the flat base; S: the surface base
# ----------------------------------------------------------------------------------------------
def test_flat_base(ref, mview):
    """The left flat, rotated by 30: lV1's flat voxels (Perimeter, Opaque), the overlay cubes in
    flat space, the image below and above (its colours; placed on the voxels, where MATLAB's
    surface is half a pixel off). MATLAB's setBaseVisibility fails on a flat (no side slices):
    the port shows the slice on the far side."""
    v, bases = mview
    if "flat" not in ref:
        pytest.skip("render3d_check did not record flat")
    F = ref.flat                    # (its error, if any, is setBaseVisibility's, after drawing)
    if not isinstance(F.get("initial"), MatStruct) or not is_empty(F.initial.get("error")):
        pytest.skip(f"render3d_check drew no flat figure: {_err(F, 'error')}")
    view_set(v, "curBase", bases["flat"])
    fig = _figure(v, F)
    assert fig.d.base2scan is None
    ini = F.initial
    if "rois" in ini:
        _check_rois(fig, ini.rois, "Perimeter", "flat")
    if "opaque" in F and not _err(F, "opaqueError"):
        _check_rois(fig, F.opaque, "Opaque", "flat")
    if "overlay" in ini and "d" in ini.overlay:
        _check_overlay_arrays(fig, ini.overlay, "flat")
        _check_overlay(fig, ini.overlay, "flat")
    if "axes" in ini:
        for b in as_list(ini.axes.slices):
            if not int(b.valid):
                continue
            p = fig.d.planes[(int(b.dim), int(b.side))]
            assert np.array_equal(p.rgb, np.asarray(b.cdata, dtype=float)), (b.dim, b.side)
            z = np.asarray(b.z, dtype=float)
            assert np.allclose((p.transform @ [1, 1, 0, 1])[2], z[0, 0])
            x = np.asarray(b.x, dtype=float)
            assert (p.transform @ [1, 1, 0, 1])[0] == x[0, 0]      # the same first voxel
    assert any(isinstance(i, ImagePlane) for i in fig.scene().items)


def test_surface_base(ref, mview):
    """The left surface: the inner and outer surfaces in the box at the view's depths (vertices,
    triangles, colours), the inner one moved to depth 0.2, the outer's alpha 0.5."""
    v, bases = mview
    S = _part(ref, "surface")
    view_set(v, "curBase", bases["surf"])
    fig = _figure(v, S)
    s = fig.d.surfaces
    surfaces = _part(S, "initial", "surfaces")

    def check(harvest, which, depth, alpha):
        p = harvest[which]
        verts = np.asarray(p.vertices, dtype=float).reshape(-1, 3)
        assert np.allclose(s.inner + depth * (s.outer - s.inner), verts, atol=1e-9), which
        assert np.array_equal(s.faces + 1, np.asarray(p.faces, dtype=np.int64).reshape(-1, 3))
        assert np.allclose(s.rgb, np.asarray(p.cdata, dtype=float).reshape(-1, 3), atol=1e-12)
        assert float(np.ravel(p.alpha)[0]) == pytest.approx(alpha)
        item = fig.scene().item("surface:" + ("inner" if which == "InnerSurface" else "outer"))
        assert np.allclose(item.vertices, verts, atol=1e-9) and item.alpha == pytest.approx(alpha)
    check(surfaces, "InnerSurface", s.depth[0], 1.0)
    check(surfaces, "OuterSurface", s.depth[1], 1.0)
    if "innerDepth" in S:
        fig.dialog_callback(dict(fig.params, innerDepth=0.2))
        check(_part(S, "innerDepth"), "InnerSurface", 0.2, 1.0)
        fig.dialog_callback(dict(fig.params, outerAlpha=0.5))
        check(_part(S, "outerAlpha"), "OuterSurface", s.depth[1], 0.5)
    _check_rois(fig, _part(S, "initial", "rois"), "Perimeter", "surface")
    _check_overlay(fig, _part(S, "initial", "overlay"), "surface")
