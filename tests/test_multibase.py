"""Tests for render/multibase.py (getBaseSurface and the multiDisplay bases of refreshMLRDisplay.m,
:168-181 and :598-625) and for what render/display.py's refresh_display now returns besides the
image: altBases, alpha, the colour bar MATLAB ends up showing, and the surface contours of the
volume images it draws."""

import os

import numpy as np
import pytest

import _example_data
from _session_factory import make_session
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list
from mrpytools.render import multibase as MB
from mrpytools.render import surfcontours as SC
from mrpytools.render.display import refresh_display
from test_surfcontours import CENTRE, octahedron, surface_base, volume_base

SWAP = [1, 0, 2]


@pytest.fixture
def bases(tmp_path):
    """Base 1: a 20 x 24 x 16 volume (1 mm); base 2: surface 's1' in its frame (WM octahedron of
    radius 4, GM of radius 6, display surfaces of radius 4 and 8); base 3: surface 's2' with 2 mm
    voxels (its voxel p is the volume's 2p - 1), WM radius 1, GM radius 2 about (3, 3, 3)."""
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    view_set(v, "newBase", volume_base())
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    disp_out, _ = octahedron(radius=8.0)
    view_set(v, "newBase", surface_base("s1", wm, gm, tris, outer_vtcs=disp_out))
    wm2, _ = octahedron((3.0, 3.0, 3.0), radius=1.0)
    gm2, _ = octahedron((3.0, 3.0, 3.0), radius=2.0)
    view_set(v, "newBase", surface_base("s2", wm2, gm2, tris, sform=np.diag([2.0, 2.0, 2.0, 1.0]),
                                        vox=(2.0, 2.0, 2.0)))
    view_set(v, "curBase", 1)
    yield v
    close_session()


# ----------------------------------------------------------------------------------------------
# get_base_surface
# ----------------------------------------------------------------------------------------------
def test_current_base_is_viewget_basesurface(bases):
    v = bases
    view_set(v, "curBase", 2)
    s = MB.get_base_surface(v, 2)
    ref = view_get(v, "baseSurface", 2)
    assert s.vtcs is ref.vtcs and s.tris is ref.tris
    # the display surfaces (innerVtcs / outerVtcs) at depth 0.5, x and y swapped
    wm, _ = octahedron(radius=4.0)
    out, _ = octahedron(radius=8.0)
    np.testing.assert_allclose(s.vtcs, (wm + 0.5 * (out - wm))[:, SWAP])


def test_same_anatomy_keeps_the_vertices(bases):
    """base2base the identity (round(inv(base2base)*1e5)/1e5 == eye(4)): baseSurfaceCoords as is
    -- the anatomical coordinates (innerCoords/outerCoords) at the base's depth, swapped."""
    v = bases                                        # current: the volume, same frame as s1
    s = MB.get_base_surface(v, 2)
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    np.testing.assert_array_equal(s.vtcs, (wm + 0.5 * (gm - wm))[:, SWAP])
    assert s.tris is view_get(v, "baseVolume", 2).coordMap.tris
    # a base2base within 1e-5 of the identity counts as the identity
    b = view_get(v, "baseVolume", 2).copy(deep=False)
    sform = np.eye(4)
    sform[0, 3] = 4e-6
    b.hdr = MatStruct(sform44=sform, qform44=sform.copy(), sform_code=1.0, qform_code=1.0,
                      pixdim=b.hdr.pixdim)
    v.s.baseVolumes[1] = b
    np.testing.assert_array_equal(MB.get_base_surface(v, 2).vtcs, s.vtcs)


def test_other_frame_is_transformed_by_swapped_inverse_base2base(bases):
    v = bases
    s = MB.get_base_surface(v, 3)
    coords = view_get(v, "baseSurfaceCoords", 3)
    # surface voxel p is volume voxel 2p - 1 (swapXY*inv(base2base)*swapXY on swapped coords)
    np.testing.assert_allclose(s.vtcs, 2 * coords.vtcs - 1, rtol=0, atol=1e-12)
    # from the geometry alone: s2 at depth 0.5 is the octahedron of radius 1.5 about its voxel
    # (3, 3, 3), i.e. of radius 3 about the volume's voxel (5, 5, 5), x and y swapped
    mid, _ = octahedron((5.0, 5.0, 5.0), radius=3.0)
    np.testing.assert_allclose(s.vtcs, mid[:, SWAP], rtol=0, atol=1e-12)


def test_the_frame_change_acts_on_unswapped_coordinates(bases):
    """swapXY*inv(base2base)*swapXY: the transform acts on (dim 1, dim 2, dim 3) although the
    vertices are stored (dim 2, dim 1, dim 3). A surface whose frame is shifted 5 mm along x
    (the volume's dim 1, 1 mm voxels): its vertices move by 5 in their second column."""
    v = bases
    b = view_get(v, "baseVolume", 2).copy(deep=False)
    sform = np.eye(4)
    sform[0, 3] = 5.0
    b.hdr = MatStruct(sform44=sform, qform44=sform.copy(), sform_code=1.0, qform_code=1.0,
                      pixdim=b.hdr.pixdim)
    v.s.baseVolumes[1] = b
    s = MB.get_base_surface(v, 2)
    coords = view_get(v, "baseSurfaceCoords", 2).vtcs
    np.testing.assert_allclose(s.vtcs, coords + [0.0, 5.0, 0.0], rtol=0, atol=1e-12)


def test_singular_base2base_draws_nothing_with_matlabs_warning(bases, headless_ui):
    """MATLAB's inv of a singular base2base warns and returns Inf: every vertex non-finite,
    nothing drawn. numpy's inv raises -- which stopped the redraw. Here: the warning and NaN
    vertices, and the redraw goes on. Two ways there: the current volume's sform singular (the
    inverse in getBaseSurface), and the alt surface's (viewGet base2base inverts its base2mag)."""
    v = bases
    view_set(v, "baseMultiDisplay", 1, 3)
    view_set(v, "baseMultiAxis", 1)
    view_set(v, "curCoords", [CENTRE[0] + 1, CENTRE[1] + 1, CENTRE[2] + 1])

    def with_hdr(b, hdr):
        b = view_get(v, "baseVolume", b).copy(deep=False)
        b.hdr = hdr
        return b

    good = view_get(v, "baseVolume", 1).hdr
    flat = np.diag([1.0, 1.0, 0.0, 1.0])
    singular = MatStruct(sform44=flat, qform44=flat.copy(),
                         sform_code=1.0, qform_code=1.0, pixdim=good.pixdim)
    v.s.baseVolumes[0] = with_hdr(1, singular)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(view_get(v, "base2base", 3))                # what crashed the redraw
    out = refresh_display(v)
    alt, = out.altBases
    assert alt.surface.vtcs.shape == (6, 3) and np.all(np.isnan(alt.surface.vtcs))
    assert alt.surface.tris is view_get(v, "baseVolume", 3).coordMap.tris
    warning = [m for m in headless_ui.messages if "singular" in m]
    assert warning and "getBaseSurface" in warning[-1]
    n = len(warning)
    refresh_display(v)                                            # memoised, warned again
    assert len([m for m in headless_ui.messages if "singular" in m]) == n + 1
    # the alt surface's own sform singular (and a contour surface): no crash, nothing drawn
    v.s.baseVolumes[0] = with_hdr(1, good)
    v.s.baseVolumes[2] = with_hdr(3, singular)
    view_set(v, "baseMultiDisplayContours", 1, 3)
    b2b = view_get(v, "base2base", 3)              # MATLAB's inv: a warning and Inf(4)
    assert b2b.shape == (4, 4) and not np.any(np.isfinite(b2b))
    out = refresh_display(v)
    assert np.all(np.isnan(out.altBases[0].surface.vtcs))
    assert [p.surfaceContours for p in out.parts] == [[], [], []]


@pytest.fixture
def ramp(tmp_path):
    """The bases of ``bases`` on a scan that holds both surfaces (12 x 14 x 8 voxels of 2 mm), with
    one overlay -- setRangeToMax -- whose values grow along the scan's first dimension (1 to 12):
    the two surfaces take their colour ranges over different values. Current base: s1."""
    v = make_session(str(tmp_path / "s"), [np.zeros((12, 14, 8, 5), np.float32)],
                     pix=(2.0, 2.0, 2.0))
    view_set(v, "newBase", volume_base())
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    view_set(v, "newBase", surface_base("s1", wm, gm, tris))
    wm2, _ = octahedron((3.0, 3.0, 3.0), radius=1.0)
    gm2, _ = octahedron((3.0, 3.0, 3.0), radius=2.0)
    view_set(v, "newBase", surface_base("s2", wm2, gm2, tris, sform=np.diag([2.0, 2.0, 2.0, 1.0]),
                                        vox=(2.0, 2.0, 2.0)))
    data = np.empty((1, 1), dtype=object)
    data[0, 0] = np.broadcast_to(np.arange(1.0, 13.0)[:, None, None], (12, 14, 8)).copy()
    ov = isoverlay(MatStruct(groupName="Raw", name="ramp", params=MatStruct(), data=data,
                             range=np.array([[0.0, 20.0]]), clip=np.array([[0.0, 20.0]]),
                             colormapType="setRangeToMax", alphaOverlay=None))[1]
    an = isanalysis(MatStruct(name="ramp", groupName="Raw", type="ramp", params=MatStruct(),
                              overlays=MatStructArray([ov]), curOverlay=1.0))[1]
    v.s.analyses = [an]
    v.s.curAnalysis = 1.0
    v.s.loadedAnalyses = [[an]]
    view_set(v, "curBase", 2)
    yield v
    close_session()


def test_colour_bar_of_a_set_range_to_max_overlay_is_the_current_bases(ramp, monkeypatch):
    """With a setRangeToMax overlay each base is coloured with the range of its own vertices'
    values. MATLAB then leaves the last multiDisplay base's colour bar on screen -- numbers that
    are not the ones the current surface is coloured with. The colour bar shown here is the
    current base's: the range its colours were made with. matlab_colorbar=True (or the module's
    MATLAB_COLORBAR) gives MATLAB's."""
    from mrpytools.render import display
    v = ramp
    view_set(v, "baseMultiDisplay", 1, 3)
    out = refresh_display(v)
    own, other = np.ravel(out.overlays.colorRange), np.ravel(out.altBases[0].overlays.colorRange)
    # s1 lies over larger values of the ramp than s2: different ranges, each within 1-12
    assert other[1] < own[1] and 1.0 <= other[0] < own[0] < own[1] <= 12.0
    np.testing.assert_array_equal(np.ravel(out.colorbarRange), own)
    assert out.colorbarCmap is out.cmap
    matlab = refresh_display(v, matlab_colorbar=True)
    np.testing.assert_array_equal(np.ravel(matlab.colorbarRange), other)
    monkeypatch.setattr(display, "MATLAB_COLORBAR", True)
    np.testing.assert_array_equal(np.ravel(refresh_display(v).colorbarRange), other)


def test_alt_surface_vertices_are_memoised(bases):
    v = bases
    a = MB.get_base_surface(v, 3)
    assert MB.get_base_surface(v, 3).vtcs is a.vtcs           # nothing changed: the same array
    view_set(v, "corticalDepth", 0.0, 3)                       # its depth
    b = MB.get_base_surface(v, 3)
    assert b.vtcs is not a.vtcs
    wm2, _ = octahedron((3.0, 3.0, 3.0), radius=1.0)
    np.testing.assert_allclose(b.vtcs, (2 * wm2 - 1)[:, SWAP], atol=1e-12)
    view_set(v, "curBase", 2)                                  # another current base, same frame:
    assert MB.get_base_surface(v, 3).vtcs is b.vtcs            # the same base2base, the same array


def test_no_base2base_keeps_the_vertices_with_matlabs_message(bases, headless_ui):
    v = bases
    b = view_get(v, "baseVolume", 3).copy(deep=False)
    # no sform (sform_code 0 would take the current base's qform: MATLAB's quirk)
    b.hdr = MatStruct(sform44=None, sform_code=1.0, qform44=None, pixdim=b.hdr.pixdim)
    v.s.baseVolumes[2] = b
    view_set(v, "curBase", 3)
    view_set(v, "curBase", 1)
    assert view_get(v, "base2base", 3) is None
    s = MB.get_base_surface(v, 3)
    np.testing.assert_array_equal(s.vtcs, view_get(v, "baseSurfaceCoords", 3).vtcs)
    assert any("(refreshMLRDisplay:getBaseSurface) Could not compute base2base xform" in m
               for m in headless_ui.messages)


# ----------------------------------------------------------------------------------------------
# multi_display_bases
# ----------------------------------------------------------------------------------------------
def test_alt_bases_only_for_surfaces_and_multi_axis_volumes(bases):
    v = bases
    view_set(v, "baseMultiDisplay", 1, 2)
    view_set(v, "baseMultiDisplay", 1, 3)
    assert MB.multi_display_bases(v) == []                    # a volume in the single-axis view
    view_set(v, "baseMultiAxis", 1)
    assert [a.baseNum for a in MB.multi_display_bases(v)] == [2, 3]
    view_set(v, "baseMultiAxis", 2)
    assert [a.baseNum for a in MB.multi_display_bases(v)] == [2, 3]
    view_set(v, "baseMultiAxis", 0)
    view_set(v, "curBase", 2)                                 # a surface: the others
    assert [a.name for a in MB.multi_display_bases(v)] == ["s2"]
    view_set(v, "baseMultiDisplay", 0, 3)
    assert MB.multi_display_bases(v) == []
    assert MB.multi_display_bases(v, 2, base_type=1.0) == []  # a flat: none


def test_alt_base_fields(bases):
    v = bases
    view_set(v, "baseMultiDisplay", 1, 3)
    view_set(v, "baseAlpha", 0.3, 3)
    view_set(v, "curBase", 2)
    alt, = MB.multi_display_bases(v)
    assert alt.baseNum == 3 and alt.name == "s2" and alt.alpha == 0.3
    assert alt.img.shape == (1, 6, 3)
    assert alt.surface.vtcs is MB.get_base_surface(v, 3).vtcs
    np.testing.assert_array_equal(alt.cmap, alt.base.cmap)    # no overlay: the base's gray
    np.testing.assert_array_equal(alt.cbarRange, alt.base.clip)


# ----------------------------------------------------------------------------------------------
# refresh_display
# ----------------------------------------------------------------------------------------------
def test_refresh_display_surface_with_alt_base_and_colour_bar(bases):
    v = bases
    view_set(v, "curBase", 2)
    view_set(v, "baseAlpha", 0.7, 2)
    out = refresh_display(v)
    assert out.altBases == [] and out.alpha == 0.7
    assert out.colorbarCmap is out.cmap and out.colorbarRange is out.cbarRange
    assert out.surfaceContours == []
    view_set(v, "baseMultiDisplay", 1, 3)
    view_set(v, "baseMax", 0.25, 3)                           # s2's clip: its own colour range
    out = refresh_display(v)
    assert [a.name for a in out.altBases] == ["s2"]
    np.testing.assert_array_equal(out.altBases[0].cbarRange, view_get(v, "baseClip", 3))
    assert np.ravel(out.altBases[0].cbarRange)[1] == 0.25 != np.ravel(out.cbarRange)[1]
    # the colour bar is the current surface's (MATLAB leaves the last alt base's)
    assert out.colorbarCmap is out.cmap and out.colorbarRange is out.cbarRange
    np.testing.assert_array_equal(out.colorbarRange, view_get(v, "baseClip", 2))
    matlab = refresh_display(v, matlab_colorbar=True)
    assert matlab.colorbarCmap is matlab.altBases[-1].cmap
    assert matlab.colorbarRange is matlab.altBases[-1].cbarRange
    # a base overlay blanks its own colour bar (addBaseOverlays: cmap = []): in MATLAB the bar
    # disappears when the last alt base has one; here the current base's stays
    view_set(v, "baseOverlay", [1.0, 0.0, 0.0], 3)
    out = refresh_display(v)
    assert out.altBases[0].cmap is None and out.colorbarCmap is out.cmap is not None
    assert refresh_display(v, matlab_colorbar=True).colorbarCmap is None
    np.testing.assert_allclose(out.altBases[0].img[0, :, 0], 0.5 * out.altBases[0].base.RGB[0, :, 0] + 0.5)


def test_refresh_display_volume_contours(bases):
    """The volume's contours of s1 (WM: an octahedron of radius 4 about voxel (10, 12, 8); GM:
    radius 6) one slice above the centre: squares whose corners are 3 and 5 voxels out (x =
    image column = dim 2, y = image row = dim 1), WM then GM."""
    v = bases
    view_set(v, "baseMultiDisplayContours", 1, 2)
    view_set(v, "sliceOrientation", 3)
    view_set(v, "rotate", 0)
    view_set(v, "curSlice", int(CENTRE[2] + 1))
    out = refresh_display(v)
    assert out.altBases == []
    assert [rgb for _, rgb in out.surfaceContours] == [(0.9, 0.4, 0.9), (0.4, 0.7, 0.9)]
    (wm, _), (gm, _) = out.surfaceContours
    for c, d in ((wm, 3.0), (gm, 5.0)):
        assert c.shape == (5, 2) and np.array_equal(c[0], c[-1])        # one closed loop
        assert {tuple(p) for p in c[:-1]} == {(12.0, 10.0 + d), (12.0, 10.0 - d),
                                               (12.0 + d, 10.0), (12.0 - d, 10.0)}
    # the colour bar is the volume's (no alt base)
    assert out.colorbarCmap is out.cmap


def test_refresh_display_multi_axis_contours_and_colour_bar(bases):
    v = bases
    view_set(v, "baseMultiDisplayContours", 1, 2)
    view_set(v, "curCoords", [CENTRE[0] + 1, CENTRE[1] + 1, CENTRE[2] + 1])
    view_set(v, "baseMultiAxis", 1)
    out = refresh_display(v)
    assert [len(p.surfaceContours) for p in out.parts] == [2, 2, 2]     # WM and GM in each
    assert out.colorbarCmap is out.parts[2].cmap                       # the axial part's
    view_set(v, "baseMultiAxis", 2)                                    # 3-D only: none drawn
    out = refresh_display(v)
    assert [p.surfaceContours for p in out.parts] == [[], [], []]
    view_set(v, "baseMultiDisplay", 1, 3)
    out = refresh_display(v)
    assert [a.name for a in out.altBases] == ["s2"]
    assert out.colorbarCmap is out.parts[2].cmap                       # still the axial part's
    assert out.colorbarRange is out.parts[2].cbarRange
    matlab = refresh_display(v, matlab_colorbar=True)                  # MATLAB: the alt base's
    assert matlab.colorbarCmap is matlab.altBases[-1].cmap
    assert matlab.colorbarRange is matlab.altBases[-1].cbarRange


def test_refresh_display_without_base(tmp_path):
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    try:
        out = refresh_display(v)
        assert out.img is None and out.altBases == [] and out.colorbarCmap is None
    finally:
        close_session()


# ----------------------------------------------------------------------------------------------
# the base memo (render/base.py) with multiDisplay bases
# ----------------------------------------------------------------------------------------------
def test_compute_base_keys_on_the_slice_getbaseslice_uses(bases):
    """getBaseSlice caps the slice at the base's size: a surface (1 x nVtx, baseSliceIndex 1) is
    always slice 1, a volume slice beyond its last is the last -- the same base, one entry."""
    from mrpytools.render import base as B
    v = bases
    a = B.compute_base(v, 2, 9.0, 1, 0.0)
    assert B.compute_base(v, 2, 13.0, 1, 0.0) is a and B.compute_base(v, 2, 1, 1, 0.0) is a
    last = B.compute_base(v, 1, 16, 3, 0.0)                  # the volume has 16 slices
    assert B.compute_base(v, 1, 40, 3, 0.0) is last
    assert B.compute_base(v, 1, 15, 3, 0.0) is not last


@pytest.mark.parametrize("mode", [1, 2])
def test_stepping_slices_does_not_recompute_the_multi_display_surface(bases, monkeypatch, mode):
    """The panel's main use: a surface in a volume's multi-axis view. At every slice step only the
    slice that moved is computed again -- not the surface's base (~91 MB, ~175 ms on the example
    session: dispBase asks for it at the volume's current slice, which getBaseSlice caps at 1),
    and not the other two slices (the base memo is least recently used first out: three slices
    and the surface fill its four entries exactly)."""
    from mrpytools.render import base as B
    v = bases
    view_set(v, "baseMultiDisplay", 1, 2)
    view_set(v, "sliceOrientation", 3)
    view_set(v, "baseMultiAxis", mode)
    centre = np.array([CENTRE[0] + 1, CENTRE[1] + 1, CENTRE[2] + 1])
    view_set(v, "curCoords", centre)
    computed = []
    real = B._compute_base_uncached
    monkeypatch.setattr(B, "_compute_base_uncached",
                        lambda vv, base_num, slice_num, slice_index, *a: computed.append(
                            (int(base_num), int(slice_index))) or real(vv, base_num, slice_num,
                                                                      slice_index, *a))
    out = refresh_display(v)
    assert [a.baseNum for a in out.altBases] == [2]
    alt = out.altBases[0].base
    computed.clear()
    slices = set()
    c = centre.copy()
    for step in range(4):
        for k in (2, 0, 1):                                  # an axial, sagittal, coronal step
            c = c.copy()
            c[k] += 1
            view_set(v, "curCoords", c)
            slices.add(float(np.ravel(view_get(v, "curslice"))[0]))
            out = refresh_display(v)
            assert out.altBases[0].base is alt               # the very same entry
            assert computed == [(1, k + 1)], computed        # the slice that moved, and only it
            computed.clear()
    assert len(slices) > 1                                   # (the surface was asked for many)


# ----------------------------------------------------------------------------------------------
# the example session
# ----------------------------------------------------------------------------------------------
def _session_base_names(session_dir):
    """mrLastView.mat's left and right white-matter surfaces and tseries base: their names, as the
    files they were made from are named -- found by the part of the name that is not the
    subject's ID or a date (tests/_example_data.py): Anatomy/*_left_WM.hdr, *_right_WM.hdr and
    the Averages scan's tseries-<date>-<time>.img."""
    anat = os.path.join(session_dir, "Anatomy")
    tseries = os.path.join(session_dir, "Averages", "TSeries")
    return tuple(os.path.splitext(_example_data.find_name(folder, pattern))[0]
                 for folder, pattern in ((anat, "*_left_WM.hdr"), (anat, "*_right_WM.hdr"),
                                         (tseries, "tseries-*.img")))


@pytest.fixture
def session_bases(session_dir, monkeypatch):
    """anat01_mr_0050, then mrLastView.mat's left and right surfaces and tseries base (bases 1-4,
    as validation/anatomy_check.m builds them)."""
    names = _session_base_names(session_dir)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    load_anat(v, "anat01_mr_0050.nii", os.path.join(session_dir, "Anatomy"))
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    byname = {b.name: b for b in as_list(lv["view"].baseVolumes)}
    for name in names:
        view_set(v, "newBase", byname[name])
    view_set(v, "curBase", 1)
    yield v
    close_session()


def test_session_left_surface_on_the_right_one_is_not_moved(session_bases, session_dir):
    v = session_bases
    view_set(v, "curBase", 3)
    b2b = view_get(v, "base2base", 2)
    assert np.array_equal(np.round(np.linalg.inv(b2b) * 1e5) / 1e5, np.eye(4))
    s = MB.get_base_surface(v, 2)
    np.testing.assert_array_equal(s.vtcs, view_get(v, "baseSurfaceCoords", 2).vtcs)
    view_set(v, "baseMultiDisplay", 1, 2)
    out = refresh_display(v)
    assert [a.name for a in out.altBases] == [_session_base_names(session_dir)[0]]
    assert out.altBases[0].img.shape == (1, s.vtcs.shape[0], 3)
    assert refresh_display(v).altBases[0].surface.vtcs is out.altBases[0].surface.vtcs


def test_session_alt_surface_agrees_with_the_contours_transform(session_bases):
    """getBaseSurface on anat01_mr_0050 (its multi-axis 3-D view) and displaySurfaceOnVolume take
    the left surface into the anatomy by the same base2base: at depth 0 the alt vertices are the
    contour code's WM vertices, x and y swapped."""
    v = session_bases
    view_set(v, "corticalDepth", 0.0, 2)
    s = MB.get_base_surface(v, 2)
    cm = view_get(v, "baseVolume", 2).coordMap
    verts = SC._to_base(view_get(v, "base2base", 2), SC._surface_vertices(cm.innerCoords))
    np.testing.assert_allclose(s.vtcs, verts[:, SWAP], rtol=0, atol=1e-9)
    dims = np.ravel(view_get(v, "baseDims", 1))
    assert np.all(s.vtcs.min(axis=0) > 0.5)
    assert np.all(s.vtcs.max(axis=0) < dims[SWAP] + 0.5)          # inside the anatomy
