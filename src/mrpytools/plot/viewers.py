"""Plots > Flat Viewer / Surface Viewer: ``GUI/mrFlatViewer.m`` and ``GUI/mrSurfViewer.m``.

mrLoadRetGUI's flatViewerMenuItem_Callback (:func:`flat_viewer_command`) opens, for the current
base, mrSurfViewer (a surface base: its outer/inner display and coordinate surfaces coloured by
curvature, or the 3-D anatomy with the surfaces' outlines) or mrFlatViewer (a flat base: where
the patch lies on its parent surfaces, the patch itself, or the anatomy with the patch's nodes).
Both are a modeless parameter dialog -- the files, which surface to show, how to colour the
patch -- driving a 3-D scene (plot/scene3d.py, shown with ``mlr.ui.show_scene``). When the flat's
.off file is missing, the callback builds MATLAB's "quick flat" from the parent surface
(:func:`quick_flat_surface`).

:class:`SurfViewer` and :class:`FlatViewer` hold what MATLAB keeps in the globals gSurfViewer /
gFlatViewer and have one method per MATLAB callback; ``scene()`` builds the picture from that
state (dispSurface / dispVolume) and every number in it -- array coordinates, curvature colours,
patch colours and their titles -- is computed here, without Qt. The window (gui/scenewindow.py)
only draws.

What MATLAB shows, and here:

* surfaces: the vertices in the anatomy's array coordinates (xformSurfaceWorld2Array), centred
  on their mean, unlit, coloured by curvature -- mrSurfViewer through ``colormap(gray)`` with
  ``CLim [-1.2 1.2]`` (:func:`surface_curvature_rgb`), mrFlatViewer clipped at +-1.2 and then
  stretched to the curvature's own range (:func:`flat_curvature_index`) with the patch blended
  in at alpha 0.6 (getPatchColoring, :func:`patch_coloring`); turned by the dialog's rotate and
  tilt (MATLAB's two sliders, setViewAngle: :func:`set_view_angle`) or with the mouse;
* the 3-D anatomy: one slice (``imagesc``, gray, its own min and max) with the surface nodes on
  that slice as dots (mrSurfViewer: inner gray, outer olive; mrFlatViewer: white matter white,
  gray matter yellow, the patch's in its colouring) and, in mrSurfViewer, the voxel under the
  mouse;
* mrFlatViewer's patch: the flat's own vertices, viewed from above (a real flat) or turned (a
  patch cut by radius, makeFlat's).

makeFlat's mrFlatViewer -- a patch given by a start point and a radius -- is FlatViewer's radius
branch: :func:`make_flat_from_radius` (makeFlatFromRadius: the start vertex nearest the clicked
point, Dijkstra's distances along the white matter surface's edges, the patch within the radius)
and the callbacks setFlatRadius / setFlatStartPoint (a new radius from the distances already
computed; a new x / y / z snapped to the nearest vertex; an automatic name following). Its fields
are shown by makeFlat's own modal dialog (analysis/makeflat.py flat_viewer_radius_params), whose
field callbacks are :meth:`FlatViewer.field_changed`; the window is drawn beside it. The views
MATLAB's switchToFlat / dispSurface / dispVolume leave are modelled (FlatViewer's ``_disp_surface``
...): the radius patch turned by the rotate / tilt rows and reset to view(0, 0) by switchToFlat,
seen from above with y down after a new colouring (dispSurface's imagesc(0); no setViewAngle
follows) -- unless the 3-D anatomy was shown, whose 'hold on' keeps the view and YDir; a real
flat's patch from above, y down, or y up on axes held since the 3-D anatomy and turned by a
surface view. MATLAB's figure showed the same picture at every step validation/flatviewer_check.m
recorded (parts B and C, 2026-11-30; tests/test_flatviewer_reference.py): its view from above
after imagesc(0) reads View [0 90], YDir 'reverse' and CameraUpVector [0 -1 0] -- imagesc's own
2-D view, y increasing downward (the camera properties are data coordinates; the reversed axis is
mirrored before the camera looks) --, which is the window's 2-D view of data mirrored in y.

Deviations (docs/differences.md, "Flat Viewer and Surface Viewer"): the surfaces are put in the
anatomy's array coordinates with the header the bases are made with (mlrImageReadNiftiHeader,
pixdim(6:8) = 1) less the base's FreeSurfer offset correction, so that they lie where the base
and the main window have them -- MATLAB's viewers read the header with cbiReadNifti, whose stored
pixdim(6:8) put every node one voxel off on each axis for the example subject
(``matlab_coords=True`` reproduces that). From the menu the convention is the base's own: a base
keeps the header its coordinates were made with, and a flat made by MATLAB's File > Import flat
(with mrFlatViewer's cbiReadNifti header) stores that pixdim(6:8), so the viewer puts the surfaces
where that base has them (io.flat.header_origin_offset; ``mrpytools check-session`` reports such
bases). The quick flat matches the parent surface in array coordinates too (MATLAB compares world
with array coordinates, two voxels off at 1 mm); the view controls MATLAB puts in the figure (two
sliders, the slice orientation popup) are rows of the dialog; MATLAB's crashes (a slice beyond the
anatomy, 'Same as surface' chosen as a coordinate surface, a degenerate triangle's complex area,
``figure(f)`` of a window the user closed) are fixed; the radius patch's ROI overlay is made again
for each new patch (MATLAB keeps the first patch's, which no longer fits); a typed rotation in the
radius patch's view turns it (MATLAB's editHandler shows anatomy slice hPos there); a file found
with 'Find file' goes into its own popup (MATLAB's guiloc indices put it into another field); the
anatomy given heads the anatomy popup (``matlab_anatomy_order=True``: MATLAB's last valid one).
"""

from __future__ import annotations

import contextlib
import glob
import math
import os

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars, get_last_dir, setext, stripext
from ..core.prefs import get_pref
from ..io.matfile import MatStruct, is_empty
from .figure import Image, image_rgb, image_rgb8
from .scene3d import Camera, ImagePlane, Mesh, Points, Scene, plane_transform

__all__ = ["SurfViewer", "FlatViewer", "flat_viewer_command", "mr_surf_viewer", "mr_flat_viewer",
           "close_viewers", "quick_flat_surface", "set_view_angle", "slider_angles", "wrap_angle",
           "surface_curvature_rgb", "flat_curvature_index", "brighten", "flatten_distribution",
           "triangle_area", "patch_coloring", "intermediate_to_rgb", "anatomy_xform",
           "surface_nodes_on_slice", "compute_roi_overlay", "make_flat_from_radius",
           "ImportPreview", "surface_import_preview", "flat_import_preview", "SURFACE_TYPES",
           "FLAT_SURFACE_TYPES", "PATCH_COLORING_TYPES", "SLICE_ORIENTATIONS", "SURF_WINDOW",
           "FLAT_WINDOW", "SURF_PREVIEW_WINDOW", "FLAT_PREVIEW_WINDOW", "RADIUS_WINDOW",
           "RADIUS_DIALOG_TITLE", "CURV_CLIM", "PATCH_ALPHA"]

FIND = "Find file"
SAME = "Same as surface"
NONE = "None"
#: The scene windows (MATLAB draws into the graph window, selectGraphWin).
SURF_WINDOW = "mrSurfViewer"
FLAT_WINDOW = "mrFlatViewer"
#: makeFlat's: mrFlatViewer of a patch given by start point and radius, beside its modal dialog
#: 'Set parameters for flat patch' (analysis/makeflat.py flat_viewer_radius_params).
RADIUS_WINDOW = "makeFlat (mrFlatViewer)"
RADIUS_DIALOG_TITLE = "Set parameters for flat patch"
#: dispSurface: ``colormap(gray); set(gca,'CLim',[-1.2 1.2])`` (gray: 256 colours, the length
#: of a new figure's colormap since R2019b).
CURV_CLIM = (-1.2, 1.2)
N_COLORS = 256
#: getPatchColoring's alpha of the patch colours over the curvature.
PATCH_ALPHA = 0.6
#: mrSurfViewer's whichSurfaceTypes.
SURFACE_TYPES = ["Outer (Gray matter) surface", "Outer (Gray matter) coords",
                 "Inner (White matter) surface", "Inner (White matter) coords", "3D Anatomy"]
#: mrFlatViewer's whichSurfaceTypes.
FLAT_SURFACE_TYPES = ["Outer (Gray matter) surface", "Inner (White matter) surface",
                      "3D Anatomy", "Patch"]
#: mrFlatViewer's patchColoringTypes (with a view, 'Current overlay' and 'Current overlay with
#: patch' come before 'None').
PATCH_COLORING_TYPES = ["Uniform", "Right in red", "Rostral in red", "Dorsal in red",
                        "Positive curvature in red", "Negative curvature in red",
                        "Compressed areas in red", "Stretched areas in red",
                        "High outer areal distortion in red", "High inner areal distortion in red"]
#: mrSurfViewer's slice orientation popup (the 3-D anatomy view).
SLICE_ORIENTATIONS = ["Axial", "Saggital", "Coronal"]
#: switchToVolume's first slice.
INIT_SLICE = 127
#: Dot colours of the 3-D anatomy views.
SURF_INNER_DOTS = (0.7, 0.7, 0.7)
SURF_OUTER_DOTS = (0.7, 0.7, 0.0)
DOT_SIZE = 2.0


# ==============================================================================================
# MATLAB pieces
# ==============================================================================================
def _stripext_delim(name, delimiter):
    """stripext(name, delimiter): everything before the last ``delimiter`` (unchanged if absent
    or only in a directory part)."""
    k = name.rfind(delimiter)
    if k < 0:
        return name
    sep = name.rfind(os.sep)
    return name[:k] if sep < 0 or k > sep else name


def _on_top(first, items):
    """putOnTopOfList: ``first`` followed by the other ``items`` (copies of ``first`` dropped)."""
    return [first] + [x for x in items if x != first]


def _num(x) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _fmt2(x) -> str:
    """MATLAB's ``%0.2f`` (NaN, Inf as MATLAB prints them)."""
    x = float(np.real(x))
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%0.2f" % x


def wrap_angle(x) -> float:
    """editHandler: an angle typed into -180 ... 180, ``round(mod(x+180,360)-180)``."""
    return float(mlab.mround(math.fmod(math.fmod(float(x) + 180.0, 360.0) + 360.0, 360.0)
                             - 180.0))


def set_view_angle(h_pos, v_pos, *, interactive=True) -> Camera:
    """setViewAngle(hPos, vPos) of mrSurfViewer and mrFlatViewer: ``view(-hPos, -vPos)`` (the
    sign flipped "to make rotations go in the right direction"; 90 degrees becomes 91, which
    MATLAB's view could not take), with camup [0 0 -1] once the elevation passes +-90 (the view
    turns over the top). ``h_pos`` is the horizontal slider (rotate around the z axis), ``v_pos``
    the vertical one."""
    h, v = -float(h_pos), -float(v_pos)
    if abs(v) == 90:
        v = math.copysign(91.0, v)
    if abs(h) == 90:
        h = math.copysign(91.0, h)
    up = (0.0, 0.0, -1.0) if (v >= 90 or v < -90) else (0.0, 0.0, 1.0)
    return Camera(azimuth=h, elevation=v, up=up, interactive=interactive)


def slider_angles(azimuth, elevation, up=(0.0, 0.0, 1.0)) -> tuple:
    """The slider values ``(hPos, vPos)`` of a view the user turned to with the mouse -- the
    inverse of :func:`set_view_angle`: ``-az``, ``-el``, in -180 ... 180 and rounded (the
    sliders' ``round(get(h,'Value'))``)."""
    return wrap_angle(-float(azimuth)), wrap_angle(-float(elevation))


def surface_curvature_rgb(curv, clim=CURV_CLIM, n=N_COLORS) -> np.ndarray:
    """mrSurfViewer's surface colours: the curvature as scaled ``FaceVertexCData`` through
    ``gray(n)`` with ``CLim`` -- row ``fix((c - cmin)/(cmax - cmin)*n) + 1``, clamped (MATLAB's
    caxis rule; NaN the first colour). An n_vertices x 3 array."""
    c = np.asarray(curv, dtype=float).reshape(1, -1)
    return image_rgb(Image(c, cmap="gray", clim=tuple(clim), n_colors=int(n)))[0]


def flat_curvature_index(curv, n=N_COLORS, limval=1.2) -> np.ndarray:
    """mrFlatViewer's curvature as gray-map rows (1-based): clipped to +-``limval`` ("the 1.2 is
    what we set the clim values to be to make them look nice"), then
    ``round((n-1)*(c-min(c))./(max(c)-min(c))+1)`` -- stretched to the clipped curvature's own
    range, so a patch whose curvature stays inside +-1.2 has more contrast than the surface
    (MATLAB's visible behaviour, kept). A constant or NaN value (MATLAB: an index error) takes
    row 1."""
    c = np.asarray(curv, dtype=float).ravel().copy()
    c[c > limval] = limval
    c[c < -limval] = -limval
    finite = c[np.isfinite(c)]
    if finite.size == 0:
        return np.ones(c.shape, dtype=np.int64)
    lo, hi = float(finite.min()), float(finite.max())
    with np.errstate(invalid="ignore", divide="ignore"):
        k = mlab.mround((n - 1) * (c - lo) / (hi - lo) + 1)
    k = np.where(np.isfinite(k), k, 1.0)
    return np.clip(k, 1, n).astype(np.int64)


def brighten(cmap, beta) -> np.ndarray:
    """MATLAB's ``brighten(map, beta)``: ``map.^gamma`` with gamma ``1 - min(1-sqrt(eps),beta)``
    for beta > 0, ``1/(1 + max(-1+sqrt(eps),beta))`` otherwise."""
    beta = float(beta)
    seps = math.sqrt(np.finfo(float).eps)
    gamma = 1 - min(1 - seps, beta) if beta > 0 else 1 / (1 + max(-1 + seps, beta))
    return np.asarray(cmap, dtype=float) ** gamma


def flatten_distribution(co, nbins=10) -> np.ndarray:
    """mrFlatViewer's flattenDistribution: each value replaced by the tenth (1/nbins ... 1) of
    the sorted values it falls in -- equal numbers per bin. MATLAB writes the bins into the
    *sorted* array at the original positions, so the few values beyond nbins*floor(n/nbins)
    keep the sorted value at their position (kept)."""
    co = np.asarray(co, dtype=float).ravel()
    order = np.argsort(co, kind="stable")          # MATLAB sort: stable, NaN last
    out = co[order]
    n = co.size
    bin_size = n // int(nbins)
    for i in range(1, int(nbins) + 1):
        out[order[(i - 1) * bin_size:min(n, i * bin_size)]] = i / nbins
    return out


def triangle_area(vtcs, tris) -> np.ndarray:
    """getTriangleArea: Heron's formula from the side lengths. ``tris`` 1-based (MATLAB's).
    Where rounding makes ``p(p-a)(p-b)(p-c)`` negative (a degenerate triangle) MATLAB's sqrt is
    imaginary and the colours that follow fail; the area is then the modulus, sqrt(|q|)."""
    v = np.asarray(vtcs, dtype=float)
    t = np.asarray(tris, dtype=np.int64) - 1
    a = np.sqrt(np.sum((v[t[:, 0]] - v[t[:, 1]]) ** 2, axis=1))
    b = np.sqrt(np.sum((v[t[:, 1]] - v[t[:, 2]]) ** 2, axis=1))
    c = np.sqrt(np.sum((v[t[:, 2]] - v[t[:, 0]]) ** 2, axis=1))
    p = (a + b + c) / 2
    return np.sqrt(np.abs(p * (p - a) * (p - b) * (p - c)))


def intermediate_to_rgb(co) -> np.ndarray:
    """The end of getPatchColoring: values between 0.3 and 0.5 become 0.3, between 0.5 and 0.7
    become 0.7 ("intermediate values turn to gray"; exactly 0.5 stays), then each value c is the
    colour (c, 1-c, 1-c): 1 red, 0 cyan."""
    co = np.asarray(co, dtype=float).ravel().copy()
    co[(co > 0.3) & (co < 0.5)] = 0.3
    co[(co > 0.5) & (co < 0.7)] = 0.7
    return np.column_stack([co, 1 - co, 1 - co])


def _nanmin(x):
    x = np.asarray(x, dtype=float)
    f = x[~np.isnan(x)]
    return float(f.min()) if f.size else np.nan


def _nanmax(x):
    x = np.asarray(x, dtype=float)
    f = x[~np.isnan(x)]
    return float(f.max()) if f.size else np.nan


def _normalised(x):
    """``(x-min(x))./(max(x)-min(x))`` with MATLAB's NaN-ignoring min and max."""
    lo, hi = _nanmin(x), _nanmax(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.asarray(x, dtype=float) - lo) / (hi - lo)


def _median(x):
    x = np.asarray(x, dtype=float)
    return float(np.median(x)) if x.size else np.nan


def _mean(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if x.size else np.nan


def patch_coloring(kind, flat, outer_vtcs, inner_vtcs, curv, voxel_size=None):
    """getPatchColoring for the colourings that need no view: ``kind`` is the 1-based index in
    :data:`PATCH_COLORING_TYPES` (1 Uniform ... 10 High inner areal distortion), or 0 for 'None'.
    ``flat`` has ``patch2parent`` (n_patch x 2, 1-based), ``tris`` (1-based, the patch's) and
    ``vtcs``; ``outer_vtcs`` / ``inner_vtcs`` are the parent surfaces' vertices (array
    coordinates) and ``curv`` the parent's curvature. Returns ``(co, alpha, title)``: ``co``
    n_patch x 3 colours (NaN for 'None'), ``alpha`` 0.6, and the title MATLAB puts on the axes
    for the areal distortions ('' otherwise).

    ``voxel_size``: the anatomy's voxel size, by which the surfaces' array coordinates are
    multiplied before their triangle areas are compared with the flat's (which are in mm).
    MATLAB compares voxel areas with mm areas: right at 1 mm, half the ratio at 0.7 mm. None:
    MATLAB's."""
    p2p = np.asarray(flat.patch2parent, dtype=float)
    patch_vtcs = p2p[:, 1].astype(np.int64) - 1
    n = int(_num(flat.Nvtcs)) if "Nvtcs" in flat else len(patch_vtcs)
    title = ""
    kind = int(kind)
    if kind == 0:
        return np.full((n, 3), np.nan), PATCH_ALPHA, title
    if kind == 1:
        co = np.ones(n)
    elif kind in (2, 3, 4):
        co = _normalised(np.asarray(outer_vtcs, dtype=float)[patch_vtcs, kind - 2])
    elif kind in (5, 6):
        c = _normalised(np.asarray(curv, dtype=float).ravel()[patch_vtcs])
        if kind == 6:
            c = 1 - c
        co = flatten_distribution(c)
    elif kind in (7, 8, 9, 10):
        tris = np.asarray(flat.tris, dtype=np.int64)
        surface = np.asarray(outer_vtcs if kind == 9 else inner_vtcs, dtype=float)[patch_vtcs]
        if voxel_size is not None:
            surface = surface * np.ravel(np.asarray(voxel_size, dtype=float))[:3]
        volume_area = triangle_area(surface, tris)
        patch_area = triangle_area(flat.vtcs, tris)
        with np.errstate(invalid="ignore", divide="ignore"):
            tris_distortion = patch_area / volume_area
        distortion = np.ones(len(patch_vtcs))
        # "a shortcut, it just sets each vertex to one value of the distortion even though the
        # vertex may belong to many triangles": the last triangle written wins
        for col in range(3):
            distortion[tris[:, col] - 1] = tris_distortion
        if kind < 9:
            co = flatten_distribution(_normalised(distortion))
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.log10(distortion)
            if kind == 8:
                co = 1 - co
                title = "Stretch: max=%sx median=%sx mean=%sx" % (
                    _fmt2(10 ** _nanmax(d)), _fmt2(10 ** _median(d[d > 0])),
                    _fmt2(10 ** _mean(d[d > 0])))
            else:
                title = "Compression: max=%sx median=%sx mean=%sx" % (
                    _fmt2(10 ** abs(_nanmin(d))), _fmt2(10 ** abs(_median(d[d < 0]))),
                    _fmt2(10 ** abs(_mean(d[d < 0]))))
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.abs(np.log10(distortion))
            co = d.copy()
            co[co > 1] = 1
            d = 10.0 ** d
            title = "Distortion: max=%sx median=%sx mean=%sx" % (
                _fmt2(_nanmax(d)), _fmt2(_median(d)), _fmt2(_mean(d)))
    else:
        raise ValueError(f"patch colouring {kind} needs the view (current overlay)")
    return intermediate_to_rgb(co), PATCH_ALPHA, title


# ==============================================================================================
# coordinates and files
# ==============================================================================================
def anatomy_xform(anat_file, offset=None, *, matlab_coords=False):
    """``(world2array, hdr)`` for surfaces over the anatomy ``anat_file``
    (xformSurfaceWorld2Array): the header the bases are made with (mlrImageReadNiftiHeader:
    pixdim(6:8) = 1) less ``offset`` voxels (a FreeSurfer offset correction; from the menu also
    the base's own header convention, :func:`flat_viewer_command`), or, with
    ``matlab_coords``, the header as cbiReadNifti reads it -- what MATLAB's viewers use, whose
    stored pixdim(6:8) can differ from 1 (0 for the example subject: every node one voxel off the
    base).
    ``hdr`` is None (and the xform the identity) when the anatomy cannot be read."""
    from ..io import nifti
    from ..io.mlrimage import read_nifti_header
    from ..io.surface import world2array
    try:
        hdr = nifti.read_header(anat_file) if matlab_coords else read_nifti_header(anat_file)
    except Exception:  # noqa: BLE001  (not a NIfTI/Analyze file)
        hdr = None
    if hdr is None:
        return np.eye(4), None
    xform = world2array(hdr)
    if offset is not None and not matlab_coords:
        xform[:3, 3] -= np.ravel(np.asarray(offset, dtype=float))[:3]
    return xform, hdr


def _to_array(vtcs, xform) -> np.ndarray:
    """World (SurfRelax) coordinates -> array coordinates (xformSurfaceWorld2Array's
    arithmetic; a new array)."""
    v = np.asarray(vtcs, dtype=float)
    h = np.concatenate([v, np.ones((v.shape[0], 1))], axis=1)
    return (np.asarray(xform, dtype=float) @ h.T)[:3].T


def _default_offset(path, anat_file, fix):
    """The FreeSurfer offset (voxels) to remove for surfaces in ``path``: io.surface's rule
    (``fix`` None: when the files sit in a FreeSurfer subject's surfRelax)."""
    from ..io.mlrimage import read_nifti_header
    from ..io.surface import freesurfer_offset, is_freesurfer_surfrelax
    if fix is None:
        fix = is_freesurfer_surfrelax(path)
    if not fix:
        return None
    try:
        hdr = read_nifti_header(anat_file)
    except Exception:  # noqa: BLE001
        hdr = None
    return None if hdr is None else freesurfer_offset(hdr)


def _full(path, name):
    name = str(name)
    return name if os.path.isabs(name) or not path else os.path.join(str(path), name)


def _surface_header(path, name):
    from ..io.surface import load_surf_off
    full = setext(_full(path, name), "off")
    if not os.path.isfile(full):
        return None
    try:
        return load_surf_off(full, load_only_header=True)
    except Exception:  # noqa: BLE001  (not an OFF file)
        return None


def _load_surface(path, name):
    from ..io.surface import load_surf_off
    full = setext(_full(path, name), "off")
    if not os.path.isfile(full):
        return None
    try:
        return load_surf_off(full)
    except Exception:  # noqa: BLE001
        return None


def _vff_size(path, name):
    """The vertex count of a .vff (curvhdr.size(3)), or None."""
    from ..io.surface import load_vff
    full = _full(path, name)
    if not os.path.isfile(full):
        return None
    try:
        _, hdr = load_vff(full, load_only_header=True)
    except Exception:  # noqa: BLE001
        return None
    if hdr is None or "size" not in hdr:
        return None
    return int(np.ravel(hdr["size"])[2])


def _load_curvature(path, name):
    from ..io.surface import load_vff
    full = _full(path, name)
    if not os.path.isfile(full):
        return None
    try:
        data, _ = load_vff(full)
    except Exception:  # noqa: BLE001
        return None
    return None if data is None else np.asarray(data, dtype=float).ravel()


def _n_vtcs(surf) -> int:
    return int(_num(surf.Nvtcs))


class _Anatomy:
    """The 3-D anatomy of a viewer: its file, header, dims and permutation matrix; slices are
    read from the file when shown (cbiReadNifti's subset), not the whole volume."""

    def __init__(self, filename, hdr):
        from ..core.xforms import get_permutation_matrix
        self.filename = filename
        self.hdr = hdr
        dim = np.ravel(np.asarray(hdr.dim, dtype=float)).astype(int)
        self.dims = tuple(int(d) for d in dim[1:4])
        self.ndims = int(dim[0])
        try:
            self.permutation = get_permutation_matrix(hdr)[0]
        except Exception:  # noqa: BLE001  (no usable qform/sform)
            self.permutation = np.eye(3)
        self._cache = {}

    def slice(self, slice_index, k) -> np.ndarray:
        """``anat.data(k,:,:)`` / ``(:,k,:)`` / ``(:,:,k)`` squeezed (slice_index 1, 2, 3;
        k 1-based)."""
        key = (int(slice_index), int(k))
        if key not in self._cache:
            from ..io import nifti
            sub = [None, None, None, None]
            sub[int(slice_index) - 1] = int(k)
            data, _ = nifti.read_nifti(self.filename, subset=sub)
            data = np.asarray(data, dtype=float)
            if data.ndim > 3:
                data = data[..., 0]
            img = np.take(data.reshape(data.shape + (1,) * (3 - data.ndim)), 0,
                          axis=int(slice_index) - 1)
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[key] = img
        return self._cache[key]


def _read_anatomy(filename, offset, matlab_coords):
    """``(anatomy, world2array)``, or ``(None, None)`` when the file cannot be read."""
    if not filename or not os.path.isfile(filename):
        return None, None
    xform, hdr = anatomy_xform(filename, offset, matlab_coords=matlab_coords)
    if hdr is None:
        return None, None
    try:
        return _Anatomy(filename, hdr), xform
    except Exception:  # noqa: BLE001
        return None, None


def surface_nodes_on_slice(vtcs, slice_index, k) -> np.ndarray:
    """The nodes whose ``round(coordinate)`` along ``slice_index`` (1-based axis) is slice
    ``k``: dispVolume's ``nodes(find(round(nodes(:,sliceIndex))==slice),:)``."""
    v = np.asarray(vtcs, dtype=float)
    if v.size == 0:
        return v.reshape(0, 3)
    return v[mlab.mround(v[:, int(slice_index) - 1]) == int(k)]


def _gray_image_plane(img, transform) -> ImagePlane:
    """``imagesc(img); colormap(gray)`` with ``CLim`` the image's min and max (when they
    differ), as an ImagePlane."""
    img = np.asarray(img, dtype=float)
    finite = img[np.isfinite(img)]
    clim = None
    if finite.size and float(finite.min()) != float(finite.max()):
        clim = (float(finite.min()), float(finite.max()))
    rgb = image_rgb8(Image(img, cmap="gray", clim=clim, n_colors=N_COLORS))
    return ImagePlane(rgb, transform=transform, tag="anatomy")


def _same_key(a, b) -> bool:
    """Two cache keys -- tuples of objects and numbers -- are the same: the objects identical (a
    freed object's id can come back, so ids are not enough), the numbers and strings equal."""
    if a is None or b is None or len(a) != len(b):
        return False
    return all(x is y or (isinstance(x, (int, float, str, bool)) and
                          isinstance(y, (int, float, str, bool)) and x == y)
               for x, y in zip(a, b))


_CACHE_SIZE = 8                 # input arrays whose centred vertices / faces a viewer keeps


def _cached(cache, kind, src, make):
    """``make(src)`` kept for the very array ``src`` (the cache holds it, so its id stays its
    own), at most :data:`_CACHE_SIZE` of a kind."""
    key = (kind, id(src))
    hit = cache.get(key)
    if hit is not None and hit[0] is src:
        return hit[1]
    if sum(1 for k in cache if k[0] == kind) >= _CACHE_SIZE:
        for k in [k for k in cache if k[0] == kind]:
            del cache[k]
    out = make(src)
    out.flags.writeable = False
    cache[key] = (src, out)
    return out


def _centred(cache, vtcs):
    """``vtcs - mean(vtcs)`` (dispSurface's "move vertices into center"), the same array for the
    same input -- so a scene that only recolours keeps the mesh's geometry (plot/scene3d.py)."""
    def make(src):
        v = np.asarray(src, dtype=float)
        return v - v.mean(axis=0) if len(v) else v.copy()
    return _cached(cache, "centred", vtcs, make)


def _faces(cache, tris):
    """1-based MATLAB triangles as 0-based faces (cached per input array)."""
    return _cached(cache, "faces", tris, lambda src: np.asarray(src, dtype=np.int64) - 1)


def _in_array_coords(viewer, name, surf):
    """The surface ``surf`` (world coordinates, as loaded) in the viewer's anatomy's array
    coordinates (xformSurfaceWorld2Array), as a struct with ``filename``, ``vtcs``, ``tris`` --
    the same object again while neither the surface nor the anatomy changes, so that a scene
    that only recolours keeps its geometry."""
    cache = viewer._cache
    key = ("array", id(surf))
    hit = cache.get(key)
    if hit is not None and hit[0] is surf and hit[1] is viewer.xform:
        return hit[2]
    if sum(1 for k in cache if k[0] == "array") >= _CACHE_SIZE:
        for k in [k for k in cache if k[0] == "array"]:
            del cache[k]
    vt = surf.vtcs if viewer.xform is None else _to_array(surf.vtcs, viewer.xform)
    out = MatStruct(filename=name, vtcs=vt, tris=surf.tris, Nvtcs=surf.Nvtcs, Ntris=surf.Ntris)
    cache[key] = (surf, viewer.xform, out)
    return out


# ==============================================================================================
# the quick flat (mrLoadRetGUI.m flatViewerMenuItem_Callback)
# ==============================================================================================
def quick_flat_surface(coord_map, parent, *, world2array=None, path=None,
                       parent_name=None, depths=None) -> MatStruct:
    """The "quick flat surface good enough for rough visualization" flatViewerMenuItem_Callback
    builds when a flat base's .off is missing: the parent-surface vertices that the flat's
    cortical sheet passes through.

    ``coord_map`` is the flat base's coordMap (``innerCoords`` / ``outerCoords``: rows x cols x
    1 x 3 array coordinates, ``dims``), ``parent`` the parent surface as loadSurfOFF returns it
    (world coordinates). For each cortical depth -0.5:0.05:1.5 the flat's coordinates
    ``inner + (outer - inner)*depth`` are rounded and marked in the volume; the parent's
    vertices whose rounded coordinates fall in a marked voxel are kept, then every parent
    triangle with at least one of them (``find`` on ``ismember(tris, vtcs)``: column by column,
    so a triangle with two or three of them is listed two or three times, as in MATLAB) and all
    of those triangles' vertices, renumbered.

    MATLAB compares the flat's *array* coordinates with the parent's *world* coordinates (two
    voxels apart at 1 mm). ``world2array`` (a 4 x 4: the anatomy's, less the base's offset
    correction) converts the parent's vertices first -- the default of
    :func:`flat_viewer_command`; None reproduces MATLAB.

    Returns the flat as MATLAB puts it in ``params.flatFileName``: ``filename`` '',
    ``nParent``, ``nPatch``, ``vtcs`` (the parent's, world coordinates), ``tris`` (1-based),
    ``parentSurfaceName``, ``Nvtcs``, ``Ntris``, ``edges`` 0, ``patch2parent`` (n x 2,
    1-based) and ``path``."""
    from ..render.rois import mr_sub2ind
    dims = [int(round(_num(d))) for d in np.ravel(np.asarray(coord_map.dims, dtype=float))[:3]]
    inner = np.asarray(coord_map.innerCoords, dtype=float).reshape(-1, 3)
    outer = np.asarray(coord_map.outerCoords, dtype=float).reshape(-1, 3)
    if depths is None:
        depths = mlab.mcolon(-0.5, 0.05, 1.5).ravel()
    marked = np.zeros(int(np.prod(dims)), dtype=bool)
    for depth in np.ravel(depths):
        c = mlab.mround(inner + (outer - inner) * float(depth))
        lin = mr_sub2ind(dims, c[:, 0], c[:, 1], c[:, 2])
        lin = lin[np.isfinite(lin)].astype(np.int64) - 1
        marked[lin] = True
    pv = np.asarray(parent.vtcs, dtype=float)
    pv_match = pv if world2array is None else _to_array(pv, world2array)
    pr = mlab.mround(pv_match)
    plin = mr_sub2ind(dims, pr[:, 0], pr[:, 1], pr[:, 2])
    good = np.isfinite(plin)
    hit = np.zeros(len(pv), dtype=bool)
    hit[good] = marked[plin[good].astype(np.int64) - 1]
    vtcs = np.flatnonzero(hit) + 1                           # find(ismember(...)): 1-based
    ptris = np.asarray(parent.tris, dtype=np.int64)
    member = np.isin(ptris, vtcs)
    # [triNum edgeNum] = find(member): column-major order
    tri_num = np.concatenate([np.flatnonzero(member[:, col]) for col in range(3)])
    tris = ptris[tri_num]
    keep = np.unique(tris.ravel())                           # vtcs = unique(tris(:))
    new_tris = (np.searchsorted(keep, tris) + 1).astype(float)   # [dummy tris(:)] = ismember
    n_parent = [float(_num(parent.Nvtcs)), float(_num(parent.Ntris)), 1.0]
    flat = MatStruct()
    flat.filename = ""
    flat.nParent = np.asarray(n_parent).reshape(-1, 1)
    flat.nPatch = np.asarray([float(len(keep)), float(len(new_tris)), 1.0]).reshape(-1, 1)
    flat.vtcs = pv[keep - 1]
    flat.tris = new_tris
    flat.parentSurfaceName = parent_name if parent_name is not None else \
        str(parent.get("filename", ""))
    flat.Nvtcs = float(len(keep))
    flat.Ntris = float(len(new_tris))
    flat.edges = 0.0
    flat.patch2parent = np.column_stack([np.arange(1, len(keep) + 1, dtype=float),
                                         keep.astype(float)])
    flat.path = path if path is not None else str(coord_map.get("path", ""))
    return flat


# ==============================================================================================
# what the two viewers share: the dialog, the window, the view controls
# ==============================================================================================
def _same(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # noqa: BLE001
        return a == b


class _Busy:
    """``mlr.ui.wait_cursor()`` around a viewer's loading (mrSurfViewer / mrFlatViewer's
    initHandler) that a file dialog can interrupt: initHandler asks for a missing parent
    surface, outer surface, curvature or anatomy half-way, and :meth:`paused` gives the normal
    cursor back while the user chooses (``mlr.ui.wait_cursor`` is never to be around a dialog).
    Re-entrant; outside a ``with`` block :meth:`paused` does nothing (the dialog's 'Find file'
    callbacks)."""

    def __init__(self):
        self._cm = None
        self._depth = 0

    def __enter__(self):
        if self._depth == 0:
            self._cm = mlr.ui.wait_cursor()
            self._cm.__enter__()
        self._depth += 1
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0:
            cm, self._cm = self._cm, None
            if cm is not None:
                cm.__exit__(None, None, None)
        return False

    @contextlib.contextmanager
    def paused(self):
        cm, self._cm = self._cm, None
        if cm is not None:
            cm.__exit__(None, None, None)
        try:
            yield
        finally:
            if cm is not None:
                self._cm = mlr.ui.wait_cursor()
                self._cm.__enter__()


_BUSY = _Busy()


class _Viewer:
    """The dialog-and-window machinery of mrSurfViewer and mrFlatViewer: a modeless
    mrParamsDialog whose one callback (:meth:`dialog_callback`) finds what was edited and runs
    MATLAB's callback for it, and the scene window (``mlr.ui.show_scene``). OK and Cancel close
    both (MATLAB closes the figure when mrParamsDialog returns); the window closed by the user
    opens again at the next edit (a fix: MATLAB's ``figure(f)`` errors on the deleted Figure
    object, and nothing is drawn any more). Dialogs rebuilt in place (a file found
    with 'Find file' joins its popup) carry a generation number: callbacks of a replaced dialog
    are ignored."""

    window = "viewer"
    dialog_title = "View"

    def __init__(self):
        self.handle = None
        self.dialog = None
        self.closed = False
        self.params = {}               # the dialog's values as last applied
        self.result = None             # the values at OK (what MATLAB returns), else None
        self._generation = 0
        self._cache = {}               # centred vertices and 0-based faces, per input array
        self.h_pos = 0.0               # the horizontal slider (rotate around the z axis)
        self.v_pos = 0.0               # the vertical slider (rotate around the y axis)
        self.slice = float(INIT_SLICE)
        #: True while a modal dialog of someone else's -- makeFlat's, through mlr.ui.ask_params
        #: with field callbacks -- shows this viewer's fields: mrParamsSet is then
        #: ``mlr.ui.params_set`` from inside one of its callbacks (:meth:`_set_dialog`)
        self.modal = False
        self._in_callback = 0          # depth of the modal dialog's field callbacks running
        self._dialog_pending = {}      # values for the modal dialog set outside its callbacks

    # -- the dialog ---------------------------------------------------------------------------
    def params_info(self) -> list:
        raise NotImplementedError

    def _view_rows(self, slice_max) -> list:
        """The controls MATLAB puts in the figure, as dialog rows."""
        return [["rotate", float(self.h_pos), "incdec=[-15 15]",
                 "Rotate around z-axis (the figure's horizontal slider in MATLAB): -180 to 180"],
                ["tilt", float(self.v_pos), "incdec=[-15 15]",
                 "Rotate around y-axis (the figure's vertical slider in MATLAB): -180 to 180"],
                ["slice", float(self.slice), "incdec=[-1 1]", "minmax=[1 %d]" % int(slice_max),
                 "round=1", "Change viewing slice of the 3D Anatomy (the horizontal slider in "
                 "that view)"]]

    def defaults(self) -> dict:
        """The dialog's values when it opens."""
        from ..core.paramsinfo import defaults_of, parse_params_info
        return defaults_of(parse_params_info(self.params_info()))

    def _open_dialog(self, replace=None):
        self._generation += 1
        gen = self._generation
        values = dict(self.params) if self.params else self.defaults()
        self.dialog = mlr.ui.params_dialog(
            self.dialog_title, self.params_info(), values,
            callback=lambda p, g=gen: self._from_dialog(g, p),
            ok_callback=lambda p=None, g=gen: self._ok(g, p),
            cancel_callback=lambda g=gen: self._cancel(g), replace=replace)

    def _from_dialog(self, gen, values):
        if gen != self._generation or self.closed:
            return None
        return self.dialog_callback(values)

    def _ok(self, gen, values):
        if gen != self._generation:
            return
        self.result = self.returned_params(dict(values) if values is not None
                                           else dict(self.params))
        self.close()

    def _cancel(self, gen):
        if gen != self._generation:
            return
        self.close()

    def returned_params(self, values) -> dict:
        """What mrParamsDialog returns to MATLAB's caller."""
        return dict(values)

    def _set_dialog(self, values):
        """mrParamsSet: show ``values`` in the dialog (no callback). A modal dialog (:attr:`modal`,
        which the viewer has no handle on) is set with ``mlr.ui.params_set`` while one of its
        field callbacks runs; values set at another time -- a turn of the view with the mouse --
        wait for its next callback (:meth:`_flush_dialog`)."""
        self.params.update(values)
        d = self.dialog
        if d is None:
            if self.modal:
                if self._in_callback:
                    mlr.ui.params_set(dict(values))
                else:
                    self._dialog_pending.update(values)
            return
        try:
            d.set_values(values)
        except RuntimeError:             # (the dialog's Qt object is gone)
            self.dialog = None

    def _flush_dialog(self, keep=()):
        """The values the modal dialog has not shown yet (set outside its callbacks), but those
        named in ``keep`` (the field just edited: what the user typed wins). Returns them."""
        pending = {k: x for k, x in self._dialog_pending.items() if k not in keep}
        self._dialog_pending = {}
        if pending and self._in_callback:
            mlr.ui.params_set(dict(pending))
        return pending

    def _rebuild_dialog(self):
        """The dialog opened again in place with new popup entries (MATLAB sets the popup's
        String)."""
        if self.dialog is None:
            return
        self._open_dialog(replace=self.dialog)

    # -- showing ------------------------------------------------------------------------------
    def show(self):
        """Open the dialog (modeless) and the window. Returns self."""
        self.params = self.defaults()
        self._open_dialog()
        try:
            self.draw()
        except Exception:
            self.close()
            raise
        return self

    def scene(self) -> Scene:
        raise NotImplementedError

    def draw(self) -> bool:
        """Show the scene for the current state; a window closed meanwhile is opened again (where
        MATLAB's ``figure(f)`` errors on the deleted figure). Returns False when closed."""
        if self.closed:
            return False
        spec = self.scene()
        if self.handle is None or self.handle.closed:
            self.handle = mlr.ui.show_scene(spec, name=self.window)
            self.handle.on_close(self._scene_closed)
            return True
        return self.handle.update(spec)

    def _scene_closed(self):
        self.handle = None

    def close(self, *args):
        """Close the window and the dialog, and let go of what the viewer holds (surfaces,
        anatomy slices, the view -- 100-200 MB for a hemisphere): a closed viewer keeps only
        ``result``. It is no longer the open viewer of its kind."""
        if self.closed:
            return
        self.closed = True
        self._generation += 1
        if _OPEN.get(self.window) is self:
            del _OPEN[self.window]
        h, self.handle = self.handle, None
        if h is not None:
            h.close()
        d, self.dialog = self.dialog, None
        if d is not None:
            try:
                d.close()
            except RuntimeError:
                pass
        self._release()

    def _release(self):
        """Drop the loaded data and the caches (after :meth:`close`)."""
        for name in ("surfaces", "arrays"):
            held = getattr(self, name, None)
            if isinstance(held, dict):
                setattr(self, name, dict.fromkeys(held))
        for name in ("curv", "anat", "xform", "flat", "view", "_mesh", "_mesh_key",
                     "_volume_items", "_volume_key", "_scene_items", "_scene_key", "_colors",
                     "_colors_key"):
            if hasattr(self, name):
                setattr(self, name, None)
        if hasattr(self, "overlays"):
            self.overlays = []
        if hasattr(self, "roi_overlays"):
            self.roi_overlays = {}
        self._cache = {}

    # -- the view: setViewAngle ----------------------------------------------------------------
    def camera(self) -> Camera:
        """setViewAngle(hPos, vPos) with the sliders' current values."""
        return set_view_angle(self.h_pos, self.v_pos)

    def _camera_turned(self, azimuth, elevation, up):
        """The user turned the view with the mouse: the sliders (the dialog's rotate and tilt)
        follow. The window keeps the view it has."""
        h, v = slider_angles(azimuth, elevation, up)
        self.h_pos, self.v_pos = h, v
        self._set_dialog({"rotate": h, "tilt": v})
        return None

    def _rotation_edited(self, values):
        """editHandler: the angles typed are put into -180 ... 180 and the view turned."""
        h = wrap_angle(values.get("rotate", self.h_pos))
        v = wrap_angle(values.get("tilt", self.v_pos))
        self.h_pos, self.v_pos = h, v
        if h != values.get("rotate") or v != values.get("tilt"):
            self._set_dialog({"rotate": h, "tilt": v})

    def _reset_rotation(self):
        """switchToSurface: both sliders back to 0."""
        self.h_pos = self.v_pos = 0.0
        self._set_dialog({"rotate": 0.0, "tilt": 0.0})

    def _file_found(self, title, spec, path):
        """'Find file': uigetfile, the answer relative to ``path`` (getRelativePath). Asked
        while the viewer loads (initHandler), the dialog has the normal cursor."""
        with _BUSY.paused():
            found = mlr.ui.get_file(title, path or None, spec)
        if isinstance(found, (list, tuple)):
            found = found[0] if found else None
        if not found:
            return None
        found = os.fspath(found)
        try:
            return os.path.relpath(found, path) if path else found
        except ValueError:                 # (another drive)
            return found


# ==============================================================================================
# mrSurfViewer
# ==============================================================================================
_SURF_FIELDS = ("outerSurface", "outerCoords", "innerSurface", "innerCoords")
_SURF_HELP = {
    "outerSurface": "The outer (gray matter) surface that will be shown as the outer surface",
    "outerCoords": "The outer (gray matter) surface that contains the coordinates for the display "
                   "surface. Usually this is the same as the outerSurface, but if you have an "
                   "inflated surface, the display surface and the coords surface will be different",
    "innerSurface": "The inner (white matter) display surface",
    "innerCoords": "The inner (white matter) coords surface",
    "curv": "The curvature file. This is a file that is usually created by Jonas' TFI command "
            "surffilt: surffilt -mcurv -iter 1 whiteMatter.off curvFileName.vff.",
    "anatomy": "The 3D anatomy file",
}


def _guess_pair(name):
    """mrSurfViewer called with one file: the inner and outer surfaces it guesses from the
    WM/GM (or Inner/Outer) naming."""
    base = os.path.basename(name)
    if "WM" in base:
        inner = name
        outer = _stripext_delim(stripext(stripext(inner)), "WM") + "GM.off"
    elif "GM" in base:
        inner = _stripext_delim(stripext(stripext(name)), "GM") + "WM.off"
        outer = _stripext_delim(stripext(stripext(inner)), "WM") + "GM.off"
    elif "Outer" in base:
        inner = _stripext_delim(stripext(stripext(name)), "Outer") + "Inner.off"
        outer = _stripext_delim(stripext(stripext(inner)), "Inner") + "Outer.off"
    else:
        inner = outer = name
    return outer, inner


class SurfViewer(_Viewer):
    """``mrSurfViewer(outerSurface, outerCoords, innerSurface, innerCoords, curv, anat,
    overlays, overlayNames)``: the state of MATLAB's gSurfViewer and its callbacks.

    File names are relative to ``path`` (MATLAB: the current directory; by default the
    directory of ``outer_surface``). Called with the outer surface only, the inner and outer
    surfaces are guessed from the WM/GM naming and every other choice is found in the directory
    (importSurfaceOFF's call). ``overlays``: n_vertices x 3 colours (a list of them) drawn over
    the surface where they are not NaN, with ``overlay_names`` (mlrImportNeuropythy's call).
    ``offset`` (voxels) is removed from the array coordinates -- a FreeSurfer offset correction;
    None: io.surface's rule for ``fix_freesurfer_offset`` (None: surfaces in a FreeSurfer
    subject). ``matlab_coords``: MATLAB's coordinates (module docstring).

    ``ok`` is False when MATLAB's initHandler would have returned (a file missing; said with a
    warning). :meth:`show` opens the dialog 'View surface' and the window; :meth:`scene` is
    what the window shows; :meth:`dialog_callback` is what an edit in the dialog does."""

    window = SURF_WINDOW
    scene_name = "mrSurfViewer"
    dialog_title = "View surface"

    def __init__(self, outer_surface, outer_coords=None, inner_surface=None, inner_coords=None,
                 curv=None, anat=None, overlays=None, overlay_names=None, *, path=None,
                 offset=None, fix_freesurfer_offset=None, matlab_coords=False):
        super().__init__()
        self.ok = False
        self.matlab_coords = bool(matlab_coords)
        outer_surface = os.fspath(outer_surface)
        if path is None:
            path = os.path.dirname(os.path.abspath(outer_surface))
            outer_surface = os.path.basename(outer_surface)
        self.path = str(path)
        self.surfaces = dict.fromkeys(_SURF_FIELDS)   # field -> (name, world surface) or None
        self.arrays = dict.fromkeys(_SURF_FIELDS)     # field -> surface in array coordinates
        self.curv = None
        self.anat = None
        self.xform = None
        self.which = 1
        self.slice_orientation = 1
        self.slice_index, self.other_dims = 3, (1, 2)
        self.status = ""
        self.lists = {}
        self.overlays, self.overlay_names, self.overlay_num = [], [], 1
        self._mesh_key = self._mesh = None
        self._volume_key = self._volume_items = None
        self._offset_arg, self._fix_arg = offset, fix_freesurfer_offset
        self._init(outer_surface, outer_coords, inner_surface, inner_coords, curv, anat,
                   overlays, overlay_names)

    # -- initHandler ---------------------------------------------------------------------------
    def _init(self, outer_surface, outer_coords, inner_surface, inner_coords, curv, anat,
              overlays, overlay_names):
        if os.path.isfile(_full(self.path, setext(outer_surface, "off"))):
            outer_surface = setext(outer_surface, "off")
        if all(x is None for x in (outer_coords, inner_surface, inner_coords, curv, anat,
                                   overlays)):
            outer_surface, inner_surface = _guess_pair(outer_surface)
        first = _load_surface(self.path, outer_surface)
        if first is None:
            if os.path.isfile(_full(self.path, outer_surface)):
                mlr.warn(f"(mrSurfViewer) {outer_surface} is not a surface file")
            else:
                mlr.warn(f"(mrSurfViewer) Could not find {outer_surface}")
            return
        self.n_vtcs = _n_vtcs(first)
        self.n_tris = int(_num(first.Ntris))
        self.surfaces["outerSurface"] = (outer_surface, first)
        # surfaces with the same number of vertices
        all_surfaces = [f for f in sorted(os.listdir(self.path)) if f.lower().endswith(".off")
                        and self._matches(_surface_header(self.path, f))]
        lists = {"outerSurface": _on_top(outer_surface, all_surfaces) + [FIND]}
        if not outer_coords:
            lists["outerCoords"] = _on_top(SAME, all_surfaces) + [FIND]
            self.surfaces["outerCoords"] = self.surfaces["outerSurface"]
        else:
            lists["outerCoords"] = _on_top(outer_coords, all_surfaces) + [FIND]
            self.surfaces["outerCoords"] = self._load(outer_coords, warn=False)
        if not inner_surface:
            guess = _stripext_delim(stripext(stripext(outer_surface)), "GM") + "WM.off"
            inner_surface = guess
        if inner_surface in all_surfaces:
            lists["innerSurface"] = _on_top(inner_surface, all_surfaces) + [FIND]
            self.surfaces["innerSurface"] = self._load(inner_surface, warn=False)
        else:
            lists["innerSurface"] = _on_top(NONE, all_surfaces) + [FIND]
        if not inner_coords:
            lists["innerCoords"] = _on_top(SAME, all_surfaces) + [FIND]
            self.surfaces["innerCoords"] = self.surfaces["innerSurface"]
        else:
            lists["innerCoords"] = _on_top(inner_coords, all_surfaces) + [FIND]
            self.surfaces["innerCoords"] = self._load(inner_coords, warn=False)
        # curvature: every matching .vff (MATLAB drops the one passed in; it goes on top here)
        curvs = [f for f in sorted(os.listdir(self.path)) if f.lower().endswith(".vff")
                 and _vff_size(self.path, f) == self.n_vtcs]
        if curv and curv in curvs:
            curvs = _on_top(curv, curvs)
        if not curvs:
            mlr.warn("(mrSurfViewer) Could not find a matching .vff curvature file. You can use "
                     "calcCurvature to generate one. Or you can use the SurfRelax tool surffilt "
                     "to generate one. Surffilt is usually invoked by doing: surffilt -mcurv "
                     f"-iter 2 {outer_surface} {stripext(outer_surface)}_curv.vff")
            return
        for name in curvs:
            self.curv = _load_curvature(self.path, name)
            if self.curv is not None:
                curvs = _on_top(name, curvs)
                break
        if self.curv is None:
            return
        lists["curv"] = curvs + [FIND]
        # anatomy: the one passed in, any 3-D .hdr here; a name also one directory up goes on top
        anats = [a for a in ([anat] if isinstance(anat, str) else list(anat or [])) if a]
        for f in sorted(os.listdir(self.path)):
            if f.lower().endswith(".hdr") and f not in anats and self._is_3d(f):
                anats.append(f)
        up = os.path.dirname(os.path.abspath(self.path))
        for ext in (".hdr", ".nii"):
            for f in sorted(os.listdir(up)) if os.path.isdir(up) else []:
                if f.lower().endswith(ext) and f in anats:
                    anats = _on_top(f, anats)
        if not anats:
            found = self._file_found("Find 3D anatomy file", "*.hdr;*.nii", self.path)
            if not found:
                return
            anats = [found]
        if os.path.isfile(_full(self.path, anats[0])):
            if not self._init_anatomy(anats[0]):
                anats = anats[1:]
        lists["anatomy"] = anats + [FIND]
        self.lists = lists
        # overlays
        good, names = [], []
        overlay_names = list(overlay_names or [])
        for k, ov in enumerate(list(overlays or [])):
            name = overlay_names[k] if k < len(overlay_names) and isinstance(
                overlay_names[k], str) else f"Overlay {k + 1}"
            ov = np.asarray(ov, dtype=float)
            if ov.ndim != 2 or len(ov) != self._coords_n():
                mlr.disp(f"(mrSurfViewer) Overlay {name} has {len(ov)} vertices, but should have "
                         f"{self._coords_n()}. Removing from overlay list.")
                continue
            good.append(ov)
            names.append(name)
        if overlays and not good:
            return
        self.overlays, self.overlay_names = good, names
        self.ok = True

    def _coords_n(self):
        s = self.surfaces.get("outerCoords")
        return _n_vtcs(s[1]) if s is not None else self.n_vtcs

    def _matches(self, hdr) -> bool:
        """myLoadSurface's test: the outer surface's number of vertices."""
        return hdr is not None and _n_vtcs(hdr) == self.n_vtcs

    def _load(self, name, warn=True):
        """myLoadSurface: ``(name, surface)``, or None when it does not load or has another
        number of vertices (a warning once the viewer is up)."""
        if name in (None, "", NONE, FIND):
            return None
        if name == SAME:
            return None
        surf = _load_surface(self.path, name)
        if surf is None:
            return None
        if _n_vtcs(surf) != self.n_vtcs:
            if warn:
                mlr.warn("(mrSurfViewer) Surface %s does not match patch Nvtcs: %i vs %i, Ntris: "
                         "%i vs %i" % (name, self.n_vtcs, _n_vtcs(surf), self.n_tris,
                                       int(_num(surf.Ntris))))
            return None
        return (name, surf)

    def _is_3d(self, name) -> bool:
        from ..io.mlrimage import read_nifti_header
        try:
            h = read_nifti_header(_full(self.path, name))
        except Exception:  # noqa: BLE001
            return False
        return h is not None and int(_num(h.dim)) == 3

    def _offset(self, anat_file):
        if self._offset_arg is not None:
            return self._offset_arg
        return _default_offset(self.path, anat_file, self._fix_arg)

    def _init_anatomy(self, name) -> bool:
        """initAnatomy, then xformSurfaces."""
        full = _full(self.path, name)
        anat, xform = _read_anatomy(full, self._offset(full), self.matlab_coords)
        if anat is None:
            mlr.disp(f"(mrSurfViewer) Unable to open canonical antomy file {name}")
            return False
        self.anat, self.xform = anat, xform
        self._init_slice_index()
        self._xform_surfaces()
        return True

    def _init_slice_index(self):
        """initSliceIndex: the array axis of the orientation chosen (Axial, Saggital, Coronal)."""
        if self.anat is None:
            return
        axis = {1: (0, 0, 1), 2: (1, 0, 0), 3: (0, 1, 0)}[int(self.slice_orientation)]
        self.slice_index = int(np.argmax(np.asarray(self.anat.permutation) @ np.array(axis))) + 1
        self.other_dims = {1: (2, 3), 2: (1, 3), 3: (1, 2)}[self.slice_index]

    def _xform_surfaces(self):
        """xformSurfaces: every loaded surface in the anatomy's array coordinates."""
        for field in _SURF_FIELDS:
            entry = self.surfaces[field]
            self.arrays[field] = None if entry is None else _in_array_coords(self, *entry)

    # -- the dialog ----------------------------------------------------------------------------
    def params_info(self) -> list:
        info = [["whichSurface", list(SURFACE_TYPES), "Choose which surface to view"]]
        for field in _SURF_FIELDS + ("curv", "anatomy"):
            info.append([field, list(self.lists[field]), _SURF_HELP[field]])
        if self.overlays:
            info.append(["overlay", list(self.overlay_names), "Which overlay to display"])
        info.append(["sliceOrientation", list(SLICE_ORIENTATIONS),
                     "Slice orientation of the 3D Anatomy view (the popup MATLAB shows in the "
                     "figure in that view)"])
        info += self._view_rows(max(self.anat.dims) if self.anat is not None else 256)
        return info

    def defaults(self) -> dict:
        d = super().defaults()
        d["whichSurface"] = SURFACE_TYPES[self.which - 1]
        d["sliceOrientation"] = SLICE_ORIENTATIONS[self.slice_orientation - 1]
        d.update(rotate=float(self.h_pos), tilt=float(self.v_pos), slice=float(self.slice))
        return d

    def returned_params(self, values) -> dict:
        """mrSurfViewer's return: the dialog's values, 'Same as surface' replaced by the
        surface's name."""
        out = dict(values)
        if out.get("outerCoords") == SAME:
            out["outerCoords"] = out.get("outerSurface")
        if out.get("innerCoords") == SAME:
            out["innerCoords"] = out.get("innerSurface")
        return out

    def dialog_callback(self, values):
        """An edit in the dialog: MATLAB's callback of the field edited (whichSurfaceCallback,
        switchFile, switchAnatomy, switchOverlay, the sliders' editHandler, the slice
        orientation popup), then the window redrawn."""
        old = self.params
        values = dict(values)
        edited = [k for k in values if not _same(values.get(k), old.get(k))]
        self.params = dict(values)
        for k in edited:
            if k == "whichSurface":
                self.which_surface_callback(values)
            elif k in _SURF_FIELDS or k == "curv":
                self.switch_file(k, values)
            elif k == "anatomy":
                self.switch_anatomy(values)
            elif k == "overlay":
                self.switch_overlay(values)
            elif k in ("rotate", "tilt"):
                self._rotation_edited(values)
            elif k == "slice":
                self._set_slice(values.get("slice", self.slice))
            elif k == "sliceOrientation":
                self.slice_orientation_handler(values)
        self.draw()
        return None

    def which_surface_callback(self, values):
        name = values.get("whichSurface")
        if name in SURFACE_TYPES:
            self.refresh(SURFACE_TYPES.index(name) + 1)

    def refresh(self, which=None, force=False):
        """refreshFlatViewer: switch between the surfaces (1-4) and the 3-D anatomy (5). Going
        back to a surface from the anatomy resets the rotation; going to the anatomy shows
        slice 127 (switchToSurface / switchToVolume)."""
        last = self.which
        which = int(which or self.which)
        if force or which != last:
            self.which = which
            if which <= 4 and last > 4:
                self._reset_rotation()
            elif which == 5:
                self._set_slice(INIT_SLICE)
            self._set_dialog({"whichSurface": SURFACE_TYPES[which - 1]})

    def _slice_max(self) -> int:
        return int(self.anat.dims[self.slice_index - 1]) if self.anat is not None else 256

    def _set_slice(self, k):
        """dispVolume's clamping: at most the anatomy's size along the axis, at least 1 (MATLAB
        reads slice 0 before clamping it, and fails)."""
        k = int(mlab.mround(float(k)))
        k = max(1, min(k, self._slice_max()))
        self.slice = float(k)
        self._set_dialog({"slice": float(k)})

    def slice_orientation_handler(self, values):
        """sliceOrientationHandler: the axis of the new orientation; the slice number stays."""
        name = values.get("sliceOrientation")
        if name in SLICE_ORIENTATIONS:
            self.slice_orientation = SLICE_ORIENTATIONS.index(name) + 1
            self._init_slice_index()
            self._set_slice(self.slice)

    def switch_overlay(self, values):
        name = values.get("overlay")
        if name in self.overlay_names:
            self.overlay_num = self.overlay_names.index(name) + 1

    def switch_file(self, field, values):
        """switchFile: load the surface (or curvature) chosen -- 'Find file' asks for one, which
        joins the top of its popup -- and show that surface; one that does not load, or has
        another number of vertices (a warning), puts the popup back to its first entry, which is
        loaded again. 'Same as surface' as a coordinate surface is the display surface
        (MATLAB tries to load a file of that name and is left with none), and follows it when
        another display surface is chosen (MATLAB keeps the copy initHandler made, although
        importSurfaceOFF then takes the new display surface as the coordinates)."""
        choice = values.get(field)
        add = False
        if choice == FIND:
            spec = "*.vff" if field == "curv" else "*.off"
            title = "VFF Curvature files (*.vff)" if field == "curv" else "OFF Surface files (*.off)"
            choice = self._file_found(title, spec, self.path)
            add = choice is not None
        loaded = None
        if choice is not None:
            if field == "curv":
                n = _vff_size(self.path, choice)
                if n is not None and n != self.n_vtcs:
                    mlr.warn("(mrSurfViewer) Curvature file %s does not match patch Nvtcs: %i vs "
                             "%i" % (choice, self.n_vtcs, n))
                else:
                    loaded = _load_curvature(self.path, choice)
            elif choice == SAME and field in ("outerCoords", "innerCoords"):
                display = "outerSurface" if field == "outerCoords" else "innerSurface"
                loaded = self.surfaces[display] or None
            else:
                loaded = self._load(choice)
        if loaded is not None:
            if field == "curv":
                self.curv = loaded
            else:
                self.surfaces[field] = loaded
                self.which = _SURF_FIELDS.index(field) + 1
                if field in ("outerSurface", "innerSurface"):
                    coords = "outerCoords" if field == "outerSurface" else "innerCoords"
                    if self.params.get(coords) == SAME:
                        self.surfaces[coords] = loaded
            self._set_dialog({"whichSurface": SURFACE_TYPES[self.which - 1]})
            if add:
                self.lists[field] = _on_top(choice, [x for x in self.lists[field] if x != FIND]) \
                    + [FIND]
                self.params[field] = choice
                self._rebuild_dialog()
        else:
            first = self.lists[field][0]
            self._set_dialog({field: first})
            if field == "curv":
                self.curv = _load_curvature(self.path, first)
            else:
                display = "outerSurface" if field == "outerCoords" else "innerSurface"
                self.surfaces[field] = (self.surfaces.get(display) if first == SAME
                                        else self._load(first, warn=False))
        self._xform_surfaces()
        self.refresh(force=True)

    def switch_anatomy(self, values):
        """switchAnatomy: load the anatomy chosen ('Find file' asks for one, which joins the
        popup), put the surfaces in its coordinates and show it."""
        choice = values.get("anatomy")
        if choice == FIND:
            choice = self._file_found("Nifti file (*.hdr/*.nii)", "*.hdr;*.nii", self.path)
            if choice is None:
                self._set_dialog({"anatomy": self.lists["anatomy"][0]})
                return
            self.lists["anatomy"] = _on_top(choice, [x for x in self.lists["anatomy"]
                                                     if x != FIND]) + [FIND]
            self.params["anatomy"] = choice
            self._rebuild_dialog()
        if not self._init_anatomy(choice):
            return
        self.refresh(5, force=True)

    # -- the scene: dispSurface / dispVolume ---------------------------------------------------
    def scene(self) -> Scene:
        if self.which <= 4:
            return self._surface_scene()
        return self._volume_scene()

    def _surface_scene(self) -> Scene:
        field = _SURF_FIELDS[self.which - 1]
        surf = self.arrays.get(field)
        title = ""
        if surf is None or self.curv is None:
            status = f"(no {SURFACE_TYPES[self.which - 1].lower()} loaded)"
            return Scene(self.scene_name, [], camera=self.camera(), title=title, status=status,
                         on_camera=self._camera_turned)
        key = (surf.vtcs, surf.tris, self.curv, self.overlay_num if self.overlays else 0)
        if not _same_key(key, self._mesh_key) or self._mesh is None:
            vt = _centred(self._cache, surf.vtcs)
            faces = _faces(self._cache, surf.tris)
            c = np.asarray(self.curv, dtype=float).ravel()
            if self.overlays:
                # MATLAB: c = [c c c] -- the curvature itself as a colour (truecolour is
                # clamped to 0-1) -- and the overlay over it where it is not NaN
                rgb = np.clip(np.column_stack([c, c, c]), 0.0, 1.0)
                ov = self.overlays[self.overlay_num - 1]
                use = ~np.isnan(ov)
                rgb[use] = np.clip(ov[use], 0.0, 1.0)
            else:
                rgb = surface_curvature_rgb(c)
            if len(rgb) != len(vt):
                return Scene(self.scene_name, [], camera=self.camera(),
                             status="(the curvature has %d values for %d vertices)"
                             % (len(rgb), len(vt)), on_camera=self._camera_turned)
            self._mesh = Mesh(vt, faces, colors=rgb, tag="surface")
            self._mesh_key = key
        return Scene(self.scene_name, [self._mesh], camera=self.camera(), title=title,
                     on_camera=self._camera_turned)

    def _nodes(self, coords_field, display_field):
        surf = self.arrays.get(coords_field)
        if surf is None:
            surf = self.arrays.get(display_field)
        return None if surf is None else np.asarray(surf.vtcs, dtype=float)

    def _volume_scene(self) -> Scene:
        """dispVolume: the slice ``imagesc(flipud(img'))`` -- the second other axis upward --
        with the inner (gray) and outer (olive) nodes on it."""
        if self.anat is None:
            return Scene(self.scene_name, [], camera=Camera(0.0, 90.0),
                         status="(no 3D anatomy loaded)")
        si = self.slice_index
        o1, o2 = self.other_dims
        k = int(self.slice)
        key = (si, k, self.anat, self.arrays["innerCoords"], self.arrays["innerSurface"],
               self.arrays["outerCoords"], self.arrays["outerSurface"])
        if _same_key(key, self._volume_key) and self._volume_items is not None:
            return Scene(self.scene_name, self._volume_items, camera=Camera(0.0, 90.0),
                         status=self.status, on_move=self._mouse_move)
        img = self.anat.slice(si, k)                        # dims(o1) x dims(o2)
        shown = np.flipud(np.asarray(img).T)
        max_dim = self.anat.dims[o2 - 1] + 1
        items = [_gray_image_plane(shown, plane_transform(y_axis=(0.0, -1.0, 0.0)))]
        for nodes, colour, tag in ((self._nodes("innerCoords", "innerSurface"), SURF_INNER_DOTS,
                                    "inner"),
                                   (self._nodes("outerCoords", "outerSurface"), SURF_OUTER_DOTS,
                                    "outer")):
            if nodes is None:
                continue
            on = surface_nodes_on_slice(nodes, si, k)
            pts = np.column_stack([on[:, o1 - 1], -(max_dim - on[:, o2 - 1]),
                                   np.zeros(len(on))])
            items.append(Points(pts, color=colour, size=DOT_SIZE, tag=tag))
        self._volume_items, self._volume_key = items, key
        return Scene(self.scene_name, items, camera=Camera(0.0, 90.0), status=self.status,
                     on_move=self._mouse_move)

    def mouse_coords(self, x, y):
        """getMouseCoords: the voxel under image axes position (x, y) of the slice shown, or
        None outside the image."""
        if self.anat is None:
            return None
        o1, o2 = self.other_dims
        mx, my = int(mlab.mround(x)), int(mlab.mround(y))
        n1, n2 = self.anat.dims[o1 - 1], self.anat.dims[o2 - 1]
        if mx < 1 or mx > n1 or my < 1 or my > n2:
            return None
        vol = [0, 0, 0]
        vol[self.slice_index - 1] = int(self.slice)
        vol[o1 - 1] = mx
        vol[o2 - 1] = n2 - my + 1
        return vol

    def _mouse_move(self, hit):
        """mrSurfViewerMouseMove: 'x,y,z' of the voxel under the mouse in the status line."""
        vol = None
        if hit is not None and hit.x is not None:
            vol = self.mouse_coords(hit.x, hit.y)
        text = "" if vol is None else "%d,%d,%d" % tuple(vol)
        if text == self.status:
            return None
        self.status = text
        return self.scene()


# ==============================================================================================
# mrFlatViewer
# ==============================================================================================
_FLAT_FILE_FIELDS = ("outerCoordsFileName", "innerCoordsFileName", "curvFileName")
_FLAT_HELP = {
    "outerCoordsFileName": "The outer (gray matter) file",
    "innerCoordsFileName": "The inner (white matter) file",
    "curvFileName": "The curvature file. This is a file that can be created from the inner (WM) "
                    "and outer (GM)  surface with the command calcCurvature",
    "anatFileName": "The 3D anatomy file",
}
#: mrFlatViewer's 3-D anatomy view: dot colours of the white and gray matter nodes and of the
#: patch's nodes when the patch colouring gives none.
WM_DOTS, GM_DOTS = (1.0, 1.0, 1.0), (1.0, 1.0, 0.0)
#: computeROIOverlay's patch, drawn with FaceAlpha 0.4 over the surface.
ROI_ALPHA = 0.4
#: Dialog fields whose edit only turns the view or steps the slice (MATLAB's sliders).
_VIEW_ONLY_FIELDS = ("rotate", "tilt", "slice")


def _flat_like(name) -> bool:
    low = name.lower()
    return ("flat" in low and "inflate" not in low) or "patch" in low


def _anatomy_ok(path, name) -> bool:
    from ..io.mlrimage import read_nifti_header
    full = _full(path, name)
    if not os.path.isfile(full):
        return False
    try:
        return read_nifti_header(full) is not None
    except Exception:  # noqa: BLE001
        return False


def _anatomy_name(path, found) -> str:
    """How an anatomy file chosen with a file dialog is kept: by its name when it is in the
    viewer's folder ``path``, otherwise by its full path -- switchAnatomy's ``fullfile(pathname,
    filename)`` for a file from another folder, which MATLAB's makeFlat and loadSurfHandler find
    too (they take a name with a directory part as it stands). (MATLAB's test compares
    uigetfile's folder, which ends in a separator, with the viewer's, which does not, and so
    keeps even a file of the folder by its full path.)"""
    full = os.path.abspath(os.fspath(found))
    if path and os.path.dirname(full) == os.path.abspath(str(path)):
        return os.path.basename(full)
    return full


def _rows_member(a, b) -> np.ndarray:
    """``ismember(a, b, 'rows')`` for n x 3 integer-valued arrays (NaN rows never match)."""
    a = np.asarray(a, dtype=float).reshape(-1, 3)
    b = np.asarray(b, dtype=float).reshape(-1, 3)
    b = b[np.all(np.isfinite(b), axis=1)]
    out = np.zeros(len(a), dtype=bool)
    if not len(b) or not len(a):
        return out
    good = np.all(np.isfinite(a), axis=1)
    view = np.dtype((np.void, 3 * 8))
    ka = np.ascontiguousarray(a[good]).view(view).ravel()
    kb = np.ascontiguousarray(b).view(view).ravel()
    out[good] = np.isin(ka, kb)
    return out


def compute_roi_overlay(v, base_coords) -> np.ndarray:
    """mrFlatViewer's computeROIOverlay: an n x 3 colour per vertex of ``base_coords`` (n x 3,
    rounded array coordinates of the base's anatomy) -- the colour of the ROI holding it, the
    selected ROIs in the selectedROIColor preference, NaN elsewhere -- for the ROIs the view
    shows ('none': none; showROIs naming 'selected': the selected ones; otherwise all).

    MATLAB's test ``if roinum ~= selectedROI`` (kept): with several ROIs selected an ROI keeps
    its own colour only when it is none of them; with none selected ``roinum ~= []`` is empty,
    i.e. false, so every ROI is drawn in selectedROIColor (unless that is 'none') -- unlike the
    main window, which colours only the selected ROI."""
    from ..core.colormaps import color2rgb
    from ..core.view import view_get
    from ..render.rois import xform_roi_coords
    base_coords = np.asarray(base_coords, dtype=float).reshape(-1, 3)
    out = np.full((len(base_coords), 3), np.nan)
    n_rois = int(view_get(v, "numberofROIs") or 0)
    cur = view_get(v, "currentROI")              # None, one number, or an array of several
    selected = [] if cur is None or is_empty(cur) else [int(x) for x in np.ravel(cur)]
    selected_color = get_pref("selectedROIColor")
    show = view_get(v, "showROIs")
    show = str(show[0] if isinstance(show, (list, tuple)) and show else show or "")
    if show == "none":
        return out
    rois = selected if "selected" in show else list(range(1, n_rois + 1))
    for r in rois:
        coords = view_get(v, "roiCoords", r)
        if is_empty(coords):
            continue
        base2roi = np.asarray(view_get(v, "base2roi", r), dtype=float)
        vox = view_get(v, "roiVoxelSize", r)
        own = bool(selected) and all(r != s for s in selected)
        if own or str(selected_color) == "none":
            color = tuple(float(c) for c in np.ravel(view_get(v, "roiColorRGB", r))[:3])
        else:
            color = color2rgb(selected_color)
        rb = xform_roi_coords(coords, np.linalg.inv(base2roi), vox, [1.0, 1.0, 1.0])
        if rb is None:
            continue
        rb = mlab.mround(np.asarray(rb, dtype=float))[:3].T
        out[_rows_member(base_coords, rb)] = color
    return out


def make_flat_from_radius(flat, radius, start_point=None, surf_file_name=None, *, surf=None):
    """mrFlatViewer's makeFlatFromRadius(flat, radius, startPoint, surfFileName): the patch of
    the parent (white matter) surface within ``radius`` mm of a start point, along its edges.
    MATLAB calls it three ways, told apart by its arguments (nargin):

    * with ``surf_file_name`` (initHandler): the parent ``<flat.path>/<name>.off`` is loaded
      (loadSurfOFF; None when it cannot be -- MATLAB's ``flat = []``; ``surf``: the parent
      already loaded, as loadSurfOFF returns it) and its edge lengths in
      world (SurfRelax, mm) coordinates, find3DNeighbourDists of findConnectionMatrix, kept as
      ``distanceMatrix``, with ``parentSurfaceName`` (the name with .off), ``nParent`` ([Nvtcs
      Ntris Nedges]) and ``parent`` (its ``vtcs`` and ``tris``) -- once per surface;
    * with ``start_point`` (a world point; also setFlatStartPoint): ``startVertex``, the parent
      vertex nearest to it (assignToNearest; 1-based), ``startPoint``, that vertex's
      coordinates rounded, and ``distance``, dijkstra's distance of every parent vertex from it
      (the MEX file's: the start vertex at eps, flatmesh/mesh.py ``dijkstra``);
    * always (setFlatRadius passes the radius alone, reusing ``distance``): ``radius`` and the
      patch -- ``patch2parent`` (n x 2, 1-based: 1..n and the parent vertices with ``distance <
      radius`` in increasing order), ``Nvtcs``, ``tris`` (the parent's triangles whose three
      vertices are in the patch, in the parent's order, renumbered 1-based), ``Ntris``,
      ``vtcs`` (the parent's world coordinates of the patch's vertices), ``Nedges`` (Nvtcs +
      Ntris - 1) and ``nPatch``.

    ``flat`` is a struct (or dict) with ``path`` and, after the first call, the fields above.
    Returns a new struct; ``flat`` and its arrays are not changed."""
    from ..flatmesh.mesh import (assign_to_nearest, dijkstra, find_3d_neighbour_dists,
                                 find_connection_matrix)
    out = MatStruct(flat)
    if surf_file_name is not None:
        surf_file_name = setext(str(surf_file_name), "off")
        if surf is None:
            surf = _load_surface("", os.path.join(str(out.path), surf_file_name))
        if surf is None:
            return None
        vtcs = np.asarray(surf.vtcs, dtype=float)
        tris = np.asarray(surf.tris)
        conn = find_connection_matrix(len(vtcs), np.asarray(tris, dtype=np.int64) - 1)
        # (MATLAB could scale find3DNeighbourDists to the voxel size; it converted the start
        #  point to world coordinates instead)
        out.distanceMatrix = find_3d_neighbour_dists(conn, vtcs)
        out.parentSurfaceName = surf_file_name
        out.nParent = np.array([[_num(surf.Nvtcs), _num(surf.Ntris), _num(surf.Nedges)]])
        out.parent = MatStruct(tris=tris, vtcs=vtcs)
    parent_vtcs = np.asarray(out.parent.vtcs, dtype=float)
    if start_point is not None:
        point = np.ravel(np.asarray(start_point, dtype=float))[:3]
        k = int(assign_to_nearest(parent_vtcs, point)[0][0])
        out.startVertex = float(k + 1)
        out.startPoint = mlab.mround(parent_vtcs[k]).reshape(1, 3)
        out.distance = dijkstra(out.distanceMatrix, k)
    out.radius = float(_num(radius))
    inside = np.flatnonzero(np.asarray(out.distance, dtype=float) < out.radius)
    n = len(inside)
    out.patch2parent = np.column_stack([np.arange(1, n + 1), inside + 1]).astype(float)
    out.Nvtcs = float(n)
    member = np.zeros(len(parent_vtcs), dtype=bool)
    member[inside] = True
    ptris = np.asarray(out.parent.tris, dtype=np.int64).reshape(-1, 3)
    tris = ptris[member[ptris - 1].all(axis=1)]                 # sum(ismember(...)') == 3
    out.Ntris = float(len(tris))
    # [tf tris] = ismember(tris(:), patch2parent(:,2)): positions in the sorted parent list
    out.tris = (np.searchsorted(inside + 1, tris) + 1).astype(float).reshape(-1, 3)
    out.vtcs = parent_vtcs[inside]
    out.Nedges = out.Nvtcs + out.Ntris - 1
    out.nPatch = np.array([[out.Nvtcs, out.Ntris, out.Nedges]])
    return out


class FlatViewer(_Viewer):
    """``mrFlatViewer(flat, outer, inner, curv, anat, viewNum)``: the state of MATLAB's
    gFlatViewer and its callbacks.

    ``flat`` is a flat patch file (.off with a #PATCH header; relative to ``path``, by default
    its own directory), a flat as a struct with ``vtcs`` (:func:`quick_flat_surface`'s), or --
    makeFlat's call -- a patch given by a start point and a radius: a struct with ``path``,
    ``parentSurfaceName``, ``startPoint`` (in the coordinates of ``view``'s current base) and
    ``radius``. ``outer`` / ``inner`` / ``curv`` / ``anat`` are the file names to offer first
    (None: found as MATLAB finds them: the patch's parent surface, its 'GM' partner,
    '<inner>_Curv.vff' ...). ``view``: the view the viewer was opened from (MATLAB's viewNum):
    adds the 'Current overlay' patch colourings and the displayROIs box (and is needed for a
    start point). ``offset``, ``fix_freesurfer_offset``, ``matlab_coords``: as
    :class:`SurfViewer`. ``fix_start_point``: as analysis/makeflat.py's -- the start point is
    converted to the surfaces' world coordinates where the surfaces really are (MATLAB's
    conversion, one voxel off for an anatomy header storing pixdim(6:8) = 0, with False).
    ``matlab_anatomy_order``: the anatomy popup in MATLAB's order -- the last valid anatomy of
    its list first, and loaded -- where by default the anatomy given (the base's) heads it and is
    loaded; only a folder holding several anatomies tells them apart.

    ``ok`` is False when MATLAB's initHandler would have returned. :meth:`show` opens the dialog
    'View flat patch location on surface' ('Set parameters for flat patch' for a patch given
    by a radius) and the window.

    A patch given by a radius (:attr:`radius_flat`; MATLAB's ``isfield(flat,'radius')``) is cut
    from the parent surface by :func:`make_flat_from_radius` and changes with the dialog's
    radius (setFlatRadius, :meth:`set_flat_radius`) and x / y / z (setFlatStartPoint,
    :meth:`set_flat_start_point`: the start point snaps to the nearest vertex); its patch view
    is a 3-D view turned by the rotate / tilt rows (MATLAB's sliders, on for it). makeFlat shows
    the fields in its own modal dialog (analysis/makeflat.py): :meth:`dialog_info` gives the
    rows with :meth:`field_changed` as each field's callback, :meth:`apply_edits` applies values
    as if typed (a script's, or edits whose callback did not run)."""

    window = FLAT_WINDOW
    scene_name = "mrFlatViewer"
    dialog_title = "View flat patch location on surface"

    def __init__(self, flat, outer=None, inner=None, curv=None, anat=None, view=None, *,
                 path=None, offset=None, fix_freesurfer_offset=None, matlab_coords=False,
                 fix_start_point=True, matlab_anatomy_order=False):
        super().__init__()
        self.ok = False
        self.view = view
        self.matlab_coords = bool(matlab_coords)
        self.fix_start_point = bool(fix_start_point)
        self.matlab_anatomy_order = bool(matlab_anatomy_order)
        self._offset_arg, self._fix_arg = offset, fix_freesurfer_offset
        self.surfaces = {"outer": None, "inner": None}    # (name, world surface)
        self.arrays = {"outer": None, "inner": None}      # array coordinates
        self.curv = None
        self.anat = None
        self.xform = None
        self.which = 1
        self.patch_coloring = 1
        self.display_rois = False
        self.roi_overlays = {}
        self.title = ""
        self.lists = {}
        self.radius_flat = False       # a patch given by start point and radius (makeFlat's)
        self.start_xyz = None          # its start point's x / y / z (the dialog's, snapped)
        self.coloring_types = list(PATCH_COLORING_TYPES)
        if view is not None:
            self.coloring_types += ["Current overlay", "Current overlay with patch"]
        self.coloring_types.append("None")
        self._scene_key = self._scene_items = None
        self._colors_key = self._colors = None
        self._redraws = 0              # redraws other than a turn of the view or a slice step
        # the axes as MATLAB's figure leaves them (:meth:`_disp_surface`): held once the 3-D
        # anatomy was shown (dispVolume's 'hold on'; MATLAB's NextPlot 'add'), the view as
        # imagesc(0) / view([0 90]) left it (from above) rather than setViewAngle, and YDir --
        # what MATLAB recorded at every step of flatviewer_check parts B and C
        self._held = False
        self._top = False
        self._ydir = "normal"
        #: surfaces initHandler has read already (a radius patch's parent, which is also the
        #: inner surface), by file: each is read once
        self._preloaded = {}
        try:
            self._init(flat, outer, inner, curv, anat, path)
        finally:
            self._preloaded = {}

    # -- initHandler ---------------------------------------------------------------------------
    def _init(self, flat, outer, inner, curv, anat, path):
        if isinstance(flat, (str, os.PathLike)):
            flat = os.fspath(flat)
            if path is None:
                path = os.path.dirname(os.path.abspath(flat))
                flat = os.path.basename(flat)
            self.path = str(path)
            name = setext(flat, "off")
            surf = _load_surface(self.path, name)
            if surf is None or "parentSurfaceName" not in surf:
                mlr.disp(f"(mrFlatViewer) {stripext(name)} is not a flat file")
                return
            surf = surf.copy(deep=False)
            surf.parentSurfaceName = get_last_dir(str(surf.parentSurfaceName))
            self.flat = surf
            self.flat_name = stripext(name)
            # flats with the same parent (MATLAB compares the stored name with this one's last
            # path component, so a parent stored with its path matches none)
            others = []
            for f in sorted(os.listdir(self.path)):
                if not f.lower().endswith(".off") or f == name:
                    continue
                h = _surface_header(self.path, f)
                if h is not None and "parentSurfaceName" in h and \
                        str(h.parentSurfaceName) == surf.parentSurfaceName:
                    others.append(f)
            self.flat_list = [self.flat_name] + others
        elif isinstance(flat, (MatStruct, dict)) and "radius" in flat:
            anat = self._init_radius(flat, anat)
            if anat is None:
                return
        elif isinstance(flat, MatStruct) and "vtcs" in flat:
            self.flat = flat
            self.flat_name = str(flat.get("filename", ""))
            self.path = str(path if path is not None else flat.get("path", ""))
            self.flat_list = [self.flat_name]
        else:
            raise TypeError(f"(mrFlatViewer) flat: a file name or a flat struct, not "
                            f"{type(flat).__name__}")
        self.n_parent = int(np.ravel(np.asarray(self.flat.nParent, dtype=float))[0])
        path = self.path
        # inner: the patch's parent, then surfaces with its stem
        check_more = True
        if not inner:
            parent = str(self.flat.parentSurfaceName)
            if os.path.isfile(_full(path, parent)):
                inner_list = [get_last_dir(parent)]
            else:
                found = self._file_found(f"Find parent surface {parent}", "*.off", path)
                if found is None:
                    return
                inner_list, check_more = [found], False
        else:
            inner_list = [inner]
        if check_more:
            stem = _stripext_delim(stripext(stripext(inner_list[0])), "WM")
            for full in sorted(glob.glob(os.path.join(glob.escape(path), glob.escape(stem)
                                                      + "*.off"))):
                f = os.path.basename(full)
                if f not in inner_list and "GM" not in f and not _flat_like(f) and \
                        self._matches(_surface_header(path, f)):
                    inner_list.append(f)
        first = self._first_loadable(inner_list)
        if first is None:
            mlr.warn(f"(mrFlatViewer) Could not load inner surface {inner_list[0]}")
            return
        self.surfaces["inner"] = first
        inner_list = _on_top(first[0], inner_list) + [FIND]
        # outer: '<stem>GM.off', then surfaces with the stem and no 'WM'
        if not outer:
            guess = _stripext_delim(stripext(stripext(inner_list[0])), "WM") + "GM.off"
            if os.path.isfile(_full(path, guess)):
                outer_list = [guess]
            else:
                found = self._file_found("Find outer surface", "*.off", path)
                if found is None:
                    return
                outer_list, check_more = [found], False
        else:
            outer_list = [outer]
        if check_more:
            # MATLAB's test: not already among the *inner* surfaces, no 'WM' (it appends a name
            # already offered, which putOnTopOfList drops again)
            stem = _stripext_delim(stripext(stripext(inner_list[0])), "WM")
            for full in sorted(glob.glob(os.path.join(glob.escape(path), glob.escape(stem)
                                                      + "*.off"))):
                f = os.path.basename(full)
                if f not in inner_list and "WM" not in f and not _flat_like(f) and \
                        self._matches(_surface_header(path, f)):
                    outer_list.append(f)
        first = self._first_loadable(outer_list)
        if first is None:                               # (MATLAB returns without a word)
            mlr.warn(f"(mrFlatViewer) Could not load outer surface {outer_list[0]}")
            return
        self.surfaces["outer"] = first
        outer_list = _on_top(first[0], outer_list) + [FIND]
        # curvature
        check_more = True
        if not curv:
            guesses = [stripext(inner_list[0]) + "_Curv.vff",
                       _stripext_delim(stripext(stripext(inner_list[0])), "WM") + "Curv.vff"]
            curvs = [g for g in guesses if os.path.isfile(_full(path, g))][:1]
            if not curvs:
                found = self._file_found("Find curvature file", "*.vff", path)
                if found is None:
                    return
                curvs, check_more = [found], False
        else:
            curvs = [curv]
        if check_more:
            for f in sorted(os.listdir(path)):
                if f.lower().endswith(".vff") and f not in curvs and \
                        _vff_size(path, f) == self.n_parent:
                    curvs.append(f)
        first = next((n for n in curvs if _vff_size(path, n) == self.n_parent), None)
        self.curv = _load_curvature(path, first) if first is not None else None
        if self.curv is None:
            mlr.warn("(mrFlatViewer) Could not find a matching .vff curvature file. You will need "
                     "to use calcCurvature to compute a curvature file from the inner (WM) and "
                     "outer (GM) surfaces.")
            return
        curvs = _on_top(first, curvs) + [FIND]
        # anatomy: the one given, the ones here, those one directory up on top; the readable
        # ones in reverse order (MATLAB: "so that the list matches what is loaded")
        anats = [anat] if anat else []
        for ext in (".hdr", ".nii"):
            for f in sorted(os.listdir(path)):
                if f.lower().endswith(ext) and f not in anats:
                    anats.append(f)
        up = os.path.dirname(os.path.abspath(path))
        for ext in (".hdr", ".nii"):
            for f in sorted(os.listdir(up)) if os.path.isdir(up) else []:
                if f.lower().endswith(ext):
                    anats = _on_top(os.path.join("..", f), anats)
        if not anats:
            found = self._file_found("Find 3D anatomy", "*.hdr;*.nii", path)
            if found is None:
                return
            anats = [found]
        anats = [a for a in anats if _anatomy_ok(path, a)][::-1]
        if not anats:
            mlr.warn("(mrFlatViewer) Could not find any valid 3D anatomies")
            return
        if anat and anat in anats and not self.matlab_anatomy_order:
            # the anatomy asked for (from the menu: the base's own anatFileName; makeFlat: the
            # clicked base's, whose header converted the start point) is the one loaded and heads
            # the popup; MATLAB loads every valid one in turn and keeps the last, which need not
            # be it -- the surfaces would then be in another anatomy's array coordinates, and
            # makeFlat's params.anatFileName (the grid of the flat base) another anatomy than the
            # one x / y / z are in (``matlab_anatomy_order=True`` reproduces it)
            anats = _on_top(anat, anats)
        if not self._init_anatomy(anats[0]):
            mlr.warn(f"(mrFlatViewer) Could not load nifti file {anats[0]}")
            return
        self.lists = {"outerCoordsFileName": outer_list, "innerCoordsFileName": inner_list,
                      "curvFileName": curvs, "anatFileName": anats + [FIND]}
        self.ok = True

    def _init_radius(self, flat, anat):
        """initHandler's branch for a patch given by a start point and a radius (makeFlat's
        call): the anatomy (asked for when none is given), the start point converted from the
        view's base to the surfaces' world coordinates (``hdr.sform44 \\ basexform``, then
        array2world of the anatomy's header as cbiReadNiftiHeader reads it:
        analysis/makeflat.py ``_clicked_world_point``, ``fix_start_point``), the patch
        (:func:`make_flat_from_radius`) and its name from the start vertex's coordinates in the
        array coordinates of that header (rounded twice, as MATLAB rounds them). Returns the
        anatomy's name for initHandler's list, or None (after a message) when it cannot go on.
        With the corrected conversion the surfaces are shown where the base the user clicked has
        them (its offset correction removed, as Plots > Flat Viewer places them)."""
        from ..analysis.makeflat import _array2world, _clicked_world_point, flat_name
        from ..io import nifti
        if self.view is None:
            raise ValueError("(mrFlatViewer) a patch given by start point and radius needs the "
                             "view whose base the start point was clicked in (viewNum)")
        path = str(flat["path"])
        self.path = path
        if not anat:
            with _BUSY.paused():
                found = mlr.ui.get_file("Select 3D Anatomy File", path, "*.hdr;*.nii")
            if isinstance(found, (list, tuple)):
                found = found[0] if found else None
            if not found:
                return None
            anatomy_file = os.fspath(found)
            # (MATLAB lists the bare name, which it looks for in the surfaces' folder: a file
            # chosen elsewhere is kept by its full path here, as switchAnatomy keeps one)
            anat = _anatomy_name(path, anatomy_file)
        elif not os.path.dirname(str(anat)):
            # no path: the anatomy is in the parent surface's folder
            anatomy_file = os.path.join(path, str(anat))
        else:
            # a name with a directory part (a base's anatFileName chosen one folder up, or kept by
            # its full path): relative to the parent surface's folder, as the viewer's lists and
            # importFlatOFF take it, and listed as it is, so that the popup and the params name
            # the file the start point was converted with. (MATLAB reads it relative to the
            # current directory and lists it by its bare name, which it then looks for in the
            # surfaces' folder: another file, or none)
            anatomy_file = _full(path, str(anat))
        try:
            hdr = nifti.read_header(anatomy_file) if os.path.isfile(anatomy_file) else None
        except Exception:  # noqa: BLE001  (not a NIfTI/Analyze file)
            hdr = None
        if hdr is None:
            mlr.warn(f"(mrFlatViewer) Could not load anatomy {anatomy_file}")
            return None
        world, delta = _clicked_world_point(self.view, flat["startPoint"], hdr, path,
                                            self.fix_start_point)
        array2world = _array2world(hdr)
        parent_name = str(flat["parentSurfaceName"])
        parent_file = setext(parent_name, "off")
        parent = _load_surface(path, parent_file)
        made = make_flat_from_radius(flat, flat["radius"], world, parent_name, surf=parent)
        if made is None:
            mlr.warn(f"(mrFlatViewer) Could not load the surface {setext(parent_name, 'off')}")
            return None
        # (the parent is the inner surface initHandler loads next: read once)
        self._preloaded[self._file_key(parent_file)] = parent
        # "convert start point back to base coordinates to print flat name"
        start = mlab.mround(np.linalg.solve(array2world, np.r_[np.ravel(made.startPoint)[:3],
                                                               1.0]))[:3]
        self.start_xyz = tuple(float(c) for c in start)
        made.name = flat_name(parent_name, *self.start_xyz, made.radius)
        made.array2worldXform = array2world
        self.flat = made
        self.flat_name = str(made.name)
        self.flat_list = [self.flat_name]
        self.radius_flat = True
        self.dialog_title = RADIUS_DIALOG_TITLE
        if not self.matlab_coords and self._offset_arg is None:
            self._offset_arg = np.asarray(delta, dtype=float)
        return anat

    def _matches(self, hdr) -> bool:
        return hdr is not None and _n_vtcs(hdr) == self.n_parent

    def _first_loadable(self, names):
        """The first of ``names`` that loads with the parent's number of vertices, as
        ``(name, surface)`` (initHandler's loop over myLoadSurface), or None. Each surface is
        read once."""
        for name in names:
            loaded = self._load(name, warn=False)
            if loaded is not None:
                return loaded
        return None

    def _file_key(self, name) -> str:
        """The file a surface name in the viewer's folder stands for (``_preloaded``'s key)."""
        return os.path.normcase(os.path.abspath(setext(_full(self.path, name), "off")))

    def _load(self, name, warn=True):
        """myLoadSurface: ``(name, surface)`` if it loads with the parent's number of vertices
        (otherwise None, with a warning once the viewer is up). A surface initHandler has read
        already (``_preloaded``) is not read again."""
        if name in (None, "", FIND):
            return None
        surf = self._preloaded.get(self._file_key(name))
        if surf is None:
            surf = _load_surface(self.path, name)
        if surf is None:
            return None
        if _n_vtcs(surf) != self.n_parent:
            if warn:
                n_tris = np.ravel(np.asarray(self.flat.nParent, dtype=float))
                mlr.warn("(mrFlatViewer) Surface %s does not match patch Nvtcs: %i vs %i, Ntris: "
                         "%i vs %i" % (name, self.n_parent, _n_vtcs(surf),
                                       int(n_tris[1]) if n_tris.size > 1 else 0,
                                       int(_num(surf.Ntris))))
            return None
        return (name, surf)

    def _offset(self, anat_file):
        if self._offset_arg is not None:
            return self._offset_arg
        return _default_offset(self.path, anat_file, self._fix_arg)

    def _init_anatomy(self, name) -> bool:
        full = _full(self.path, name)
        anat, xform = _read_anatomy(full, self._offset(full), self.matlab_coords)
        if anat is None:
            return False
        self.anat, self.xform = anat, xform
        self._xform_surfaces()
        return True

    def _xform_surfaces(self):
        """xformSurfaces: the inner and outer surfaces in the anatomy's array coordinates."""
        old = dict(self.arrays)
        for key in ("inner", "outer"):
            entry = self.surfaces[key]
            self.arrays[key] = None if entry is None else _in_array_coords(self, *entry)
        if any(self.arrays[k] is not old.get(k) for k in self.arrays):
            self.roi_overlays = {}

    @property
    def patch_vertices(self) -> np.ndarray:
        """The parent vertices of the patch, 0-based (``patch2parent(:,2) - 1``)."""
        return np.asarray(np.asarray(self.flat.patch2parent, dtype=float)[:, 1],
                          dtype=np.int64) - 1

    # -- the dialog ----------------------------------------------------------------------------
    def params_info(self) -> list:
        info = [["whichSurface", list(FLAT_SURFACE_TYPES), "type=popupmenu",
                 "Choose which surface to view the patch on"],
                ["patchColoring", list(self.coloring_types), "type=popupmenu",
                 "Choose how to color the patch"]]
        if self.view is not None:
            info.append(["displayROIs", 0, "type=checkbox", "Display the ROIs"])
        info.append(["path", self.path, "editable=0", "The directory path to the flat file"])
        if self.radius_flat:
            p = self.params
            info.append(["flatFileName", str(p.get("flatFileName", self.flat.name)), "editable=1",
                         "The flat patch file"])
            info.append(["radius", float(_num(p.get("radius", self.flat.radius))),
                         "incdec=[-5 5]", "minmax=[1 inf]",
                         "Set the radius in mm of the flat patch"])
            for k, c in enumerate("xyz"):
                info.append([c, float(_num(p.get(c, self.start_xyz[k]))), "incdec=[-10 10]",
                             "minmax=[1 inf]",
                             "Set the start %s position of patch. Note that if you modify this "
                             "field it will get reset to the closest [x y s] point that is on "
                             "the surface." % c])
        elif len(self.flat_list) == 1:
            info.append(["flatFileName", self.flat_list[0], "editable=0", "The flat patch file"])
        else:
            info.append(["flatFileName", list(self.flat_list), "The flat patch file"])
        for field in _FLAT_FILE_FIELDS:
            info.append([field, list(self.lists[field]), _FLAT_HELP[field]])
        info.append(["anatFileName", list(self.lists["anatFileName"]), _FLAT_HELP["anatFileName"]])
        info += self._view_rows(self.anat.dims[2] if self.anat is not None else 256)
        return info

    def dialog_info(self, callbacks=True) -> list:
        """:meth:`params_info` for a modal dialog of someone else's (makeFlat's 'Set parameters
        for flat patch'): with ``callbacks``, each field MATLAB gives a callback (and the rows
        of its sliders) calls :meth:`field_changed` -- core/ui.py FieldCallbacks."""
        info = self.params_info()
        if not callbacks:
            return info
        quiet = {"path"} | ({"flatFileName"} if self.radius_flat else set())
        return [row + ["callback", self.field_changed, "callbackArg", row[0]]
                if row[0] not in quiet else row for row in info]

    def defaults(self) -> dict:
        d = super().defaults()
        d["whichSurface"] = FLAT_SURFACE_TYPES[self.which - 1]
        d["patchColoring"] = self.coloring_types[self.patch_coloring - 1]
        if self.view is not None:
            d["displayROIs"] = 1 if self.display_rois else 0
        d.update(rotate=float(self.h_pos), tilt=float(self.v_pos), slice=float(self.slice))
        return d

    def returned_params(self, values) -> dict:
        """mrFlatViewer's return: the values with ``flatFileName`` made a file name
        (``setext(fixBadChars(stripext(name)),'off')``) and, for a patch given by a radius, the
        start vertex (``startVertex``, 1-based)."""
        out = dict(values)
        out["flatFileName"] = setext(fix_bad_chars(stripext(str(out.get("flatFileName", "")))),
                                     "off")
        if self.radius_flat and self.flat is not None and "startVertex" in self.flat:
            out["startVertex"] = float(_num(self.flat.startVertex))
        return out

    def dialog_callback(self, values):
        """An edit in the dialog: MATLAB's callback of the field edited (whichSurfaceCallback,
        patchColoringCallback, switchFlat, setFlatRadius, setFlatStartPoint, switchFile,
        switchAnatomy, the sliders), then the window redrawn. Every redraw but a turn of the
        view or a slice step computes the 'Current overlay' colours again (MATLAB's dispSurface
        calls getPatchColoring each time: the main window's overlay may have changed
        meanwhile)."""
        self._apply(values)
        self.draw()
        return None

    def apply_edits(self, values, redraw=True):
        """``values`` (field name -> value) as if typed into the dialog: each field that differs
        from what the dialog shows runs its callback, in the dialog's order; a new x, y and z
        together are one start point (setFlatStartPoint once, with all three). Names the dialog
        does not have are ignored. makeFlat's script values and the edits whose callback did not
        run before OK. The window is redrawn if it is open (and ``redraw``: not after OK, when it
        closes)."""
        new = dict(self.params)
        new.update({k: x for k, x in dict(values).items() if k in self.params})
        if self._apply(new) and redraw and self.handle is not None and not self.handle.closed:
            self.draw()

    def _apply(self, values) -> list:
        """The callbacks of the fields of ``values`` that differ from :attr:`params`, one field
        after the other (each callback sees the dialog as the earlier ones left it). Returns the
        fields edited."""
        values = dict(values)
        edited = [k for k in values if not _same(values.get(k), self.params.get(k))]
        if any(k not in _VIEW_ONLY_FIELDS for k in edited):
            self._redraws += 1
        xyz = [k for k in edited if k in ("x", "y", "z")] if self.radius_flat else []
        for k in edited:
            if k in xyz:
                if k != xyz[0]:
                    continue
                for c in xyz:
                    self.params[c] = values[c]
            else:
                self.params[k] = values[k]
            self._callback_for(k, dict(self.params))
        return edited

    def field_changed(self, field, values):
        """The callback of one field of a modal dialog showing this viewer's fields (core/ui.py
        FieldCallbacks, ``fn(field, values)``): MATLAB's callback of that field, with the dialog's
        values, then the window redrawn under the wait cursor. mrParamsSet inside it is
        ``mlr.ui.params_set``; rows the dialog has not shown yet (rotate and tilt after a turn of
        the view with the mouse) are set first, unless the user just typed into that row."""
        if self.closed or field not in values:
            return
        if values.get(field) == FIND and field in _FLAT_FILE_FIELDS + ("anatFileName",):
            # 'Find file': asked for when the dialog closes with OK (apply_edits), as the import
            # dialogs ask -- a modal dialog's popup cannot take the file found as an entry
            return
        self._in_callback += 1
        try:
            pending = self._flush_dialog(keep=(field,))
            # (a 'Find file' still showing in another popup waits for OK: not taken as a value)
            self.params.update({k: x for k, x in dict(values).items()
                                if k not in pending and not (isinstance(x, str) and x == FIND)})
            if field not in _VIEW_ONLY_FIELDS:
                self._redraws += 1
            self._callback_for(field, dict(self.params))
            with mlr.ui.wait_cursor():
                self.draw()
        finally:
            self._in_callback -= 1

    def _callback_for(self, k, values):
        """MATLAB's callback of field ``k`` (the rows of its sliders included)."""
        if k in ("whichSurface", "displayROIs"):
            self.which_surface_callback(values)
        elif k == "patchColoring":
            self.patch_coloring_callback(values)
        elif k == "flatFileName":
            if not self.radius_flat:              # (a radius patch's name has no callback)
                self.switch_flat(values)
        elif k == "radius":
            if self.radius_flat:
                self.set_flat_radius(values)
        elif k in ("x", "y", "z"):
            if self.radius_flat:
                self.set_flat_start_point(values)
        elif k in _FLAT_FILE_FIELDS:
            self.switch_file(k, values)
        elif k == "anatFileName":
            self.switch_anatomy(values)
        elif k in ("rotate", "tilt"):
            self._angle_edited(k, values)
        elif k == "slice":
            self._set_slice(values.get("slice", self.slice))

    def _angle_edited(self, k, values):
        """A rotate / tilt row (MATLAB's sliders and their text boxes, editHandler): the angle
        put into -180 ... 180; the other angle stays where it is (also after a turn of the view
        with the mouse). The surfaces and a radius patch turn (setViewAngle); a real flat's patch
        view stays seen from above (its sliders are hidden in MATLAB)."""
        typed = values.get(k, self.h_pos if k == "rotate" else self.v_pos)
        angle = wrap_angle(typed)
        if k == "rotate":
            self.h_pos = angle
        else:
            self.v_pos = angle
        if not _same(angle, typed):
            self._set_dialog({k: angle})
        if self.which in (1, 2) or (self.which == 4 and self.radius_flat):
            self._view_angle()

    def _camera_turned(self, azimuth, elevation, up):
        """The view turned with the mouse: the sliders follow (and the view is setViewAngle's)."""
        self._top, self._ydir = False, "normal"
        return super()._camera_turned(azimuth, elevation, up)

    # -- setFlatRadius, setFlatStartPoint (a patch given by a radius) ---------------------------
    def _updates_name(self, values) -> bool:
        """The callbacks rename the patch while its name is empty or the last automatic one."""
        name = values.get("flatFileName")
        return (name is None or str(name) == "") or str(name) == str(self.flat.name)

    def set_flat_radius(self, values):
        """setFlatRadius: the patch cut again for the radius typed -- from the distances already
        computed (no new Dijkstra) -- and named with the x / y / z the dialog shows (the snapped
        ones: every accepted edit of x, y or z has run setFlatStartPoint, and a refused one gets
        back the value shown, where MATLAB's gets back the last value typed, unsnapped) and that
        radius; an automatic name follows (mrParamsSet); then refreshFlatViewer."""
        update = self._updates_name(values)
        with mlr.ui.wait_cursor():
            self.flat = make_flat_from_radius(self.flat, values.get("radius", self.flat.radius))
        self.flat.name = self._patch_name(values.get("x"), values.get("y"), values.get("z"))
        changes = {"flatFileName": self.flat.name} if update else {}
        self._patch_changed(changes)

    def set_flat_start_point(self, values):
        """setFlatStartPoint: x / y / z (array coordinates of the anatomy's header, as the name
        has them) to world coordinates (``flat.array2worldXform``), the nearest vertex of the
        parent surface, Dijkstra from it again and the patch for the dialog's radius; x / y / z
        reset to that vertex's rounded coordinates (snapped) and an automatic name follows
        (mrParamsSet); then refreshFlatViewer."""
        update = self._updates_name(values)
        a2w = np.asarray(self.flat.array2worldXform, dtype=float)
        typed = np.array([_num(values.get(c, self.start_xyz[k])) for k, c in enumerate("xyz")])
        world = (a2w @ np.r_[typed, 1.0])[:3]
        with mlr.ui.wait_cursor():
            self.flat = make_flat_from_radius(self.flat, values.get("radius", self.flat.radius),
                                              world)
        start = mlab.mround(np.linalg.solve(a2w, np.r_[np.ravel(self.flat.startPoint)[:3],
                                                       1.0]))[:3]
        self.start_xyz = tuple(float(c) for c in start)
        self.flat.name = self._patch_name(*self.start_xyz)
        changes = dict(zip("xyz", self.start_xyz))
        if update:
            changes["flatFileName"] = self.flat.name
        self._patch_changed(changes)

    def _patch_name(self, x, y, z) -> str:
        """``sprintf('%s_Flat_%i_%i_%i_Rad%i.off', stripext(parentSurfaceName), x, y, z,
        radius)`` (analysis/makeflat.py flat_name: MATLAB's %i of a fraction)."""
        from ..analysis.makeflat import flat_name
        xyz = [self.start_xyz[k] if c is None else _num(c) for k, c in enumerate((x, y, z))]
        return flat_name(str(self.flat.parentSurfaceName), *xyz, self.flat.radius)

    def _patch_changed(self, changes):
        """After setFlatRadius / setFlatStartPoint: mrParamsSet, the patch's ROI overlay made
        again (MATLAB keeps the old patch's, whose vertex count no longer fits), refresh."""
        self._set_dialog(changes)
        self.roi_overlays.pop(4, None)
        self._scene_key = None
        self.refresh(force=True)

    def which_surface_callback(self, values):
        name = values.get("whichSurface")
        which = FLAT_SURFACE_TYPES.index(name) + 1 if name in FLAT_SURFACE_TYPES else self.which
        rois = bool(float(values.get("displayROIs", 1 if self.display_rois else 0) or 0))
        self.refresh(which, rois)

    def refresh(self, which=None, display_rois=None, force=False):
        """refreshFlatViewer: the surfaces (1, 2), the 3-D anatomy (3) or the patch (4). Back
        to a surface from the anatomy or the patch resets the rotation (switchToSurface); the
        anatomy starts at slice 127 (switchToVolume); a patch given by a radius is shown turned,
        its rotation reset (switchToFlat) -- also when it is shown again after a new radius or
        start point."""
        last, last_rois = self.which, self.display_rois
        which = int(which or self.which)
        display_rois = self.display_rois if display_rois is None else bool(display_rois)
        if force or which != last or display_rois != last_rois:
            self.which, self.display_rois = which, display_rois
            if which <= 2:
                if last > 2:
                    self._switch_to_surface()
                else:
                    self._disp_surface()
            elif which == 3:
                self._switch_to_volume()
            else:
                self._switch_to_flat()
            self._set_dialog({"whichSurface": FLAT_SURFACE_TYPES[which - 1]})

    # -- the axes as MATLAB's switchTo* / dispSurface / dispVolume leave them --------------------
    def _imagesc0(self):
        """dispSurface's ``cla; imagesc(0)``: the high-level image resets the axes (NextPlot
        'replace') and sets View [0 90] and YDir 'reverse' -- its 2-D view, whose automatic
        CameraUpVector reads [0 -1 0] (data coordinates: y increasing downward), frozen by
        dispSurface's camup('manual'); the window's view from above with ``ydir='reverse'`` is
        that picture (flatviewer_check B step 4, C step 1) -- unless the axes are held
        (dispVolume's 'hold on' stays for good), when it changes none of them."""
        if not self._held:
            self._top, self._ydir = True, "reverse"

    def _view_angle(self):
        """setViewAngle: the sliders' view, X/Y/ZDir 'normal'."""
        self._top, self._ydir = False, "normal"

    def _disp_surface(self):
        """dispSurface: a real flat's patch view([0 90]) first -- on held axes turned by a
        surface view it makes setViewAngle's camup [0 0 1] into [0 1 0]: from above, y up, with
        the YDir 'normal' setViewAngle left (flatviewer_check C step 4) --; imagesc(0); the
        surfaces end with setViewAngle. (A radius patch's view is what imagesc(0) leaves -- seen
        from above, y down, until a slider moves -- unless the 3-D anatomy view was shown
        before.)"""
        if self.which == 4 and not self.radius_flat:
            self._top = True
        self._imagesc0()
        if self.which <= 2:
            self._view_angle()

    def _disp_volume(self):
        """dispVolume: ``cla reset; imagesc(img); hold on; view([0 90])`` -- View [0 90], YDir
        'reverse', the automatic CameraUpVector [0 -1 0], NextPlot 'add' (as recorded)."""
        self._held, self._top, self._ydir = True, True, "reverse"

    def _switch_to_surface(self):
        self._reset_rotation()
        self._disp_surface()
        self._view_angle()

    def _switch_to_volume(self):
        self._set_slice(INIT_SLICE)
        self._disp_volume()

    def _switch_to_flat(self):
        """switchToFlat: a real flat seen from above (its sliders hidden); a radius patch with the
        sliders on, reset to 0, and setViewAngle(0, 0)."""
        if self.radius_flat:
            self._reset_rotation()
            self._disp_surface()
            self._view_angle()
        else:
            self._disp_surface()

    def patch_coloring_callback(self, values):
        """patchColoringCallback: the colouring chosen, then dispVolume (the 3-D anatomy) or
        dispSurface -- which leaves a radius patch seen from above (imagesc(0); no setViewAngle
        follows), as MATLAB shows it, until a slider or the mouse turns it."""
        name = values.get("patchColoring")
        if name in self.coloring_types:
            self.patch_coloring = self.coloring_types.index(name) + 1
        if self.which == 3:
            self._disp_volume()
        else:
            self._disp_surface()

    def _set_slice(self, k):
        """The slice of the 3-D anatomy: MATLAB's slider goes to 256 whatever the anatomy's size
        (a slice beyond it fails); here at most the size."""
        n = self.anat.dims[2] if self.anat is not None else 256
        k = max(1, min(int(mlab.mround(float(k))), int(n)))
        self.slice = float(k)
        self._set_dialog({"slice": float(k)})

    def switch_flat(self, values):
        """switchFlat: load the flat chosen in the popup."""
        name = str(values.get("flatFileName", ""))
        surf = _load_surface(self.path, setext(name, "off"))
        if surf is None or "patch2parent" not in surf:
            mlr.warn(f"(mrFlatViewer) Could not load flat {name}")
            return
        surf = surf.copy(deep=False)
        surf.parentSurfaceName = get_last_dir(str(surf.parentSurfaceName))
        self.flat = surf
        self.flat_name = stripext(name)
        self.roi_overlays = {}
        self._scene_key = None
        self.refresh(force=True)

    def switch_file(self, field, values):
        """switchFile: load the surface or curvature chosen ('Find file' asks for one, which
        joins its popup); a surface becomes the one shown. One that does not load or has another
        number of vertices than the patch's parent (a warning) puts the popup back to its first
        entry, which is loaded again."""
        choice = values.get(field)
        add = False
        if choice == FIND:
            if field == "curvFileName":
                choice = self._file_found("Select curvature file", "*.vff", self.path)
            else:
                choice = self._file_found("Select surface", "*.off", self.path)
            add = choice is not None
        loaded = None
        if choice is not None:
            if field == "curvFileName":
                n = _vff_size(self.path, choice)
                if n is not None and n != self.n_parent:
                    mlr.warn("(mrFlatViewer) Curvature file %s does not match patch Nvtcs: %i vs "
                             "%i" % (choice, self.n_parent, n))
                else:
                    loaded = _load_curvature(self.path, choice)
            else:
                loaded = self._load(choice)
        key = "outer" if field == "outerCoordsFileName" else "inner"
        if loaded is not None:
            if field == "curvFileName":
                self.curv = loaded
            else:
                self.surfaces[key] = loaded
                self._xform_surfaces()
                self.which = 1 if key == "outer" else 2
            self._set_dialog({"whichSurface": FLAT_SURFACE_TYPES[self.which - 1]})
            if add:
                self.lists[field] = _on_top(choice, [x for x in self.lists[field] if x != FIND]) \
                    + [FIND]
                self.params[field] = choice
                self._rebuild_dialog()
        else:
            first = self.lists[field][0]
            self._set_dialog({field: first})
            if field == "curvFileName":
                self.curv = _load_curvature(self.path, first)
            else:
                self.surfaces[key] = self._load(first, warn=False)
                self._xform_surfaces()
        self._scene_key = None
        self.refresh(force=True)

    def switch_anatomy(self, values):
        """switchAnatomy: load the anatomy chosen ('Find file' asks: a file from another folder is
        kept by its full path, as MATLAB keeps it -- :func:`_anatomy_name`), put the surfaces in
        its coordinates and show it."""
        choice = values.get("anatFileName")
        if choice == FIND:
            with _BUSY.paused():
                found = mlr.ui.get_file("Select 3D Anatomy File", self.path or None,
                                        "*.hdr;*.nii")
            if isinstance(found, (list, tuple)):
                found = found[0] if found else None
            if not found:
                self._set_dialog({"anatFileName": self.lists["anatFileName"][0]})
                return
            choice = _anatomy_name(self.path, found)
            self.lists["anatFileName"] = _on_top(choice, [x for x in self.lists["anatFileName"]
                                                          if x != FIND]) + [FIND]
            self.params["anatFileName"] = choice
            self._rebuild_dialog()
        if not self._init_anatomy(choice):
            mlr.warn(f"(mrFlatViewer) Could not load nifti file {choice}")
            return
        self.refresh(3, force=True)

    # -- getPatchColoring ----------------------------------------------------------------------
    def patch_colors(self):
        """getPatchColoring: ``(co, alpha, title)`` for the patch's vertices (plot/viewers.py
        :func:`patch_coloring`, and the current overlay's colours with a view)."""
        kind = self.patch_coloring
        name = self.coloring_types[kind - 1]
        outer = self.arrays["outer"].vtcs
        inner = self.arrays["inner"].vtcs
        if name == "None":
            return patch_coloring(0, self.flat, outer, inner, self.curv)
        if name in ("Current overlay", "Current overlay with patch"):
            return self._current_overlay(name == "Current overlay with patch")
        voxel_size = None
        if not self.matlab_coords and self.anat is not None:
            voxel_size = np.ravel(np.asarray(self.anat.hdr.pixdim, dtype=float))[1:4]
        return patch_coloring(kind, self.flat, outer, inner, self.curv, voxel_size)

    def _current_overlay(self, with_patch):
        """The current overlay's colours at the patch's vertices (computeOverlay on the outer
        surface's coordinates when it is shown, the inner's otherwise); 'with patch' blends them
        with the curvature through ``brighten(gray, -0.5)``."""
        from ..core.view import view_get
        from ..render.overlay import compute_overlay
        p = self.patch_vertices
        surf = self.arrays["outer"] if self.which == 1 else self.arrays["inner"]
        coords = np.asarray(surf.vtcs, dtype=float)[p]
        n = len(p)
        co = np.full((n, 3), np.nan)
        alpha = 1.0
        v = self.view
        if v is not None and not is_empty(view_get(v, "currentOverlay")):
            base2scan = view_get(v, "base2scan")
            h = np.vstack([coords.T, np.ones(n)])
            ov = compute_overlay(v, base2scan, h, [n, 1])
            if ov.get("RGB") is not None:
                rgb = np.asarray(ov.RGB, dtype=float)[:, 0, :, 0].copy()      # N x 3, overlay 1
                amap = np.asarray(ov.alphaMap, dtype=float)[:, 0, :]
                rgb[amap == 0] = np.nan
                co = rgb
                alpha = float(np.ravel(view_get(v, "alpha"))[0])
        if with_patch:
            cmap = brighten(mlab.gray(N_COLORS), -0.5)
            idx = flat_curvature_index(np.asarray(self.curv, dtype=float)[p]) - 1
            none = np.isnan(co[:, 0])
            co[none] = cmap[idx[none]]
            some = ~none
            co[some] = alpha * co[some] + (1 - alpha) * cmap[idx[some]]
            alpha = 1.0
        return co, alpha, ""

    def roi_overlay(self, which):
        """computeROIOverlay for surface ``which`` (kept per surface, as MATLAB's roiOverlays):
        the vertices' rounded coordinates (the patch's on the inner surface for the patch)."""
        if which not in self.roi_overlays:
            if which <= 2:
                vt = (self.arrays["outer"] if which == 1 else self.arrays["inner"]).vtcs
            else:
                vt = np.asarray(self.arrays["inner"].vtcs, dtype=float)[self.patch_vertices]
            self.roi_overlays[which] = compute_roi_overlay(self.view, mlab.mround(
                np.asarray(vt, dtype=float)))
        return self.roi_overlays[which]

    def _combined(self, c, overlay, alpha, roi=None):
        """dispSurface's colours: the curvature in gray (:func:`flat_curvature_index`), the patch
        colours over it at ``alpha`` where they are not NaN, and the ROIs' at 0.4 (MATLAB draws
        the ROI overlay as a second patch with FaceAlpha 0.4)."""
        rgb = mlab.gray(N_COLORS)[flat_curvature_index(c) - 1]
        ov = np.asarray(overlay, dtype=float)
        use = ~np.isnan(ov[:, 0])
        rgb[use] = alpha * ov[use] + (1 - alpha) * rgb[use]
        if roi is not None:
            r = ~np.isnan(roi[:, 0])
            rgb[r] = ROI_ALPHA * roi[r] + (1 - ROI_ALPHA) * rgb[r]
        return np.clip(rgb, 0.0, 1.0)

    # -- the scene -----------------------------------------------------------------------------
    def scene(self) -> Scene:
        current = self.coloring_types[self.patch_coloring - 1].startswith("Current overlay")
        # the colours are kept for a turn of the view or a slice step; the current overlay's
        # are computed again at every other redraw (they depend on the view, not only on these)
        key = (self.patch_coloring, self.which if current else 0, self._redraws if current else 0,
               self.arrays["outer"], self.arrays["inner"], self.flat, self.curv)
        if not _same_key(key, self._colors_key):
            self._colors, self._colors_key = self.patch_colors(), key
        co, alpha, title = self._colors
        self.title = title
        if self.which == 3:
            return self._volume_scene(co, title)
        return self._surface_scene(co, alpha, title)

    def _surface_scene(self, co, alpha, title) -> Scene:
        p = self.patch_vertices
        key = (self.which, self.patch_coloring, self.display_rois, self.arrays["outer"],
               self.arrays["inner"], self.flat, self.curv, self._colors)
        if not _same_key(key, self._scene_key) or self._scene_items is None:
            curv = np.asarray(self.curv, dtype=float).ravel()
            if self.which <= 2:
                surf = self.arrays["outer"] if self.which == 1 else self.arrays["inner"]
                vtcs, tris, c = surf.vtcs, surf.tris, curv
                overlay = np.full((len(c), 3), np.nan)
                overlay[p] = co
            else:
                vtcs, tris, c = self.flat.vtcs, self.flat.tris, curv[p]
                overlay = co
            roi = None
            if self.view is not None and self.display_rois:
                roi = self.roi_overlay(self.which)
            mesh = Mesh(_centred(self._cache, vtcs), _faces(self._cache, tris),
                        colors=self._combined(c, overlay, alpha, roi),
                        tag="patch" if self.which == 4 else "surface")
            self._scene_items = [mesh]
            self._scene_key = key
        if self.which == 4 and self._top:
            # the patch seen from above as dispSurface leaves it: a real flat always
            # (view([0 90])), a radius patch after a new colouring (imagesc(0), no setViewAngle);
            # imagesc(0) has set YDir 'reverse' unless the axes were held (the 3-D anatomy shown
            # before), when the YDir setViewAngle or dispVolume left stays. MATLAB's
            # CameraUpVector there is [0 -1 0] with YDir 'reverse' and [0 1 0] with 'normal' (data
            # coordinates): the window's 2-D view of the data mirrored by ``ydir`` is that picture
            return Scene(self.scene_name, self._scene_items, camera=Camera(0.0, 90.0),
                         title=title, ydir=self._ydir)
        return Scene(self.scene_name, self._scene_items, camera=self.camera(), title=title,
                     on_camera=self._camera_turned)

    def _volume_scene(self, co, title) -> Scene:
        """dispVolume(3, slice): ``imagesc`` of the anatomy's slice (rows the first array axis,
        downward) with the white matter (white) and gray matter (yellow) nodes on it and the
        patch's nodes: on the white matter magenta to blue, on the gray matter in the patch's
        colours (white and yellow without a colouring)."""
        if self.anat is None:
            return Scene(self.scene_name, [], camera=Camera(0.0, 90.0), title=title,
                         status="(no 3D anatomy loaded)")
        k = int(self.slice)
        key = ("volume", k, self.patch_coloring, self.anat, self.arrays["outer"],
               self.arrays["inner"], self.flat, self.curv, self._colors)
        if _same_key(key, self._scene_key) and self._scene_items is not None:
            return Scene(self.scene_name, self._scene_items, camera=Camera(0.0, 90.0),
                         title=title)
        img = self.anat.slice(3, k)
        items = [_gray_image_plane(img, plane_transform(y_axis=(0.0, -1.0, 0.0)))]
        inner = np.asarray(self.arrays["inner"].vtcs, dtype=float)
        outer = np.asarray(self.arrays["outer"].vtcs, dtype=float)

        def dots(vt):
            return np.column_stack([vt[:, 1], -vt[:, 0], np.zeros(len(vt))])
        for vt, colour, tag in ((inner, WM_DOTS, "wm"), (outer, GM_DOTS, "gm")):
            on = surface_nodes_on_slice(vt, 3, k)
            items.append(Points(dots(on), color=colour, size=DOT_SIZE, tag=tag))
        p = self.patch_vertices
        co = np.asarray(co, dtype=float)
        coloured = co.size and not np.isnan(co[0, 0])
        for vt, kind in ((inner[p], "wm"), (outer[p], "gm")):
            on = mlab.mround(vt[:, 2]) == k
            if coloured:
                c = co[on]
                if kind == "wm":                           # "make into magenta vs blue"
                    i = c[:, 0]
                    c = np.column_stack([i, np.zeros(len(i)), np.maximum(i, 1 - i)])
                bad = np.isnan(c).any(axis=1)              # (MATLAB fails on a NaN colour)
                c[bad] = WM_DOTS if kind == "wm" else GM_DOTS
            else:
                c = np.tile(WM_DOTS if kind == "wm" else GM_DOTS, (int(on.sum()), 1))
            items.append(Points(dots(vt[on]), colors=c, size=DOT_SIZE, tag="patch_" + kind))
        self._scene_items, self._scene_key = items, key
        return Scene(self.scene_name, items, camera=Camera(0.0, 90.0), title=title)


# ==============================================================================================
# the functions and the menu item
# ==============================================================================================
_OPEN = {}                      # window name -> the viewer shown (MATLAB's one global each)


def _show(viewer):
    """Show ``viewer``, closing the one of its kind already open (MATLAB keeps one gSurfViewer /
    gFlatViewer; a second call takes over the first's state). Returns the viewer; a viewer
    leaves :data:`_OPEN` when it closes."""
    old = _OPEN.get(viewer.window)
    if old is not None and old is not viewer:
        old.close()
    _OPEN[viewer.window] = viewer
    return viewer.show()


def close_viewers():
    """Close every viewer open (dialog and window): the main window closes (QtUI.close_figures),
    and the viewers' modeless dialogs would otherwise go with it without telling them."""
    for viewer in list(_OPEN.values()):
        viewer.close()
    _OPEN.clear()


def mr_surf_viewer(outer_surface, outer_coords=None, inner_surface=None, inner_coords=None,
                   curv=None, anat=None, overlays=None, overlay_names=None, *, show=True,
                   **options):
    """``mrSurfViewer(outerSurface, outerCoords, innerSurface, innerCoords, curv, anat,
    overlays, overlayNames)``: a :class:`SurfViewer`, shown (dialog and window) unless
    ``show=False``; None (after MATLAB's message) when a file is missing. ``options``:
    SurfViewer's keywords (``path``, ``offset``, ``fix_freesurfer_offset``,
    ``matlab_coords``). The wait cursor shows while the files load, not while a file is asked
    for."""
    with _BUSY:
        viewer = SurfViewer(outer_surface, outer_coords, inner_surface, inner_coords, curv, anat,
                            overlays, overlay_names, **options)
    if not viewer.ok:
        return None
    if not show:
        return viewer
    with _BUSY:
        return _show(viewer)


def mr_flat_viewer(flat, outer=None, inner=None, curv=None, anat=None, view=None, *, show=True,
                   **options):
    """``mrFlatViewer(flat, outer, inner, curv, anat, viewNum)``: a :class:`FlatViewer`, shown
    unless ``show=False``; None (after MATLAB's message) when a file is missing."""
    with _BUSY:
        viewer = FlatViewer(flat, outer, inner, curv, anat, view, **options)
    if not viewer.ok:
        return None
    if not show:
        return viewer
    with _BUSY:
        return _show(viewer)


def _offset_correction(coord_map):
    """The voxels a base's FreeSurfer offset correction removed (coordMap.offsetCorrection), or
    zeros: the viewers put the surfaces where the base has them."""
    if coord_map is not None and "offsetCorrection" in coord_map and \
            not is_empty(coord_map.offsetCorrection):
        return np.ravel(np.asarray(coord_map.offsetCorrection, dtype=float))[:3]
    return np.zeros(3)


def _base_origin_offset(v):
    """The voxels by which the current base's coordinates lie below mrTools' placement because
    its header (the one its coordinates were made with) stores pixdim(6:8) other than 1 -- a
    flat made by MATLAB's File > Import flat (io.flat.header_origin_offset) -- with a warning
    naming the base; zeros for every other base."""
    from ..core.view import view_get
    from ..io.flat import header_origin_offset
    try:
        hdr = view_get(v, "baseHdr")
    except Exception:  # noqa: BLE001  (no header: mrTools' placement)
        return np.zeros(3)
    offset = header_origin_offset(hdr)
    if np.any(np.abs(offset) > 1e-9):
        name = view_get(v, "baseName")
        mlr.warn("(mrFlatViewer) The base %s was made with an anatomy header storing pixdim(6:8) "
                 "= [%s] (MATLAB's File > Import flat): its coordinates lie [%s] voxels below "
                 "where makeFlat and importSurfaceOFF put the same surfaces. The viewer shows "
                 "the surfaces where this base has them; 'mrpytools fix-base-origin' writes a "
                 "corrected copy of a saved base." % (
                     name, " ".join("%g" % x for x in np.ravel(hdr.pixdim)[5:8]),
                     " ".join("%g" % x for x in offset)))
    return offset


def flat_viewer_command(v, *, matlab_coords=False, matlab_anatomy_order=False):
    """Plots > Flat Viewer / Surface Viewer (mrLoadRetGUI.m flatViewerMenuItem_Callback): the
    viewer of the current base's files -- mrFlatViewer for a flat base (with the view: its
    overlay and ROIs can colour the patch), mrSurfViewer for a surface base -- from the base's
    coordMap, in the directory of viewGet baseCoordMapPath.

    When the file is not there: for a surface base MATLAB asks for the anatomy folder (and
    stores it with viewSet baseCoordMapPath); for a flat base it builds the quick flat from the
    parent surface (:func:`quick_flat_surface`, in array coordinates unless ``matlab_coords``)
    -- and here, when the parent is missing too, it asks for the folder as for a surface
    (MATLAB shows nothing then). The surfaces are placed as the base has them: its FreeSurfer
    offset correction removed, and in the convention of the base's own header -- a flat made by
    MATLAB's File > Import flat stores the anatomy's raw pixdim(6:8), and its coordinates follow
    it (said with a warning); ``matlab_coords``: MATLAB's viewer coordinates. A flat base's own
    anatomy is loaded (``matlab_anatomy_order``: MATLAB's choice, the last valid one of the
    folder's list). Returns the viewer, or None if cancelled or a file is missing."""
    from ..core.view import view_get, view_set
    params = view_get(v, "baseCoordMap")
    if params is None or is_empty(params):
        mlr.warn("(mrLoadRetGUI) The current base is not a flat or a surface")
        return None
    flat_path = view_get(v, "baseCoordMapPath")
    flat_path = "" if flat_path is None or is_empty(flat_path) else str(flat_path)
    base_type = int(_num(view_get(v, "baseType")))
    if base_type == 1:
        filename = stripext(str(params.flatFileName)) + ".off"
    else:
        filename = stripext(str(params.outerSurfaceFileName)) + ".off"
    offset = None if matlab_coords else _offset_correction(params) + _base_origin_offset(v)
    path, flat = flat_path, filename

    def ask_folder():
        mlr.warn("(mrLoadRetGUI) File %s does not exist, please find the anatomy folder for this "
                 "surface/flat" % os.path.join(flat_path, filename))
        found = mlr.ui.get_directory("Find anatomy folder from which this flat was created",
                                     get_pref("volumeDirectory") or None)
        if not found:
            return None
        found = os.fspath(found)
        view_set(v, "baseCoordMapPath", found)
        return found

    if not (flat_path and os.path.isdir(flat_path) and os.path.isfile(
            os.path.join(flat_path, filename))):
        if base_type != 1:
            path = ask_folder()
            if path is None:
                return None
        else:
            flat = _quick_flat(params, flat_path, offset, matlab_coords)
            if flat is None:
                path = ask_folder()
                if path is None:
                    return None
                flat = filename if os.path.isfile(os.path.join(path, filename)) else \
                    _quick_flat(params, path, offset, matlab_coords)
                if flat is None:
                    mlr.warn(f"(mrFlatViewer) Could not find {filename} or its parent surface "
                             f"{params.innerCoordsFileName} in {path}")
                    return None
    if base_type == 1:
        return mr_flat_viewer(flat, str(params.outerCoordsFileName),
                              str(params.innerCoordsFileName), str(params.curvFileName),
                              str(params.anatFileName), v, path=path, offset=offset,
                              matlab_coords=matlab_coords,
                              matlab_anatomy_order=matlab_anatomy_order)
    return mr_surf_viewer(str(params.outerSurfaceFileName), str(params.outerCoordsFileName),
                          str(params.innerSurfaceFileName), str(params.innerCoordsFileName),
                          str(params.curvFileName), str(params.anatFileName), path=path,
                          offset=offset, matlab_coords=matlab_coords)


def _quick_flat(params, path, offset, matlab_coords):
    """flatViewerMenuItem_Callback's fallback: the quick flat from the parent surface in
    ``path`` (MATLAB looks in coordMap.path; here the directory baseCoordMapPath found), or
    None when the parent is not there."""
    parent_file = os.path.join(str(path), str(params.innerCoordsFileName)) if path else ""
    if not parent_file or not os.path.isfile(parent_file):
        return None
    mlr.disp("(mrLoadRetGUI) Creating missing flat off surface")
    mlr.disp("(mrLoadRetGUI) Note this will create a quick flat surface good enough for rough "
             "visualization of location but is not exactly correct")
    with mlr.ui.wait_cursor():
        parent = _load_surface("", parent_file)
        if parent is None:
            return None
        world2array = None
        if not matlab_coords:
            xform, hdr = anatomy_xform(_full(path, str(params.anatFileName)), offset)
            world2array = xform if hdr is not None else None
        return quick_flat_surface(params, parent, world2array=world2array, path=str(path),
                                  parent_name=parent_file)


# ==============================================================================================
# the previews beside the Import surface / Import flat dialogs (edit/surfaces.py)
# ==============================================================================================
SURF_PREVIEW_WINDOW = "Import surface (mrSurfViewer)"
FLAT_PREVIEW_WINDOW = "Import flat (mrFlatViewer)"


class ImportPreview:
    """What mrSurfViewer / mrFlatViewer show while importSurfaceOFF / importFlatOFF's dialog is
    open: a viewer without a dialog of its own, in its own window, following the import dialog's
    choices through the dialog's field callbacks (``options(field)`` gives a paramsInfo row
    what to add). A file chosen is shown as the viewer's switchFile shows it (that surface, or
    with the new curvature); an anatomy chosen shows the 3-D anatomy (switchAnatomy); the
    FreeSurfer offset box moves the surfaces; 'Find file' waits for the file the import asks for
    after the dialog. :meth:`close` closes the window."""

    def __init__(self, viewer):
        self.viewer = viewer

    def options(self, field) -> list:
        return ["callback", self.field_changed, "callbackArg", field]

    def field_changed(self, field, values):
        v = self.viewer
        if v.closed:
            return
        value = values.get(field)
        if value == FIND:
            return
        v.params.update({k: x for k, x in values.items() if x != FIND})
        if field == "fixFreeSurferOffset":
            v._offset_arg = None
            v._fix_arg = bool(float(value or 0))
            if v.anat is not None:
                v._init_anatomy(v.anat.filename)
        elif field in ("anatomy", "anatFileName"):
            v.switch_anatomy({field: value})
        elif field in _SURF_FIELDS + ("curv",) + _FLAT_FILE_FIELDS:
            v.switch_file(field, {field: value})
        else:
            return
        v.draw()

    def close(self):
        self.viewer.close()


def _real(*names) -> bool:
    return all(n and n != FIND for n in names)


def surface_import_preview(path, seed, fix_freesurfer_offset=None):
    """The preview for edit/surfaces.py import_surface: mrSurfViewer of the dialog's first
    choices (``seed``: outerSurface, outerCoords, innerSurface, innerCoords, curv, anatomy) in the
    window :data:`SURF_PREVIEW_WINDOW`, or None when a file it needs is not chosen yet or does
    not load (the import says why)."""
    if not _real(seed.get("outerSurface"), seed.get("curv"), seed.get("anatomy")):
        return None
    oc, ic = seed.get("outerCoords"), seed.get("innerCoords")
    viewer = SurfViewer(seed["outerSurface"], None if oc in (SAME, FIND) else oc,
                        seed.get("innerSurface"), None if ic in (SAME, FIND) else ic,
                        seed["curv"], seed["anatomy"], path=path,
                        fix_freesurfer_offset=fix_freesurfer_offset)
    if not viewer.ok:
        return None
    viewer.window = SURF_PREVIEW_WINDOW
    viewer.scene_name = "mrSurfViewer (Import surface)"
    viewer.params = dict(seed)
    viewer.draw()
    return ImportPreview(viewer)


def flat_import_preview(path, flat_name, seed, fix_freesurfer_offset=None):
    """The preview for edit/surfaces.py import_flat: mrFlatViewer of the patch ``flat_name`` in
    ``path`` with the dialog's first choices (outerCoordsFileName, innerCoordsFileName,
    curvFileName, anatFileName), in the window :data:`FLAT_PREVIEW_WINDOW`, or None."""
    names = [seed.get(k) for k in ("outerCoordsFileName", "innerCoordsFileName", "curvFileName",
                                   "anatFileName")]
    if not _real(*names):
        return None
    viewer = FlatViewer(flat_name, *names, path=path, fix_freesurfer_offset=fix_freesurfer_offset)
    if not viewer.ok:
        return None
    viewer.window = FLAT_PREVIEW_WINDOW
    viewer.scene_name = "mrFlatViewer (Import flat)"
    viewer.params = dict(seed)
    viewer.draw()
    return ImportPreview(viewer)
