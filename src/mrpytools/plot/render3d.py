"""Plots > 3D Viewer: GLM_v2's ``renderIn3D.m`` (Julien Besle, 2011; GLM_v2Plugin.m:271 adds the
menu item after Flat Viewer) -- the visible ROIs, the current overlays and the base anatomy in
3-D, in the base's coordinates.

What MATLAB shows, and here (:func:`render_in_3d`; the menu item is :func:`render_in_3d_command`):

* **ROIs** as voxels: the scan voxels of each visible ROI (getROICoordinates in the current scan;
  on a flat base the flat-map voxels -- row, column, cortical depth -- its base voxels pass
  through) drawn around each voxel in the ROI's colour, as 'Perimeter' (the cube edges that
  belong to one voxel only), 'Grid' (every edge) or 'Opaque' (the outside faces of the voxels,
  lit, with their edges): plot/voxelmesh.py. No isosurface, no smoothing.
* **Overlays** as cubes: every scan voxel (flat-map voxel) inside the box around the ROIs that
  passes the overlays' clipping, a cube in its overlay colour; several overlays blended as
  premultiplied colours; per-voxel transparency from the alpha slider and an alpha overlay (shown
  through MATLAB's 64-level alphamap: :func:`displayed_alpha`); a face shared by two cubes drawn
  once (not at all when everything is opaque). 'Restrict to all / selected ROIs' keeps the ROIs'
  voxels only. The cubes are lit (AmbientStrength .5, SpecularStrength .3). More than
  :data:`MAX_CUBES` cubes are not drawn (a warning and a line under the view say why; MATLAB
  tries, and runs out of memory with a permissive clip in a large box).
* **The base**: a volume's slices on the six sides of the box around the ROIs, of which the
  three on the far side of the view are shown (setBaseVisibility); a flat map's image below and
  above its cortical depths; a surface's inner and outer surfaces at two cortical depths, with
  their transparency -- coloured by the base (gray, clip and gamma: rescale2rgb).
* the axes: ``daspect(1./baseVoxelSize)``, ``view(3)``, ``axis tight vis3d``, XDir 'reverse'
  (a checkbox turns it back, keeping the zoom), two lights ``camlight(90,45)`` and
  ``camlight(-90,-45)`` and ``lighting phong`` (gouraud in current MATLAB: lit per vertex;
  computed into the colours with OpenGL's Blinn-Phong model: plot/scene3d.py
  :func:`lit_colors`), the figure grey (.7), the view turned with the mouse (rotate3d) or the
  azimuth and elevation controls.

MATLAB's controls are uicontrols in the figure; here they are the rows of a modeless parameter
dialog beside the window (:class:`RenderIn3D`, one method per MATLAB callback: drawRois,
showRois, recomputeOverlay, blendOverlays, recomputeSurface, changeView, setBaseVisibility,
reverseX, makeVisible). Every number is computed here, without Qt; the window
(gui/scenewindow.py) only draws.

The overlay colours are MATLAB's: each overlay's colormap spans its clip as the edit boxes round
it (``str2num(num2str(overlayClip))``), which the dialog's 'colorRange' row shows (the figure has
no colour bar); an alpha overlay is scaled to its clip, a setRangeToMax one narrowed to its values
over the whole scan. ``colors='main window'`` gives the main window's colours instead
(render/overlay.py's colour range -- overlayColorRange or overlayRange, setRangeToMax over the
voxels shown -- and its alpha-overlay scaling, clamped to 0-1).

Deviations (docs/differences.md, "3D Viewer (renderIn3D)"): on a volume base the ROI voxels left
out as "outside the base anatomy" are those whose centre is outside it, where MATLAB compares the
scan coordinates with the base's dimensions -- and on a base whose axes are not the scan's loses
ROIs (``fix_outside_voxels=False``); MATLAB's crashes (no ROI voxel, an overlay listbox emptied, a
flat base's missing side slices, a scalar cortical depth on a surface base, several current
overlays with alpha overlays, the azimuth and elevation boxes) are fixed; the controls keep their
state (unticked, Show Base stays off when the view turns; a clip typed beyond its limit is put
back to the limit and applied; a flat's image is drawn on its voxels, not half a pixel off);
MATLAB's lights (local, at the camera's distance) are taken as directional, and its transparency
sorting is approximated (translucent faces and meshes ordered back to front for the view).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..io.matfile import is_empty
from . import voxelmesh as VM
from .scene3d import (Camera, ImagePlane, Lighting, Lines, Mesh, Scene, camlight_direction,
                      lit_colors, matlab_view_direction, vertex_normals)

__all__ = ["RenderIn3D", "Render3D", "RoiShape", "BasePlane", "BaseSurfaces", "OverlaySet",
           "render_in_3d", "render_in_3d_command", "render3d_data", "mask_overlay_voxels",
           "voxels_in_box", "blend_overlays", "base_visibility", "num2str_roundtrip",
           "displayed_alpha", "close_render_in_3d",
           "WINDOW", "DIALOG_TITLE", "FIGURE_NAME", "FIGURE_COLOR", "VIEW_3", "CAMLIGHTS",
           "ROI_MODES", "OVERLAY_ROI_MODES", "OVERLAY_LIGHTING", "ROI_LINE_WIDTH",
           "FLAT_RESOLUTION", "COLOR_MODES", "MAX_CUBES", "ALPHAMAP_LEVELS"]

#: The scene window's name (MATLAB draws into the graph window: selectGraphWin).
WINDOW = "renderIn3D"
#: The dialog that holds the figure's controls.
DIALOG_TITLE = "RenderRois3D"
#: The figure's name ('RenderRois3D - <homeDir> - <analysisName>' with an analysis).
FIGURE_NAME = "RenderRois3D"
#: set(hFigure, 'color', [.7 .7 .7]).
FIGURE_COLOR = (0.7, 0.7, 0.7)
#: view(3).
VIEW_3 = (-37.5, 30.0)
#: camlight(90,45); camlight(-90,-45): "2 lights at opposite sides of the object".
CAMLIGHTS = ((90.0, 45.0), (-90.0, -45.0))
#: The ROI popup.
ROI_MODES = ("Perimeter", "Grid", "Opaque")
#: The overlay ROI-mode popup.
OVERLAY_ROI_MODES = ("Show all voxels", "Restrict to all ROIs", "Restrict to selected ROIs")
#: set(d.hOverlay,'ambientStrength',.5); set(d.hOverlay,'specularStrength',.3).
OVERLAY_LIGHTING = Lighting(ambient=0.5, specular=0.3)
#: The ROIs' and the base's: MATLAB's defaults.
DEFAULT_LIGHTING = Lighting()
#: patch(..., 'LineWidth', 2) of the ROIs.
ROI_LINE_WIDTH = 2.0
#: "we assume that flat maps have a resolution of 3 times the base voxel dimensions".
FLAT_RESOLUTION = 3
N_GRAY = 256
#: The overlay colours: 'matlab' -- renderIn3D's, each overlay's colormap over its rounded clip
#: -- or 'main window' -- the main window's colour range and alpha-overlay scaling.
COLOR_MODES = ("matlab", "main window")
#: The most overlay cubes drawn (voxels after blending): a cube costs about 2-4 KB of memory
#: while it is built and drawn (its six faces, duplicates removed, lit, sorted, uploaded), so
#: 250,000 is about 0.5-1 GB. Above it no cube is drawn (a warning; the controls -- 'Restrict
#: to ...', Min. -- bring the number down). ``render_in_3d(v, max_cubes=...)``; 0 or None: no
#: limit (MATLAB has none).
MAX_CUBES = 250_000
#: MATLAB's default figure alphamap: 64 opacities from 0 to 1 (the overlay patch's
#: FaceVertexAlphaData go through it: :func:`displayed_alpha`).
ALPHAMAP_LEVELS = 64


# ==============================================================================================
# small MATLAB pieces
# ==============================================================================================
def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _ints(x) -> list:
    if is_empty(x):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


def _num(x, default=None):
    if is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def num2str_roundtrip(x) -> np.ndarray:
    """MATLAB's ``str2num(num2str(x))`` of a numeric vector: the values as the edit boxes show them
    (num2str's significant digits: max(floor(log10(max|x|)) + 5, 5)). renderIn3D applies it to
    the clip values ("the edit box rounds the values"). A float vector."""
    from ..combine.mexpr import num2str
    a = np.ravel(np.asarray(x, dtype=float))
    if a.size == 0:
        return np.zeros(0)
    return np.array([float(t) for t in num2str(a).split()])


def displayed_alpha(alpha) -> np.ndarray:
    """The opacity MATLAB shows for the overlay patch's FaceVertexAlphaData ``alpha``: with
    'FaceAlpha' 'flat' the data are 'scaled' alpha data, indexing the figure's alphamap (64
    opacities from 0 to 1, MATLAB's default) through renderIn3D's ALim [0 1] -- index
    ``fix(a * 64) + 1`` clamped to 1..64 -- so 0.5 shows as 32/63 = 0.508, and anything from
    63/64 up (and anything below 0) as 1 (0). A new float array."""
    a = np.nan_to_num(np.asarray(alpha, dtype=float), nan=0.0)
    k = np.clip(np.floor(a * ALPHAMAP_LEVELS), 0, ALPHAMAP_LEVELS - 1)
    return k / (ALPHAMAP_LEVELS - 1)


def _color_mode(colors) -> str:
    mode = str(colors).strip().lower()
    if mode not in COLOR_MODES:
        raise ValueError(f"colors: one of {COLOR_MODES}, got {colors!r}")
    return mode


# ==============================================================================================
# maskOverlay without boxInfo, the box, the base
# ==============================================================================================
def mask_overlay_voxels(v, overlay_list, scan, index=None, scan_dims=None):
    """``[maskOverlays, overlays] = maskOverlay(view, overlayList, scanNum)`` -- the form without
    boxInfo: the overlays at the scan's own voxels -- for the voxels ``index`` (0-based linear
    indices, column-major, into the scan; None: all of them). ``overlay_list`` may hold 0s
    (renderIn3D appends the alpha overlays, 0 where an overlay has none).

    Each overlay's mask is its clip (``clip(1) <= x <= clip(2)``, outside the clip for a reversed
    one, nothing for an empty range) or NaN; with clipAcrossOverlays every overlay's mask is the
    intersection of all the analysis' overlays'; a voxel without a value is masked out. Returns
    ``(mask, data)``: N x len(overlay_list) logical and float arrays (MATLAB's are scan-shaped:
    restricting them to some voxels changes no value, every test being per voxel)."""
    clip_across = bool(_num(_vg(v, "clipAcrossOverlays"), 0))
    n_in = int(_num(_vg(v, "numberofOverlays"), 0) or 0)
    overlay_list = [int(o) for o in overlay_list]
    if clip_across:
        to_get, out_list = list(range(1, n_in + 1)), overlay_list
    else:
        to_get, out_list = overlay_list, list(range(1, len(overlay_list) + 1))
    if scan_dims is None:
        scan_dims = [int(d) for d in np.ravel(_vg(v, "scanDims"))]
    scan_dims = (list(scan_dims) + [1, 1, 1])[:3]
    npts = int(np.prod(scan_dims)) if index is None else len(index)
    sub = None if index is None else np.unravel_index(np.asarray(index, dtype=np.int64),
                                                      scan_dims, order="F")
    data = np.full((npts, len(to_get)), np.nan)
    mask = np.ones((npts, len(to_get)), dtype=bool)
    for c, o in enumerate(to_get):
        d = _vg(v, "overlayData", scan, o) if o else None
        if is_empty(d):
            continue
        d = np.asarray(d)
        d = d.reshape(d.shape + (1,) * (3 - d.ndim))
        vals = d.ravel(order="F") if sub is None else d[sub]
        vals = np.real(vals).astype(float) if np.iscomplexobj(vals) else np.asarray(vals, float)
        data[:, c] = vals
        if vals.size and not np.all(np.isnan(vals)):
            clip = np.ravel(np.asarray(_vg(v, "overlayClip", o), dtype=float))
            with np.errstate(invalid="ignore"):
                if clip[1] - clip[0] > 0:
                    mask[:, c] = ((vals >= clip[0]) & (vals <= clip[1])) | np.isnan(vals)
                elif clip[1] - clip[0] < 0:
                    mask[:, c] = (vals >= clip[0]) | (vals <= clip[1]) | np.isnan(vals)
                else:
                    mask[:, c] = np.isnan(vals)
    if clip_across and mask.shape[1]:
        mask[:] = np.all(mask, axis=1, keepdims=True)
    out_mask = np.ones((npts, len(out_list)), dtype=bool)
    out_data = np.full((npts, len(out_list)), np.nan)
    for j, o in enumerate(out_list):
        if o:
            out_mask[:, j] = mask[:, o - 1]
            out_data[:, j] = data[:, o - 1]
    from ..core.prefs import get_pref
    if str(get_pref("defaultPrecision") or "double").lower() == "single":
        out_data = out_data.astype(np.float32).astype(float)   # NaN(..., 'single')
    out_mask[np.isnan(out_data)] = False
    return out_mask, out_data


def voxels_in_box(dims, base2scan, lo, hi):
    """The voxels of a grid ``dims`` (scan voxels, or a flat map's) whose centres fall inside the
    box ``lo`` <= base <= ``hi`` (base coordinates, inclusive): renderIn3D's scanVoxelsInBox,
    ``base2scan \\ [x; y; z; 1]`` for every voxel (``base2scan`` None: the identity). Returns
    ``(index, coords)``: 0-based column-major linear indices in increasing order (MATLAB's
    logical indexing) and their 3 x N 1-based coordinates. Computed slice by slice."""
    nx, ny, nz = (list(int(d) for d in dims) + [1, 1, 1])[:3]
    lo = np.asarray(lo, dtype=float)[:3, None]
    hi = np.asarray(hi, dtype=float)[:3, None]
    ii, jj = np.meshgrid(np.arange(1, nx + 1, dtype=float), np.arange(1, ny + 1, dtype=float),
                         indexing="ij")
    ii, jj = ii.ravel(order="F"), jj.ravel(order="F")
    m = None if base2scan is None else np.asarray(base2scan, dtype=float)
    out = []
    for k in range(1, nz + 1):
        if m is None:
            b = np.vstack([ii, jj, np.full(ii.shape, float(k))])
        else:
            b = np.linalg.solve(m, np.vstack([ii, jj, np.full(ii.shape, float(k)),
                                              np.ones(ii.shape)]))[:3]
        ok = np.all((b >= lo) & (b <= hi), axis=0)
        out.append(np.flatnonzero(ok) + (k - 1) * nx * ny)
    index = np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
    coords = np.vstack(np.unravel_index(index, (nx, ny, nz), order="F")).astype(float) + 1
    return index.astype(np.int64), coords


def base_visibility(azimuth, elevation, reversed_x) -> dict:
    """setBaseVisibility: which of the two slices along each axis is shown -- the one on the
    far side of the view, behind the ROIs -- ``{dim: side}`` with side 1 (the box's low side) or
    2 (its high side). Along x the test is ``-sin(az) > 0`` with XDir reversed (``sin(az) > 0``
    otherwise), along y ``-cos(az) > 0``, along z ``sin(el) > 0``."""
    a, e = math.radians(float(azimuth)), math.radians(float(elevation))
    x_negative = -math.sin(a) if reversed_x else math.sin(a)
    return {1: 1 if x_negative > 0 else 2, 2: 1 if -math.cos(a) > 0 else 2,
            3: 1 if math.sin(e) > 0 else 2}


# ==============================================================================================
# what renderIn3D computes before drawing (its struct d)
# ==============================================================================================
@dataclass
class RoiShape:
    """A visible ROI as renderIn3D draws it: ``number`` (roiList(iRoi)), ``name``, ``color``
    (color2RGB of its colour), ``coords`` (3 x n voxel coordinates: scan voxels, or flat-map
    voxels on a flat base), and in base coordinates the segment points of its 'Grid' and
    'Perimeter' edges (2m x 3) and the corners of its 'Opaque' faces (k x 4 x 3); ``outside``
    the number of its voxels left out as outside the base anatomy."""
    number: int
    name: str
    color: tuple
    coords: np.ndarray
    grid: np.ndarray
    perimeter: np.ndarray
    faces: np.ndarray
    outside: int = 0

    @property
    def empty(self) -> bool:
        return self.coords.shape[1] == 0


@dataclass
class BasePlane:
    """One of the base's slices: ``dim`` (the axis it is perpendicular to, 1-3) and ``side`` (1
    the box's low side, 2 its high side), ``rgb`` (rows x cols x 3, rescale2rgb of the base:
    rows along the first other axis, columns the second) and its ImagePlane ``transform``."""
    dim: int
    side: int
    rgb: np.ndarray
    transform: np.ndarray


@dataclass
class BaseSurfaces:
    """A surface base's vertices in the box (mid cortical depth inside it): ``inner``/``outer``
    (n x 3 base coordinates), ``faces`` (0-based, only triangles all of whose vertices are in the
    box), ``rgb`` (n x 3: the base data through gray, clip, gamma), ``depths`` (the coordMap's
    corticalDepths: the depth sliders' range) and ``depth`` (the view's cortical depth: the
    inner and the outer surface's)."""
    inner: np.ndarray
    outer: np.ndarray
    faces: np.ndarray
    rgb: np.ndarray
    depths: np.ndarray
    depth: tuple


@dataclass
class OverlaySet:
    """The overlays renderIn3D shows, at the voxels it keeps (N: in the box, not masked in every
    overlay, not transparent in every one, a value in at least one):

    ``names`` / ``numbers`` (the listbox: the current overlays), ``alpha_numbers`` (their alpha
    overlays, 0 for none), ``clip`` / ``alpha_clip`` (n x 2, as the edit boxes show them:
    str2num(num2str()); [-1 1] without an alpha overlay), ``data`` / ``mask`` / ``alpha`` /
    ``alpha_data`` / ``alpha_mask`` (N x n), ``scan_coords`` (3 x N), ``rgb`` (N x 3 x n: each
    overlay's colours), ``color_ranges`` (n x 2: what they are scaled to), ``roi_index`` (per
    ROI, 0-based indices of its voxels among the N, in MATLAB's intersect order) and
    ``all_rois_index``; ``alpha_value`` the view's alpha (the slider's start); ``alpha_ranges``
    (n x 2: the range each alpha overlay is scaled to, NaN without one)."""
    names: list
    numbers: list
    alpha_numbers: list
    clip: np.ndarray
    alpha_clip: np.ndarray
    data: np.ndarray
    mask: np.ndarray
    alpha: np.ndarray
    alpha_data: np.ndarray
    alpha_mask: np.ndarray
    scan_coords: np.ndarray
    rgb: np.ndarray
    color_ranges: np.ndarray
    roi_index: list
    all_rois_index: np.ndarray
    alpha_value: float
    alpha_ranges: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return len(self.numbers)

    @property
    def has_alpha(self) -> bool:
        return any(self.alpha_numbers)


@dataclass
class Render3D:
    """renderIn3D's struct d: everything computed from the view before the figure is drawn.
    ``base2scan`` None on a flat base (MATLAB's eye(4)); ``box`` the base coordinates
    ``(minBaseCoords, maxBaseCoords)`` around the ROIs; ``planes`` {(dim, side): BasePlane} for
    a volume or flat base, ``surfaces`` for a surface base; ``overlay`` None without an analysis
    (or without a current overlay); ``colors`` one of :data:`COLOR_MODES`."""
    name: str
    base_type: int
    base_num: int
    base2scan: Optional[np.ndarray]
    base_voxel_size: tuple
    box: tuple
    rois: list
    planes: dict = field(default_factory=dict)
    surfaces: Optional[BaseSurfaces] = None
    overlay: Optional[OverlaySet] = None
    colors: str = "matlab"
    fix_outside_voxels: bool = True


def _color_range(v, o, values, mask, base_type, analysis_num, scan) -> np.ndarray:
    """The colour range the main window scales overlay ``o`` to (render/overlay.py
    compute_overlay), with the voxels shown in 3-D (``values[mask]``) in place of the slice's
    for setRangeToMax and setRangeToMaxAroundZero."""
    from ..core.prefs import get_pref
    ctype = _vg(v, "overlayCtype", o)
    if base_type == 0 and _vg(v, "baseMultiAxis") and ctype == "setRangeToMax":
        ctype = "setRangeToMaxAcrossSlices"
    clip = np.ravel(np.asarray(_vg(v, "overlayClip", o), dtype=float)).copy()
    shown = values[mask] if mask is not None else values
    shown = shown[~np.isnan(shown)]
    if ctype == "setRangeToMax":
        cr = clip.copy()
        if np.any(mask):
            cr[0] = max(cr[0], float(np.min(shown))) if shown.size else cr[0]
            cr[1] = min(float(np.max(shown)), cr[1]) if shown.size else cr[1]
        return cr
    if ctype == "setRangeToMaxAroundZero":
        if np.any(mask) and shown.size:
            m = float(np.max(np.abs(shown)))
            return np.array([-m, m])
        return clip
    if ctype in ("setRangeToMaxAcrossSlices", "setRangeToMaxAcrossSlicesAndScans"):
        cr = clip.copy()
        if ctype == "setRangeToMaxAcrossSlices":
            mn = _vg(v, "minOverlaydata", o, analysis_num, scan)
            mx = _vg(v, "maxOverlaydata", o, analysis_num, scan)
        else:
            mn = _vg(v, "minOverlaydata", o, analysis_num)
            mx = _vg(v, "maxOverlaydata", o, analysis_num)
        if not is_empty(mn):
            cr[0] = max(_num(mn), cr[0])
        if not is_empty(mx):
            cr[1] = min(_num(mx), cr[1])
        return cr
    behaviour = get_pref("overlayRangeBehaviour")
    cr = _vg(v, "overlayColorRange", o) if behaviour == "New" else _vg(v, "overlayRange", o)
    return np.ravel(np.asarray(cr, dtype=float)).copy()


def _extremes(values):
    """``(min, max)`` of the values that are not NaN (MATLAB's min/max), or None for none."""
    vals = np.asarray(values, dtype=float).ravel()
    vals = vals[~np.isnan(vals)]
    return (float(vals.min()), float(vals.max())) if vals.size else None


def _alpha_range(v, ao, matlab_colors, extremes) -> np.ndarray:
    """The range alpha overlay ``ao`` is scaled to. renderIn3D's (``matlab_colors``): its clip
    (as viewGet gives it, not rounded); a setRangeToMax alpha overlay's narrowed to ``extremes``
    -- renderIn3D takes them before it reduces the data to the box: over the whole scan (on a
    flat base the whole flat map at the depths shown) where the alpha overlay passes its own
    mask (renderIn3D.m:305-312). The main window's: the alpha overlay's range; setRangeToMax:
    its clip narrowed to ``extremes`` -- computeOverlay's values where the overlay is shown
    (here the voxels in the box). ``extremes`` None: no value, the range stays."""
    if matlab_colors:
        rng = np.ravel(np.asarray(_vg(v, "overlayClip", ao), dtype=float)).copy()[:2]
        if _vg(v, "overlayCtype", ao) == "setRangeToMax" and extremes is not None:
            rng[0] = max(rng[0], extremes[0])
            rng[1] = min(extremes[1], rng[1])
        return rng
    rng = np.ravel(np.asarray(_vg(v, "overlayRange", ao), dtype=float)).copy()[:2]
    if _vg(v, "overlayCtype", ao) == "setRangeToMax" and extremes is not None:
        clip = np.ravel(np.asarray(_vg(v, "overlayClip", ao), dtype=float))
        rng[0] = max(clip[0], extremes[0])
        rng[1] = min(extremes[1], clip[1])
    return rng


def _alpha_factor(v, o, alpha_data, rng, matlab_colors) -> np.ndarray:
    """The per-voxel alpha that an alpha overlay with values ``alpha_data`` gives overlay ``o``
    (before the alpha slider): ``((x - r1) / (r2 - r1)) ^ exponent`` (1 - that for a negative
    exponent, the overlay's alphaOverlayExponent) for the range ``rng``
    (:func:`_alpha_range`). The main window's is clamped to 0-1; renderIn3D's
    (``matlab_colors``) is not (the voxels its masks exclude get 0 later anyway)."""
    exp = _vg(v, "alphaOverlayExponent", o)
    e = _num(exp, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (alpha_data - rng[0]) / (rng[1] - rng[0])
        if e < 0:
            e = -e
            a = 1 - a
        if float(e).is_integer():
            a = np.power(a, e)
        else:                                   # (MATLAB: complex for a negative base)
            a = np.where(a >= 0, np.power(np.abs(a), e), np.nan)
    if not matlab_colors:
        a = np.where(np.isnan(a), 0.0, a)
        a = np.clip(a, 0.0, 1.0)
    return a


def _roi_keys(coords, dims) -> np.ndarray:
    """0-based column-major linear indices of 3 x n integer coordinates in a grid ``dims``
    (-1 outside)."""
    c = np.rint(np.asarray(coords, dtype=float)).astype(np.int64) - 1
    d = np.asarray(dims, dtype=np.int64)[:3]
    ok = np.all((c >= 0) & (c < d[:, None]), axis=0)
    return np.where(ok, c[0] + d[0] * (c[1] + d[1] * c[2]), -1)


def _intersect_index(kept_coords, kept_keys, roi_coords, dims) -> np.ndarray:
    """``[~, ia] = intersect(overlayScanCoords', roiCoords', 'rows')``: 0-based indices of the
    kept voxels that are in the ROI, ordered as the common rows sorted (x, then y, then z)."""
    if roi_coords is None or np.size(roi_coords) == 0 or not len(kept_keys):
        return np.zeros(0, dtype=np.int64)
    rk = _roi_keys(roi_coords, dims)
    idx = np.flatnonzero(np.isin(kept_keys, rk[rk >= 0]))
    c = kept_coords[:, idx]
    order = np.lexsort((c[2], c[1], c[0]))
    return idx[order]


def render3d_data(v, *, colors="matlab", fix_outside_voxels=True) -> Optional[Render3D]:
    """renderIn3D up to the figure: the visible ROIs' voxels, edges and faces, the box around
    them, the base's slices or surfaces, and the current overlays at the voxels kept -- MATLAB's
    struct d. None (after MATLAB's warning) when no ROI is visible, and (where MATLAB fails) when
    no visible ROI has a voxel to draw or the base has no transform to the scan.

    ``colors``: 'matlab' (the default) -- the overlays' colours and alphas as renderIn3D
    computes them (module docstring); 'main window' -- as the main window does.
    ``fix_outside_voxels``: on a volume base the ROI voxels whose centre lies outside the base
    are left out; False: MATLAB's test, which compares the *scan* coordinates with the base's
    dimensions (on the example session's tseries base, 168 x 54 x 204 against scans of 168 x
    204 x 54, it removes every voxel of lV1)."""
    matlab_colors = _color_mode(colors) == "matlab"
    from ..core.mlrutil import color2rgb
    from ..core.prefs import get_pref
    from ..core.roi_coords import get_roi_coordinates
    from ..render.base import get_base_slice
    from ..render.imgproc import rescale2rgb
    from ..render.rois import _ind2sub, _ismember_loc, mr_sub2ind

    scan = _vg(v, "currentScan")
    scan = int(_num(scan, 0) or 0)
    overlay_list = _ints(_vg(v, "currentOverlay"))
    roi_list = _ints(_vg(v, "visibleROIs"))
    if not roi_list:
        mlr.warn("(renderRois3D) Please make at least one ROI visible")
        return None
    analysis_num = _vg(v, "currentAnalysis")
    has_analysis = not is_empty(analysis_num) and bool(_num(analysis_num, 0))
    base_num = int(_num(_vg(v, "currentBase")))
    base_type = int(_num(_vg(v, "baseType", base_num), 0))

    base2scan = None
    cm = None
    if base_type == 1:                                     # a flat map
        cm = _vg(v, "baseCoordMap", base_num)
        base_dims = [int(d) for d in np.ravel(_vg(v, "baseDims", base_num))] + [1]
        bins = int(_num(get_pref("corticalDepthBins"), 11))
        depths = np.ravel(np.asarray(_vg(v, "corticalDepth", base_num), dtype=float))
        grid = mlab.mcolon(0, 1 / (bins - 1), 1).ravel() if bins > 1 else np.zeros(1)
        eps = np.finfo(float).eps
        depth_index = np.flatnonzero((grid >= depths[0] - eps) & (grid <= depths[-1] + eps))
        base_dims[2] = len(depth_index)
        rotate = float(_num(_vg(v, "rotate"), 0.0))
        base_image, _, coords_h = get_base_slice(
            v, _num(_vg(v, "curSlice"), 1), int(_num(_vg(v, "baseSliceIndex", base_num), 3)),
            rotate, base_num, base_type)
        ch = np.asarray(coords_h, dtype=float)[:, :, depth_index]
        ch = mlab.mround(ch.reshape(4, -1, order="F"))
        cm_dims = [int(d) for d in np.ravel(cm.dims)]
        base_linear = mr_sub2ind(cm_dims, ch[0], ch[1], ch[2])
        overlay_dims = list(base_dims[:3])
        inner = np.asarray(cm.innerCoords, dtype=float)
        outer = np.asarray(cm.outerCoords, dtype=float)
        mean_thickness = float(np.mean(np.mean(np.sum((inner - outer) ** 2, axis=3), axis=0)))
        base_voxel_size = (1 / FLAT_RESOLUTION, 1 / FLAT_RESOLUTION, mean_thickness / bins)
    else:
        base_dims = [int(d) for d in np.ravel(_vg(v, "baseDims", base_num))]
        base_dims = (base_dims + [1, 1, 1])[:3]
        b2s = _vg(v, "base2scan")
        if is_empty(b2s) or not scan:
            mlr.warn("(renderRois3D) The current group has no scan: there is no transform from "
                     "the base to scan voxels")
            return None
        base2scan = np.asarray(b2s, dtype=float)
        overlay_dims = [int(d) for d in np.ravel(_vg(v, "scanDims"))]
        overlay_dims = (overlay_dims + [1, 1, 1])[:3]
        base_voxel_size = tuple(float(x) for x in np.ravel(_vg(v, "baseVoxelSize", base_num)))

    # ------------------------------------------------------------------- the ROIs' voxels
    mlr.disp("(renderRois3D) Constructing 3D ROIs...")
    rois, all_coords = [], []
    for r in roi_list:
        if base_type == 1:
            rc, _ = get_roi_coordinates(v, r, 0, None, base_num=base_num)
            coords = np.zeros((3, 0))
            if rc is not None and np.size(rc):
                roi_linear = mr_sub2ind(cm_dims, rc[0], rc[1], rc[2])
                tf, _ = _ismember_loc(base_linear, roi_linear)
                idx = np.flatnonzero(tf) + 1
                if idx.size:
                    coords = np.vstack(_ind2sub(base_dims[:3], idx)).astype(float)
        else:
            rc, _ = get_roi_coordinates(v, r)
            coords = np.zeros((3, 0)) if rc is None else np.asarray(rc, dtype=float)[:3]
        n_outside = 0
        if coords.size and base_type == 0:
            d = np.asarray(base_dims, dtype=float)
            if fix_outside_voxels:
                # "we need to remove any coordinate that might fall outside the base anatomy (or
                # do we ?)": the voxels whose centre is outside the base
                b = VM.convert_to_base(coords.T, base2scan)
                outside = np.any((b < 0.5) | (b > d + 0.5), axis=1)
            else:
                # MATLAB compares the *scan* coordinates with the base's dimensions
                outside = np.any((coords < 1) | (coords > d[:, None]), axis=0)
            n_outside = int(np.count_nonzero(outside))
            coords = coords[:, ~outside]
        color = tuple(float(c) for c in color2rgb(_vg(v, "roiColor", r)))
        name = str(_vg(v, "roiName", r))
        if coords.size:
            all_coords.append(coords)
            grid_e, perim_e = VM.cube_edges(coords)
            grid_pts = VM.segment_points(grid_e, base2scan)
            perim_pts = VM.segment_points(perim_e, base2scan)
            faces, _, _ = VM.make_cube_faces(coords, opaque=True, base2scan=base2scan)
        else:
            grid_pts = perim_pts = np.zeros((0, 3))
            faces = np.zeros((0, 4, 3))
        rois.append(RoiShape(r, name, color, coords, grid_pts, perim_pts, faces, n_outside))
    mlr.disp("(renderRois3D) Done")
    if not all_coords:
        if any(roi.outside for roi in rois):
            how = ("" if fix_outside_voxels else
                   " by MATLAB's test, which compares their scan coordinates with the base's "
                   "dimensions (fix_outside_voxels=False)")
            mlr.warn("(renderRois3D) Every voxel of the visible ROIs lies outside the base "
                     f"anatomy{how}: nothing to draw")
        else:
            mlr.warn("(renderRois3D) The visible ROIs have no voxel in this scan: nothing to draw")
        return None
    all_rois, _ = VM.unique_rows(np.hstack(all_coords).T)
    all_rois = all_rois.T

    # ---------------------------------------------------------------------------- the box
    allb = VM.convert_to_base(all_rois.T, base2scan)
    lo = np.floor(allb.min(axis=0))
    hi = np.ceil(allb.max(axis=0))
    if base_type == 0:
        lo = np.maximum(lo, 1.0)
        hi = np.minimum(hi, np.asarray(base_dims, dtype=float))
    lo_i, hi_i = lo.astype(np.int64), hi.astype(np.int64)

    # ------------------------------------------------------------------------- the base
    cmap = mlab.gray(N_GRAY)
    clip = _vg(v, "baseClip", base_num)
    gamma = float(_num(_vg(v, "baseGamma", base_num), 1.0))
    planes, surfaces = {}, None
    if base_type == 0:
        for dim in (1, 2, 3):
            o1, o2 = [k for k in (1, 2, 3) if k != dim]
            for side in (1, 2):
                slice_num = int(lo_i[dim - 1] if side == 1 else hi_i[dim - 1])
                im, _, _ = get_base_slice(v, slice_num, dim, 0.0, base_num, base_type)
                rgb = rescale2rgb(np.asarray(im, dtype=float), cmap, clip, gamma)
                rgb = rgb[lo_i[o1 - 1] - 1:hi_i[o1 - 1], lo_i[o2 - 1] - 1:hi_i[o2 - 1], :]
                planes[(dim, side)] = BasePlane(dim, side, rgb, _plane_transform(
                    dim, slice_num + (-0.5 if side == 1 else 0.5), o1, o2, lo_i))
    elif base_type == 1:
        crop = np.asarray(base_image, dtype=float)[lo_i[0] - 1:hi_i[0], lo_i[1] - 1:hi_i[1]]
        rgb = rescale2rgb(crop, cmap, clip, gamma)
        for side, z in ((1, lo[2] - 0.5), (2, hi[2] + 0.5)):
            planes[(3, side)] = BasePlane(3, side, rgb, _plane_transform(3, z, 1, 2, lo_i))
    else:
        surfaces = _surfaces(v, base_num, lo, hi, cmap, clip, gamma)

    # ---------------------------------------------------------------------- the overlays
    overlay = None
    if has_analysis and overlay_list:
        mlr.disp("(renderRois3D) Computing overlays...")
        overlay = _overlays(v, overlay_list, scan, base_type, base_num, base2scan,
                            overlay_dims, lo, hi, rois, all_rois, matlab_colors,
                            analysis_num, (bins, rotate, depth_index) if base_type == 1 else None)
        mlr.disp("(renderRois3D) Done")

    name = FIGURE_NAME
    if has_analysis and overlay_list:
        name = f"{FIGURE_NAME} - {_vg(v, 'homeDir')} - {_vg(v, 'analysisName')}"
    return Render3D(name, base_type, base_num, base2scan, base_voxel_size, (lo, hi), rois,
                    planes, surfaces, overlay, _color_mode(colors), bool(fix_outside_voxels))


def _plane_transform(dim, fixed, o1, o2, lo):
    """The ImagePlane transform of a base slice perpendicular to axis ``dim`` at ``fixed``,
    whose rows run along axis ``o1`` and columns along ``o2`` from the box's low corner ``lo``:
    image column c is base coordinate lo(o2) - 1 + c, row r is lo(o1) - 1 + r (pixel centres on
    voxel centres, squares a voxel wide -- MATLAB's surface with the added row and column)."""
    t = np.eye(4)
    t[:3, :3] = 0.0
    t[o2 - 1, 0] = 1.0
    t[o1 - 1, 1] = 1.0
    t[dim - 1, 2] = 1.0
    t[o2 - 1, 3] = float(lo[o2 - 1]) - 1.0
    t[o1 - 1, 3] = float(lo[o1 - 1]) - 1.0
    t[dim - 1, 3] = float(fixed)
    return t


def _surfaces(v, base_num, lo, hi, cmap, clip, gamma) -> BaseSurfaces:
    """A surface base's inner and outer vertices in the box (mid cortical depth inside it), the
    triangles among them and the base's colours."""
    from ..render.imgproc import rescale2rgb
    cm = _vg(v, "baseCoordMap", base_num)
    inner = np.asarray(cm.innerCoords, dtype=float).reshape(-1, 3)    # permute(..,[2 4 1 3])
    outer = np.asarray(cm.outerCoords, dtype=float).reshape(-1, 3)
    tris = np.asarray(cm.tris, dtype=np.int64)
    depths = num2str_roundtrip(cm.get("corticalDepths") if "corticalDepths" in cm else
                               mlab.mcolon(0, 0.1, 1))
    depth = num2str_roundtrip(_vg(v, "corticalDepth", base_num))
    data = np.ravel(np.asarray(_vg(v, "baseData", base_num), dtype=float))
    mid = (outer + inner) / 2
    in_box = np.all((mid >= lo[:3]) & (mid <= hi[:3]), axis=1)
    renumber = np.zeros(len(inner) + 1, dtype=np.int64)
    renumber[1:][in_box] = np.arange(1, int(in_box.sum()) + 1)
    faces = renumber[tris]
    faces = faces[np.all(faces > 0, axis=1)] - 1
    rgb = rescale2rgb(data[in_box], cmap, clip, gamma).reshape(-1, 3)
    d0 = float(depth[0]) if depth.size else 0.5
    d1 = float(depth[-1]) if depth.size else d0        # (MATLAB: corticalDepth(2), a scalar fails)
    return BaseSurfaces(inner[in_box], outer[in_box], faces, rgb, depths, (d0, d1))


def _overlays(v, overlay_list, scan, base_type, base_num, base2scan, overlay_dims, lo, hi,
              rois, all_rois, matlab_colors, analysis_num, flat) -> Optional[OverlaySet]:
    """renderIn3D's 'Mask and Alpha overlay data' and 'Reduce Overlay Data'."""
    from ..render.imgproc import rescale2rgb
    n = len(overlay_list)
    alpha_numbers = []
    for o in overlay_list:
        num = _vg(v, "overlayNum", _vg(v, "alphaOverlay", o))
        alpha_numbers.append(int(_num(num, 0) or 0) if not is_empty(num) else 0)
    clip = np.vstack([num2str_roundtrip(_vg(v, "overlayClip", o))[:2] for o in overlay_list])
    alpha_clip = np.vstack([num2str_roundtrip(_vg(v, "overlayClip", a))[:2] if a else
                            np.array([-1.0, 1.0]) for a in alpha_numbers])
    to_get = list(overlay_list) + alpha_numbers
    # renderIn3D narrows a setRangeToMax alpha overlay's range to its values before reducing the
    # data to the box: over the whole scan (the whole flat map at the depths shown)
    whole = [c for c in range(n) if matlab_colors and alpha_numbers[c]
             and _vg(v, "overlayCtype", alpha_numbers[c]) == "setRangeToMax"]
    extremes = [None] * n
    if base_type == 1:
        index, coords = voxels_in_box(overlay_dims, None, lo, hi)
        mask, data, full = _flat_overlays(v, to_get, scan, base_num, flat, index,
                                          stats=[n + c for c in whole])
        for c in whole:
            extremes[c] = full.get(n + c)
    else:
        index, coords = voxels_in_box(overlay_dims, base2scan, lo, hi)
        mask, data = mask_overlay_voxels(v, to_get, scan, index, overlay_dims)
        seen = {}
        for c in whole:
            a = alpha_numbers[c]
            if a not in seen:
                m_all, d_all = mask_overlay_voxels(v, [a], scan, None, overlay_dims)
                seen[a] = _extremes(d_all[m_all[:, 0], 0])
                del m_all, d_all
            extremes[c] = seen[a]
    alpha_data = data[:, n:].copy()
    alpha_mask = mask[:, n:].copy()
    data, mask = data[:, :n].copy(), mask[:, :n].copy()
    alpha = np.ones((len(index), n))
    alpha_ranges = np.full((n, 2), np.nan)
    if any(alpha_numbers):
        for c in range(n):
            if not alpha_numbers[c]:
                alpha_data[:, c] = 0.0
                alpha_mask[:, c] = True
            else:
                ext = extremes[c] if matlab_colors else _extremes(alpha_data[:, c][mask[:, c]])
                rng = _alpha_range(v, alpha_numbers[c], matlab_colors, ext)
                alpha_ranges[c] = rng
                alpha[:, c] = _alpha_factor(v, overlay_list[c], alpha_data[:, c], rng,
                                            matlab_colors)
        alpha[np.isnan(alpha)] = 0.0
    else:
        alpha_data = np.zeros((len(index), n))
        alpha_mask = np.ones((len(index), n), dtype=bool)
    keep = (np.any(mask, axis=1) & np.any(alpha_mask, axis=1) & np.any(alpha != 0, axis=1)
            & ~np.all(np.isnan(data), axis=1))
    data, mask, alpha = data[keep], mask[keep], alpha[keep]
    alpha_data, alpha_mask = alpha_data[keep], alpha_mask[keep]
    coords = coords[:, keep]
    keys = index[keep]
    roi_index = [_intersect_index(coords, keys, roi.coords, overlay_dims) for roi in rois]
    all_index = _intersect_index(coords, keys, all_rois, overlay_dims)
    rgb = np.full((len(keys), 3, n), np.nan)
    ranges = np.zeros((n, 2))
    for c, o in enumerate(overlay_list):
        cmap = np.asarray(_vg(v, "overlayCmap", o), dtype=float)
        if matlab_colors:
            ranges[c] = clip[c]
        else:
            ranges[c] = _color_range(v, o, data[:, c], mask[:, c], base_type, analysis_num,
                                     scan)[:2]
        rgb[:, :, c] = rescale2rgb(data[:, c], cmap, ranges[c]).reshape(-1, 3)
    names = list(_vg(v, "overlayNames") or [])
    names = [names[o - 1] if 0 < o <= len(names) else str(o) for o in overlay_list]
    return OverlaySet(names, list(overlay_list), alpha_numbers, clip, alpha_clip, data, mask,
                      alpha, alpha_data, alpha_mask, coords, rgb, ranges, roi_index, all_index,
                      float(_num(_vg(v, "alpha"), 1.0)), alpha_ranges)


def _flat_overlays(v, to_get, scan, base_num, flat, index, stats=()):
    """On a flat base: maskOverlay over the whole scan, then the data (linearly) and the mask
    (nearest) resampled into the flat map at every cortical depth (getBaseSpaceOverlay), the
    displayed depths kept, at the flat-map voxels ``index``. (MATLAB does not mask out what the
    linear resampling leaves NaN: a voxel whose nearest scan voxel passes shows the colormap's
    first colour there when another overlay has a value. Kept.) Returns ``(mask, data,
    extremes)``: ``extremes`` {column: (min, max) or None} for the columns ``stats``, over the
    whole flat map at the displayed depths where the column's mask passes (renderIn3D's range
    of a setRangeToMax alpha overlay)."""
    from ..render.basespace import get_base_space_overlay
    bins, rotate, depth_index = flat
    scan_dims = ([int(d) for d in np.ravel(_vg(v, "scanDims"))] + [1, 1, 1])[:3]
    mask, data = mask_overlay_voxels(v, to_get, scan, None, scan_dims)
    m = data.shape[1]
    out_data = np.full((len(index), m), np.nan)
    out_mask = np.zeros((len(index), m), dtype=bool)
    extremes = {j: None for j in stats}
    live = [j for j in range(m) if not np.all(np.isnan(data[:, j]))]
    if live:
        d4 = data[:, live].reshape(scan_dims + [len(live)], order="F")
        m4 = mask[:, live].astype(float).reshape(scan_dims + [len(live)], order="F")
        del mask, data
        new_d, _ = get_base_space_overlay(v, d4, scan, base_num, None, bins, rotate)
        del d4
        new_m, _ = get_base_space_overlay(v, m4, scan, base_num, "nearest", bins, rotate)
        del m4
        full = []
        for arr in (new_d, new_m):
            a = np.asarray(arr, dtype=float)
            a = a.reshape(a.shape[:2] + (bins, len(live)))[:, :, depth_index, :]
            full.append(a.reshape(-1, len(live), order="F"))
        del new_d, new_m
        full_d, full_m = full[0], np.nan_to_num(full[1]) != 0
        for j in stats:
            if j in live:
                k = live.index(j)
                extremes[j] = _extremes(full_d[full_m[:, k], k])
        out_data[:, live] = full_d[index]
        out_mask[:, live] = full_m[index]
    return out_mask, out_data, extremes


def blend_overlays(overlay: OverlaySet, which, mode, roi_selected, clipped_mask,
                   alpha_clipped_mask):
    """renderIn3D's blendOverlays: the cubes to draw for the overlays ``which`` (1-based, the
    listbox's selection) in ``mode`` (:data:`OVERLAY_ROI_MODES`; 'Restrict to selected ROIs'
    uses ``roi_selected``, the ROI listbox's selection as booleans): each overlay's colours
    premultiplied by its alpha (0 where masked by its -- clipped -- mask or alpha mask) and
    blended as ``c = c*(1-c') + c'``, the alphas as ``a = a*(1-a') + a'``; then divided by the
    alpha (0/0: no cube) and ordered by alpha ("this will be important when removing duplicate
    cube faces"). Returns ``(rgb k x 3, alpha k, coords 3 x k)``. No overlay chosen: no cube
    (MATLAB reuses the last cubes)."""
    if mode == OVERLAY_ROI_MODES[1]:
        idx = overlay.all_rois_index
    elif mode == OVERLAY_ROI_MODES[2]:
        sel = [overlay.roi_index[k] for k, on in enumerate(roi_selected) if on]
        idx = np.unique(np.concatenate(sel)) if sel else np.zeros(0, dtype=np.int64)
    else:
        idx = np.arange(len(overlay.data))
    which = [int(w) for w in which]
    if not which or not len(idx):
        return np.zeros((0, 3)), np.zeros(0), np.zeros((3, 0))
    a_mask = alpha_clipped_mask[idx]
    alpha = overlay.alpha[idx].copy()
    alpha[~a_mask] = 0.0
    mask = clipped_mask[idx]
    rgb_all = overlay.rgb[idx]
    cubes_rgb = cubes_a = None
    for c, w in enumerate(which):
        a = alpha[:, w - 1].copy()
        a[~mask[:, w - 1]] = 0.0
        rgb = a[:, None] * rgb_all[:, :, w - 1]
        if c == 0:
            cubes_rgb, cubes_a = rgb, a
        else:
            cubes_rgb = cubes_rgb * (1 - rgb) + rgb
            cubes_a = cubes_a * (1 - a) + a
    with np.errstate(invalid="ignore", divide="ignore"):
        cubes_rgb = cubes_rgb / cubes_a[:, None]
    keep = np.flatnonzero(np.any(~np.isnan(cubes_rgb), axis=1))
    order = np.argsort(cubes_a[keep], kind="stable")
    keep = keep[order]
    return cubes_rgb[keep], cubes_a[keep], overlay.scan_coords[:, idx[keep]]


# ==============================================================================================
# the figure and its controls
# ==============================================================================================
def _same(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # noqa: BLE001
        return a == b


def _unique_names(prefix, names) -> list:
    out, seen = [], {}
    for name in names:
        label = f"{prefix}{name}"
        if label in seen:
            seen[label] += 1
            label = f"{label} ({seen[label]})"
        else:
            seen[label] = 1
        out.append(label)
    return out


class RenderIn3D:
    """The figure renderIn3D draws and its controls: the state of MATLAB's uicontrols, one
    method per callback, :meth:`scene` (what the window shows) and :meth:`dialog_callback`
    (what an edit in the controls' dialog does). ``d`` is the :class:`Render3D` computed from the
    view; ``max_cubes`` the most overlay cubes drawn (:data:`MAX_CUBES`; 0 or None: no limit).
    Without a GUI there is no dialog; the methods and :meth:`dialog_callback` work all the same
    (tests drive them)."""

    window = WINDOW
    dialog_title = DIALOG_TITLE

    def __init__(self, d: Render3D, max_cubes=MAX_CUBES):
        self.d = d
        self.max_cubes = int(max_cubes) if max_cubes else 0
        self.handle = None
        self.dialog = None
        self.closed = False
        self._generation = 0
        self.params = {}
        # the ROI controls
        self.roi_mode = ROI_MODES[0]
        self.show_rois = True
        self.roi_selected = [True] * len(d.rois)
        self.roi_labels = _unique_names("ROI: ", [r.name for r in d.rois])
        # the axes
        self.reversed_x = True
        self.camera = Camera(VIEW_3[0], VIEW_3[1], interactive=True)
        self.view_angles = VIEW_3                   # what the azimuth / elevation boxes show
        self.show_base = True
        self.base_sides = base_visibility(VIEW_3[0], VIEW_3[1], True)
        # the lights: fixed when made (camlight), in the window's coordinates with XDir reversed
        self._lights = [camlight_direction(self.camera, az, el) for az, el in CAMLIGHTS]
        self._lights_reversed = True
        # the surfaces
        s = d.surfaces
        if s is not None:
            self.inner_depth, self.outer_depth = float(s.depth[0]), float(s.depth[1])
            self.inner_alpha = self.outer_alpha = 1.0
            self.show_inner = self.show_outer = True
        # the overlays
        ov = d.overlay
        self.overlay_labels = []
        self.too_many = 0                           # cubes not drawn: more than max_cubes
        self._warned_too_many = False
        self._step_overlay = 0                      # whose clip the Min/Max arrows step through
        if ov is not None:
            self.overlay_labels = _unique_names("overlay: ", ov.names)
            self.show_overlay = True
            self.overlay_roi_mode = OVERLAY_ROI_MODES[0]
            self.overlay_selected = [True] * ov.n
            self.current_clip = ov.clip.copy()
            self.alpha_current_clip = ov.alpha_clip.copy()
            self.clipped_mask = ov.mask.copy()
            self.alpha_clipped_mask = ov.alpha_mask.copy()
            self.overlay_alpha = float(ov.alpha_value)
            self.use_alpha = bool(ov.has_alpha)
        self._cache = {}
        self._items = {}
        self.cubes = None                           # (corners, rgb, alpha) of the overlay
        if ov is not None:
            self.recompute_overlay(None)
        self.limits = self._axis_limits()

    # -- names ---------------------------------------------------------------------------------
    @property
    def which_overlays(self) -> list:
        """The overlays chosen in the listbox (1-based)."""
        if self.d.overlay is None:
            return []
        return [k + 1 for k, on in enumerate(self.overlay_selected) if on]

    def color_range_text(self) -> str:
        """What the dialog's 'colorRange' row shows: the range each overlay's colormap spans
        (``co [0.2 1]``; several overlays separated by ';')."""
        from ..combine.mexpr import num2str
        ov = self.d.overlay
        if ov is None:
            return ""
        return "; ".join(f"{name} [{num2str(float(lo))} {num2str(float(hi))}]"
                         for name, (lo, hi) in zip(ov.names, ov.color_ranges))

    # -- the dialog ----------------------------------------------------------------------------
    def params_info(self) -> list:
        """MATLAB's uicontrols as paramsInfo rows."""
        d = self.d
        info = [["showROIs", 1 if self.show_rois else 0, "type=checkbox", "Show ROIs"],
                ["roiDisplay", list(ROI_MODES), "type=popupmenu",
                 "How the ROIs are drawn: Perimeter (the voxel edges that belong to one voxel "
                 "only), Grid (every voxel edge) or Opaque (the outside faces of the voxels)"]]
        for label, roi in zip(self.roi_labels, d.rois):
            note = ""
            if roi.empty:
                note = (" -- all its voxels are outside the base anatomy" if roi.outside else
                        " -- it has no voxel in this scan")
            info.append([label, 1, "type=checkbox", f"Show ROI {roi.name} (the ROI list){note}"])
        ov = d.overlay
        if ov is not None:
            w = min(max(int(self._step_overlay), 0), ov.n - 1) if ov.n else 0
            r0 = float(np.ptp(ov.clip[w])) if ov.n else 1.0
            step = max(r0 / 100.0, 1e-12)            # the slider's SliderStep(1): 1% of its range
            if self.d.colors == "matlab":
                how = ("each overlay's clip, as MATLAB's renderIn3D scales the colours "
                       "(render_in_3d(v, colors='main window'): the main window's colour range)")
            else:
                how = ("the main window's colour range (render_in_3d(v, colors='matlab'): the "
                       "clip, as MATLAB's renderIn3D scales the colours)")
            info += [["showOverlay", 1, "type=checkbox", "Show Overlay"],
                     ["overlayRoiMode", list(OVERLAY_ROI_MODES), "type=popupmenu",
                      "Which voxels of the overlays are shown: all those in the box around the "
                      "ROIs, those of all ROIs, or those of the ROIs chosen above"]]
            for label, name in zip(self.overlay_labels, ov.names):
                info.append([label, 1, "type=checkbox", f"Show overlay {name} (the overlay "
                             "list; several are blended)"])
            info += [["colorRange", self.color_range_text(), "type=string", "editable=0",
                      "The range each overlay's colormap spans (the 3-D figure has no colour "
                      f"bar): {how}"],
                     ["oneOverlay", 1 if ov.n == 1 else 0, "type=checkbox", "visible=0"],
                     ["overlayMin", float(self.current_clip[w, 0]), f"incdec=[-{step} {step}]",
                      "contingent=oneOverlay", "Min. (only for one overlay chosen): voxels at or "
                      "below it are hidden once it is changed"],
                     ["overlayMax", float(self.current_clip[w, 1]), f"incdec=[-{step} {step}]",
                      "contingent=oneOverlay", "Max. (only for one overlay chosen): voxels at or "
                      "above it are hidden once it is changed"],
                     ["overlayAlpha", float(self.overlay_alpha), "incdec=[-0.1 0.1]",
                      "minmax=[0 1]", "Alpha: the overlay cubes' opacity"]]
            if ov.has_alpha:
                one = ov.n == 1 and bool(ov.alpha_numbers[0])
                astep = max(float(np.ptp(ov.alpha_clip[w])) / 100.0, 1e-12)
                info += [["useAlphaOverlay", 1, "type=checkbox", "Use Alpha Overlay"],
                         ["oneAlphaOverlay", 1 if one else 0, "type=checkbox", "visible=0"],
                         ["alphaOverlayMin", float(self.alpha_current_clip[w, 0]),
                          f"incdec=[-{astep} {astep}]", "contingent=oneAlphaOverlay",
                          "Min. of the alpha overlay"],
                         ["alphaOverlayMax", float(self.alpha_current_clip[w, 1]),
                          f"incdec=[-{astep} {astep}]", "contingent=oneAlphaOverlay",
                          "Max. of the alpha overlay"]]
        s = d.surfaces
        if s is not None:
            lo, hi = float(s.depths[0]), float(s.depths[-1])
            step = (float(s.depths[1] - s.depths[0]) if len(s.depths) > 1 else 0.1) * (hi - lo
                                                                                      or 1.0)
            info += [["showInnerSurface", 1, "type=checkbox", "Show Inner Surface"],
                     ["innerDepth", self.inner_depth, f"incdec=[-{step} {step}]",
                      f"minmax=[{lo} {hi}]", "Depth of the inner surface"],
                     ["innerAlpha", 1.0, "incdec=[-0.1 0.1]", "minmax=[0 1]",
                      "Alpha of the inner surface"],
                     ["showOuterSurface", 1, "type=checkbox", "Show Outer Surface"],
                     ["outerDepth", self.outer_depth, f"incdec=[-{step} {step}]",
                      f"minmax=[{lo} {hi}]", "Depth of the outer surface"],
                     ["outerAlpha", 1.0, "incdec=[-0.1 0.1]", "minmax=[0 1]",
                      "Alpha of the outer surface"]]
        else:
            info.append(["showBase", 1, "type=checkbox", "Show Base"])
        info += [["reverseX", 1, "type=checkbox", "Reverse X Axis"],
                 ["azimuth", float(self.view_angles[0]), "incdec=[-15 15]", "round=1",
                  "Azimuth (the view also turns with the mouse)"],
                 ["elevation", float(self.view_angles[1]), "incdec=[-10 10]", "round=1",
                  "minmax=[-90 90]", "Elevation"]]
        return info

    def defaults(self) -> dict:
        from ..core.paramsinfo import defaults_of, parse_params_info
        return defaults_of(parse_params_info(self.params_info()))

    def _open_dialog(self, replace=None):
        self._generation += 1
        gen = self._generation
        self.dialog = mlr.ui.params_dialog(
            self.dialog_title, self.params_info(), dict(self.params),
            callback=lambda p, g=gen: self._from_dialog(g, p),
            ok_callback=lambda p=None, g=gen: self._end(g),
            cancel_callback=lambda g=gen: self._end(g), replace=replace)

    def _rebuild_dialog(self):
        """The dialog opened again in place (MATLAB sets the sliders' Min, Max -- and so their
        step -- to the overlay chosen: here the arrows' step is part of the row)."""
        if self.dialog is None or self.closed:
            return
        self._open_dialog(replace=self.dialog)

    def _from_dialog(self, gen, values):
        if gen != self._generation or self.closed:
            return None
        return self.dialog_callback(values)

    def _end(self, gen):
        if gen == self._generation:
            self.close()

    def _set_dialog(self, values):
        """mrParamsSet: show ``values`` in the dialog (no callback)."""
        self.params.update(values)
        if self.dialog is None:
            return
        try:
            self.dialog.set_values(values)
        except RuntimeError:                 # (the dialog's Qt object is gone)
            self.dialog = None

    def dialog_callback(self, values):
        """An edit in the controls: MATLAB's callback of the field edited, then the window
        redrawn."""
        old = self.params
        values = dict(values)
        edited = [k for k in values if not _same(values.get(k), old.get(k))]
        self.params = dict(values)
        overlay_fields = {"overlayRoiMode", "overlayMin", "overlayMax", "overlayAlpha",
                          "useAlphaOverlay", "alphaOverlayMin", "alphaOverlayMax"}
        roi_list_edited = False
        for k in edited:
            if k == "roiDisplay":
                self.draw_rois(values[k])
            elif k == "showROIs" or k in self.roi_labels:
                roi_list_edited = roi_list_edited or k in self.roi_labels
            elif k == "showOverlay":
                self.show_overlay = bool(float(values[k] or 0))
            elif k in overlay_fields or k in self.overlay_labels:
                self.recompute_overlay(k, values)
            elif k == "showBase":
                self.make_base_visible(bool(float(values[k] or 0)))
            elif k in ("innerDepth", "outerDepth", "innerAlpha", "outerAlpha",
                       "showInnerSurface", "showOuterSurface"):
                self.recompute_surface(k, values[k])
            elif k == "reverseX":
                self.reverse_x(bool(float(values[k] or 0)))
            elif k in ("azimuth", "elevation"):
                self.change_view(values.get("azimuth"), values.get("elevation"))
        if any(k == "showROIs" or k in self.roi_labels for k in edited):
            self.show_rois_callback(values, roi_list_edited)
        self.draw()
        return None

    # -- MATLAB's callbacks --------------------------------------------------------------------
    def draw_rois(self, mode):
        """drawRois: Perimeter, Grid or Opaque."""
        if mode in ROI_MODES:
            self.roi_mode = mode

    def show_rois_callback(self, values, list_edited=False):
        """showRois: the ROIs ticked in the list are shown while Show ROIs is ticked; a change
        of the list recomputes the overlay in 'Restrict to selected ROIs'."""
        self.show_rois = bool(float(values.get("showROIs", 1) or 0))
        self.roi_selected = [bool(float(values.get(label, 1) or 0)) for label in self.roi_labels]
        if list_edited and self.d.overlay is not None and \
                self.overlay_roi_mode == OVERLAY_ROI_MODES[2]:
            self.recompute_overlay("roiList", values)

    def make_base_visible(self, on):
        """makeBaseVisible: ticked, setBaseVisibility for the current view; unticked, the
        slices go (and stay hidden while turning the view)."""
        self.show_base = bool(on)
        if self.show_base:
            self.base_sides = base_visibility(self.camera.azimuth, self.camera.elevation,
                                              self.reversed_x)

    def reverse_x(self, on):
        """reverseX: XDir 'reverse' or 'normal'; on a volume base the slice shown along x goes to
        the other side."""
        self.reversed_x = bool(on)
        if self.d.base_type == 0:
            self.base_sides = dict(self.base_sides)
            self.base_sides[1] = 2 if self.base_sides.get(1, 1) == 1 else 1

    def change_view(self, azimuth=None, elevation=None):
        """changeView from the azimuth / elevation boxes: ``view(round(az), round(el))``, the
        base slices shown follow."""
        az = float(mlab.mround(float(azimuth if azimuth is not None else self.view_angles[0])))
        el = float(mlab.mround(float(elevation if elevation is not None else
                                     self.view_angles[1])))
        el = max(-90.0, min(90.0, el))
        self.view_angles = (az, el)
        self.camera = Camera(az, el, interactive=True)
        self._set_dialog({"azimuth": az, "elevation": el})
        self.base_sides = base_visibility(az, el, self.reversed_x)

    def camera_turned(self, azimuth, elevation, up=(0.0, 0.0, 1.0)):
        """changeView after rotate3d: the boxes show the view rounded, the base slices follow
        (MATLAB's view stays where the mouse left it), the lighting follows the view."""
        self.camera = Camera(azimuth, elevation, up, interactive=True)
        az, el = float(mlab.mround(azimuth)), float(mlab.mround(elevation))
        self.view_angles = (az, el)
        self._set_dialog({"azimuth": az, "elevation": el})
        self.base_sides = base_visibility(az, el, self.reversed_x)
        return self.scene()

    def recompute_surface(self, field, value):
        """recomputeSurface: a surface's depth (its vertices ``inner + depth*(outer-inner)``),
        its alpha, or whether it is shown."""
        s = self.d.surfaces
        if s is None:
            return
        if field == "innerDepth":
            self.inner_depth = float(value)
        elif field == "outerDepth":
            self.outer_depth = float(value)
        elif field == "innerAlpha":
            self.inner_alpha = float(value)
        elif field == "outerAlpha":
            self.outer_alpha = float(value)
        elif field == "showInnerSurface":
            self.show_inner = bool(float(value or 0))
        elif field == "showOuterSurface":
            self.show_outer = bool(float(value or 0))

    def recompute_overlay(self, handle, values=None):
        """recomputeOverlay, called from the control ``handle`` (a field name; None: at the
        start, as MATLAB's call from the alpha box): the overlays chosen, the clip of the one
        chosen (only one: its clip boxes are enabled and show its clip -- their arrows step by
        1% of it, as MATLAB's sliders; one of them edited clips the voxels at or beyond it --
        MATLAB's mask then excludes the limits), the alpha overlay's clip likewise, then
        blendOverlays and the cubes (makeCubeFaces: opaque when every alpha is 1, always on a
        flat base) -- none when there are more than ``max_cubes`` (a warning the first time, and
        a line under the view)."""
        ov = self.d.overlay
        if ov is None:
            return
        values = dict(values or {})
        if handle in self.overlay_labels:
            self.overlay_selected = [bool(float(values.get(label, 1) or 0))
                                     for label in self.overlay_labels]
        if handle == "overlayRoiMode" and values.get(handle) in OVERLAY_ROI_MODES:
            self.overlay_roi_mode = values[handle]
        if handle == "useAlphaOverlay":
            self.use_alpha = bool(float(values.get(handle) or 0))
        if handle == "overlayAlpha":
            self.overlay_alpha = min(1.0, max(0.0, float(values[handle])))
        which = self.which_overlays
        clip_fields = ("overlayMin", "overlayMax")
        alpha_fields = ("alphaOverlayMin", "alphaOverlayMax")
        rebuild = False
        if len(which) == 1:
            w = which[0] - 1
            if w != self._step_overlay:
                self._step_overlay = w             # the clip boxes' arrows follow its clip
                rebuild = True
            if handle not in clip_fields:
                self._set_dialog({"oneOverlay": 1, "overlayMin": float(self.current_clip[w, 0]),
                                  "overlayMax": float(self.current_clip[w, 1])})
            else:
                limit = ov.clip[w]
                value = min(max(float(values[handle]), limit[0]), limit[1])
                if value != float(values[handle]):
                    self._set_dialog({handle: value})
                self.current_clip[w, 0 if handle == "overlayMin" else 1] = value
                m = ov.mask[:, w].copy()
                with np.errstate(invalid="ignore"):
                    m[(ov.data[:, w] <= self.current_clip[w, 0])
                      | (ov.data[:, w] >= self.current_clip[w, 1])] = False
                self.clipped_mask[:, w] = m
            if ov.has_alpha:
                if ov.alpha_numbers[w]:
                    if handle not in alpha_fields:
                        self._set_dialog({"oneAlphaOverlay": 1,
                                          "alphaOverlayMin": float(self.alpha_current_clip[w, 0]),
                                          "alphaOverlayMax": float(self.alpha_current_clip[w, 1])})
                    else:
                        limit = ov.alpha_clip[w]
                        value = min(max(float(values[handle]), limit[0]), limit[1])
                        if value != float(values[handle]):
                            self._set_dialog({handle: value})
                        self.alpha_current_clip[w, 0 if handle == alpha_fields[0] else 1] = value
                        m = ov.alpha_mask[:, w].copy()
                        with np.errstate(invalid="ignore"):
                            m[(ov.alpha_data[:, w] <= self.alpha_current_clip[w, 0])
                              | (ov.alpha_data[:, w] >= self.alpha_current_clip[w, 1])] = False
                        self.alpha_clipped_mask[:, w] = m
                else:
                    self._set_dialog({"oneAlphaOverlay": 0})
        else:
            self._set_dialog({"oneOverlay": 0})
            if ov.has_alpha:
                self._set_dialog({"oneAlphaOverlay": 0})
        rgb, alpha, coords = blend_overlays(ov, which, self.overlay_roi_mode, self.roi_selected,
                                            self.clipped_mask, self.alpha_clipped_mask)
        if self.use_alpha:
            cubes_alpha = self.overlay_alpha * alpha
        else:
            cubes_alpha = self.overlay_alpha * np.ones(len(alpha))
        n_cubes = len(cubes_alpha)
        self.too_many = n_cubes if self.max_cubes and n_cubes > self.max_cubes else 0
        if self.too_many:
            if not self._warned_too_many:
                self._warned_too_many = True
                mlr.warn(f"(renderRois3D) {self.too_many_text()}")
            corners, colors, alphas = np.zeros((0, 4, 3)), np.zeros((0, 3)), np.zeros(0)
        elif n_cubes:
            opaque = bool(np.all(cubes_alpha == 1)) or self.d.base_type == 1
            corners, colors, alphas = VM.make_cube_faces(coords, rgb, cubes_alpha, opaque,
                                                         self.d.base2scan)
        else:
            corners, colors, alphas = np.zeros((0, 4, 3)), np.zeros((0, 3)), np.zeros(0)
        self.cubes = (corners, colors, alphas)
        if rebuild:
            self._rebuild_dialog()

    def too_many_text(self) -> str:
        """Why the overlay is not drawn (more than ``max_cubes`` cubes), or ''."""
        if not self.too_many:
            return ""
        return (f"The overlay is not drawn: {self.too_many:,} voxels to draw as cubes, more than "
                f"{self.max_cubes:,} (2-4 KB of memory each; render_in_3d(v, max_cubes=...) "
                "changes the limit). Restrict it to the ROIs or raise its Min.")

    # -- the window ----------------------------------------------------------------------------
    def show(self):
        """Open the controls (a modeless dialog) and the window. Returns self."""
        self.params = self.defaults()
        self._open_dialog()
        try:
            self.draw()
        except Exception:
            self.close()
            raise
        return self

    def draw(self) -> bool:
        """Show the scene for the current state. Returns False once closed."""
        if self.closed:
            return False
        spec = self.scene()
        if self.handle is None or self.handle.closed:
            self.handle = mlr.ui.show_scene(spec, name=self.window)
            self.handle.on_close(self._scene_closed)
            return True
        return self.handle.update(spec)

    def _scene_closed(self):
        """The figure closed (by the user): its controls go with it, as MATLAB's uicontrols."""
        self.handle = None
        self.close()

    def close(self, *args):
        """Close the window and the controls, and let go of what the figure holds (the overlay
        arrays, the ROI geometry, the base's slices, the drawn items): a closed figure keeps
        nothing, and it is no longer the open 3D Viewer."""
        if self.closed:
            return
        self.closed = True
        self._generation += 1
        if _OPEN.get(self.window) is self:
            del _OPEN[self.window]
        h, self.handle = self.handle, None
        if h is not None:
            h.close()
        dlg, self.dialog = self.dialog, None
        if dlg is not None:
            try:
                dlg.close()
            except RuntimeError:
                pass
        self._cache, self._items = {}, {}
        self.cubes = None
        self.d = None

    # -- the scene -----------------------------------------------------------------------------
    def _signs(self) -> np.ndarray:
        s = np.array([-1.0 if self.reversed_x else 1.0, 1.0, 1.0])
        return s / self._aspect()

    def _aspect(self) -> np.ndarray:
        vox = np.asarray(self.d.base_voxel_size, dtype=float)[:3]
        a = np.where(np.isfinite(vox) & (vox > 0), 1.0 / np.where(vox > 0, vox, 1.0), 1.0)
        return a

    def lights(self) -> list:
        """The two lights' directions in the window's current coordinates (fixed in the data
        when made: mirrored when XDir changed since)."""
        flip = self.reversed_x != self._lights_reversed
        return [L * np.array([-1.0, 1.0, 1.0]) if flip else L for L in self._lights]

    def view_direction(self) -> np.ndarray:
        return matlab_view_direction(self.camera.azimuth, self.camera.elevation)

    def _lit_quads(self, corners, rgb, lighting, alphas=None):
        """Lit colours of quads, one RGB(A) per vertex (4 per quad): MATLAB lights per vertex
        (gouraud), and each of these faces has its own four vertices (as in MATLAB's patches),
        whose normals are the face's -- under directional lights the same colour at all four."""
        q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
        n = VM.quad_normals(q * self._signs())
        rgb = np.asarray(rgb, dtype=float).reshape(-1, 3)
        c = lit_colors(n, rgb, self.view_direction(), self.lights(), lighting)
        if alphas is not None:
            c = np.column_stack([c, np.asarray(alphas, dtype=float)])
        return np.repeat(c, 4, axis=0)

    def _cached(self, key, make):
        hit = self._cache.get(key)
        if hit is None:
            hit = make()
            self._cache[key] = hit
        return hit

    def _light_key(self):
        """What lit colours depend on besides the item: the view and XDir."""
        c = self.camera
        return (c.azimuth, c.elevation, c.up, self.reversed_x)

    def _lit(self, ident, extra, make):
        """``make()`` -- an item with lit colours -- kept while the view, XDir and ``extra`` (a
        tuple of objects compared by identity or equality) stay, so that a redraw for something
        else gives the window the very same item (one entry per ``ident``)."""
        key = self._light_key()
        hit = self._items.get(ident)
        if hit is not None and hit[0] == key and len(hit[1]) == len(extra) and all(
                a is b or (isinstance(a, (int, float, str, bool)) and
                           isinstance(b, (int, float, str, bool)) and a == b)
                for a, b in zip(hit[1], extra)):
            return hit[2]
        item = make()
        self._items[ident] = (key, tuple(extra), item)
        return item

    def _roi_items(self, k, roi) -> list:
        if roi.empty:
            return []
        if self.roi_mode != "Opaque":
            pts = roi.perimeter if self.roi_mode == "Perimeter" else roi.grid
            key = ("roi", k, self.roi_mode)
            if not len(pts):
                return []
            return [self._cached(key, lambda: Lines(pts, color=roi.color, width=ROI_LINE_WIDTH,
                                                    connect="segments", tag=f"roi:{roi.name}"))]
        verts, faces = self._cached(("roi-mesh", k), lambda: VM.quad_mesh(roi.faces))
        # the faces behind their edges: one patch in MATLAB (its edges drawn over its faces),
        # two items here at the same depth -- the faces pushed back a hair (polygon offset)
        mesh = self._lit(("roi", k), (), lambda: Mesh(
            verts, faces, colors=self._lit_quads(roi.faces, np.tile(roi.color,
                                                                    (len(roi.faces), 1)),
                                                 DEFAULT_LIGHTING), tag=f"roi:{roi.name}",
            polygon_offset=True))
        edges = self._cached(("roi-edges", k), lambda: Lines(
            VM.quad_edges(roi.faces), color=roi.color, width=ROI_LINE_WIDTH, connect="segments",
            tag=f"roi:{roi.name}:edges"))
        return [mesh, edges]

    def _overlay_item(self):
        corners, rgb, alphas = self.cubes
        if not len(corners):
            return None
        return self._lit("overlay", (self.cubes,), self._make_overlay_item)

    def _make_overlay_item(self):
        corners, rgb, alphas = self.cubes
        shown = displayed_alpha(alphas)              # through MATLAB's 64-level alphamap
        colors = self._lit_quads(corners, rgb, OVERLAY_LIGHTING, shown)
        if np.any(shown < 1):
            # translucent: the faces back to front for this view (the window blends them in
            # the order given)
            centre = (np.asarray(corners).mean(axis=1) * self._signs()) @ self.view_direction()
            order = np.argsort(centre, kind="stable")
            colors = colors.reshape(-1, 4, colors.shape[1])[order].reshape(-1, colors.shape[1])
            verts, faces = VM.quad_mesh(np.asarray(corners)[order])
        else:
            hit = self._cache.get("overlay-mesh")
            if hit is None or hit[0] is not corners:
                hit = (corners,) + VM.quad_mesh(corners)
                self._cache["overlay-mesh"] = hit
            verts, faces = hit[1], hit[2]
        return Mesh(verts, faces, colors=colors, tag="overlay")

    def _plane_item(self, plane):
        def make():
            img = plane.rgb
            normal = np.zeros(3)
            normal[plane.dim - 1] = 1.0
            normal = normal * self._signs()
            normal = normal / np.linalg.norm(normal)
            flat = img.reshape(-1, 3)
            lit = lit_colors(np.tile(normal, (len(flat), 1)), flat, self.view_direction(),
                             self.lights(), DEFAULT_LIGHTING)
            return ImagePlane(lit.reshape(img.shape), transform=plane.transform,
                              tag=f"base:{plane.dim}:{plane.side}")
        return self._lit(("plane", plane.dim, plane.side), (), make)

    def _surface_item(self, which):
        s = self.d.surfaces
        depth = self.inner_depth if which == "inner" else self.outer_depth
        alpha = self.inner_alpha if which == "inner" else self.outer_alpha

        def make():
            verts = self._cached(("surface", depth),
                                 lambda: s.inner + depth * (s.outer - s.inner))
            signs = tuple(self._signs())
            normals = self._cached(("surface-normals", depth, signs),
                                   lambda: vertex_normals(verts * np.asarray(signs), s.faces))
            colors = lit_colors(normals, s.rgb, self.view_direction(), self.lights(),
                                DEFAULT_LIGHTING)
            faces = s.faces
            if alpha < 1 and len(faces):
                depth_of = (verts[faces].mean(axis=1) * np.asarray(signs)) @ \
                    self.view_direction()
                faces = faces[np.argsort(depth_of, kind="stable")]
            return Mesh(verts, faces, colors=colors, alpha=alpha, tag=f"surface:{which}",
                        pickable=False)
        return self._lit(("surface", which), (depth, alpha), make)

    def items(self, everything=False) -> list:
        """What the figure shows now (``everything``: also what is hidden -- both slices along
        each axis, the ROIs in 'Perimeter', every surface -- for axis tight)."""
        d = self.d
        out = []
        if d.planes:
            for (dim, side), plane in sorted(d.planes.items()):
                if everything or (self.show_base and self.base_sides.get(dim) == side):
                    out.append(self._plane_item(plane))
        if d.surfaces is not None and len(d.surfaces.faces):
            if everything or self.show_inner:
                out.append(self._surface_item("inner"))
            if everything or self.show_outer:
                out.append(self._surface_item("outer"))
        if everything or self.show_rois:
            for k, roi in enumerate(d.rois):
                if everything or self.roi_selected[k]:
                    out += self._roi_items(k, roi)
        if d.overlay is not None and (everything or self.show_overlay):
            item = self._overlay_item()
            if item is not None:
                out.append(item)
        return out

    def _axis_limits(self):
        """axis tight: the extent of everything drawn at the start (the six slices before
        setBaseVisibility hides three)."""
        from .scene3d import item_bounds
        boxes = [b for b in (item_bounds(it) for it in self.items(everything=True))
                 if b is not None]
        if not boxes:
            return None
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        return tuple((float(a), float(b)) for a, b in zip(lo, hi))

    def scene(self) -> Scene:
        """The figure for the current state."""
        status = self.too_many_text() if self.d.overlay is not None and self.show_overlay else ""
        return Scene(self.d.name, self.items(), camera=self.camera, bgcolor=FIGURE_COLOR,
                     xdir="reverse" if self.reversed_x else "normal",
                     aspect=tuple(float(a) for a in self._aspect()),
                     limits=self.limits, on_camera=self.camera_turned, status=status)


# ==============================================================================================
# the function and the menu item
# ==============================================================================================
_OPEN = {}                     # the figure shown (MATLAB draws into one graph window); a figure
                               # leaves it when it closes


def render_in_3d(v, *, show=True, colors="matlab", fix_outside_voxels=True,
                 max_cubes=MAX_CUBES) -> Optional[RenderIn3D]:
    """``renderIn3D``: the 3-D figure of the view's visible ROIs, current overlays and base,
    with its controls (a modeless dialog) unless ``show=False``. Returns the
    :class:`RenderIn3D`, or None (after MATLAB's warning) when there is nothing to draw.
    ``colors``: 'matlab' (renderIn3D's: each overlay's colormap over its clip) or 'main window'
    (the main window's colour range and alpha scaling); ``fix_outside_voxels=False``: MATLAB's
    removal of ROI voxels "outside the base" (:func:`render3d_data`); ``max_cubes``: the most
    overlay cubes drawn (:data:`MAX_CUBES`; 0 or None: no limit)."""
    with mlr.ui.wait_cursor():
        d = render3d_data(v, colors=colors, fix_outside_voxels=fix_outside_voxels)
    if d is None:
        return None
    fig = RenderIn3D(d, max_cubes=max_cubes)
    if not show:
        return fig
    old = _OPEN.get(WINDOW)
    if old is not None and old is not fig:
        old.close()
    _OPEN[WINDOW] = fig
    return fig.show()


def close_render_in_3d():
    """Close the 3D Viewer if one is open (window and controls). (The main window's
    QtUI.close_figures closes it through its scene; this is for scripts.)"""
    for fig in list(_OPEN.values()):
        fig.close()
    _OPEN.clear()


def render_in_3d_command(v):
    """Plots > 3D Viewer (GLM_v2Plugin's viewIn3DMenuItem -> renderIn3D)."""
    return render_in_3d(v)
