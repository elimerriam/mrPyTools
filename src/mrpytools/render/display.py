"""refreshMLRDisplay without graphics: the image (and intermediate structs) mrLoadRet would draw.

    from mrpytools.render.display import refresh_display
    out = refresh_display(v)          # out.img (rows x cols x 3), out.base, out.overlays, ...

Single-axis volumes, flats and surfaces (for surfaces ``img`` is 1 x nVtx x 3: the per-vertex
colours given to ``patch``). Multi-axis volumes return one image per slice orientation.
MATLAB's base/overlay/ROI caches are not ported as such: the pure intermediate results are
memoised instead (core/memo.py: the base of render/base.py, ROI coordinates, contours, ...).

What a window draws from ``out`` besides the image (the fields MATLAB's figure ends up showing):

* ``out.altBases``: the other bases drawn in the same 3-D axes -- when the current base is a
  surface, or a volume in the multi-axis display -- every other surface base with
  ``baseMultiDisplay`` set (render/multibase.py ``multi_display_bases``; empty otherwise): each
  a MatStruct(baseNum, name, img, base, overlays, roi, cmap, cbarRange, surface, alpha);
* ``out.alpha``: ``baseAlpha`` of the current base (the FaceAlpha of a surface);
* ``out.colorbarCmap`` / ``out.colorbarRange``: the colour bar to show -- the current base's
  (the axial part's in the multi-axis display, the colour bar MATLAB draws before its loop over
  the multiDisplay bases); None as cmap hides the bar (MATLAB's ``cmap = []``: a base overlay).
  MATLAB's dispBase draws the colour bar again at each multiDisplay base's call, so the last
  alt base's is left on screen -- with a setRangeToMax overlay, a range taken over another
  base's vertices beside a current base coloured with its own (docs/differences.md, "Fixed on
  purpose"). ``refresh_display(v, matlab_colorbar=True)`` -- or :data:`MATLAB_COLORBAR` set
  True -- gives MATLAB's;
* ``surfaceContours`` of a volume image MATLAB draws as an image (``out`` itself in the
  single-axis display, each of ``out.parts`` in multi-axis mode 1; empty for mode 2, whose
  dispBase calls draw nothing, and for flats and surfaces): ``[(polyline k x 2, rgb)]``, the
  intersections of the surfaces with ``baseMultiDisplayContours`` set with the slice, in the
  image's axes coordinates (x = column, y = row: as ROI lines; render/surfcontours.py).
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import MatStruct, is_empty
from .base import compute_base
from .basespace import flat_depths
from .imgproc import edge_sobel
from .overlay import add_base_overlays, compute_overlay

__all__ = ["refresh_display", "disp_base", "blend", "MATLAB_COLORBAR"]

#: refresh_display's default for ``matlab_colorbar``: False shows the current base's colour bar;
#: True reproduces MATLAB, whose last multiDisplay base's colour bar stays on screen
MATLAB_COLORBAR = False


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def blend(base_rgb, overlay_rgb, alpha_maps, method: str = "Additive"):
    """Combine base and overlays (refreshMLRDisplay.m:332-355). ``overlay_rgb`` and ``alpha_maps``
    are rows x cols x 3 x n. 'Alpha blend' = ordered "over"; 'Additive' = commutative screen of
    alpha-premultiplied colours, then over the base."""
    if method == "Alpha blend":
        img = base_rgb
        for i in range(overlay_rgb.shape[3]):
            a = alpha_maps[:, :, :, i]
            img = a * overlay_rgb[:, :, :, i] + (1 - a) * img
        return img
    if method == "Additive":
        rgb = alpha_maps * overlay_rgb
        img = rgb[:, :, :, 0]
        alpha = alpha_maps[:, :, :, 0]
        for i in range(1, overlay_rgb.shape[3]):
            img = img * (1 - rgb[:, :, :, i]) + rgb[:, :, :, i]
            alpha = alpha * (1 - alpha_maps[:, :, :, i]) + alpha_maps[:, :, :, i]
        return img + (1 - alpha) * base_rgb
    raise NotImplementedError(f"colorBlending {method!r}")


def disp_base(v, base_num: int, slice_index=None, slice_num=None, fig_color=None, *,
              drawn=False) -> MatStruct:
    """The non-drawing part of dispBase: returns MatStruct(img, base, overlays,
    cursliceBaseCoords, cmap, cbarRange, contours, surfaceContours) for one slice of one base.

    ``drawn``: this image is drawn (MATLAB calls dispBase with an axis), so a volume gets the
    surface contours displaySurfaceOnVolume draws over it (refreshMLRDisplay.m:549-552;
    render/surfcontours.py) as ``surfaceContours``; otherwise -- and for flats and surfaces --
    ``surfaceContours`` is empty. (``contours`` is the Contours colour blending's overlay.)"""
    from ..core.prefs import get_pref
    from ..core.view import view_set
    base_type = int(_vg(v, "baseType", base_num))
    if slice_index is None:
        slice_num = _vg(v, "curslice")
        rotate = float(_vg(v, "rotate")) if base_type < 2 else 0.0
        slice_index = _vg(v, "baseSliceIndex", base_num)
    else:
        rotate = 0.0
    out = MatStruct()
    base = compute_base(v, base_num, slice_num, int(slice_index), rotate, fig_color=fig_color)

    # cortical depth: mean coords over the selected depth bins
    coords = base.coords
    if coords is not None and coords.shape[3] > 1:
        cd = np.ravel(np.asarray(_vg(v, "corticalDepth", base_num), dtype=float))
        bins = int(get_pref("corticalDepthBins"))
        depths = flat_depths(bins).ravel()             # refreshMLRDisplay.m:303, MATLAB's colon
        eps = np.finfo(float).eps
        sel = (depths >= cd[0] - eps) & (depths <= cd[-1] + eps)
        cur_coords = coords[:, :, :, sel].mean(axis=3)
    else:
        cur_coords = coords[:, :, :, 0] if coords is not None else None

    base2scan = _vg(v, "base2scan", None, None, base_num)
    overlays = compute_overlay(v, base2scan, base.coordsHomogeneous, base.dims, None, base_num)
    overlays = add_base_overlays(v, base_num, overlays)
    try:
        view_set(v, "cursliceOverlayCoords", overlays.get("coords"))
    except Exception:
        pass

    img = cmap = cbar = None
    contours = None
    if base.RGB is not None and not is_empty(overlays.get("RGB")):
        method = get_pref("colorBlending")
        if method == "Contours":
            # the image part only; MATLAB then draws contour() lines of the next overlay
            if overlays.RGB.shape[3] == 1:
                img = base.RGB
                contours = overlays.overlayIm[:, :, 0].copy()
                contours[overlays.alphaMaps[:, :, 0, 0] == 0] = np.nan
            else:
                a = overlays.alphaMaps[:, :, :, 0]
                img = a * overlays.RGB[:, :, :, 0] + (1 - a) * base.RGB
                contours = overlays.overlayIm[:, :, 1].copy()
                contours[overlays.alphaMaps[:, :, 0, 1] == 0] = np.nan
        else:
            img = blend(base.RGB, overlays.RGB, overlays.alphaMaps, method)
        gs = _vg(v, "displayGyrusSulcusBoundary")
        if base_type == 1 and not is_empty(gs) and gs:
            # base.gyrusSulcusBoundary = edge(im>0.5)&edge(im<0.5): black pixels on the curvature boundary
            with np.errstate(invalid="ignore"):
                boundary = edge_sobel(base.im > 0.5) & edge_sobel(base.im < 0.5)
            img = np.array(img, dtype=float)
            img[boundary] = 0.0
        cmap = overlays.get("cmap")
        cbar = overlays.get("colorRange")
    elif base.RGB is not None:
        img = base.RGB
        cmap = base.cmap
        cbar = base.clip
    else:
        img = np.zeros((1, 1))
        cmap = np.zeros((1, 3))
        cbar = np.array([[0.0, 1.0]])
    out.img = np.asarray(img, dtype=float) if not np.iscomplexobj(img) else img
    out.base = base
    out.overlays = overlays
    out.cursliceBaseCoords = cur_coords
    out.cmap = cmap
    out.cbarRange = cbar
    out.contours = contours
    out.rotate = rotate
    out.sliceIndex = int(slice_index)
    out.slice = slice_num
    out.roi = None
    if int(_vg(v, "numberofROIs") or 0) and base.coordsHomogeneous is not None:
        from .rois import roi_display
        out.roi = roi_display(v, slice_num, int(slice_index), base_num, base.coordsHomogeneous,
                              base.dims, rotate)
    out.surfaceContours = []
    if drawn and base_type == 0:
        # Display Surface contours on volume (refreshMLRDisplay.m:549-552)
        from .surfcontours import surface_contours
        dims = base.dims if base.dims is not None else np.zeros((1, 2))
        out.surfaceContours = surface_contours(v, base_num, slice_num, int(slice_index), rotate,
                                               dims)
    return out


def refresh_display(v, fig_color=None, *, matlab_colorbar=None) -> MatStruct:
    """refreshMLRDisplay(viewNum) without drawing. Returns MatStruct(img, base, overlays, ...)
    for the current base; for multi-axis volumes, ``img``/``base``/... are lists over slice
    orientations 1..3 (MATLAB's img{iSliceIndex}). Also ``altBases``, ``alpha``,
    ``colorbarCmap``/``colorbarRange`` and the ``surfaceContours`` of volume images (module
    docstring). ``matlab_colorbar``: True gives MATLAB's colour bar -- the last multiDisplay
    base's when there is one --, False the current base's; None (default) takes
    :data:`MATLAB_COLORBAR` (False)."""
    from ..core.view import view_set
    if matlab_colorbar is None:
        matlab_colorbar = MATLAB_COLORBAR
    base_num = _vg(v, "currentBase")
    if is_empty(base_num):
        return MatStruct(img=None, base=None, overlays=None, altBases=[], alpha=None,
                         colorbarCmap=None, colorbarRange=None)
    base_type = int(_vg(v, "baseType"))
    multi = _vg(v, "baseMultiAxis")
    if base_type == 0 and not is_empty(multi) and multi > 0:
        cur = [float(x) for x in np.ravel(_vg(v, "curCoords"))]
        # mode 1 draws each part into its slice axes (contours too); mode 2 calls dispBase with
        # hAxis = [], which returns before drawing anything but the colour bar (:75-84)
        drawn = bool(multi == 1)
        parts = [disp_base(v, base_num, k, cur[k - 1], fig_color, drawn=drawn)
                 for k in (1, 2, 3)]
        out = MatStruct(img=[p.img for p in parts], base=parts[-1].base,
                        overlays=parts[-1].overlays, parts=parts)
        cbar = (parts[2].cmap, parts[2].cbarRange)        # dispColorbar = (iSliceIndex == 3)
    else:
        out = disp_base(v, base_num, fig_color=fig_color, drawn=True)
        try:
            view_set(v, "cursliceBaseCoords", out.cursliceBaseCoords)
        except Exception:
            pass
        cbar = (out.cmap, out.cbarRange)
    out.alpha = _vg(v, "baseAlpha", base_num)
    # draw any other base that has multiDisplay set (:168-181)
    from .multibase import multi_display_bases
    out.altBases = multi_display_bases(v, base_num, fig_color, base_type=base_type,
                                       multi_axis=multi)
    if out.altBases and matlab_colorbar:
        # MATLAB: each alt base's dispBase draws the colour bar again, the last one stays
        cbar = (out.altBases[-1].cmap, out.altBases[-1].cbarRange)
    out.colorbarCmap, out.colorbarRange = cbar
    return out
