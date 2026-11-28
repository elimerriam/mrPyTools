"""Bases drawn together: refreshMLRDisplay's multiDisplay bases (refreshMLRDisplay.m:168-181) and
getBaseSurface (:598-625), without drawing.

    from mrpytools.render.multibase import get_base_surface, multi_display_bases
    surf = get_base_surface(v, baseNum)          # MatStruct(vtcs, tris) in the current base's frame
    alt = multi_display_bases(v)                 # [MatStruct(baseNum, name, img, ..., surface, alpha)]

When the current base is a surface -- or a volume in the multi-axis display (baseMultiAxis 1 or
2), which draws a 3-D panel -- MATLAB draws into the same 3-D axes every other surface base whose
``baseMultiDisplay`` is set (the mlrAnatomy plugin's "Multiple base display" panel), each
coloured with its own overlays and ROIs (a dispBase of that base), with its own ``baseAlpha``.
Its vertices come from getBaseSurface: the surface's anatomical coordinates (viewGet
'baseSurfaceCoords': innerCoords/outerCoords at its cortical depth, x and y swapped as every
surface is drawn) taken into the current base's voxel frame by ``swapXY*inv(base2base)*swapXY``
-- the frame in which the current surface, or the multi-axis display's slices (X = base dim 2,
Y = dim 1, Z = dim 3), are drawn.

refresh_display (render/display.py) returns these as ``out.altBases``. The transformed vertices
are memoised so that the array is the same object at every redraw while nothing it depends on
changed: a window recolours such a mesh instead of uploading it again (plot/scene3d.py
same_geometry).
"""

from __future__ import annotations

import numpy as np

from ..core import memo
from ..io.matfile import MatStruct, as_list, is_empty
from ..mlab import mround

__all__ = ["get_base_surface", "multi_display_bases", "base_fields", "SWAP_XY"]

#: getBaseSurface's swapXY (refreshMLRDisplay.m:619)
SWAP_XY = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0]])

_ALT_SURFACE_CACHE = memo.register("render.multibase.alt_surface", limit=8)


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _num(x, default=None):
    if is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _flag(x) -> bool:
    """MATLAB ``if x``: true when x is non-empty and all of it non-zero."""
    if is_empty(x):
        return False
    return bool(np.all(np.asarray(x) != 0))


def _mean_depth(depth) -> float:
    """MATLAB ``mean(corticalDepth)`` as viewGet 'baseSurfaceCoords' takes it ([] -> NaN)."""
    if is_empty(depth):
        return float("nan")
    return float(np.mean(np.asarray(depth, dtype=float)))


def base_fields(v, *names) -> list:
    """``[(baseNum, field1, field2, ...)]`` for every base, in base order: the stored fields
    ``view.baseVolumes(b).<name>`` (None where missing) -- what viewGet 'baseType',
    'baseMultiDisplay', 'baseMultiDisplayContours' return for base b -- read in one pass.
    refreshMLRDisplay's loops over all bases (refreshMLRDisplay.m:173-175, :1026-1027) run at
    every redraw; a viewGet per base and field (~11 us each) would make every redraw slower
    even with no base to add."""
    bases = v.s.get("baseVolumes") if v is not None else None
    if is_empty(bases):
        return []
    return [(i + 1,) + tuple(b.get(n) for n in names) for i, b in enumerate(as_list(bases))]


def get_base_surface(v, base_num) -> MatStruct:
    """``baseSurface = getBaseSurface(v,baseNum)`` (refreshMLRDisplay.m:598-625): the mesh drawn for
    surface base ``base_num`` -- MatStruct(vtcs (n x 3), tris (m x 3, 1-based, the stored array)).

    The current base: viewGet 'baseSurface' (its display vertices at its cortical depth, the very
    array viewGet returns). Another base (a multiDisplay base): viewGet 'baseSurfaceCoords'
    transformed into the current base's frame by ``swapXY*inv(base2base)*swapXY`` -- unless
    ``round(inv(base2base)*1e5)/1e5`` equals eye(4) (two bases of one anatomy), when the vertices
    are kept as they are. Without a base2base (an empty base2mag) MATLAB prints a message and
    keeps the vertices untransformed. A singular base2base (a degenerate sform): MATLAB's inv
    warns and returns Inf, so every vertex becomes non-finite and nothing is drawn; here the
    same warning (``mlr.disp``, at every call) and NaN vertices -- gui/mainscene.py draws no face
    with a non-finite vertex (where numpy's inv would raise and stop the redraw).

    For another base the result is memoised -- on the surface's coordinate and triangle arrays
    (by identity), its cortical depth and base2base -- so its ``vtcs`` is the same array object
    at every call while those do not change; it is shared: never modify it."""
    cur = _vg(v, "currentBase")
    if not is_empty(cur) and _num(base_num) == _num(cur):
        return _vg(v, "baseSurface", base_num)
    # if this is not the current base, we're using multibase (:603-606)
    try:
        b2b = _vg(v, "base2base", base_num)
    except np.linalg.LinAlgError:
        # viewGet base2base warns and returns Inf for a singular sform, as MATLAB's inv does
        # (core/viewget_base_roi.py, since 2026-11-28): kept for a base2base that raises anyway
        b2b = np.full((4, 4), np.inf)
    if is_empty(b2b):
        from ..core.mlr import mlr
        # (viewGet base2base has said why; MATLAB's inv([]) is [])
        mlr.disp("(refreshMLRDisplay:getBaseSurface) Could not compute base2base xform")
    base = _vg(v, "baseVolume", base_num)
    cm = None if base is None else base.get("coordMap")
    if is_empty(cm):
        return _vg(v, "baseSurfaceCoords", base_num)
    # what viewGet 'baseSurfaceCoords' reads (viewget_base_roi.py): the key of the memo
    inputs = (cm.get("innerCoords"), cm.get("outerCoords"), cm.get("innerVtcs"), cm.get("tris"))
    depth = _mean_depth(_vg(v, "corticalDepth", base_num))
    b2b_bytes = None if is_empty(b2b) else np.asarray(b2b, dtype=float).tobytes()
    key = tuple(id(a) for a in inputs) + ("outerVtcs" in cm, depth, b2b_bytes)
    hit = _ALT_SURFACE_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], inputs)):
        if hit[2]:
            _warn_singular()
        return hit[1]
    surface = _vg(v, "baseSurfaceCoords", base_num)
    singular = False
    if b2b_bytes is not None and surface is not None and not is_empty(surface.get("vtcs")):
        # get xform that xforms coordinates from this base to the current base (:610)
        try:
            b2b = np.asarray(b2b, dtype=float)
            if not np.all(np.isfinite(b2b)):
                raise np.linalg.LinAlgError("non-finite base2base")
            base2base = np.linalg.inv(b2b)
        except np.linalg.LinAlgError:
            # MATLAB: "Warning: Matrix is singular to working precision." and inv = Inf(4), so
            # the transformed vertices are all Inf/NaN: nothing is drawn
            singular = True
            _warn_singular()
            surface = MatStruct(vtcs=np.full(np.shape(surface.vtcs), np.nan), tris=surface.tris)
        else:
            # remove some sigfigs so that the isequal check works (:615-616)
            if not np.array_equal(mround(base2base * 100000) / 100000, np.eye(4)):
                vtcs = np.asarray(surface.vtcs, dtype=float)
                h = np.column_stack([vtcs, np.ones(len(vtcs))])      # baseSurface.vtcs(:,4) = 1
                m = SWAP_XY @ base2base @ SWAP_XY                      # (MATLAB's left-to-right)
                vtcs = np.ascontiguousarray((m @ h.T).T[:, :3])
                surface = MatStruct(vtcs=vtcs, tris=surface.tris)
    _ALT_SURFACE_CACHE.put(key, (inputs, surface, singular))
    return surface


def _warn_singular():
    from ..core.mlr import mlr
    mlr.disp("Warning: Matrix is singular to working precision. (refreshMLRDisplay:getBaseSurface "
             "inv(base2base))")


def multi_display_bases(v, base_num=None, fig_color=None, *, base_type=None,
                        multi_axis=None) -> list:
    """The other bases refreshMLRDisplay draws (refreshMLRDisplay.m:168-181): when the current base
    is a surface (or any base type >= 2), or a volume in the multi-axis display (baseMultiAxis >
    0), every other base of type >= 2 with ``baseMultiDisplay`` set, in base order. For each a
    MatStruct with

    * ``baseNum``, ``name``;
    * ``img`` (1 x nVtx x 3: the per-vertex colours, blended with its overlays and base overlay),
      ``base``, ``overlays``, ``roi`` (its ROIs: ``overlayImage`` per ROI), ``cmap``,
      ``cbarRange``: its ``disp_base`` (MATLAB's ``altBase(iBase)`` plus what dispBase colours
      the colour bar with);
    * ``surface``: :func:`get_base_surface` -- its vertices in the current base's frame;
    * ``alpha``: its ``baseAlpha`` (the patch's FaceAlpha).

    ``base_num``: the current base (default viewGet 'currentBase'); ``base_type`` /
    ``multi_axis``: its type and baseMultiAxis when the caller has them (refresh_display). An
    empty list otherwise."""
    from .display import disp_base
    if base_num is None:
        base_num = _vg(v, "currentBase")
    if is_empty(base_num):
        return []
    base_num = int(_num(base_num))
    if base_type is None:
        base_type = _vg(v, "baseType")                    # the current base's (:23)
    if multi_axis is None:
        multi_axis = _vg(v, "baseMultiAxis")
    base_type, multi_axis = _num(base_type, 0.0), _num(multi_axis, 0.0)
    out = []
    if not (base_type >= 2 or (base_type == 0 and multi_axis > 0)):
        return out
    for i_base, b_type, b_multi in base_fields(v, "type", "multiDisplay"):
        if i_base == base_num:                            # setdiff(1:numBase,baseNum)
            continue
        if _num(b_type, 0.0) >= 2 and _flag(b_multi):
            d = disp_base(v, i_base, fig_color=fig_color)
            out.append(MatStruct(baseNum=i_base, name=_vg(v, "baseName", i_base),
                                 img=d.img, base=d.base, overlays=d.overlays, roi=d.roi,
                                 cmap=d.cmap, cbarRange=d.cbarRange,
                                 surface=get_base_surface(v, i_base),
                                 alpha=_vg(v, "baseAlpha", i_base)))
    return out
