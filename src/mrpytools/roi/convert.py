"""ROI > Convert: ``ROI/convertROICorticalDepth.m`` (Convert cortical depth) and
``ROI/convertROI.m`` (Convert coordinates), without Qt.

Convert cortical depth (:func:`convert_roi_cortical_depth`) takes each chosen ROI to the flat or
surface base it was created on (``roi.createdOnBase``; the current base when that is not set,
not loaded -- or, a fix, a volume base) and either **projects it through depth** -- the pixels
(vertices) whose voxel at the reference depth is in the ROI give their voxels at every depth of
``minDepth:depthStep:maxDepth``, added to the ROI (which is emptied first if
``excludeOtherVoxels``) -- or **restricts it to the reference depth** -- the ROI keeps its voxels
the base shows at the reference depth (and, a fix, those the base does not show at all). An ROI
with less than 10% of its voxels on the base at the reference depth is left alone with a warning
("Perhaps you need to load the base that it was orignally created on"). Undo (ROI > Undo) puts
the ROI back as it was before the conversion::

    from mrpytools.roi.convert import convert_roi_cortical_depth, convert_roi
    convert_roi_cortical_depth(v, {"conversionType": "Project through depth",
                                   "referenceDepth": 0.5, "minDepth": 0, "depthStep": 0.1,
                                   "maxDepth": 1, "excludeOtherVoxels": 1})   # every ROI
    convert_roi_cortical_depth(v, roi_list=[2])      # the dialog, then ROI 2 (no ROI list)
    convert_roi(v, {"conversionType": "Convert coordinates",
                    "destinationSpace": "current scan"}, roi_list=[1])

Convert coordinates (:func:`convert_roi`) installs, for each ROI chosen, a copy (viewSet
'newROI': its dialog asks for another name, or whether to replace the ROI, since the name is
taken) whose coordinates are converted into a loaded base's space or the current scan's (as
getROICoordinates converts them: resampled, rounded, unique; for the scan only the voxels inside
it) -- or, with 'Only adopt xform', whose coordinates are kept and only the xform, sformCode,
vol2mag, vol2tal and voxel size are the destination's (for a base or scan whose sform changed
after the ROI was drawn).

Everything is asked through ``mlr.ui`` (``params_dialog``); a script passes ``params`` (MATLAB's
convertROICorticalDepth then converts every ROI; ``roi_list`` chooses some). The MATLAB errors
fixed here -- crashes, and data errors (docs/differences.md, "ROI > Convert and Show > Set
Group") -- are reproduced with ``matlab=True``.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars
from ..core.paramsinfo import mr_params_default, mr_params_get
from ..core.prefs import get_pref
from ..core.roi_coords import get_roi_coordinates
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..mlab import mcolon, mround
from ..render.rois import _ismember_loc, mr_sub2ind
from . import ops

__all__ = ["CONVERSION_TYPES", "COORDINATE_CONVERSIONS", "DEPTH_TITLE", "DEPTH_ROIS_TITLE",
           "COORDINATES_TITLE", "cortical_depth_enabled", "cortical_depth_params_info",
           "convert_roi_cortical_depth", "convert_roi_cortical_depth_command",
           "convert_roi_params_info", "convert_roi", "convert_roi_command"]

#: convertROICorticalDepth's conversionType popup
CONVERSION_TYPES = ("Project through depth", "Restrict to reference depth")
#: convertROI's conversionType popup
COORDINATE_CONVERSIONS = ("Convert coordinates", "Only adopt xform")
#: the dialogs' titles (convertROICorticalDepth.m:57 and :68, convertROI.m:69)
DEPTH_TITLE = "ROI cortical depth conversion"
DEPTH_ROIS_TITLE = "Select ROIs to convert cortical depth"
COORDINATES_TITLE = "Select ROIs to convert"


# ==============================================================================================
# helpers
# ==============================================================================================
def _num(x, default=float("nan")) -> float:
    """A scalar parameter (its first element)."""
    if x is None or is_empty(x):
        return default
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else default


def _truthy(x) -> bool:
    if x is None or is_empty(x):
        return False
    if isinstance(x, str):
        return bool(x)
    return bool(np.any(np.asarray(x, dtype=float) != 0))


def _first(x):
    """A view_get number (or vector) -> its first element as int, None if empty."""
    if x is None or is_empty(x):
        return None
    return int(np.ravel(np.asarray(x, dtype=float))[0])


def _has_depths(v, base_num) -> bool:
    """The base has cortical depths (a flat or surface: a coordMap); a volume base has none."""
    if base_num is None:
        return False
    return not is_empty(view_get(v, "baseCoordMap", base_num, 0.5))


def _depth_slices(coords) -> list:
    """viewGet baseCoordMap's ``coords`` -- rows x cols x 1 x 3 (x nDepths) -- as a list, one
    per depth, of the (x, y, z) vectors taken column-major (MATLAB's ``coords(:,:,:,k,d)`` and
    ``(:)``)."""
    a = np.asarray(coords, dtype=float)
    if a.ndim == 5:
        return [tuple(a[:, :, :, k, d].ravel(order="F") for k in range(3))
                for d in range(a.shape[4])]
    if a.ndim == 4:
        return [tuple(a[:, :, :, k].ravel(order="F") for k in range(3))]
    if a.ndim == 3 and a.shape[2] == 3:
        return [tuple(a[:, :, k].ravel(order="F") for k in range(3))]
    raise ValueError(f"(convertROICorticalDepth) unexpected coordMap coords of shape {a.shape}")


def _linear(dims, xyz):
    """``mrSub2ind(baseDims, round(x), round(y), round(z))``: NaN outside the volume (and for
    NaN coordinates)."""
    x, y, z = xyz
    return mr_sub2ind(dims, mround(x), mround(y), mround(z))


def _ind2sub3(dims, lin) -> np.ndarray:
    """``[x y z] = ind2sub(dims, lin); coords(4,:) = 1`` -> 4 x N."""
    i = np.asarray(lin, dtype=np.int64).ravel() - 1
    d0, d1 = int(dims[0]), int(dims[1])
    x = i % d0 + 1
    i = i // d0
    y = i % d1 + 1
    z = i // d1 + 1
    return np.vstack([x, y, z, np.ones(x.size)]).astype(float)


def _homogeneous(coords) -> np.ndarray:
    """3 x N -> 4 x N (``coords(4,:) = 1``)."""
    c = np.asarray(coords, dtype=float)
    return np.vstack([c[:3], np.ones((1, c.shape[1]))])


def _hdr_dims(hdr):
    """``hdr.dim(2:4)``, the dimensions of a NIfTI header's volume, or None when the header has
    none."""
    if not isinstance(hdr, MatStruct) or is_empty(hdr.get("dim")):
        return None
    d = np.ravel(np.asarray(hdr.dim, dtype=float))
    if d.size < 4 or not np.all(d[1:4] >= 1):
        return None
    return d[1:4].copy()


def _base_dims(v, base_num, coord_map, matlab):
    """The dimensions of the volume the coordMap's coordinates index (mrSub2ind's baseDims).
    convertROICorticalDepth.m:113 takes ``coordMap.dims`` as it is (``matlab``). That is right
    for a flat (importFlatOFF.m:271: ``hdr.dim([2 3 4])``) and for a plane base -- type 2, like
    a surface, but its ``coordMap.dims`` is the canonical volume's size, unswapped
    (mlrAnatomyPlugin.m:557), which its coordinates index (calcPlaneCoords) -- but a surface's is
    ``hdr.dim([3 2 4])`` (importSurfaceOFF.m:174), the first two swapped: with an anatomy whose
    first two dimensions differ, the voxels beyond the smaller one (the example subject's,
    176 x 256 x 256: y > 176) fall outside and are never found. A surface (type 2 with an empty
    ``plane``: every base of a saved view has the field) takes the dimensions of its anatomy,
    ``hdr.dim(2:4)`` -- the volume whose array coordinates xformSurfaceWorld2Array maps its
    vertices into (importSurfaceOFF.m:150-152) --, or without them its ``coordMap.dims`` swapped
    back (viewGet 'baseSurfaceDims')."""
    dims = np.ravel(np.asarray(coord_map.dims, dtype=float))
    if matlab or _num(view_get(v, "baseType", base_num), 0) != 2:
        return dims
    base = view_get(v, "baseVolume", base_num)
    if isinstance(base, MatStruct) and not is_empty(base.get("plane")):
        return dims                              # a plane base: the canonical's size
    anatomy = _hdr_dims(view_get(v, "baseHdr", base_num))
    return anatomy if anatomy is not None else np.array([dims[1], dims[0], dims[2]])


def _params_struct(params, info) -> MatStruct:
    """A params struct from a dict or MatStruct, the fields it lacks filled with the dialog's
    defaults (mrParamsDefault)."""
    out = mr_params_default(info)
    items = params.items() if isinstance(params, (dict, MatStruct)) else []
    for k, val in items:
        out[k] = val
    return out


def _roi_checkboxes(names, help_text):
    """One checkbox per ROI, named as MATLAB's dialog shows it (fixBadChars of the name)."""
    return [[fix_bad_chars(n), 0, "type=checkbox", help_text % (i, n)]
            for i, n in enumerate(names, start=1)]


# ==============================================================================================
# convertROICorticalDepth
# ==============================================================================================
def cortical_depth_enabled(v) -> bool:
    """ROI > Convert > Convert cortical depth is enabled for a flat or surface current base
    (mlrGuiSet 'baseType': off for a volume)."""
    if v is None:
        return False
    return _num(view_get(v, "baseType"), 0) >= 1


def cortical_depth_params_info(v) -> list:
    """convertROICorticalDepth.m:34-52: the dialog's rows, its defaults taken from the current
    base's cortical depth (the reference depth their mean; minDepth / maxDepth the two depths
    when they differ, 0 and 1 otherwise) and the corticalDepthBins preference (the step)."""
    depth = view_get(v, "corticalDepth")
    depth = np.ravel(np.asarray(depth, dtype=float)) if not is_empty(depth) else np.zeros(0)
    reference = float(np.mean(depth)) if depth.size else float("nan")       # mean([]) is NaN
    if depth.size == 2 and depth[0] != depth[1]:
        min_depth, max_depth = float(depth[0]), float(depth[1])
    else:
        min_depth, max_depth = 0.0, 1.0
    bins = _num(get_pref("corticalDepthBins"), 11.0)
    step = 1.0 / (bins - 1) if bins != 1 else float("inf")
    incdec = "incdec=[-%f %f]" % (step, step)
    return [
        ["conversionType", list(CONVERSION_TYPES), "type=popupmenu",
         "If you set project through depth, then this will add all the voxels from each cortical "
         "depth that are in the same position as the ones at the reference depth. If you set to "
         "restrict to reference depth, this will remove any voxels that are not on the reference "
         "depth (note that you will still see some voxels on other depths, but those are voxels "
         "that exist at the reference depth--also, voxels that do not exist on this flat map "
         "will not be affected)"],
        ["referenceDepth", reference, "min=0", "max=1", incdec,
         "The cortical depth to start from"],
        ["minDepth", min_depth, "min=0", "max=1", incdec, "The start depth"],
        ["depthStep", step, "min=0", "max=1", incdec,
         "The depth step (i.e. we will go from minDepth:depthStep:maxDepth (skipping the "
         "reference depth), including or excluding voxels"],
        ["maxDepth", max_depth, "min=0", "max=1", incdec, "The end depth"],
        ["excludeOtherVoxels", 1, "type=checkbox",
         "If ROI voxels exist oustide the projected surface, they will be remove. Uncheck to keep "
         "them. this option is ignored if restriction is selected"],
    ]


def _choose_rois(v, names, title, help_text, with_all=True):
    """The ROI checkbox dialog (convertROICorticalDepth.m:61-68): the numbers ticked ('all'
    ticks every one), or None when cancelled."""
    info = _roi_checkboxes(names, help_text)
    if with_all:
        info.append(["all", 0, "type=checkbox", "Select all ROIs"])
    values = mlr.ui.params_dialog(title, info)
    if values is None:
        return None
    every = with_all and _truthy(values.get("all"))
    return [i for i, n in enumerate(names, start=1)
            if every or _truthy(values.get(fix_bad_chars(n)))]


#: the most voxel-boundary crossings (segments x crossings) :func:`_shown_linear` holds at once
_CROSSINGS_PER_BATCH = 1 << 18


def _crossed_voxels(inner, delta, dims):
    """The voxels (linear indices; NaN outside the volume) that the segments ``inner`` ->
    ``inner + delta`` (rows of array coordinates) pass through: the voxels of their two ends --
    viewGet baseCoordMap's ``inner + depth*(outer-inner)`` at depths 0 and 1 -- and of each
    stretch between two consecutive voxel boundaries a segment crosses (the coordinates k + 0.5,
    where MATLAB's round changes), taken at the stretch's middle. A voxel a segment only touches
    at an edge or a corner is not counted."""
    m = inner.shape[0]
    cuts = [np.zeros((m, 1)), np.ones((m, 1))]
    for a in range(3):
        x0, dx = inner[:, a], delta[:, a]
        # the boundaries strictly between the ends, of the volume's voxels only (0 <= k <=
        # dims: farther out a boundary parts two voxels outside, NaN alike)
        first = np.maximum(np.floor(np.minimum(x0, x0 + dx) + 0.5), 0.0)
        last = np.minimum(np.ceil(np.maximum(x0, x0 + dx) - 0.5) - 1, float(dims[a]))
        count = last - first + 1
        k = int(np.max(count, initial=0))
        if k > 0:
            j = np.arange(k, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (first[:, None] + j + 0.5 - x0[:, None]) / dx[:, None]
            t[j >= count[:, None]] = np.nan
            cuts.append(t)
    t = np.sort(np.concatenate(cuts, axis=1), axis=1)    # (the unused ones, NaN, last)
    lo, hi = t[:, :-1], t[:, 1:]
    rows, cols = np.nonzero(hi > lo)                     # (NaN: never; two at once: no stretch)
    seg = np.concatenate([np.arange(m), np.arange(m), rows])
    at = np.concatenate([np.zeros(m), np.ones(m), 0.5 * (lo[rows, cols] + hi[rows, cols])])
    p = inner[seg] + at[:, None] * delta[seg]
    return _linear(dims, (p[:, 0], p[:, 1], p[:, 2]))


def _shown_linear(v, base_num, dims, reference_linear):
    """The voxels (linear indices) the base shows at some cortical depth, by its geometry: those
    that the segment of one of its pixels (a surface's vertices) from the inner to the outer
    surface passes through (:func:`_crossed_voxels`: found exactly, at every voxel boundary the
    segment crosses, without dilation), and the reference depth's. The set does not depend on
    the corticalDepthBins preference -- the depths the display draws, 0:1/(corticalDepthBins-1):1
    (refreshMLRDisplay.m:301-305), and viewGet baseCoordMap's default: with 3 bins (0, 0.5, 1)
    the voxels between them would count as off the base."""
    cm = view_get(v, "baseCoordMap", base_num, np.array([0.0, 1.0]))
    slices = _depth_slices(cm.coords)
    inner = np.column_stack(slices[0])
    delta = np.column_stack(slices[-1]) - inner          # (a coordMap without depths: 0)
    usable = np.flatnonzero(np.all(np.isfinite(inner), axis=1)
                            & np.all(np.isfinite(delta), axis=1))   # (NaN at every depth)
    # batches of segments with about as many crossings (at most min(|delta|, dims) + 1 on each
    # axis, and the two ends)
    span = np.minimum(np.abs(delta[usable]), np.asarray(dims, dtype=float)[None, :3])
    level = np.ceil(np.log2(5 + np.sum(span, axis=1))).astype(np.int64)
    parts = [reference_linear[~np.isnan(reference_linear)]]
    for g in np.unique(level):
        idx = usable[level == g]
        batch = max(1, _CROSSINGS_PER_BATCH >> int(g))
        for start in range(0, idx.size, batch):
            sel = idx[start:start + batch]
            lin = _crossed_voxels(inner[sel], delta[sel], dims)
            parts.append(np.unique(lin[~np.isnan(lin)]))
    return np.unique(np.concatenate(parts))


def convert_roi_cortical_depth(v, params=None, *, just_get_params=False, default_params=False,
                               roi_list=None, matlab=False):
    """``[v params] = convertROICorticalDepth(v,<params>,<justGetParams>,<defaultParams>)``.

    Without ``params``: the dialog 'ROI cortical depth conversion' (conversionType 'Project
    through depth' / 'Restrict to reference depth', referenceDepth, minDepth, depthStep,
    maxDepth, excludeOtherVoxels; ``default_params``: its defaults, mrParamsDefault) and then the
    ROI list 'Select ROIs to convert cortical depth' (a checkbox per ROI and 'all'; ``roi_list``
    -- ROI numbers -- answers it). With ``params`` (a dict or params struct; missing fields take
    the dialog's defaults) no dialog: MATLAB converts every ROI ("coverting all ROIs in the
    view"), ``roi_list`` some. ``just_get_params``: the params, nothing converted. Returns the
    params (MATLAB's second output), or None when cancelled or there is no ROI.

    Each ROI converted is the current ROI while it is (modifyROI); the current ROI is put back
    at the end and the display redrawn. ROI > Undo restores the converted ROI, if it is the
    current one, as it was before the conversion.

    Fixed (``matlab=True`` reproduces MATLAB; docs/differences.md):

    * 'Restrict to reference depth' removes only the ROI's voxels the base shows, as the
      dialog's help says ("voxels that do not exist on this flat map will not be affected"):
      those that a segment of the base from the inner to the outer surface passes through
      (:func:`_shown_linear`: every pixel's or vertex's segment, followed exactly; not the
      corticalDepthBins depths the display draws); MATLAB removes every voxel of the ROI that is
      not at the reference depth, also those of another hemisphere or outside the patch;
    * Restrict passes the ROI's base coordinates to modifyROI with their row of ones: MATLAB
      passes 3 rows (convertROICorticalDepth.m:163), and xformROIcoords' ``xform*coords`` fails
      unless the ROI is in the base's own frame and voxel size (an ROI drawn on the EPI volume);
    * a surface's ``coordMap.dims`` has its first two dimensions swapped (importSurfaceOFF.m:174):
      the dimensions of its anatomy are used (``hdr.dim(2:4)``; MATLAB: voxels with y beyond the
      anatomy's first dimension are never found, so a projection drops them and a restriction
      removes them) -- a plane base (mlrAnatomy's Make plane), also type 2, stores its
      dimensions unswapped and keeps them;
    * an ROI created on a volume base that is loaded is converted on the current base (MATLAB:
      the volume's coordMap is [], and ``.dims`` fails); an ROI with no flat or surface to
      convert on is skipped with a warning;
    * 'Project through depth' with excludeOtherVoxels: Undo goes back to the ROI before the
      conversion (MATLAB's two modifyROI calls leave the emptied ROI as the undo state: an Undo
      shows an empty ROI and the ROI before the conversion is lost); an empty depth list
      (minDepth > maxDepth, or a step of 0) is refused before anything changes (MATLAB empties
      the ROI with excludeOtherVoxels, then fails at ind2sub, convertROICorticalDepth.m:155),
      and a projection with no voxel in the volume changes nothing (MATLAB, without an error,
      empties the ROI with excludeOtherVoxels);
    * the ROI's creation base is read by its number (MATLAB reads it by name, and viewGet
      roiNum takes a one-character name for a character code: 'no roi a found');
    * an unknown conversionType raises (MATLAB restricts for anything but 'Project through
      depth').

    Kept: the 10% rule and its warning's wording; the ROI dialog's names (fixBadChars); a
    projection that excludes other voxels removes every ROI voxel first, also those off the
    base ("If ROI voxels exist oustide the projected surface, they will be remove"); the
    reference depth is projected only if minDepth:depthStep:maxDepth contains it (the help's
    "skipping the reference depth" is not what the code does); with excludeOtherVoxels and an
    ROI in another frame than the base, the removal is a resampling (xformROIcoords keeps the
    ROI's volume), so it may leave or take voxels at the edges.
    Deviations: Cancel in the parameter dialog ends the command, and ``just_get_params`` does
    not ask for the ROIs (MATLAB shows the ROI list in both cases and ignores the answer).
    """
    numrois = int(view_get(v, "numberofrois") or 0)
    if numrois == 0:
        mlr.warn("(convertROICorticalDepth) No currently loaded ROIs")
        return None
    roinames = list(view_get(v, "roiNames") or [])
    info = cortical_depth_params_info(v)
    if params is None:
        # convertROICorticalDepth.m:33-68
        if default_params:
            params = mr_params_default(info)
        else:
            values = mlr.ui.params_dialog(DEPTH_TITLE, info)
            params = None if values is None else mr_params_get(info, values)
        if (params is None or just_get_params) and not matlab:
            return params
        if roi_list is None:
            which = _choose_rois(v, roinames, DEPTH_ROIS_TITLE,
                                 "Convert cortical depth of ROI %i: %s")
        else:
            which = [int(r) for r in np.ravel(roi_list)]
    else:
        params = _params_struct(params, info)
        if roi_list is None:
            mlr.disp("(convertROICorticalDepth) coverting all ROIs in the view")
            which = list(range(1, numrois + 1))
        else:
            which = [int(r) for r in np.ravel(roi_list)]
    if params is None:
        return None
    if just_get_params:
        return params

    conversion = str(params.conversionType)
    if conversion not in CONVERSION_TYPES and not matlab:
        raise ValueError(f"(convertROICorticalDepth) unknown conversionType {conversion!r}: "
                         f"{CONVERSION_TYPES[0]!r} or {CONVERSION_TYPES[1]!r}")
    project = conversion == CONVERSION_TYPES[0]
    reference_depth = _num(params.referenceDepth)
    exclude = _truthy(params.excludeOtherVoxels)
    depths = mcolon(_num(params.minDepth), _num(params.depthStep), _num(params.maxDepth))
    if not which:                                # the ROI list cancelled, or no ROI ticked
        return params
    if project and depths.size == 0 and not matlab:
        mlr.warn("(convertROICorticalDepth) No cortical depth to project through: "
                 f"minDepth:depthStep:maxDepth ({_num(params.minDepth):g}:"
                 f"{_num(params.depthStep):g}:{_num(params.maxDepth):g}) is empty")
        return params

    current_roi = view_get(v, "currentROI")
    need_refresh = False
    chosen = set(which)
    for roinum in range(1, len(roinames) + 1):
        if roinum not in chosen:
            continue
        need_refresh = True
        name = roinames[roinum - 1]
        mlr.disp(f"(convertROICorticalDepth) Processing ROI {roinum}:{name}")
        view_set(v, "curROI", roinum)
        # convertROICorticalDepth.m:88-100: the base the ROI was created on
        created = view_get(v, "roiCreatedOnBase", name if matlab else roinum)
        if is_empty(created):
            mlr.disp(f"(convertROICorticalDepth) Converting {name} based on base:"
                     f"{view_get(v, 'baseName')} because roiCreatedOnBase has not been set.")
            base_num = _first(view_get(v, "curBase"))
        else:
            base_num = _first(view_get(v, "baseNum", created))
            if base_num is None:
                mlr.disp(f"(convertROICorticalDepth) Converting {name} based on base:"
                         f"{view_get(v, 'baseName')} because base:{created} which this roi was "
                         "created on is not loaded")
                base_num = _first(view_get(v, "curBase"))
            elif not matlab and not _has_depths(v, base_num):
                mlr.disp(f"(convertROICorticalDepth) Converting {name} based on base:"
                         f"{view_get(v, 'baseName')} because base:{created} which this roi was "
                         "created on has no cortical depths (it is not a flat or a surface)")
                base_num = _first(view_get(v, "curBase"))
        if not matlab and not _has_depths(v, base_num):
            mlr.warn(f"(convertROICorticalDepth) Cannot convert {name}: base "
                     f"{view_get(v, 'baseName', base_num) if base_num else '(none)'} has no "
                     "cortical depths (load a flat or a surface)")
            continue
        base2roi = view_get(v, "base2roi", roinum, base_num)
        roi_base_coords, _ = get_roi_coordinates(v, roinum, None, None, base_num=base_num)
        if roi_base_coords is None or roi_base_coords.size == 0:
            mlr.warn(f"(convertROICorticalDepth) {name} has no coordinates on this flat")
            continue
        base_voxel_size = view_get(v, "baseVoxelSize", base_num)
        coord_map = view_get(v, "baseCoordMap", base_num, reference_depth)
        if is_empty(coord_map):                  # (matlab: a volume base)
            raise AttributeError("Dot indexing is not supported for variables of this type. "
                                 "(convertROICorticalDepth.m:113: baseCoordMap.dims of base "
                                 f"{view_get(v, 'baseName', base_num)}, which has no coordMap)")
        dims = _base_dims(v, base_num, coord_map, matlab)
        reference_linear = _linear(dims, _depth_slices(coord_map.coords)[0])
        roi_linear = mr_sub2ind(dims, roi_base_coords[0], roi_base_coords[1], roi_base_coords[2])
        # convertROICorticalDepth.m:120-129: the pixels whose reference voxel is in the ROI, and
        # the share of the ROI's voxels found there
        is_in_roi, roi_in_base = _ismember_loc(reference_linear, roi_linear)
        found = np.unique(roi_in_base[roi_in_base != 0]).size
        fraction = found / roi_linear.size
        if fraction < 0.1:
            mlr.warn("(convertROICorticalDepth) !!! %s has less than %0.0f%% coordinates on "
                     "surface %s. Perhaps you need to load the base that it was orignally "
                     "created on. !!!" % (name, math.ceil(100 * fraction),
                                          view_get(v, "baseName", base_num)))
            continue
        at_reference = _ismember_loc(roi_linear, reference_linear)[0]
        reference_voxels = roi_linear[at_reference]
        if project:
            _project(v, roinum, roi_base_coords, base2roi, base_voxel_size, base_num, dims,
                     depths, is_in_roi, exclude, matlab, name)
        else:
            cur = view_get(v, "roiCoords", roinum)
            if matlab:
                remove = roi_base_coords                         # (3 rows)
            else:
                shown = _ismember_loc(roi_linear,
                                      _shown_linear(v, base_num, dims, reference_linear))[0]
                remove = _homogeneous(roi_base_coords[:, shown])
            ops.modify_roi(v, remove, base2roi, base_voxel_size, 0)
            ops.modify_roi(v, _ind2sub3(dims, reference_voxels), base2roi, base_voxel_size, 1)
            # (and save for undo: modifyROI was called twice)
            view_set(v, "prevROIcoords", cur)
    view_set(v, "currentROI", current_roi)
    if need_refresh:
        mlr.refresh_display(view_get(v, "viewNum"))
    return params


def _project(v, roinum, roi_base_coords, base2roi, base_voxel_size, base_num, dims, depths,
             is_in_roi, exclude, matlab, name):
    """convertROICorticalDepth.m:133-158: the voxels at each depth of the pixels whose reference
    voxel is in the ROI, added to the ROI (emptied first with excludeOtherVoxels)."""
    cur = view_get(v, "roiCoords", roinum)

    def projection():
        cm = view_get(v, "baseCoordMap", base_num, depths)
        parts = [_linear(dims, xyz)[is_in_roi] for xyz in
                 (_depth_slices(cm.coords) if depths.size else [])]
        lin = np.concatenate(parts) if parts else np.zeros(0)
        return np.unique(lin[~np.isnan(lin)])                     # union; NaN dropped

    if matlab:
        if exclude:
            ops.modify_roi(v, _homogeneous(roi_base_coords), base2roi, base_voxel_size, 0)
        if depths.size == 0:
            # no depth: the loop leaves roiBaseCoordsLinear = [] (0x0), and assigning ind2sub's
            # 0x0 outputs to the rows of roiBaseCoords = [] deletes rows it does not have
            raise IndexError("Matrix index is out of range for deletion. "
                             "(convertROICorticalDepth.m:155: no cortical depth to project "
                             "through)")
        # a projection with no voxel inside the volume (every depth off it) is 0x1 after the
        # NaNs are dropped: assigned, not deleted -- modifyROI adds nothing, and the ROI stays
        # emptied (excludeOtherVoxels) or unchanged
        lin = projection()
    else:
        lin = projection()                       # (it does not depend on the ROI: first)
        if lin.size == 0:
            mlr.warn(f"(convertROICorticalDepth) {name}: no voxel at the depths "
                     "minDepth:depthStep:maxDepth: nothing changed")
            return
        if exclude:
            ops.modify_roi(v, _homogeneous(roi_base_coords), base2roi, base_voxel_size, 0)
    ops.modify_roi(v, _ind2sub3(dims, lin), base2roi, base_voxel_size, 1)
    if exclude and not matlab:
        view_set(v, "prevROIcoords", cur)        # Undo: the ROI before the conversion


def convert_roi_cortical_depth_command(v):
    """ROI > Convert > Convert cortical depth (convertCorticalDepthRoiMenuItem_Callback):
    :func:`convert_roi_cortical_depth` with its dialogs."""
    return convert_roi_cortical_depth(v)


# ==============================================================================================
# convertROI
# ==============================================================================================
def _spaces(v):
    """The bases' names and xforms, the current base's number and the current scan's xform
    (convertROI.m:18-27)."""
    n = int(view_get(v, "numberofBaseVolumes") or 0)
    names = [view_get(v, "baseName", b) for b in range(1, n + 1)]
    xforms = [view_get(v, "baseXform", b) for b in range(1, n + 1)]
    return names, xforms, _first(view_get(v, "currentBase")), view_get(v, "scanxform")


def _same(a, b) -> bool:
    """MATLAB isequal of two transforms ([] equals only [])."""
    if a is None or b is None or is_empty(a) or is_empty(b):
        return (a is None or is_empty(a)) and (b is None or is_empty(b))
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def convert_roi_params_info(v) -> list:
    """convertROI.m:29-65: the dialog's rows -- conversionType, destinationSpace (the bases'
    names and 'current scan'), and per ROI a checkbox, its space (the current scan's, the current
    base's, the first base with its xform, or 'Unknown/Not loaded') and, unless it is the scan's
    or the current base's, its voxel size. Names as MATLAB's dialog shows them (fixBadChars:
    'lV1 space' is 'lV1_space')."""
    base_names, base_xforms, cur_base, scan_xform = _spaces(v)
    roi_names = list(view_get(v, "roiNames") or [])
    info = [
        ["conversionType", list(COORDINATE_CONVERSIONS), "type=popupmenu",
         "Convert will convert the ROI coordinates to the destination space. This is not "
         "normally necessary (as ROIs are always converted on the fly to the base anatomy), but "
         "you may want to do this if you originally defined the ROI on a low resolution scan "
         "and want to have the ROI represented in a higher resolution or vice-vers. 'Adopt "
         "xform' is only necessary in even more rare cases. This does not convert the roi "
         "voxels, but simply adopts the xform and voxel size of the base anatomy/scan. If for "
         "example you changed the qform/sform of your base anatomy/scan you might need to use "
         "this."],
        ["destinationSpace", list(base_names) + ["current scan"], "type=popupmenu",
         "which coordinate space you want to convert the ROI to/adopt the xform from"],
    ]
    for roinum, name in enumerate(roi_names, start=1):
        key = fix_bad_chars(name)
        info.append([key, 0, "type=checkbox", f"Convert ROI {roinum}: {name}"])
        roi_xform = view_get(v, "roiXform", roinum)
        space = "Unknown/Not loaded"
        if _same(roi_xform, scan_xform):
            space = "Current Scan"
        elif cur_base is not None and _same(roi_xform, base_xforms[cur_base - 1]):
            space = f"Current Base ({base_names[cur_base - 1]})"
        else:
            # (the first base with the same xform; MATLAB adds the voxel size row whether one
            # is found or not -- its 'break' leaves only the loop)
            for b, x in enumerate(base_xforms):
                if _same(x, roi_xform):
                    space = base_names[b]
                    break
            info.append([fix_bad_chars(f"{key}_voxelSize"),
                         view_get(v, "roiVoxelSize", roinum), "editable=0",
                         f"Current voxel size for roi {name}"])
        info.append([fix_bad_chars(f"{key} space"), space, "editable=0",
                     f"Current coordinate space for roi {name}"])
    return info


def convert_roi(v, params=None, *, roi_list=None, matlab=False):
    """``thisView = convertROI(thisView)``: the dialog 'Select ROIs to convert' -- conversionType
    ('Convert coordinates' / 'Only adopt xform'), destinationSpace (a loaded base, by name, or
    'current scan') and a checkbox per ROI -- then, for each ROI ticked, a copy installed with
    viewSet 'newROI' (its name dialog asks for another name or to replace the ROI): converted
    into the destination's voxels (getROICoordinates; for the scan only the voxels inside it) or,
    'Only adopt xform', with its coordinates as they are; its xform, sformCode, vol2mag, vol2tal
    and voxelSize those of the destination. The current ROI is the one it was (by name), and the
    display is redrawn. A script passes ``params`` (conversionType, destinationSpace, and the
    ROIs' checkboxes by MATLAB's names -- or ``roi_list``, ROI numbers); MATLAB's convertROI
    always shows the dialog. Returns the params, or None when cancelled.

    Fixed (``matlab=True`` reproduces MATLAB): with no base loaded the dialog opens with 'current
    scan' only (MATLAB: 'baseName' is undefined, convertROI.m:38); each ROI is taken by its
    number (MATLAB looks it up by name, and viewGet roiNum takes a one-character name for a
    character code: the current ROI is converted instead); converting into the current scan when
    the group has no scan warns and does nothing (MATLAB installs an ROI without an xform); a
    destination that is neither a loaded base nor 'current scan' raises. Kept: the voxel size
    row also when a base with the ROI's xform is found (its comment says otherwise); the ROI
    keeps its name, so newROI's dialog asks for another; an ROI without coordinates gets the
    destination's xform all the same, after the warning."""
    base_names, base_xforms, cur_base, scan_xform = _spaces(v)
    if matlab and not base_names:
        raise NameError("Unrecognized function or variable 'baseName'. (convertROI.m:38: no "
                        "base anatomy is loaded)")
    roi_names = list(view_get(v, "roiNames") or [])
    info = convert_roi_params_info(v)
    if params is None:
        values = mlr.ui.params_dialog(COORDINATES_TITLE, info)
        if values is None:                       # (user pressed cancel)
            return None
        params = mr_params_get(info, values)
    else:
        params = _params_struct(params, info)
    if roi_list is None:
        selected = {r for r, n in enumerate(roi_names, start=1)
                    if fix_bad_chars(n) in params and _truthy(params[fix_bad_chars(n)])}
    else:
        selected = {int(r) for r in np.ravel(roi_list)}
    destination = str(params.destinationSpace)
    conversion = str(params.conversionType)
    # convertROI.m:77-95: the destination's transforms
    if destination == "current scan":
        if not matlab and is_empty(scan_xform):
            mlr.warn("(convertROI) There is no current scan to convert the ROIs to")
            return params
        new = {"sformCode": view_get(v, "scanSformCode"), "xform": scan_xform,
               "vol2mag": view_get(v, "scanVol2mag"), "vol2tal": view_get(v, "scanVol2tal"),
               "voxelSize": view_get(v, "scanVoxelSize")}
        which_volume, base_num = None, None
    else:
        hits = [b for b, n in enumerate(base_names, start=1) if n == destination]
        if not hits:
            raise ValueError(f"(convertROI) {destination!r} is neither a loaded base nor "
                             "'current scan'")
        base_num = hits[0]
        new = {"sformCode": view_get(v, "baseSformCode", base_num),
               "xform": base_xforms[base_num - 1],
               "vol2mag": view_get(v, "baseVol2mag", base_num),
               "vol2tal": view_get(v, "baseVol2tal", base_num),
               "voxelSize": view_get(v, "baseVoxelSize", base_num)}
        which_volume = 0
    current_name = view_get(v, "roiName")
    current_roi = view_get(v, "currentROI")
    need_refresh = False
    for roinum, name in enumerate(roi_names, start=1):
        if roinum not in selected:
            continue
        this = view_get(v, "roinum", name) if matlab else roinum
        roi = view_get(v, "ROI", this).copy(deep=True)
        if conversion == COORDINATE_CONVERSIONS[0]:
            mlr.disp(f"(convertROI) Converting ROI {roinum}:{name} to {destination} coordinate "
                     "space")
            if not is_empty(roi.get("coords")):
                coords, _ = get_roi_coordinates(v, this, which_volume, None, base_num=base_num)
                roi.coords = None if coords is None else np.array(coords, dtype=float)
            else:
                mlr.warn(f"(convertROI) ROI {roinum}:{name} has empty coordinates in "
                         "transformation, skipping conversion...")
        else:
            mlr.disp(f"(convertROI) Adopting {destination} xform for ROI {roinum}:{name}")
        # set roi xform and voxel size, vol2mag and vol2tal
        for field in ("sformCode", "xform", "vol2mag", "vol2tal", "voxelSize"):
            roi[field] = copy.deepcopy(new[field])
        view_set(v, "newROI", roi)
        need_refresh = True
    if need_refresh:
        # select the same current roi: MATLAB looks it up by its name; newROI keeps every ROI's
        # place (a copy is added at the end, a replaced ROI keeps its number), so its number is
        # the same ROI (and a one-character name is no character code)
        if matlab:
            if isinstance(current_name, list):
                current_name = current_name[0] if current_name else None
            num = view_get(v, "roinum", current_name) if current_name else None
        else:
            num = current_roi
        view_set(v, "curROI", num)
        mlr.refresh_display(view_get(v, "viewNum"))
    return params


def convert_roi_command(v):
    """ROI > Convert > Convert coordinates (convertRoiCoordsMenuItem_Callback): :func:`convert_roi`
    with its dialog."""
    return convert_roi(v)
