"""makeFlat.m: the makeFlat interrogator -- cut a patch of cortex around the clicked point, flatten
it with mrFlatMesh, write it next to the surfaces and install it as a flat base anatomy.

MATLAB's makeFlat runs when the user clicks a point with makeFlat as the interrogator (it is in
mrLoadRet's default interrogator list): mrFlatViewer asks for the patch (start point, radius, the
surfaces), a second dialog for the resolution and thresholding of the flat base and the
flattening method; then runMrFlatMesh flattens the patch of the mid-depth surface, checks which
way up it came out, writes the patch with writePatchOFF and loads it back with importFlatOFF,
and viewSet 'newBase' installs it. Here that is split into the three stages of an analysis
(core/jobs.py):

* :func:`prepare_make_flat` (GUI thread): the dialogs -- through ``mlr.ui`` -- and everything
  read from the view and the files that the dialogs need: the start point, the surfaces
  (loadSurfHandler);
* :func:`compute_make_flat` (a worker thread in the GUI): the cut and flattenSurfaceMFM, the
  winding check, the flattening method chosen, the distortion readout if asked for,
  writePatchOFF and importFlatOFF (io/flat.py, imported when needed);
* :func:`install_make_flat` (GUI thread): viewSet 'newBase', refreshMLRDisplay.

:func:`make_flat` is the interrogator: with the GUI's job runner (``runner=``, passed because
``make_flat.background`` is true) it returns the started job at once, otherwise it runs the
three stages in a row and returns the installed base. It never returns a figure.

Flattening methods (beyond MATLAB; flatmesh/methods.py): the flattenMethod popup offers
mrFlatMesh (the default, MATLAB's), conformal and distance-preserving. All flatten the same cut
patch; the other two are written as ``<name>_conformal.off`` / ``<name>_distance.off`` beside
MATLAB's, in writePatchOFF's format (MATLAB's importFlatOFF loads them), with mrFlatMesh's
handedness and rotated to best match mrFlatMesh's flat of the same patch. The base records the
method as ``coordMap.flattenMethod``. The distortion readout -- the flat's areal, angular and
metric distortion (flatmesh/distortion.py), said in one line (the log and the status bar) and
stored as ``coordMap.distortion`` -- is the dialog's measureDistortion checkbox, off by default
(the owner's choice, 2026-11-25): its geodesic neighbour pairs add 1-11 s to a plain mrFlatMesh
flat. Off, none of that work is done -- the distance-preserving method computes the pairs for its
own objective all the same -- except when baseValues is a distortion map: the dialog's
baseValues can make the areal or angular distortion the flat's background image (io/flat.py),
and then the readout is measured too.

Deviations (docs/differences.md, "makeFlat and mrFlatMesh"): the 'surfRelax' method (SurfRelax's
surfcut and FlattenSurface.tcl) is not ported; mrFlatViewer's 3-D preview of
the patch and its display-only fields (whichSurface, patchColoring, displayROIs) are not shown --
its other fields are a parameter dialog, and editing the start point or the radius has the effect
its callbacks have (the start point snaps to the nearest surface vertex, an automatic file name
follows); and, by default, the clicked point is converted to the surfaces' coordinates correctly
(``fix_start_point``), where MATLAB centres the patch a voxel off for anatomies whose header has
pixdim(6:8) = 0, and MATLAB's FreeSurfer offset off for offset-corrected bases.
"""

from __future__ import annotations

import dataclasses
import glob
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.jobs import Job, Task, check_cancelled, run_task
from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars, get_last_dir, setext, stripext
from ..core.prefs import get_pref
from ..core.view import view_get, view_set_tf
from ..flatmesh import FlatMeshSummary, cut_patch_mfm, solve_patch_mfm
from ..flatmesh.flatten import RTOL
from ..flatmesh.mesh import assign_to_nearest
from ..flatmesh.methods import FLATTEN_METHODS, patch_from_cut
from ..io import nifti
from ..io.flat import BASE_VALUES, DISTORTION_CLIP
from ..io.matfile import MatStruct, is_empty
from ..mlab import mround

__all__ = ["make_flat", "prepare_make_flat", "compute_make_flat", "install_make_flat",
           "MakeFlatJob", "MakeFlatResult", "flat_viewer_radius_params", "make_flat_params_info",
           "load_surf_handler", "run_mr_flat_mesh", "run_flatten", "winding_mismatch",
           "write_patch_off", "flat_name", "method_file_name", "distortion_struct",
           "measures_distortion", "extra_params_info", "DEFAULT_RADIUS", "FLATTEN_METHODS",
           "BASE_VALUES"]

DEFAULT_RADIUS = 75
FIND = "Find file"
_OFF_SPEC = "*.off"


def _on(x) -> bool:
    """A checkbox's value (0/1, True/False, '0'/'1') as a bool."""
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return False
    if isinstance(x, str):
        return x.strip() not in ("", "0")
    return bool(np.ravel(np.asarray(x, dtype=float))[0])


def _fmt_i(x) -> str:
    """MATLAB's %i: an integer value as an integer, anything else in %e notation."""
    x = float(x)
    return "%d" % x if np.isfinite(x) and x == int(x) else "%e" % x


def _stripext_delim(name, delimiter):
    """stripext(name, delimiter): everything before the last ``delimiter`` (if after the last
    file separator)."""
    k = name.rfind(delimiter)
    if k >= 0 and k > name.rfind(os.sep):
        return name[:k]
    return name


def _fullfile(path, name):
    return os.path.join(str(path), str(name))


def _on_top(first, items):
    """putOnTopOfList: ``first`` followed by the other ``items`` (copies of ``first`` dropped)."""
    return [first] + [x for x in items if x != first]


def _num(x) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def flat_name(parent_surface_name, x, y, z, radius) -> str:
    """mrFlatViewer's patch name ``<parent>_Flat_<x>_<y>_<z>_Rad<radius>.off`` (``%i``)."""
    return "%s_Flat_%s_%s_%s_Rad%s.off" % (stripext(parent_surface_name), _fmt_i(x), _fmt_i(y),
                                           _fmt_i(z), _fmt_i(radius))


def method_file_name(flat_file_name, method) -> str:
    """The patch's file name for a flattening method: the method's suffix (``_conformal``,
    ``_distance``; none for mrFlatMesh) before ``.off``, unless the name already ends with it --
    so another method never overwrites a patch MATLAB made, and both can be compared."""
    entry = FLATTEN_METHODS.get(str(method))
    suffix = entry.suffix if entry is not None else ""
    stem = stripext(str(flat_file_name))
    if suffix and not stem.endswith(suffix):
        stem += suffix
    return setext(stem, "off")


# ==============================================================================================
# mrFlatViewer, the branch makeFlat uses (a start point and a radius)
# ==============================================================================================
def _array2world(hdr):
    """mlrXFormFromHeader(hdr,'array2world'): ``diag(pixdim(2:4))`` and ``-pixdim(6:8) - 1``."""
    pixdim = np.ravel(np.asarray(hdr.pixdim, dtype=float))
    xform = np.eye(4)
    xform[:3, :3] = np.diag(pixdim[1:4])
    xform[:3, 3] = -pixdim[5:8] - 1
    return xform


def _clicked_world_point(v, start_point, hdr, path, fix_start_point):
    """The clicked point in the surfaces' world (SurfRelax) coordinates.

    MATLAB (mrFlatViewer): ``array2world * (hdr.sform44 \\ viewGet(v,'basexform') * [p 1]')`` with
    ``hdr`` and array2world from cbiReadNiftiHeader, i.e. the pixdim(6:8) stored in the anatomy's
    header. The surface and flat bases, however, were made with mlrImageReadNiftiHeader's header,
    where pixdim(6:8) is 1 (importSurfaceOFF, importFlatOFF), so for an anatomy whose header holds
    0 there (SurfRelax/old mlrImportFreeSurfer .hdr files, e.g. s0017b) MATLAB's patch is centred
    one voxel (per axis) away from the point clicked; and a base whose FreeSurfer offset was
    corrected (``coordMap.offsetCorrection``), or a click on the volume anatomy of a FreeSurfer
    subject, is a further 1/d - 1 voxels off MATLAB's surface coordinates. With
    ``fix_start_point`` (the default) the point is mapped where the surfaces really are:
    ``array2world_mlr * (c + delta)``, delta the base's offsetCorrection, or for a volume base the
    FreeSurfer offset when the surfaces are a FreeSurfer subject's (io.surface)."""
    p = np.r_[np.ravel(np.asarray(start_point, dtype=float))[:3], 1.0]
    base_xform = np.asarray(view_get(v, "baseXform"), dtype=float)
    base_start_point = np.linalg.solve(np.asarray(hdr.sform44, dtype=float), base_xform) @ p
    if not fix_start_point:
        return (_array2world(hdr) @ base_start_point)[:3], np.zeros(3)
    from ..io.surface import freesurfer_offset, is_freesurfer_surfrelax
    pixdim_mlr = MatStruct(pixdim=np.r_[np.ravel(np.asarray(hdr.pixdim, dtype=float))[:5],
                                        1.0, 1.0, 1.0])
    delta = np.zeros(3)
    base_type = view_get(v, "baseType")
    if base_type is not None and int(_num(base_type)) in (1, 2):
        cm = view_get(v, "baseCoordMap")
        if cm is not None and "offsetCorrection" in cm and not is_empty(cm.offsetCorrection):
            delta = np.ravel(np.asarray(cm.offsetCorrection, dtype=float))[:3]
    elif is_freesurfer_surfrelax(path):
        delta = np.asarray(freesurfer_offset(pixdim_mlr), dtype=float)
    return (_array2world(pixdim_mlr) @ np.r_[base_start_point[:3] + delta, 1.0])[:3], delta


def _nearest_vertex(parent_vtcs, world_point, array2world):
    """makeFlatFromRadius' start vertex: the parent surface vertex nearest the world point
    (assignToNearest), its coordinates rounded, and those in array coordinates, rounded:
    ``(start_vertex, start_point, [x y z])``."""
    start_vertex = int(assign_to_nearest(parent_vtcs, world_point)[0][0])
    start_point = mround(np.asarray(parent_vtcs[start_vertex], dtype=float))
    array_start_point = mround(np.linalg.solve(array2world, np.r_[start_point, 1.0]))
    return start_vertex, start_point, array_start_point[:3]


def _surface_choices(path, given, n_parent, exclude, keep_if):
    """mrFlatViewer's search for more surfaces with the inner surface's stem: ``given`` first,
    then each ``<stem>*.off`` (sorted) not in ``exclude`` for which ``keep_if(name)`` holds and
    whose vertex count is the parent's."""
    out = list(given)
    stem = _stripext_delim(stripext(stripext(out[0])), "WM")
    for full in sorted(glob.glob(_fullfile(path, glob.escape(stem) + "*.off"))):
        name = os.path.basename(full)
        low = name.lower()
        if name in exclude or not keep_if(name):
            continue
        if ("flat" in low and "inflate" not in low) or "patch" in low:
            continue
        if _surface_matches(path, name, n_parent):
            out.append(name)
    return out


def _curv_matches(path, name, n_parent):
    """mrFlatViewer's myLoadCurvature check: the .vff's size(3) is the parent's vertex count."""
    from ..io.surface import load_vff
    _, hdr = load_vff(_fullfile(path, name), load_only_header=True)
    return hdr is not None and int(np.ravel(hdr["size"])[2]) == n_parent


def _surface_matches(path, name, n_parent):
    """mrFlatViewer's myLoadSurface check: the surface reads and has the parent's vertex count."""
    from ..io.surface import load_surf_off
    hdr = load_surf_off(_fullfile(path, name), load_only_header=True)
    return hdr is not None and int(_num(hdr.Nvtcs)) == n_parent


def _valid_anatomy(path, name):
    """mrFlatViewer loads every candidate anatomy (mlrImageReadNifti) and keeps those with data;
    here the header must read and the image file exist (the volumes are not loaded)."""
    full = _fullfile(path, name)
    if not os.path.isfile(full):
        return False
    try:
        hdr = nifti.read_header(full)
    except Exception:  # noqa: BLE001  (not a NIfTI/Analyze file)
        return False
    if hdr is None:
        return False
    if full.lower().endswith(".hdr"):
        return os.path.isfile(setext(full, "img"))
    return True


def flat_viewer_radius_params(v, flat, outer=None, inner=None, curv=None, anat=None, *,
                              overrides=None, fix_start_point=True):
    """``params = mrFlatViewer(flat, outer, inner, curv, anat, viewNum)`` for a ``flat`` struct
    with a ``radius`` (``path``, ``parentSurfaceName``, ``startPoint`` in base coordinates,
    ``radius``): the patch's start vertex and name, the file choices, and the dialog 'Set
    parameters for flat patch' (``mlr.ui.ask_params``; without a GUI its defaults, updated with
    ``overrides`` as if typed into it). Returns the params (``path``, ``flatFileName``, ``radius``,
    ``x``/``y``/``z`` -- the start point in the array coordinates of the anatomy's header --,
    ``outerCoordsFileName``, ``innerCoordsFileName``, ``curvFileName``, ``anatFileName``,
    ``startVertex``) or None if cancelled or a file is missing (after a message)."""
    from ..io.surface import load_surf_off, load_vff
    path = str(flat["path"])
    overrides = dict(overrides or {})
    # -- the anatomy, for the start point
    if not anat:
        found = mlr.ui.get_file("Select 3D Anatomy File", path, "*.hdr;*.nii")
        if not found:
            return None
        anatomy_file, anat = found, os.path.basename(found)
    elif not os.path.dirname(anat):
        anatomy_file = _fullfile(path, anat)
    else:
        anatomy_file, anat = anat, os.path.basename(anat)
    hdr = nifti.read_header(anatomy_file)
    if hdr is None:
        mlr.warn(f"(mrFlatViewer) Could not load anatomy {anatomy_file}")
        return None
    array2world = _array2world(hdr)
    world_point, _ = _clicked_world_point(v, flat["startPoint"], hdr, path, fix_start_point)
    # -- makeFlatFromRadius: the parent (inner) surface and the vertex nearest the point
    surf_file_name = setext(str(flat["parentSurfaceName"]), "off")
    parent = load_surf_off(_fullfile(path, surf_file_name))
    if parent is None:
        mlr.warn(f"(mrFlatViewer) Could not load the surface {surf_file_name}")
        return None
    n_parent = int(_num(parent.Nvtcs))
    radius = float(_num(flat["radius"]))
    start_vertex, _, xyz = _nearest_vertex(parent.vtcs, world_point, array2world)
    name = flat_name(surf_file_name, *xyz, radius)

    # -- the surfaces, curvature and anatomy offered (mrFlatViewer's initHandler); each list
    #    starts with the first one that loads with the parent's vertex count
    inner = _surface_choices(path, [inner] if inner else [surf_file_name], n_parent, (),
                             lambda n: "GM" not in n)
    first = next((n for n in inner if _surface_matches(path, n, n_parent)), None)
    if first is None:
        mlr.warn(f"(mrFlatViewer) Could not load inner surface {inner[0]}")
        return None
    inner = _on_top(first, inner) + [FIND]
    if outer:
        outer = [outer]
    else:
        guess = _stripext_delim(stripext(stripext(inner[0])), "WM") + "GM.off"
        if os.path.isfile(_fullfile(path, guess)):
            outer = [guess]
        else:
            found = mlr.ui.get_file("Find outer surface", path, _OFF_SPEC)
            if not found:
                return None
            outer = [os.path.relpath(found, path)]
    # (MATLAB tests innerDir(i).name here: the same listing)
    outer = _surface_choices(path, outer, n_parent, inner, lambda n: "WM" not in n)
    first = next((n for n in outer if _surface_matches(path, n, n_parent)), None)
    if first is None:                   # (MATLAB returns without a message)
        mlr.warn(f"(mrFlatViewer) Could not load outer surface {outer[0]}")
        return None
    outer = _on_top(first, outer) + [FIND]
    if curv:
        curvs = [curv]
    else:
        guesses = [stripext(inner[0]) + "_Curv.vff",
                   _stripext_delim(stripext(stripext(inner[0])), "WM") + "Curv.vff"]
        curvs = [g for g in guesses if os.path.isfile(_fullfile(path, g))][:1]
        if not curvs:
            found = mlr.ui.get_file("Find curvature file", path, "*.vff")
            if not found:
                return None
            curvs = [os.path.relpath(found, path)]
    for full in sorted(glob.glob(_fullfile(path, "*.vff"))):
        name_vff = os.path.basename(full)
        if name_vff not in curvs and _curv_matches(path, name_vff, n_parent):
            curvs.append(name_vff)
    # (MATLAB tries curv{1} only, whatever the loop index)
    curv_data, _ = load_vff(_fullfile(path, curvs[0]))
    if curv_data is None or np.size(curv_data) != n_parent:
        mlr.warn("(mrFlatViewer) Could not find a matching .vff curvature file. You will need to "
                 "use calcCurvature to compute a curvature file from the inner (WM) and outer (GM) "
                 "surfaces.")
        return None
    curvs = curvs + [FIND]
    anats = [anat]
    for ext in ("*.hdr", "*.nii"):
        for full in sorted(glob.glob(_fullfile(path, ext))):
            if os.path.basename(full) not in anats:
                anats.append(os.path.basename(full))
    parent_dir = os.path.dirname(os.path.abspath(path))
    for ext in ("*.hdr", "*.nii"):
        for full in sorted(glob.glob(_fullfile(parent_dir, ext))):
            anats = _on_top(os.path.join("..", os.path.basename(full)), anats)
    # MATLAB keeps the loadable ones in reverse order ("so that the list matches what is loaded")
    anats = [a for a in anats if _valid_anatomy(path, a)][::-1]
    if not anats:
        mlr.warn("(mrFlatViewer) Could not find any valid 3D anatomies")
        return None
    anats = anats + [FIND]

    # -- the dialog
    info = make_flat_params_info(path, name, radius, xyz, outer, inner, curvs, anats)
    seed = {"path": path, "flatFileName": name, "radius": radius, "x": float(xyz[0]),
            "y": float(xyz[1]), "z": float(xyz[2]), "outerCoordsFileName": outer[0],
            "innerCoordsFileName": inner[0], "curvFileName": curvs[0], "anatFileName": anats[0]}
    answer = mlr.ui.ask_params("Set parameters for flat patch", info, dict(seed, **overrides))
    if answer is None:
        return None
    params = MatStruct()
    for k in seed:
        params[k] = answer.get(k, seed[k])
    params.path = path                                              # editable=0
    for field, what, spec in (("outerCoordsFileName", "Select surface", _OFF_SPEC),
                              ("innerCoordsFileName", "Select surface", _OFF_SPEC),
                              ("curvFileName", "Select curvature file", "*.vff"),
                              ("anatFileName", "Select 3D Anatomy File", "*.hdr;*.nii")):
        if str(params[field]) == FIND:                              # switchFile/switchAnatomy
            found = mlr.ui.get_file(what, path, spec)
            params[field] = os.path.relpath(found, path) if found else seed[field]
        params[field] = str(params[field])

    # what mrFlatViewer's callbacks do when the start point or the radius is edited
    auto_name = (not params.flatFileName) or params.flatFileName == name
    x, y, z = (float(params[k]) for k in ("x", "y", "z"))
    if (x, y, z) != tuple(float(c) for c in xyz):                   # setFlatStartPoint
        world = (array2world @ np.array([x, y, z, 1.0]))[:3]
        start_vertex, _, xyz = _nearest_vertex(parent.vtcs, world, array2world)
        params.x, params.y, params.z = (float(c) for c in xyz)
    radius = float(params.radius)                                    # setFlatRadius
    if auto_name:
        params.flatFileName = flat_name(surf_file_name, params.x, params.y, params.z, radius)
    params.radius = radius
    params.flatFileName = setext(fix_bad_chars(stripext(str(params.flatFileName))), "off")
    params.startVertex = float(start_vertex + 1)
    return params


def make_flat_params_info(path, name, radius, xyz, outer, inner, curvs, anats):
    """mrFlatViewer's paramsInfo for a patch defined by a start point and a radius (without its
    display-only whichSurface/patchColoring/displayROIs)."""
    return [
        ["path", path, "editable=0", "The directory path to the flat file"],
        ["flatFileName", name, "editable=1", "The flat patch file"],
        ["radius", radius, "incdec=[-5 5]", "minmax=[1 inf]",
         "Set the radius in mm of the flat patch"],
        ["x", float(xyz[0]), "incdec=[-10 10]", "minmax=[1 inf]",
         "Set the start x position of patch. Note that if you modify this field it will get "
         "reset to the closest [x y s] point that is on the surface."],
        ["y", float(xyz[1]), "incdec=[-10 10]", "minmax=[1 inf]",
         "Set the start y position of patch. Note that if you modify this field it will get "
         "reset to the closest [x y s] point that is on the surface."],
        ["z", float(xyz[2]), "incdec=[-10 10]", "minmax=[1 inf]",
         "Set the start z position of patch. Note that if you modify this field it will get "
         "reset to the closest [x y s] point that is on the surface."],
        ["outerCoordsFileName", list(outer), "The outer (gray matter) file"],
        ["innerCoordsFileName", list(inner), "The inner (white matter) file"],
        ["curvFileName", list(curvs), "The curvature file"],
        ["anatFileName", list(anats), "The 3D anatomy file"],
    ]


def _method_help():
    return ("How to flatten the patch (all cut the same patch). " + "; ".join(
        "%s: %s" % (m.name, m.help) for m in FLATTEN_METHODS.values()) +
        ". conformal and distance-preserving add _conformal / _distance to the file name, so "
        "MATLAB's patches are never overwritten. (MATLAB also offers surfRelax, which needs the "
        "SurfRelax programs.)")


def extra_params_info():
    """makeFlat's own dialog (after mrFlatViewer's): flatRes, threshold, flattenMethod -- every
    method registered in flatmesh/methods.py, read when the dialog opens --, baseValues and
    measureDistortion (not in MATLAB: the distortion readout, off by default)."""
    return [
        ["flatRes", 2, "resolution of flat patch", "round=1", "minmax=[1 10]", "incdec=[-1 1]",
         "The resolution of the flat patch -- a value of 2 doubles the resolution"],
        ["threshold", 1, "type=checkbox",
         "Thresholding the surface makes the background two-tone (binary curvature)"],
        ["flattenMethod", list(FLATTEN_METHODS), "type=popupmenu", _method_help()],
        ["baseValues", list(BASE_VALUES), "type=popupmenu",
         "The flat base's background image: curvature (two-tone if threshold is on), thickness, "
         "or the flattening's distortion -- areal: log2 of flat/3-D area, normalised to the "
         "whole patch (shown from -1, half the area, black, to +1, double, white); angular: log2 "
         "of the ratio of the largest to the smallest stretch (0, angles kept, black, to 1, a "
         "2:1 stretch, white). The distortion maps are never thresholded"],
        ["measureDistortion", 0, "type=checkbox",
         "Measure how much the flat distorts the patch -- areal, angular and metric distortion "
         "(the error of the distances to each point's neighbours along the cortex) -- and show a "
         "one-line summary in the status bar; kept in the base as coordMap.distortion. Finding "
         "the neighbours adds 1-11 s, except to the distance-preserving method, which needs "
         "them anyway. Always measured when baseValues is a distortion map"],
    ]


def measures_distortion(params) -> bool:
    """Whether makeFlat measures the flat's distortion: the measureDistortion checkbox, or a
    distortion map (areal or angular) chosen as baseValues."""
    return _on(params.get("measureDistortion", 0)) or \
        str(params.get("baseValues", "curvature")) in DISTORTION_CLIP


#: the dialog as the registry stood at import (extra_params_info() reads it again)
EXTRA_PARAMS_INFO = extra_params_info()


# ==============================================================================================
# loadSurfHandler, runMrFlatMesh, writePatchOFF
# ==============================================================================================
def _anatomy_file(params):
    anat = str(params.anatFileName)
    return _fullfile(params.path, anat) if not os.path.dirname(anat) else anat


def load_surf_handler(params):
    """makeFlat's loadSurfHandler: the anatomy's header -- as cbiReadNifti returns it, pixdim(6:8)
    as stored, which places the surfaces in the coordinates the start point's x/y/z are in --,
    vol2mag/vol2tal from the anatomy's .mat (added to ``params``), and the inner and outer
    surfaces in array coordinates (xformSurfaceWorld2Array). The curvature MATLAB also reads is
    unused by the flattening and not read. Returns a MatStruct with ``anat`` (``hdr``),
    ``inner``, ``outer``. Raises FileNotFoundError for a missing file."""
    from ..io.matfile import loadmat
    from ..io.surface import load_surf_off, xform_surface_world2array
    anatomy_file = _anatomy_file(params)
    hdr = nifti.read_header(anatomy_file) if os.path.isfile(anatomy_file) else None
    if hdr is None:
        raise FileNotFoundError(f"(makeFlat) Could not load anatomy {anatomy_file}")
    mat_file = stripext(anatomy_file) + ".mat"
    params.vol2mag = params.vol2tal = None
    if os.path.isfile(mat_file):
        base = loadmat(mat_file).get("base")
        if base is not None:
            params.vol2mag = base.get("vol2mag")
            params.vol2tal = base.get("vol2tal")
    surf = MatStruct(anat=MatStruct(hdr=hdr))
    for which, field in (("inner", "innerCoordsFileName"), ("outer", "outerCoordsFileName")):
        s = load_surf_off(_fullfile(params.path, params[field]))
        if s is None:
            raise FileNotFoundError(f"(makeFlat) Could not load surface {params[field]}")
        surf[which] = xform_surface_world2array(s, hdr)
    return surf


def winding_mismatch(v_in, v_out, v_flat, faces):
    """runMrFlatMesh's check of which way up the patch came out: for each face, the sign of
    ``det([tri 1; normalPoint 1])`` with the point ``(mean(triIn)-mean(triOut))+mean(triIn)`` on
    the 3-D inner surface, and with ``[0 0 1]`` above the flat triangle (z = 0). Returns
    ``(match, misMatch)`` counts of equal and different signs."""
    f = np.asarray(faces, dtype=np.int64)
    tri_in = np.asarray(v_in, dtype=float)[f]                     # F x 3 vertices x 3
    tri_out = np.asarray(v_out, dtype=float)[f]
    m_in = tri_in.sum(axis=1) / 3
    norm_pt = (m_in - tri_out.sum(axis=1) / 3) + m_in
    ones = np.ones((f.shape[0], 4, 1))
    a = np.concatenate([np.concatenate([tri_in, norm_pt[:, None, :]], axis=1), ones], axis=2)
    tri_flat = np.zeros((f.shape[0], 3, 3))
    tri_flat[:, :, :2] = np.asarray(v_flat, dtype=float)[f]
    flat_norm = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (f.shape[0], 1, 3))
    b = np.concatenate([np.concatenate([tri_flat, flat_norm], axis=1), ones], axis=2)
    s_in = np.sign(np.linalg.det(a))
    s_flat = np.sign(np.linalg.det(b))
    match = int(np.sum(s_in == s_flat))
    return match, int(f.shape[0] - match)


def run_mr_flat_mesh(params, surf=None, *, disp=None, progress=None, cancelled=None,
                     rtol=RTOL):
    """makeFlat's runMrFlatMesh up to writePatchOFF: the mid-depth surface (corticalDepth 0.5),
    flattenSurfaceMFM around ``[params.x params.y params.z]`` with ``params.radius`` and the
    anatomy's voxel size, the winding check (X-Y flip when most triangles came out the other way
    round) and the patch written to ``<params.path>/<params.flatFileName>``. ``surf``: what
    :func:`load_surf_handler` returned (loaded here if None). Returns ``(surf, summary,
    flipped)``; ``surf.flat`` is the :class:`~mrpytools.flatmesh.FlatMeshSummary` with
    ``locs2d`` as written. (:func:`run_flatten` with the method 'mrFlatMesh' and no distortion
    readout.)"""
    out = run_flatten(params, surf, "mrFlatMesh", disp=disp, progress=progress,
                      cancelled=cancelled, rtol=rtol, distortion=False)
    return out.surf, out.summary, out.flipped


@dataclass(eq=False)
class FlattenOutcome:
    """What :func:`run_flatten` did: the surfaces (``surf.flat`` the summary written), the
    summary (``locs2d`` as written), whether mrFlatMesh's flat was X-Y flipped, the method, its
    seconds, the patch (:class:`~mrpytools.flatmesh.patch.Patch`), the distortion
    (:class:`~mrpytools.flatmesh.distortion.Distortion`, or None) and its one-line summary."""
    surf: Any
    summary: FlatMeshSummary
    flipped: bool
    method: str
    seconds: float
    patch: Any = None
    distortion: Any = None
    line: str | None = None


def run_flatten(params, surf=None, method="mrFlatMesh", *, disp=None, progress=None,
                cancelled=None, rtol=RTOL, distortion=False) -> FlattenOutcome:
    """runMrFlatMesh with a choice of flattening method (flatmesh/methods.py
    :data:`FLATTEN_METHODS`): the mid-depth surface, mrFlatMesh's circular cut and flattening
    around ``[params.x params.y params.z]`` with ``params.radius`` -- always, as MATLAB does,
    with its winding check and X-Y flip --, then for another method its flat of the same patch,
    given mrFlatMesh's handedness (the same winding check) and rotated (no scaling, no
    reflection) to best match mrFlatMesh's layout, weighted by the vertices' 3-D areas. With
    ``distortion`` (makeFlat: :func:`measures_distortion`) the flat's distortion is measured
    (flatmesh/distortion.py) and said in one line; without it nothing only the readout needs is
    computed (for mrFlatMesh not even the :class:`~mrpytools.flatmesh.patch.Patch`). The patch is
    written to ``<params.path>/<params.flatFileName>`` in writePatchOFF's format either way.
    Returns a :class:`FlattenOutcome`."""
    from ..flatmesh.distortion import compute_distortion
    from ..flatmesh.patch import align_rotation
    disp = disp or (lambda msg: None)
    report = progress or (lambda fraction, text: None)
    method = str(method)
    if method not in FLATTEN_METHODS:
        raise ValueError(f"(makeFlat) unknown flattenMethod {method!r}: "
                         f"{', '.join(FLATTEN_METHODS)}")
    if surf is None:
        surf = load_surf_handler(params)
    inner, outer = surf.inner, surf.outer
    vertices = inner.vtcs + 0.5 * (outer.vtcs - inner.vtcs)
    faces = np.asarray(inner.tris, dtype=np.int64) - 1
    # (MATLAB reads the same header again with cbiReadNiftiHeader for the voxel size)
    voxel_size = np.ravel(np.asarray(surf.anat.hdr.pixdim, dtype=float))[1:4]
    mfm = method == "mrFlatMesh"
    # the progress bar: the cut and mrFlatMesh, the method, the distortion readout
    share = (0.8 if distortion else 1.0) if mfm else 0.2
    stage = (lambda f, t: report(share * f, t))
    disp("(makeFlat) Calling flattenSurfaceMFM")
    cut = cut_patch_mfm(vertices, faces, [_num(params.x), _num(params.y), _num(params.z)],
                        _num(params.radius), voxel_size, disp=disp, cancelled=cancelled,
                        progress=stage)
    t0 = time.monotonic()
    flat = solve_patch_mfm(cut, disp=disp, cancelled=cancelled, progress=stage, rtol=rtol)
    seconds = time.monotonic() - t0
    patch2parent = flat.patch2parent
    v_in, v_out = inner.vtcs[patch2parent], outer.vtcs[patch2parent]
    match, mismatch = winding_mismatch(v_in, v_out, flat.locs2d, flat.uniqueFaceIndexList)
    pct = 100 * mismatch / max(match + mismatch, 1)
    flipped = mismatch > match
    if flipped:
        disp("(makeFlat) The patch is NOT oriented properly (misMatch=%0.2f%%), X-Y flipping the "
             "patch..." % pct)
        flat.locs2d = flat.locs2d[:, ::-1].copy()
    else:
        disp("(makeFlat) The patch is oriented properly (misMatch=%0.2f%%), not going to flip "
             "it..." % pct)
    patch = None
    if not mfm or distortion:
        patch = patch_from_cut(cut, reference=flat.locs2d)
        patch.cache["mrFlatMesh"] = flat
    if not mfm:
        disp("(makeFlat) Flattening the patch (%d vertices) with the %s method"
             % (patch.n, method))
        t0 = time.monotonic()
        xy = FLATTEN_METHODS[method](patch, disp=disp, cancelled=cancelled,
                                     progress=lambda f, t: report(0.2 + 0.6 * f, t))
        seconds = time.monotonic() - t0
        xy = np.asarray(xy, dtype=float)
        # mrFlatMesh's handedness (makeFlat's winding check), then its rotation
        m2, mm2 = winding_mismatch(v_in, v_out, xy, flat.uniqueFaceIndexList)
        if mm2 > m2:
            xy = xy[:, ::-1].copy()
        weights = np.bincount(patch.faces.ravel(), weights=np.repeat(patch.areas, 3),
                              minlength=patch.n) + 1e-12
        xy, angle = align_rotation(xy, flat.locs2d, weights)
        disp("(makeFlat) %s flat %sturned %.1f degrees to match mrFlatMesh's layout"
             % (method, "X-Y flipped and " if mm2 > m2 else "", np.degrees(angle)))
        flat = dataclasses.replace(flat, locs2d=xy)
    dist = line = None
    if distortion:
        report(0.8, "Measuring distortion")
        pairs = patch.neighbour_pairs(cancelled=cancelled,
                                      progress=lambda f, t: report(0.8 + 0.2 * f, t))
        dist = compute_distortion(patch.vertices, patch.faces, flat.locs2d, pairs)
        line = dist.line(method, seconds)
        disp("(makeFlat) " + line)
    if cancelled is not None:
        check_cancelled(cancelled)          # the last chance: once written, the patch is kept
    surf.flat = flat
    write_patch_off(surf, params)
    return FlattenOutcome(surf=surf, summary=flat, flipped=flipped, method=method,
                          seconds=seconds, patch=patch, distortion=dist, line=line)


def distortion_struct(outcome: FlattenOutcome) -> MatStruct:
    """``coordMap.distortion``: the summary numbers of a flat's distortion (medians and 95th
    percentiles over the vertices of |areal| and angular distortion, log2, and of the metric
    distortion, a fraction; the mean relative error over the pairs, folds, the flat/3-D area
    ratio, the pairs used), the method, its seconds and the one-line summary."""
    s = outcome.distortion.summary()
    pairs = outcome.patch.neighbour_pairs() if outcome.patch is not None else None
    return MatStruct(method=outcome.method, summary=outcome.line or "",
                     seconds=float(outcome.seconds),
                     arealMedian=s["arealMedian"], areal95=s["areal95"],
                     angularMedian=s["angularMedian"], angular95=s["angular95"],
                     metricMedian=s["metricMedian"], metric95=s["metric95"],
                     metricMean=s["metricMean"], folds=s["folds"], areaRatio=s["areaRatio"],
                     nPairs=s["nPairs"],
                     neighbourRadius=float(pairs.radius) if pairs is not None else float("nan"))


def write_patch_off(surf, params):
    """makeFlat's writePatchOFF: ``<params.path>/<params.flatFileName>``, a '#PATCH' header (the
    parent surface's path and dimensions, the patch's, and the parent vertex of each patch vertex)
    then the OFF BINARY big-endian body: counts (int32), vertices (x, y, 0; float32), faces
    (3, a, b, c, 0; int32, 0-based). Byte for byte what MATLAB writes for the same patch.
    Returns the file's path."""
    flat = surf.flat
    locs = np.asarray(flat.locs2d, dtype=float)
    faces = np.asarray(flat.uniqueFaceIndexList, dtype=np.int64)
    patch2parent = np.asarray(flat.patch2parent, dtype=np.int64)
    n_v, n_f = locs.shape[0], faces.shape[0]
    vertices = np.zeros((n_v, 3))
    vertices[:, :2] = locs
    tris = np.zeros((n_f, 5), dtype=np.int64)
    tris[:, 0] = 3
    tris[:, 1:4] = faces
    filename = _fullfile(params.path, params.flatFileName)
    lines = ["#PATCH",
             "#parent_surface=%s" % _fullfile(params.path, params.innerCoordsFileName),
             "#parent_dimensions=%s %s %s" % (_fmt_i(_num(surf.inner.Nvtcs)),
                                               _fmt_i(_num(surf.inner.Ntris)), 1),
             # length() of the 3 x nV and 5 x nF arrays MATLAB writes
             "#patch_dimensions=%d %d %d" % (max(3, n_v), max(5, n_f), 1),
             "#parent_vertex_indexes:"]
    n_lines = max(3, flat.uniqueVertices.shape[0])               # length(uniqueVertices)
    lines.extend("#%d %d" % (i, patch2parent[i]) for i in range(n_lines))
    lines.append("OFF BINARY")
    try:
        with open(filename, "wb") as f:
            f.write(("\n".join(lines) + "\n").encode("latin-1"))
            f.write(np.array([n_v, n_f, 0], dtype=">i4").tobytes())
            f.write(vertices.astype(">f4").tobytes())               # column-major x y 0 x y 0 ...
            f.write(tris.astype(">i4").tobytes())
    except OSError as e:
        raise OSError(f"(makeFlat) Could not open {filename} for saving the flat patch. Do you "
                      "have permissions set correctly in the directory?") from e
    return filename


# ==============================================================================================
# the three stages and the interrogator
# ==============================================================================================
@dataclass(eq=False, kw_only=True)
class MakeFlatJob(Job):
    """What makeFlat's compute stage needs: the complete ``params`` (mrFlatViewer's and the
    makeFlat dialog's), the loaded surfaces (``surf``, loadSurfHandler) and the view's number."""
    params: Any
    surf: Any
    view_num: int = 1
    rtol: float = RTOL


@dataclass(eq=False)
class MakeFlatResult:
    """compute's result: the job, the flattening (``summary``), whether the patch was X-Y
    flipped, the file written and the flat base importFlatOFF made of it (None: nothing to
    install); the flat's ``distortion`` and its one-line summary (``line``), if measured."""
    job: MakeFlatJob
    summary: FlatMeshSummary
    flipped: bool
    flat_file: str
    base: Any
    distortion: Any = None
    line: str | None = None


class MakeFlatTask(Task):
    """The Task of one makeFlat run: titled 'Make flat' (progress bar, status line)."""

    @property
    def title(self) -> str:
        return "Make flat"

    def done_text(self, value):
        """'Installed flat base <name>', and the flat's distortion summary when it has one."""
        if value is None:
            return None
        text = f"Installed flat base {value.name}"
        cm = value.get("coordMap") if hasattr(value, "get") else None
        dist = cm.get("distortion") if cm is not None and hasattr(cm, "get") else None
        summary = dist.get("summary") if dist is not None and hasattr(dist, "get") else None
        return f"{text} -- {summary}" if summary else text


def prepare_make_flat(v, params=None, *, base_coords=None, fix_start_point=True):
    """makeFlat up to the flattening (GUI thread): the start point (``base_coords`` or
    ``viewGet(v,'mouseDownBaseCoords')``), mrFlatViewer's dialog, the makeFlat dialog and
    loadSurfHandler. ``params`` (a dict) seeds both dialogs, as if typed into them -- without a
    GUI they are the answers. Returns a :class:`MakeFlatJob`, or None when cancelled or there is
    nothing to do (after a message). Changes nothing in the view."""
    overrides = dict(params or {})
    base_coord_map = view_get(v, "baseCoordMap")
    base_coord_map_path = view_get(v, "baseCoordMapPath")
    start_point = base_coords if base_coords is not None else view_get(v, "mouseDownBaseCoords")
    view_num = int(view_get(v, "viewNum"))
    if start_point is None or is_empty(start_point) or \
            np.any(~np.isfinite(np.ravel(np.asarray(start_point, dtype=float))[:3])):
        mlr.warn("(makeFlat) No point clicked: click a point of the base with makeFlat as the "
                 "interrogator")
        return None
    flat = {"startPoint": np.ravel(np.asarray(start_point, dtype=float))[:3],
            "radius": DEFAULT_RADIUS}
    if not is_empty(base_coord_map):
        outer = setext(str(base_coord_map.outerCoordsFileName), "off")
        inner = setext(str(base_coord_map.innerCoordsFileName), "off")
        path = base_coord_map_path
        if not path or not os.path.isfile(_fullfile(path, inner)):
            found = mlr.ui.get_file("Choose inner (WM) OFF surface file", path, _OFF_SPEC)
            if not found:
                return None
            path, inner = os.path.dirname(found), stripext(os.path.basename(found))
        flat["path"], flat["parentSurfaceName"] = path, inner
        curv = str(base_coord_map.get("curvFileName") or "") or None
        anat = str(base_coord_map.get("anatFileName") or "") or None
    else:
        found = mlr.ui.get_file("Choose inner (WM) OFF file", get_pref("volumeDirectory") or
                                os.getcwd(), _OFF_SPEC)
        if not found:
            return None
        flat["path"] = os.path.dirname(found)
        flat["parentSurfaceName"] = stripext(os.path.basename(found))
        inner = get_last_dir(found)
        outer = curv = anat = None
    viewer_overrides = {k: overrides[k] for k in ("flatFileName", "radius", "x", "y", "z",
                                                  "outerCoordsFileName", "innerCoordsFileName",
                                                  "curvFileName", "anatFileName")
                        if k in overrides}
    p = flat_viewer_radius_params(v, flat, outer, inner, curv, anat,
                                  overrides=viewer_overrides, fix_start_point=fix_start_point)
    if p is None:
        mlr.disp("(makeFlat) User pressed Cancel.")
        return None
    seed = {"flatRes": 2.0, "threshold": 1.0, "flattenMethod": next(iter(FLATTEN_METHODS)),
            "baseValues": BASE_VALUES[0], "measureDistortion": 0.0}
    seed.update({k: overrides[k] for k in seed if k in overrides})
    extra = mlr.ui.ask_params("makeFlat", extra_params_info(), seed)
    if extra is None:
        mlr.disp("(makeFlat) User pressed Cancel.")
        return None
    for k in seed:
        p[k] = extra.get(k, seed[k])
    p.flattenMethod, p.baseValues = str(p.flattenMethod), str(p.baseValues)
    p.measureDistortion = 1.0 if _on(p.measureDistortion) else 0.0
    if not os.path.isdir(p.path):
        found = mlr.ui.get_directory("Find anatomy directory", get_pref("volumeDirectory"))
        if not found:
            return None
        p.path = found
    if p.flattenMethod not in FLATTEN_METHODS:
        mlr.warn(f"(makeFlat) flattenMethod {p.flattenMethod} is not available: choose one of "
                 f"{', '.join(FLATTEN_METHODS)} (surfRelax needs the SurfRelax programs)")
        return None
    if p.baseValues not in BASE_VALUES:
        mlr.warn(f"(makeFlat) baseValues {p.baseValues} is not available: choose one of "
                 f"{', '.join(BASE_VALUES)}")
        return None
    # another method's patch gets its own name, beside MATLAB's
    p.flatFileName = method_file_name(p.flatFileName, p.flattenMethod)
    surf = load_surf_handler(p)
    group = view_get(v, "groupName") or ""
    return MakeFlatJob(group_name=str(group), params=p, surf=surf, view_num=view_num)


def compute_make_flat(job, progress, cancelled):
    """runMrFlatMesh (any thread; no mlr, view or Qt): cut, flatten with ``params.flattenMethod``
    (:func:`run_flatten`: mrFlatMesh, conformal or distance-preserving), measure the distortion
    if :func:`measures_distortion` (the measureDistortion checkbox, or a distortion map as
    baseValues), write the patch, and load it back as a flat base with importFlatOFF
    (io/flat.py), whose ``coordMap`` gets ``flattenMethod`` -- and ``distortion``
    (:func:`distortion_struct`) when measured. Messages go to ``job.messages``."""
    from ..io.flat import import_flat_off                  # (ported separately)
    disp = job.messages.disp
    method = str(job.params.get("flattenMethod", "mrFlatMesh"))
    if method == "mrFlatMesh":
        disp("Flattening using the mrVista mrFlatMesh")
    else:
        disp(f"Flattening with the {method} method (the patch cut as mrFlatMesh cuts it)")
    outcome = run_flatten(job.params, job.surf, method, disp=disp, cancelled=cancelled,
                          rtol=job.rtol, progress=lambda f, t: progress(0.9 * f, t),
                          distortion=measures_distortion(job.params))
    progress(0.9, "Loading the flat patch")
    # importFlatOFF(params): with threshold/flatRes in params it asks nothing and touches neither
    # the view nor mlr; its messages go to the job's, said by whoever finishes the job
    base = import_flat_off(job.params, disp=disp, warn=job.messages.warn)
    base = None if base is None or is_empty(base) else base
    if base is not None:
        # (MATLAB's isbase keeps coordMap fields it does not know)
        base.coordMap.flattenMethod = method
        if outcome.distortion is not None:
            base.coordMap.distortion = distortion_struct(outcome)
    progress(1.0, "Done")
    return MakeFlatResult(job=job, summary=outcome.summary, flipped=outcome.flipped,
                          flat_file=_fullfile(job.params.path, job.params.flatFileName),
                          base=base, distortion=outcome.distortion, line=outcome.line)


def install_make_flat(v, result):
    """makeFlat's end: name the base without '.off', viewSet 'newBase' (it becomes the current
    base) and refreshMLRDisplay. Returns the base, or None if there was none."""
    base = result.base
    if base is None:
        return None
    base = base.copy(deep=False)
    base.name = stripext(str(base.name))
    mlr.disp("(makeFlat) installing new flat base anatomy: %s" % result.job.params.flatFileName)
    _, installed = view_set_tf(v, "newBase", base)
    if not installed:                   # (a base of that name is loaded and the user kept it)
        return None
    mlr.refresh_display(view_get(v, "viewNum"))
    return base


def make_flat(v, overlay_num=None, scan=None, x=None, y=None, s=None, roi=None, *,
              shift_down=False, runner=None, params=None, base_coords=None,
              fix_start_point=True, progress=None):
    """makeFlat(view, overlayNum, scan, x, y, s, roi): the interrogator. Asks for the patch,
    then flattens it -- by ``runner`` (the GUI's job runner: returns the started
    :class:`~mrpytools.core.jobs.BackgroundJob`) or now (returns the installed flat base). None
    when cancelled. ``params``/``base_coords``/``fix_start_point``: see
    :func:`prepare_make_flat`; ``progress(fraction, text)`` gets compute's reports when it runs
    now."""
    job = prepare_make_flat(v, params, base_coords=base_coords,
                            fix_start_point=fix_start_point)
    if job is None:
        return None
    return run_task(MakeFlatTask("makeFlat", v, job, compute_make_flat, install_make_flat),
                    runner, progress)


#: An interrogator that acts rather than plots: the GUI passes its job runner (``runner=``) and
#: opens no graph window (plot/interrogators.py run_interrogator).
make_flat.background = True
