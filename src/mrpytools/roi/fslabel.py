"""FreeSurfer labels as ROIs: mrUtilities' mlrImportFreesurferLabel and mlrGetSurfaceNames
(mrUtilities/File/FreeSurfer) and mlrMakeROIFromSurfaceVertices (mrUtilities/File/neuropythy),
and File > ROI > Import Freesurfer Label, the menu item the mlrAnatomy plugin adds (MATLAB's
callback only prints 'Not yet implemented'; here it runs mlrImportFreesurferLabel)::

    from mrpytools.roi.fslabel import mlr_get_surface_names, mlr_import_freesurfer_label
    left, right = mlr_get_surface_names(surf_path=".../surfRelax/0017b_left_GM.off")
    roi = mlr_import_freesurfer_label(".../label/lh.V1_exvivo.label", left_surface_names=left,
                                      right_surface_names=right)
    view_set(v, "newROI", roi)

A label file lists vertices of a FreeSurfer surface (0-based vertex numbers, then tkregister
coordinates and a value, which are not read). SurfRelax surfaces made from FreeSurfer
(mlrImportFreeSurfer) keep FreeSurfer's vertex order, so the numbers index the subject's .off
surfaces: the ROI is the voxels of the anatomy that the chosen vertices pass through at 11
cortical depths between the white matter (inner) and grey matter (outer) surface, rounded
(mlrMakeROIFromSurfaceVertices). The surfaces and the anatomy are imported as File > Base
anatomy > Import surface does (io/surface.py import_surface_off), which corrects MATLAB's
FreeSurfer surface offset for surfaces in a FreeSurfer subject's surfRelax folder (none at 1 mm;
``fix_freesurfer_offset=False`` reproduces MATLAB). The dialogs go through ``mlr.ui``: the
surface (mlrGetPathStrDialog -> ``get_file``, starting in the volumeDirectory preference), the
anatomy when the surfaces' folder has several, the hemisphere when the label's file name does not
start with 'lh.' or 'rh.' (``params_dialog``).

Deviations (docs/differences.md, "mlrAnatomy plugin and FreeSurfer label import"): crashes fixed
-- a label of one vertex (MATLAB's squeeze turns its coordinates into a column), coordinates
outside the anatomy (sub2ind's 'Out of range subscript'; ``fix_out_of_range=False`` raises as
MATLAB does), the directory form given surface names (``rightSurfaceNAmes``, a typo), a label
with no vertices, a vertex number beyond the surface or a cancelled dialog (MATLAB goes on with
[] and fails later) --; doTestInMLR is not ported.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars, get_last_dir, getext, setext
from ..core.prefs import get_pref
from ..core.validate import isroi
from ..io.matfile import MatStruct, as_list, is_empty
from ..io.surface import import_surface_off, load_surf_off
from ..mlab import hsv, mcolon, mround

__all__ = ["mlr_get_surface_names", "mlr_import_freesurfer_label",
           "mlr_make_roi_from_surface_vertices", "read_label", "unique_coords",
           "import_freesurfer_label_command", "CORTICAL_DEPTHS", "SURFACE_DIALOG_TITLE"]

#: mlrMakeROIFromSurfaceVertices' default cortical depths, MATLAB's 0:0.1:1 (bit for bit)
CORTICAL_DEPTHS = mcolon(0, 0.1, 1).ravel()
#: mlrGetSurfaceNames' dialog title
SURFACE_DIALOG_TITLE = "Choose left gray matter (outer) surface for this subject"


def _start_dir():
    """mlrGetPathStrDialog's start: the volumeDirectory preference if it is a directory, else
    the current directory."""
    d = get_pref("volumeDirectory")
    d = os.path.expanduser(d) if isinstance(d, str) else d     # ('~/...', as MATLAB takes it)
    return d if isinstance(d, str) and d and os.path.isdir(d) else os.getcwd()


def _replace_str(s, search, replace):
    """mlrGetSurfaceNames' replaceStr: the first occurrence only."""
    k = s.find(search)
    return s if k < 0 else s[:k] + replace + s[k + len(search):]


def _surface_names(surf_filename, surf_path) -> MatStruct:
    return MatStruct(outerSurface=_replace_str(surf_filename, "GM.", "Inf."),
                     outerCoords=surf_filename,
                     innerSurface=_replace_str(surf_filename, "GM.", "WM."),
                     innerCoords=_replace_str(surf_filename, "GM.", "WM."),
                     curv=setext(_replace_str(surf_filename, "GM.", "Curv."), "vff"),
                     path=surf_path)


# ----------------------------------------------------------------------------------------------
# mlrGetSurfaceNames
# ----------------------------------------------------------------------------------------------
def mlr_get_surface_names(surf_path=None):
    """``[leftSurfaces rightSurfaces] = mlrGetSurfaceNames('surfPath', surfPath)``: the file names
    of a subject's left and right surfaces -- outerSurface (the inflated one), outerCoords (GM),
    innerSurface and innerCoords (WM), curv (.vff), path and anatomy -- from any one of its
    SurfRelax surfaces (WM or Inf names are turned into the GM one; 'left' and 'right' swapped).
    Without ``surf_path`` a file dialog asks for the left grey matter surface, starting in the
    volumeDirectory preference. The anatomy is the .hdr or .nii file in the surfaces' folder (a
    dialog when there are several). Returns ``(left, right)`` MatStructs, or ``(None, None)``
    when cancelled or when the folder has no anatomy (MATLAB returns the names without one, and
    importing them fails)."""
    if surf_path is None:
        mlr.disp(f"(mlrImportFreesurferLAbel) {SURFACE_DIALOG_TITLE}")     # (MATLAB's text)
        surf_path = mlr.ui.get_file(SURFACE_DIALOG_TITLE, _start_dir(), "*.off")
        if isinstance(surf_path, (list, tuple)):
            surf_path = surf_path[0] if surf_path else None
        if not surf_path:
            return None, None
    surf_path = os.fspath(surf_path)
    # make sure this is a GM (not WM or Inf) surface
    surf_filename = get_last_dir(surf_path)
    folder = os.path.dirname(surf_path)
    surf_filename = _replace_str(surf_filename, "WM.", "GM.")
    surf_filename = _replace_str(surf_filename, "Inf.", "GM.")
    left = _surface_names(_replace_str(surf_filename, "right", "left"), folder)
    right = _surface_names(_replace_str(surf_filename, "left", "right"), folder)
    # the anatomy file
    try:
        entries = sorted(os.listdir(folder or "."))
    except OSError:
        entries = []
    anat_names = [f for f in entries if getext(f) in ("hdr", "nii")]
    if not anat_names:
        mlr.disp(f"(mlrGetSurfaceNames) Could not find 3D anatomy in folder: {folder}")
        return None, None
    if len(anat_names) > 1:
        params = mlr.ui.params_dialog("Choose anatomy file", [["anatomyName", anat_names]])
        if params is None:
            return None, None
        anat_names = [params["anatomyName"]]
    left.anatomy = anat_names[0]
    right.anatomy = anat_names[0]
    return left, right


# ----------------------------------------------------------------------------------------------
# mlrMakeROIFromSurfaceVertices
# ----------------------------------------------------------------------------------------------
def unique_coords(coords, dims, *, fix_out_of_range: bool = True) -> np.ndarray:
    """mlrMakeROIFromSurfaceVertices.m:63-68: ``unique(sub2ind(dims, c1, c2, c3))`` and ind2sub
    back -- the distinct voxels of the rows of ``coords`` (n x 3, rounded), ordered by their
    column-major linear index in an array of ``dims``: by the third coordinate, then the second,
    then the first. sub2ind refuses a coordinate outside 1..dims(k) ('Out of range subscript.'):
    then, by default, the distinct finite rows in that same order (which is MATLAB's own order
    whenever it succeeds: a linear index sorts its subscripts that way as long as each lies
    within its dimension); ``fix_out_of_range=False`` raises MATLAB's error. Returns k x 3."""
    from ..core.viewget_analysis import MatlabError
    c = np.asarray(coords, dtype=float).reshape(-1, 3)
    if c.shape[0] == 0:
        return np.zeros((0, 3))
    d = [int(x) for x in np.ravel(dims)[:3]]
    finite = np.all(np.isfinite(c), axis=1)
    inside = finite & np.all((c >= 1) & (c <= np.array(d, dtype=float)), axis=1)
    if np.all(inside):
        ci = c.astype(np.int64)
        idx = (ci[:, 0] - 1) + d[0] * ((ci[:, 1] - 1) + d[1] * (ci[:, 2] - 1))
        u = np.unique(idx)
        x = u % d[0] + 1
        rest = u // d[0]
        return np.column_stack([x, rest % d[1] + 1, rest // d[1] + 1]).astype(float)
    if not fix_out_of_range:
        raise MatlabError("Out of range subscript.")
    rows = np.unique(c[finite], axis=0)
    return rows[np.lexsort((rows[:, 0], rows[:, 1], rows[:, 2]))]


def _as_names(x) -> MatStruct:
    if isinstance(x, MatStruct):
        return x
    if isinstance(x, dict):
        return MatStruct(**x)
    raise TypeError(f"surface names: expected a struct of file names, got {type(x).__name__}")


def mlr_make_roi_from_surface_vertices(vertex_nums, surface_names, cortical_depth=None, *,
                                       fix_freesurfer_offset=None,
                                       fix_out_of_range: bool = True):
    """``roi = mlrMakeROIFromSurfaceVertices(vertexNums, surfaceNames, 'corticalDepth', d)``: a
    volume ROI from surface vertices. ``vertex_nums``: one entry per vertex of the surface, non
    zero for the vertices in the ROI; ``surface_names``: the file names mlrGetSurfaceNames
    returns (with ``path``). The surfaces are imported (io/surface.py import_surface_off), the
    chosen vertices' inner (WM) and outer (GM) coordinates are blended at each cortical depth
    (MATLAB's 0:0.1:1 by default: ``round(d*inner + (1-d)*outer)``) and the distinct voxels kept
    (:func:`unique_coords`). The ROI's voxelSize and xform are the anatomy's (sform if its code is
    not 0, else qform). Returns the ROI (coords 3 x k), or None -- with MATLAB's message when the
    number of vertices does not match the surface's.

    MATLAB also stores the imported surface base and the vertex list in ``roi.surface`` and then
    calls isroi, which removes that field again (it is not an ROI field): so does this; the ROI
    returned, and the one viewSet newROI installs, have no ``surface``."""
    surface_names = _as_names(surface_names)
    depths = CORTICAL_DEPTHS if cortical_depth is None else np.ravel(cortical_depth)
    # load the surfaces
    base = import_surface_off(None, params=surface_names,
                              fix_freesurfer_offset=fix_freesurfer_offset)
    if base is None:
        return None                 # (Fixed: MATLAB goes on with [] and fails on base.coordMap)
    cm = base.coordMap
    vertex_nums = np.ravel(np.asarray(vertex_nums))
    n_vertices = vertex_nums.size
    n_base = np.shape(cm.innerVtcs)[0]
    if n_vertices != n_base:
        mlr.disp(f"(mlrMakeROIFromSurfaceVertices) Number of vertices {n_vertices} does not "
                 f"match the number in base {os.path.join(str(cm.path), str(cm.innerCoordsFileName))}"
                 f" ({n_base})")
        return None
    # make the roi
    roi = MatStruct()
    roi.name = "roi"
    roi.voxelSize = np.ravel(np.asarray(base.hdr.pixdim, dtype=float))[1:4].reshape(-1, 1)
    sform = base.hdr.get("sform44")
    sform_code = base.hdr.get("sform_code")
    if not is_empty(sform) and not is_empty(sform_code) and \
            float(np.ravel(np.asarray(sform_code, dtype=float))[0]) != 0:
        roi.xform = np.asarray(sform, dtype=float)
    else:
        roi.xform = np.asarray(base.hdr.qform44, dtype=float)
    roi.createdBy = "mlrMakeROIFromSurfaceVertices"
    roi.surface = MatStruct(base=base, vertexNums=vertex_nums)
    tf, roi = isroi(roi)            # (removes roi.surface: not an ROI field)
    if not tf:
        raise RuntimeError("(mlrMakeROIFromSurfaceVertices) not a valid ROI")   # (MATLAB: keyboard)
    # the inner and outer coordinates of the chosen vertices (Fixed: MATLAB's squeeze makes one
    # vertex's 1x3 coordinates a 3x1 column, and the indexing below then fails)
    sel = np.flatnonzero(vertex_nums)
    inner = np.asarray(cm.innerCoords, dtype=float).reshape(-1, 3)[sel]
    outer = np.asarray(cm.outerCoords, dtype=float).reshape(-1, 3)[sel]
    # over the cortical depths
    coords = [mround(d * inner + (1 - d) * outer) for d in depths]
    coords = np.vstack(coords) if coords else np.zeros((0, 3))
    # the distinct voxels, in an array of coordMap.dims([2 1 3]) -- the anatomy's size, since
    # importSurfaceOFF stores dims as hdr.dim([3 2 4])
    dims_cm = np.ravel(np.asarray(cm.dims, dtype=float))
    dims = [dims_cm[1], dims_cm[0], dims_cm[2]]
    roi.coords = unique_coords(coords, dims, fix_out_of_range=fix_out_of_range).T
    return roi


# ----------------------------------------------------------------------------------------------
# mlrImportFreesurferLabel
# ----------------------------------------------------------------------------------------------
def read_label(filename) -> np.ndarray:
    """A FreeSurfer ASCII label as mlrImportFreesurferLabel reads it: a header line, the number
    of vertices, then one row of numbers per vertex (vertex number, x, y, z, value). Returns the
    rows (n x columns; 0 x 5 for none)."""
    with open(filename, encoding="latin-1") as f:
        f.readline()                                    # header
        first = f.readline().split()
        if len(first) != 1:
            raise ValueError(f"(mlrImportFreesurferLabel) {filename}: the second line should "
                             "hold the number of vertices")
        n = int(float(first[0]))
        rows = []
        for i in range(n):
            line = f.readline()
            if not line:
                raise ValueError(f"(mlrImportFreesurferLabel) {filename}: {n} vertices "
                                 f"announced, {i} found")
            rows.append([float(t) for t in line.split()])
    if not rows:
        return np.zeros((0, 5))
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"(mlrImportFreesurferLabel) {filename}: the vertex rows do not all "
                         "have the same number of values")
    return np.array(rows, dtype=float)


def _save_rois(save_dir, rois):
    """mlrImportFreesurferLabel's saveROI: each ROI into <saveDir>/<name>.mat as the variable
    fixBadChars(name) with '.' made '_'. A saveDir inside the folder of a session open
    read-only is refused before the folder is made (ReadOnlySessionError: io/writeguard.py)."""
    from ..io import matfile
    from ..io.writeguard import check_write
    check_write(save_dir, what="Import Freesurfer Label: saveDir")
    os.makedirs(save_dir, exist_ok=True)
    for roi in rois:
        savename = fix_bad_chars(roi.name, None, [(".", "_")])
        matfile.savemat(os.path.join(save_dir, savename + ".mat"), {savename: roi})


def mlr_import_freesurfer_label(filename, left_surface_names=None, right_surface_names=None,
                                hemi=None, save_dir=None, *, fix_freesurfer_offset=None,
                                fix_out_of_range: bool = True):
    """``roi = mlrImportFreesurferLabel(filename, 'leftSurfaceNames', l, 'rightSurfaceNames', r,
    'hemi', h, 'saveDir', d)``: a FreeSurfer label file as an ROI (named after the file, e.g.
    'lh.V1_exvivo.label'), or every .label file of a directory as a list of ROIs coloured with
    hsv(n) (the surface names then asked once). The hemisphere is the file name's first part
    ('lh' / 'rh'), else asked ('right' or 'left'; MATLAB's dialog offers 'right' first); the
    surfaces of that hemisphere are ``left_surface_names`` / ``right_surface_names`` or
    mlrGetSurfaceNames' dialog. ``save_dir``: also save each ROI there. Returns None when the
    file is missing or a dialog is cancelled. (MATLAB's doTestInMLR is not ported.)"""
    filename = os.fspath(filename)
    # a directory: import every label in it
    if os.path.isdir(filename):
        label_names = sorted(f for f in os.listdir(filename) if getext(f) == "label")
        if not label_names:
            mlr.disp("(mlrImportFreesurferLabel) Could not find any .label files in directory: "
                     f"{filename}")
            return None
        # (Fixed: MATLAB tests isempty(rightSurfaceNAmes), a typo that fails whenever left
        # surface names are given)
        if is_empty(left_surface_names) or is_empty(right_surface_names):
            left_surface_names, right_surface_names = mlr_get_surface_names()
            if left_surface_names is None:
                return None
        colors = hsv(len(label_names))
        rois = []
        for i, name in enumerate(label_names):
            mlr.disp(f"(mlrImportFreesurferLabel) Importing {name}")
            roi = mlr_import_freesurfer_label(
                os.path.join(filename, name), left_surface_names=left_surface_names,
                right_surface_names=right_surface_names,
                fix_freesurfer_offset=fix_freesurfer_offset, fix_out_of_range=fix_out_of_range)
            if roi is None:
                continue            # (Fixed: MATLAB would set the colour of [], making a struct)
            roi.color = colors[i].reshape(1, 3)
            rois.append(roi)
        if save_dir:
            _save_rois(save_dir, rois)
        return rois

    if not os.path.isfile(filename):
        mlr.disp(f"(mlrImportFreesurferLabel) Could not find file {filename}")
        return None
    vertex = read_label(filename)

    # left or right
    if is_empty(hemi):
        split = get_last_dir(filename).split(".")
        if split[0] not in ("lh", "rh"):
            params = mlr.ui.params_dialog(f"Which hemisphere is roi {filename} for?",
                                          [["hemisphere", ["right", "left"]]])
            if params is None:
                return None
            hemi = "rh" if params["hemisphere"] == "right" else "lh"
        else:
            hemi = split[0]
    # the surfaces of that hemisphere
    if hemi == "rh":
        surface_names = right_surface_names
        if is_empty(surface_names):
            _, surface_names = mlr_get_surface_names()
    else:
        surface_names = left_surface_names
        if is_empty(surface_names):
            surface_names, _ = mlr_get_surface_names()
    if surface_names is None:
        return None                 # (Fixed: MATLAB fails on the unassigned output)
    surface_names = _as_names(surface_names)

    # the surface's number of vertices (MATLAB reads the whole GM surface for it)
    surf = load_surf_off(os.path.join(str(surface_names.path), str(surface_names.outerCoords)),
                         load_only_header=True)
    if surf is None:
        return None                 # (Fixed: MATLAB fails on surf.Nvtcs of [])
    n = int(np.ravel(surf.Nvtcs)[0])
    vno = vertex[:, 0].astype(np.int64) if vertex.shape[0] else np.zeros(0, np.int64)
    if np.any(vno < 0):
        mlr.disp(f"(mlrImportFreesurferLabel) {filename} has negative vertex numbers")
        return None                 # (Fixed: MATLAB's index error)
    if vertex.shape[0] == 0:
        mlr.disp(f"(mlrImportFreesurferLabel) {filename} has no vertices: an ROI without "
                 "coordinates")         # (Fixed: MATLAB fails on the unassigned vertex list)
    # roiVertices(vertex(:,1)+1) = 1 grows the list for a vertex number beyond the surface, which
    # mlrMakeROIFromSurfaceVertices then refuses (its length differs from the surface's)
    roi_vertices = np.zeros(max(n, int(vno.max()) + 1) if vno.size else n)
    roi_vertices[vno] = 1
    # make the roi
    roi = mlr_make_roi_from_surface_vertices(roi_vertices, surface_names,
                                             fix_freesurfer_offset=fix_freesurfer_offset,
                                             fix_out_of_range=fix_out_of_range)
    if roi is None:
        return None                 # (Fixed: MATLAB names [], making a struct of one field)
    roi.name = get_last_dir(filename)
    if save_dir:
        _save_rois(save_dir, [roi])
    return roi


# ----------------------------------------------------------------------------------------------
# File > ROI > Import Freesurfer Label
# ----------------------------------------------------------------------------------------------
def _installed_roi_num(before, after) -> int:
    """The number of the ROI viewSet newROI has just installed, from the view's ROIs ``before``
    and ``after`` the call: the last one when the list grew; after a 'replace' answer in newROI's
    name dialog the list keeps its length and the new ROI takes the replaced one's place
    (viewSet.m:2046-2061, as core/viewset_analysis.py does). newROI rebuilds the list from
    shallow copies, so every other ROI keeps its field values (the same objects): the installed
    one is the ROI whose values are not those of the ROI that was in its place."""
    if len(after) != len(before):
        return len(after)
    for i, (old, new) in enumerate(zip(before, after), start=1):
        if any(new.get(f) is not old[f] for f in old.keys()):
            return i
    return len(after)


def import_freesurfer_label_command(v, filenames=None, *, fix_freesurfer_offset=None):
    """File > ROI > Import Freesurfer Label (added by the mlrAnatomy plugin; a deviation: MATLAB's
    item only prints 'Not yet implemented'): choose one or more .label files (starting in the
    volumeDirectory preference), import them (:func:`mlr_import_freesurfer_label`: one file as
    it does; several as its directory form -- the surfaces asked once, hsv colours) and install
    each with viewSet 'newROI', then select as loadROI does (loadROI.m:89-96: the last ROI, also
    after a 'replace' answer in newROI's name dialog, which puts the new ROI in the replaced one's
    place -- MATLAB's quirk, kept); then redraw. Returns the names of the ROIs installed, as they
    were installed (renamed or replacing another in newROI's dialog), for the status bar; None if
    cancelled."""
    from ..core.view import view_get, view_set, view_set_tf
    if filenames is None:
        filenames = mlr.ui.get_file("Choose one or more FreeSurfer label files (.label)",
                                    _start_dir(), "*.label", multi_select=True)
        if not filenames:
            return None
    if isinstance(filenames, (str, os.PathLike)):
        filenames = [filenames]
    filenames = [os.fspath(f) for f in filenames]
    if len(filenames) == 1:
        out = mlr_import_freesurfer_label(filenames[0],
                                          fix_freesurfer_offset=fix_freesurfer_offset)
        rois = out if isinstance(out, list) else ([] if out is None else [out])
    else:
        left, right = mlr_get_surface_names()
        if left is None:
            return None
        colors = hsv(len(filenames))
        rois = []
        for i, f in enumerate(filenames):
            mlr.disp(f"(mlrImportFreesurferLabel) Importing {get_last_dir(f)}")
            roi = mlr_import_freesurfer_label(f, left_surface_names=left,
                                              right_surface_names=right,
                                              fix_freesurfer_offset=fix_freesurfer_offset)
            if roi is None:
                continue
            roi.color = colors[i].reshape(1, 3)
            rois.append(roi)
    names = []
    for roi in rois:
        before = as_list(v.s.ROIs)
        _, ok = view_set_tf(v, "newROI", roi)
        if not ok:
            continue
        installed = _installed_roi_num(before, as_list(v.s.ROIs))
        names.append(view_get(v, "roiName", installed))
        # loadROI: select it -- numberofROIs, the last ROI
        n = int(view_get(v, "numberofROIs") or 0)
        if n > 0:
            view_set(v, "currentROI", n)
    mlr.refresh_display(v.view_num)
    return names
