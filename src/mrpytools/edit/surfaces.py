"""File > Base anatomy > Import flat, Import surface, and Import FreeSurfer subject.

``import_flat`` is mrLoadRetGUI's importFlatMenuItem_Callback: importFlatOFF asks for a flat patch
(.off), mrFlatViewer offers the surfaces, curvature and anatomy to build the flat base from, and
importFlatOFF's 'Flat patch parameters' (base values, threshold, flip, resolution, name) follow;
here both are one dialog. The base is made by io.flat.import_flat_off and installed with
``viewSet(v,'newBase',base)``.

``import_surface`` is mrLoadRetGUI's importSurfaceMenuItem_Callback: importSurfaceOFF asks for one
of the segmented surfaces (an .off file), mrSurfViewer offers the file set to build the base from,
and the new base is installed with ``viewSet(v,'newBase',base)``. mrSurfViewer's popups are kept
-- outer/inner display surface, outer/inner coordinate surface ("Same as surface"), curvature,
anatomy, each with "Find file".

In the window both dialogs have mrSurfViewer's / mrFlatViewer's 3-D view beside them
(plot/viewers.py ImportPreview, in a window of its own that can be turned with the mouse): it
shows the surface (and patch) of the dialog's choices and follows them -- the file popups and
the FreeSurfer offset box call it back -- as MATLAB's viewer does while its dialog is open. It
closes with the dialog; without a GUI it is not made.

``import_freesurfer`` has no menu item in MATLAB, where mlrImportFreeSurfer is run from the
command line to write a FreeSurfer subject's SurfRelax files before importing them as above. Here
it is one menu command: choose the subject directory; if ``<subject>/surfRelax`` already has
surfaces, import those or convert again; otherwise convert (io.freesurfer.mlr_import_freesurfer,
which needs no FreeSurfer installation); then the import above, starting from the left white
matter surface.

All three correct MATLAB's FreeSurfer surface offset by default (io.surface.import_surface_off,
docs/differences.md): the dialogs have a checkbox for it, ticked for surfaces inside a FreeSurfer
subject, which can be unticked to reproduce MATLAB's placement. Import flat also places the flat
as makeFlat does, where MATLAB's File > Import flat uses mrFlatViewer's header (cbiReadNifti's,
whose stored pixdim(6:8) -- 0 for the example subject -- moves the flat a voxel per axis):
``import_flat(v, fix_menu_import=False)`` reproduces MATLAB's menu (io.flat.import_flat_off).
"""

from __future__ import annotations

import glob
import os

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.flat import flat_base_name, flat_viewer_choices, import_flat_off
from ..io.surface import (import_surface_off, is_freesurfer_surfrelax, load_surf_off, load_vff,
                          surf_viewer_params)
from ..plot.viewers import flat_import_preview, surface_import_preview

__all__ = ["import_flat", "import_surface", "import_freesurfer", "surface_import_choices"]

SAME = "Same as surface"
FIND = "Find file"
_FILE_FIELDS = {"outerSurface": ("an outer (display) surface", "*.off"),
                "outerCoords": ("the outer coordinate surface", "*.off"),
                "innerSurface": ("an inner (display) surface", "*.off"),
                "innerCoords": ("the inner coordinate surface", "*.off"),
                "curv": ("a curvature file", "*.vff"),
                "anatomy": ("the 3D anatomy", "*.hdr;*.nii")}


def _on_top(first, items):
    """putOnTopOfList: ``first`` followed by the other ``items`` (no duplicates)."""
    return [first] + [x for x in items if x != first]


def _preview(make):
    """mrSurfViewer / mrFlatViewer's 3-D view beside an import dialog (plot/viewers.py
    ImportPreview): made only when the user interface draws (a script without a GUI would load
    the surfaces for nothing), and never in the way of the import -- a preview that cannot be
    made is left out (the import's own checks say what is wrong)."""
    if not getattr(mlr.ui, "draws", False):
        return None
    try:
        with mlr.ui.wait_cursor():
            return make()
    except Exception as e:  # noqa: BLE001
        from ..core.ui import report_error
        report_error(e, "(the import's 3-D preview)", quiet=True)
        return None


def surface_import_choices(path, defaults):
    """mrSurfViewer's popup lists for the surfaces in directory ``path``: every readable .off
    file, curvature (.vff) and anatomy (.hdr/.nii, also one directory up), with ``defaults``'
    choice first and "Find file" last."""
    surfaces = sorted(f for f in os.listdir(path) if f.lower().endswith(".off")
                      and load_surf_off(os.path.join(path, f), load_only_header=True) is not None)
    curvs = sorted(f for f in os.listdir(path) if f.lower().endswith(".vff"))
    anats = sorted(f for f in os.listdir(path) if f.lower().endswith((".hdr", ".nii")))
    up = os.path.dirname(os.path.abspath(path))
    anats += sorted(os.path.join("..", f) for f in os.listdir(up)
                    if f.lower().endswith((".hdr", ".nii")))
    return {
        "outerSurface": _on_top(defaults.outerSurface, surfaces) + [FIND],
        "outerCoords": _on_top(defaults.outerCoords if defaults.outerCoords else SAME,
                               [SAME] + surfaces) + [FIND],
        "innerSurface": _on_top(defaults.innerSurface, surfaces) + [FIND],
        "innerCoords": _on_top(SAME if defaults.innerCoords == defaults.innerSurface
                               else defaults.innerCoords, [SAME] + surfaces) + [FIND],
        "curv": (_on_top(defaults.curv, curvs) if defaults.curv else curvs) + [FIND],
        "anatomy": (_on_top(defaults.anatomy, anats) if defaults.anatomy else anats) + [FIND],
    }


def import_surface(v, filename=None):
    """importSurfaceMenuItem_Callback: choose a surface, confirm or change the file set, import
    it (io.surface.import_surface_off) and install it as a new base. Returns the base, or None
    if cancelled or refused (with a warning saying why)."""
    if filename is None:
        filename = mlr.ui.get_file("Choose one of the segmented surfaces (.off)",
                                   get_pref("volumeDirectory") or os.getcwd(), "*.off")
        if not filename:
            return None
    filename = os.fspath(filename)
    defaults = surf_viewer_params(filename)
    path = defaults.path
    if not defaults.curv:
        mlr.warn("(mrSurfViewer) Could not find a matching .vff curvature file next to "
                 f"{os.path.basename(filename)}.")
    choices = surface_import_choices(path, defaults)
    freesurfer = is_freesurfer_surfrelax(path)
    seed = {field: choices[field][0] for field in _FILE_FIELDS}
    seed["fixFreeSurferOffset"] = 1.0 if freesurfer else 0.0
    preview = _preview(lambda: surface_import_preview(path, seed, freesurfer))
    more = (lambda field: preview.options(field)) if preview is not None else (lambda field: [])
    info = [[field, choices[field], _help(field)] + more(field) for field in _FILE_FIELDS]
    info.append(["fixFreeSurferOffset", 1.0 if freesurfer else 0.0, "type=checkbox",
                 "Place FreeSurfer surfaces where FreeSurfer has them. MATLAB's import puts them "
                 "(1/voxel size - 1) voxels off on each axis (0.3 mm at 0.7 mm; nothing at 1 mm); "
                 "untick to reproduce MATLAB exactly. Ticked by default for surfaces inside a "
                 "FreeSurfer subject."] + more("fixFreeSurferOffset"))
    try:
        answer = mlr.ui.ask_params("Import surface (mrSurfViewer)", info, seed)
    finally:
        if preview is not None:
            preview.close()
    if answer is None:
        return None

    params = defaults.copy(deep=False)
    for field, (what, spec) in _FILE_FIELDS.items():
        value = str(answer.get(field, seed[field]))
        if value == FIND:
            found = mlr.ui.get_file(f"Find {what}", path, spec)
            if not found:
                return None
            value = os.path.relpath(found, path)
        params[field] = value
    if not params.curv or not params.anatomy:
        mlr.warn("(importSurfaceOFF) A curvature file and a 3D anatomy are needed to import a "
                 "surface.")
        return None

    sizes = {}
    for field in ("outerSurface", "outerCoords", "innerSurface", "innerCoords"):
        name = params[field]
        if name == SAME:
            continue
        hdr = load_surf_off(os.path.join(path, name), load_only_header=True)
        if hdr is None:
            mlr.warn(f"(importSurfaceOFF) Could not read {name}")
            return None
        sizes[name] = int(hdr.Nvtcs)
    curv, _ = load_vff(os.path.join(path, params.curv))
    if curv is not None:
        sizes[params.curv] = int(curv.size)
    if len(set(sizes.values())) > 1:
        mlr.warn("(importSurfaceOFF) The surfaces and the curvature must have the same number of "
                 "vertices: " + ", ".join(f"{k} {n}" for k, n in sizes.items()))
        return None

    base = import_surface_off(None, params=params,
                              fix_freesurfer_offset=bool(float(answer.get("fixFreeSurferOffset",
                                                                          seed["fixFreeSurferOffset"]))))
    if base is None:
        return None
    view_set(v, "newBase", base)
    mlr.disp(f"(importSurfaceOFF) Imported {base.name} as base {view_get(v, 'numBase')}")
    return base


def _help(field):
    return {
        "outerSurface": "The outer (grey matter) surface shown as the outer surface",
        "outerCoords": "The outer surface holding the coordinates; usually the same as the outer "
                       "surface, but with an inflated display surface it is the grey matter one",
        "innerSurface": "The inner (white matter) display surface",
        "innerCoords": "The inner (white matter) coordinate surface",
        "curv": "The curvature file (.vff)",
        "anatomy": "The 3D anatomy the surfaces were made from",
    }[field]


def import_freesurfer(v, subject_dir=None):
    """Import a FreeSurfer subject as a surface base: write (or reuse) its SurfRelax files in
    ``<subject>/surfRelax``, then :func:`import_surface` from its left white matter surface.
    Returns the base, or None if cancelled."""
    if subject_dir is None:
        subject_dir = mlr.ui.get_directory("Choose a FreeSurfer subject directory (with surf/ "
                                           "and mri/)", get_pref("volumeDirectory") or os.getcwd())
        if not subject_dir:
            return None
    subject_dir = os.fspath(subject_dir)
    if not os.path.isdir(os.path.join(subject_dir, "surf")):
        mlr.warn(f"(mlrImportFreeSurfer) {subject_dir} is not a FreeSurfer subject (no surf/ "
                 "directory).")
        return None
    out_dir = os.path.join(subject_dir, "surfRelax")
    existing = sorted(glob.glob(os.path.join(out_dir, "*_WM.off")))
    convert = not existing
    if existing:
        choice = mlr.ui.ask_question(
            f"{out_dir} already has surfaces. Import those, or convert the FreeSurfer files "
            "again (overwriting them)?", ["Import existing", "Convert again", "Cancel"],
            "Import existing")
        if choice in (None, "Cancel"):
            return None
        convert = choice == "Convert again"
    if convert:
        from ..io.freesurfer import mlr_import_freesurfer
        with mlr.ui.progress("Converting the FreeSurfer subject (surfaces, curvature, anatomy)") as h:
            h.update(0.0)
            params = mlr_import_freesurfer(subject_dir, out_dir=out_dir)
        if params is None:
            return None
        out_dir = str(params.outDir)
        existing = sorted(glob.glob(os.path.join(out_dir, "*_WM.off")))
        if not existing:
            mlr.warn(f"(mlrImportFreeSurfer) No white matter surface was written to {out_dir}")
            return None
    left = [f for f in existing if "_left_" in os.path.basename(f)]
    return import_surface(v, (left or existing)[0])


# ------------------------------------------------------------------------------- Import flat
_FLAT_FILE_FIELDS = {"outerCoordsFileName": ("the outer (gray matter) surface", "*.off"),
                     "innerCoordsFileName": ("the inner (white matter) surface", "*.off"),
                     "curvFileName": ("a curvature file", "*.vff"),
                     "anatFileName": ("the 3D anatomy", "*.hdr;*.nii")}
_FLAT_HELP = {
    "outerCoordsFileName": "The outer (gray matter) file",
    "innerCoordsFileName": "The inner (white matter) file",
    "curvFileName": "The curvature file. This is a file that can be created from the inner (WM) "
                    "and outer (GM) surface with the command calcCurvature",
    "anatFileName": "The 3D anatomy file",
}


def import_flat(v, filename=None, *, fix_menu_import=True):
    """importFlatMenuItem_Callback: choose a flat patch, confirm or change mrFlatViewer's file set
    and importFlatOFF's flat patch parameters in one dialog, import it (io.flat.import_flat_off)
    and install it as a new base. Returns the base, or None if cancelled or refused (with a
    warning saying why). ``fix_menu_import=False``: MATLAB's menu placement (with the anatomy
    header's stored pixdim(6:8), io.flat.import_flat_off); by default the flat lies where
    makeFlat puts it."""
    if filename is None:
        filename = mlr.ui.get_file("Choose flat OFF file",
                                   get_pref("volumeDirectory") or os.getcwd(), "*.off")
        if not filename:
            return None
    filename = os.fspath(filename)
    choices = flat_viewer_choices(filename)
    if choices is None:
        mlr.warn(f"(importFlatOFF) {os.path.basename(filename)} is not a flat patch (an .off file "
                 "with a #PATCH header)")
        return None
    path, flat_name, n_parent = choices["path"], choices["flatFileName"], choices["nParent"]
    freesurfer = is_freesurfer_surfrelax(path)
    lists = {field: list(choices[field]) + [FIND] for field in _FLAT_FILE_FIELDS}
    seed = {"path": path, "flatFileName": flat_name, "baseValues": "curvature",
            "threshold": 1.0, "flipFlag": 0.0, "flatRes": 2.0,
            "flatBaseName": flat_base_name(flat_name),
            "fixFreeSurferOffset": 1.0 if freesurfer else 0.0}
    seed.update({field: lists[field][0] for field in _FLAT_FILE_FIELDS})
    preview = _preview(lambda: flat_import_preview(path, flat_name, seed, freesurfer))
    more = (lambda field: preview.options(field)) if preview is not None else (lambda field: [])
    info = [["path", path, "editable=0", "The directory path to the flat file"],
            ["flatFileName", flat_name, "editable=0", "The flat patch file"]]
    info += [[field, lists[field], _FLAT_HELP[field]] + more(field) for field in _FLAT_FILE_FIELDS]
    info += [["baseValues", ["curvature", "thickness"],
              "What values to use for the flat patch base amplitudes"],
             ["threshold", 1.0, "type=checkbox", "Whether or not to threshold the flat patch"],
             ["flipFlag", 0.0, "type=checkbox",
              "Some patches come out flipped.  Use this option to correct this problem"],
             ["flatRes", 2.0, "incdec=[-1 1]", "minmax=[1 inf]",
              "Factor by which the resolution of the flat patch is increased"],
             ["flatBaseName", flat_base_name(flat_name), "Name of the flat base anatomy"],
             ["fixFreeSurferOffset", 1.0 if freesurfer else 0.0, "type=checkbox",
              "Place FreeSurfer surfaces where FreeSurfer has them. MATLAB's import puts them "
              "(1/voxel size - 1) voxels off on each axis (0.3 mm at 0.7 mm; nothing at 1 mm); "
              "untick to reproduce MATLAB exactly. Ticked by default for surfaces inside a "
              "FreeSurfer subject."] + more("fixFreeSurferOffset")]
    try:
        answer = mlr.ui.ask_params("Import flat patch (mrFlatViewer, importFlatOFF)", info, seed)
    finally:
        if preview is not None:
            preview.close()
    if answer is None:
        return None

    files = {}
    for field, (what, spec) in _FLAT_FILE_FIELDS.items():
        value = str(answer.get(field, seed[field]))
        if value == FIND:
            found = mlr.ui.get_file(f"Find {what}", path, spec)
            if not found:
                return None
            value = os.path.relpath(found, path)
        files[field] = value
    # mrFlatViewer refuses surfaces and curvature that do not have the patch's parent's vertices
    sizes = {}
    for field in ("outerCoordsFileName", "innerCoordsFileName"):
        hdr = load_surf_off(os.path.join(path, files[field]), load_only_header=True) \
            if os.path.isfile(os.path.join(path, files[field])) else None
        if hdr is None:
            mlr.warn(f"(mrFlatViewer) Could not read {files[field]}")
            return None
        sizes[files[field]] = int(np.ravel(hdr.Nvtcs)[0])
    _, vff = load_vff(os.path.join(path, files["curvFileName"]), load_only_header=True)
    if vff is None:
        mlr.warn(f"(mrFlatViewer) Could not read {files['curvFileName']}")
        return None
    sizes[files["curvFileName"]] = int(np.ravel(vff["size"])[2])
    wrong = {name: n for name, n in sizes.items() if n != n_parent}
    if wrong:
        mlr.warn(f"(mrFlatViewer) {flat_name} was cut from a surface with {n_parent} vertices, but "
                 + ", ".join(f"{k} has {n}" for k, n in wrong.items()))
        return None

    from ..io.matfile import MatStruct
    params = MatStruct(path=path, flatFileName=flat_name, **files,
                       baseValues=str(answer.get("baseValues", "curvature")),
                       threshold=float(answer.get("threshold", 1.0)),
                       flipFlag=float(answer.get("flipFlag", 0.0)),
                       flatRes=float(answer.get("flatRes", 2.0)),
                       flatBaseName=str(answer.get("flatBaseName") or flat_base_name(flat_name)))
    fix = bool(float(answer.get("fixFreeSurferOffset", seed["fixFreeSurferOffset"])))
    if fix_menu_import:
        _menu_origin_note(path, files["anatFileName"])
    with mlr.ui.progress(f"(importFlatOFF) Importing {flat_name}") as h:
        h.update(0.0)
        base = import_flat_off(params, fix_freesurfer_offset=fix, fix_menu_import=fix_menu_import)
    if base is None:
        return None
    view_set(v, "newBase", base)
    mlr.disp(f"(importFlatOFF) Imported {base.name} as base {view_get(v, 'numBase')}")
    return base


def _menu_origin_note(path, anat_name):
    """Say so when MATLAB's File > Import flat would place this flat elsewhere: it uses the
    anatomy's header as cbiReadNifti reads it, whose stored pixdim(6:8) is then the origin
    (io.flat.header_origin_offset; docs/differences.md, "Flat patch import")."""
    from ..io import nifti
    from ..io.flat import header_origin_offset
    anat = anat_name if os.path.isabs(anat_name) else os.path.join(path, anat_name)
    try:
        raw = nifti.read_header(anat)
    except Exception:  # noqa: BLE001  (the import says what is wrong with the anatomy)
        return
    offset = header_origin_offset(raw)
    if np.any(np.abs(offset) > 1e-9):
        mlr.disp("(importFlatOFF) %s stores pixdim(6:8) = [%s]: MATLAB's File > Import flat would "
                 "put this flat [%s] voxels lower on each axis than makeFlat and importSurfaceOFF "
                 "put the same surfaces; it is placed as makeFlat places it" % (
                     os.path.basename(anat), " ".join("%g" % x for x in np.ravel(raw.pixdim)[5:8]),
                     " ".join("%g" % x for x in offset)))
