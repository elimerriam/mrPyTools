"""File > Base anatomy > Import surface, and Import FreeSurfer subject.

``import_surface`` is mrLoadRetGUI's importSurfaceMenuItem_Callback: importSurfaceOFF asks for one
of the segmented surfaces (an .off file), mrSurfViewer offers the file set to build the base from,
and the new base is installed with ``viewSet(v,'newBase',base)``. mrSurfViewer's popups are kept
-- outer/inner display surface, outer/inner coordinate surface ("Same as surface"), curvature,
anatomy, each with "Find file" -- but not its 3-D preview.

``import_freesurfer`` has no menu item in MATLAB, where mlrImportFreeSurfer is run from the
command line to write a FreeSurfer subject's SurfRelax files before importing them as above. Here
it is one menu command: choose the subject directory; if ``<subject>/surfRelax`` already has
surfaces, import those or convert again; otherwise convert (io.freesurfer.mlr_import_freesurfer,
which needs no FreeSurfer installation); then the import above, starting from the left white
matter surface.

Both correct MATLAB's FreeSurfer surface offset by default (io.surface.import_surface_off,
docs/differences.md): the dialog has a checkbox for it, ticked for surfaces inside a FreeSurfer
subject, which can be unticked to reproduce MATLAB's placement.
"""

from __future__ import annotations

import glob
import os

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.surface import (import_surface_off, is_freesurfer_surfrelax, load_surf_off, load_vff,
                          surf_viewer_params)

__all__ = ["import_surface", "import_freesurfer", "surface_import_choices"]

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
    info = [[field, choices[field], _help(field)] for field in _FILE_FIELDS]
    info.append(["fixFreeSurferOffset", 1.0 if freesurfer else 0.0, "type=checkbox",
                 "Place FreeSurfer surfaces where FreeSurfer has them. MATLAB's import puts them "
                 "(1/voxel size - 1) voxels off on each axis (0.3 mm at 0.7 mm; nothing at 1 mm); "
                 "untick to reproduce MATLAB exactly. Ticked by default for surfaces inside a "
                 "FreeSurfer subject."])
    seed = {field: choices[field][0] for field in _FILE_FIELDS}
    seed["fixFreeSurferOffset"] = 1.0 if freesurfer else 0.0
    answer = mlr.ui.ask_params("Import surface (mrSurfViewer)", info, seed)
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
