"""File menu: save analyses, overlays and base anatomies (``File/saveAnalysis.m``,
``saveOverlay.m``, ``saveAnat.m``) and load overlays (``loadOverlay.m``).

Saving over an existing file asks (Merge / Rename / Overwrite, following the 'overwritePolicy'
preference) exactly as MATLAB does; ``method=`` skips the question. Merge reconciles old and new
params/data with the analysis' own reconcile/merge functions and replaces the analysis in the view.

FIX (data, docs/differences.md "GLM_v2 analysis: the driver and Recompute"): MATLAB merges two
analyses of the same type and group (saveAnalysis.m:78) whatever function made them -- GLM_v2's
glmAnalysis and eventRelatedGlm both make type 'glmAnal' (name 'glmAnal' when GLM_v2 recomputes
an eventRelatedGlm analysis), so their scans, of two models, ended up in one file under one
function. An existing analysis made by another function (both ``function`` fields present and
different) takes MATLAB's own type-mismatch path: "Merge failed. Save analysis aborted.", the
file untouched, the new analysis installed but not saved. ``fix_function_mismatch=False``
reproduces MATLAB (merged by type and group alone).
"""

from __future__ import annotations

import copy
import os

import numpy as np

from ..analysis.reconcile import feval, has_function
from ..core.mlr import check_writable, mlr
from ..core.mlrutil import fix_bad_chars, stripext
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io import matfile
from ..io import session as session_io
from ..io.matfile import as_list, is_empty

__all__ = ["save_analysis", "save_all_analyses", "save_overlay", "save_all_overlays", "load_overlays", "save_base",
           "SAVE_METHODS", "MergeRefused"]

SAVE_METHODS = ("Merge", "Rename", "Overwrite")


class MergeRefused(ValueError):
    """A merge function (an analysis' or overlay's mergeFunction) refuses to join the old and
    the new analysis -- e.g. pRFMergeParams for the fits of two models (analysis/prf/merge.py
    ModelMismatch). saveAnalysis' Merge says the message (mlr.warn) and saves nothing, as its
    other refusals: the file unchanged, the new analysis kept in the view; Save All goes on with
    the other analyses."""


def _save_method(filename, confirm, method):
    """The Merge/Rename/Overwrite decision (None = cancelled)."""
    if method is not None:
        return method
    pref = get_pref("overwritePolicy")
    if not confirm and pref in SAVE_METHODS:
        return pref
    p = mlr.params_dialog(f"{filename} already exists",
                          [["saveMethod", list(SAVE_METHODS), "type=popupmenu", "Choose how you want to save the variable"]],
                          {"saveMethod": SAVE_METHODS[0]}, modal=True)
    return None if p is None else p["saveMethod"]


def _put_file(title, path):
    """uiputfile: a new file name (mlr.ask {'dialog': 'putfile'}), or None."""
    return mlr.ask(title, {"dialog": "putfile", "startPath": path, "filterspec": "*.mat"}, None)


def _analysis_index(v, analysis):
    if analysis is None:
        return view_get(v, "currentAnalysis")
    if isinstance(analysis, str):
        names = view_get(v, "analysisNames") or []
        return names.index(analysis) + 1 if analysis in names else None
    return int(analysis)


def _function_name(analysis):
    """The analysis' ``function`` field, or None when it has none (old analyses)."""
    get = getattr(analysis, "get", None)
    name = get("function") if callable(get) else None
    return name if isinstance(name, str) and name else None


def _merge_analyses(v, analysis_num, old, filename="", *, fix_function_mismatch=True):
    """Merge branch of saveAnalysis: returns the merged analysis or None (mismatch). The old
    file's analysis must have the new one's type and group (saveAnalysis.m:78) -- and, unless
    ``fix_function_mismatch`` is False (MATLAB), have been made by the same function. A merge
    function that refuses (:class:`MergeRefused`, e.g. pRFMergeParams for two models' fits) is
    reported as the other refusals: its message said, None returned (nothing saved)."""
    current = view_get(v, "analysis", analysis_num)
    if old.type != current.type or old.groupName != current.groupName:
        mlr.warn("(saveAnalysis) Merge failed. Save analysis aborted.")
        return None
    old_function, new_function = _function_name(old), _function_name(current)
    if fix_function_mismatch and old_function and new_function and old_function != new_function:
        mlr.warn(f"(saveAnalysis) Merge failed: {filename or 'the file'} holds a "
                 f"'{current.type}' analysis made by {old_function}, this one was made by "
                 f"{new_function}: merging would mix the two analyses' scans under one. Save "
                 "analysis aborted (the file is unchanged; the analysis is kept in the view, "
                 "File > Analysis > Save can save it under another name).")
        return None
    new = copy.deepcopy(current)
    if not has_function(new.get("mergeFunction")):
        # Deviation: MATLAB's feval errors on a missing function; ours passes unknown names
        # through, which here would keep only the new scans and silently drop the file's others
        # (e.g. pRFMergeParams, not ported). Refuse instead, like a failed merge.
        mlr.warn(f"(saveAnalysis) Merge function {new.get('mergeFunction')} is not available, so "
                 "the old and new analyses cannot be merged. Save analysis aborted.")
        return None
    try:
        old_p, old_d = feval(old.reconcileFunction, old.groupName, old.params, old.get("d"))
        new_p, new_d = feval(new.reconcileFunction, new.groupName, new.params, new.get("d"))
        merged_p, merged_d = feval(new.mergeFunction, new.groupName, old_p, new_p, old_d, new_d)
        new.params, new.d = merged_p, merged_d
        new_overlays = list(as_list(new.overlays)) if not is_empty(new.overlays) else []
        for oo in (as_list(old.overlays) if not is_empty(old.overlays) else []):
            matched = False
            for k, no in enumerate(new_overlays):
                if oo.type == no.type and oo.groupName == no.groupName:
                    matched = True
                    op, od = feval(oo.reconcileFunction, oo.groupName, oo.params, oo.data)
                    np_, nd = feval(no.reconcileFunction, no.groupName, no.params, no.data)
                    mp, md = feval(no.mergeFunction, no.groupName, op, np_, od, nd)
                    no.params, no.data = mp, md
                    mlr.disp(f"(saveAnalysis) Merged overlay {oo.name} from old analysis")
            if not matched:
                new_overlays.append(oo)
                mlr.disp(f"(saveAnalysis) Added overlay {oo.name} from old analysis")
    except MergeRefused as e:
        # (the merge function's own message: why, and that the file is unchanged)
        mlr.warn(str(e))
        return None
    from ..io.matfile import MatStructArray
    new.overlays = MatStructArray(new_overlays, new_overlays[0].fieldnames) if new_overlays else None
    return new


def save_analysis(v, analysis=None, confirm=False, method=None, *, fix_function_mismatch=True):
    """saveAnalysis: write ``<analysisDir>/<name>.mat``. Returns the path or None.
    ``fix_function_mismatch=False``: Merge as MATLAB, by type and group alone (module
    docstring). A session open read-only (the GUI's --read-only) raises ReadOnlySessionError
    before anything is asked or written (io/writeguard.py)."""
    num = _analysis_index(v, analysis)
    if num is None:
        raise RuntimeError(f"Bad analysis name: {analysis}")
    name = view_get(v, "analysisName", num)
    check_writable(what=f"Analysis {name}")
    directory = view_get(v, "analysisdir", None, num)
    filename = name + ".mat"
    if os.path.isfile(os.path.join(directory, filename)):
        m = _save_method(filename, confirm, method)
        if m is None:
            return None
        if m == "Merge":
            mlr.disp("(saveAnalysis) Merging with old analysis")
            old = session_io.load_analysis_file(os.path.join(directory, filename))
            merged = _merge_analyses(v, num, old, filename,
                                     fix_function_mismatch=fix_function_mismatch)
            if merged is None:
                return None
            view_set(v, "deleteAnalysis", num)
            view_set(v, "newAnalysis", merged)
            num = _analysis_index(v, name)
        elif m == "Rename":
            new = _put_file("Enter new name to save analysis as", os.path.join(directory, filename))
            if not new:
                return None
            directory, filename = os.path.dirname(new), stripext(os.path.basename(new)) + ".mat"
            view_set(v, "analysisName", stripext(filename), num)
            name = view_get(v, "analysisName", num)
        else:
            mlr.disp("(saveAnalysis) Overwriting old analysis")
    a = view_get(v, "analysis", _analysis_index(v, name))
    return session_io.save_analysis_file(a, os.path.join(directory, filename))


def save_all_analyses(v, confirm=False, method=None, *, fix_function_mismatch=True):
    """saveAllAnalyses: save_analysis of every analysis of the view, in order. Returns the paths
    written. An analysis whose merge is refused (said by _merge_analyses: its file unchanged)
    or whose save is cancelled is skipped, and the others are saved all the same."""
    n = int(view_get(v, "numberofAnalyses") or 0)
    paths = []
    for i in range(1, n + 1):
        p = save_analysis(v, i, confirm, method, fix_function_mismatch=fix_function_mismatch)
        if p:
            paths.append(p)
    return paths


def _overlay_index(v, overlay, analysis_num):
    if overlay is None:
        return view_get(v, "currentOverlay", analysis_num)
    if isinstance(overlay, str):
        names = view_get(v, "overlayNames", analysis_num) or []
        return names.index(overlay) + 1 if overlay in names else None
    return int(overlay)


def save_overlay(v, overlay=None, analysis=None, confirm=False, method=None):
    """saveOverlay: write ``<overlayDir>/<analysisName>-<overlayName>.mat``. Returns the path or
    None. (A session open read-only: ReadOnlySessionError, nothing asked or written.)"""
    a_num = _analysis_index(v, analysis)
    o_num = _overlay_index(v, overlay, a_num)
    if o_num is None or is_empty(o_num):
        raise RuntimeError(f"Bad overlay name: {overlay}")
    o_num = int(np.ravel(o_num)[0])
    oname = view_get(v, "overlayName", o_num, a_num)
    check_writable(what=f"Overlay {oname}")
    aname = view_get(v, "analysisName", a_num)
    directory = view_get(v, "overlaydir", None, a_num)
    filename = f"{aname}-{oname}.mat"
    if os.path.isfile(os.path.join(directory, filename)):
        m = _save_method(filename, confirm, method)
        if m is None:
            return None
        if m == "Merge":
            mlr.disp("(saveOverlay) Merging with old overlay")
            d = matfile.loadmat(os.path.join(directory, filename))
            old = next(iter(d.values()))
            new = copy.deepcopy(view_get(v, "overlay", o_num, a_num))
            if old.type != new.type or old.groupName != new.groupName:
                mlr.warn("(saveOverlay) Merge failed. Save overlay aborted.")
                return None
            op, od = feval(old.reconcileFunction, old.groupName, old.params, old.data)
            np_, nd = feval(new.reconcileFunction, new.groupName, new.params, new.data)
            new.params, new.data = feval(new.mergeFunction, new.groupName, op, np_, od, nd)
            view_set(v, "deleteOverlay", o_num, a_num)
            view_set(v, "newOverlay", new, a_num)
            o_num = _overlay_index(v, oname, a_num)
        elif m == "Rename":
            new = _put_file("Enter new name to save overlay", os.path.join(directory, filename))
            if not new:
                return None
            directory, filename = os.path.dirname(new), stripext(os.path.basename(new)) + ".mat"
        else:
            mlr.disp("(saveOverlay) Overwriting old overlay")
    o = view_get(v, "overlay", _overlay_index(v, oname, a_num), a_num)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    matfile.savemat(path, {fix_bad_chars(oname): o})
    return path


def save_all_overlays(v, confirm=False, method=None):
    n = int(view_get(v, "numberofOverlays") or 0)
    return [p for p in (save_overlay(v, i, None, confirm, method) for i in range(1, n + 1)) if p]


def load_overlays(v, files, start_path=None):
    """loadOverlay: install the overlays stored in ``files`` (names or paths) into the current analysis."""
    start = start_path or view_get(v, "overlaydir")
    if is_empty(start):
        mlr.warn("(loadOverlay) Cannot load an overlay without an analysis")
        return 0
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    n = 0
    for f in files:
        f = os.fspath(f)
        path = f if os.path.isabs(f) else os.path.join(start, f)
        path = stripext(path) + ".mat"
        if not os.path.isfile(path):
            mlr.warn(f"Overlay {path} not found.")
            continue
        d = matfile.loadmat(path)
        var, o = next(iter(d.items()))
        o.name = var
        view_set(v, "newOverlay", o)
        n += 1
    return n


def save_base(v, base=None, confirm=None, save_as=None):
    """saveAnat: write the base as a NIfTI file plus its ``.mat`` sidecar into the anatomy directory (or
    ``save_as`` = a full file path). Returns the path or None. A session open read-only refuses
    the anatomy directory -- and a ``save_as`` inside its folder -- before anything is asked or
    written (ReadOnlySessionError); a ``save_as`` elsewhere is written."""
    from ..io import nifti
    num = view_get(v, "currentBase") if base is None else (
        (view_get(v, "baseNames") or []).index(base) + 1 if isinstance(base, str) else int(base))
    if is_empty(num):
        raise RuntimeError("Invalid base volume (anatomy) name")
    if confirm is None:
        confirm = get_pref("overwritePolicy") != "Overwrite"
    bv = view_get(v, "baseVolume", num)
    ext = get_pref("niftiFileExtension") or ".img"
    name = view_get(v, "baseName", num)
    if save_as:
        check_writable(os.fspath(save_as), what=f"Base anatomy {name}")
    else:
        check_writable(what=f"Base anatomy {name}")
    path = os.fspath(save_as) if save_as else os.path.join(view_get(v, "anatomydir"), name + ext)
    if os.path.isfile(stripext(path) + ".mat") and confirm:
        if mlr.ask(f"{path} already exists. Overwrite?", ["Yes", "No"], "No") != "Yes":
            return None
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    nifti.write_nifti(path, np.asarray(bv.data), bv.hdr, "float32")
    session_io.save_base_sidecar(view_get(v, "base", num), path)
    return path
