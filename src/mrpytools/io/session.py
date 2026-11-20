"""Reading and writing mrTools session files.

=====================================  =====================================================
MATLAB                                 here
=====================================  =====================================================
loadSession / saveSession              :func:`load_session` / :func:`save_session`
load(analysis) in loadAnalysis         :func:`load_analysis_file`
save in saveAnalysis (no merge)        :func:`save_analysis_file`
loadROI / saveROI (file part)          :func:`load_roi_file` / :func:`save_roi_file`
base sidecar <anat>.mat                :func:`load_base_sidecar` / :func:`save_base_sidecar`
mlrLoadLastView / mrSaveView           :func:`load_last_view` / :func:`save_last_view`
=====================================  =====================================================

These functions only deal with files; installing analyses/ROIs/bases into a view (with
reconcile, merge, etc.) is done by the view layer, as in MATLAB's viewSet.

Nothing here creates directories as a side effect of *reading* (MATLAB's viewGet does, which
recreates pruned Raw/ folders); writers create the directory they write into.
"""

from __future__ import annotations

import os
import shutil
import warnings

import numpy as np

from . import matfile
from .matfile import MatStruct, MatStructArray, MatOpaque, as_list, is_empty
from ..core.mlrutil import fix_bad_chars, stripext, get_last_dir
from ..core.validate import isscan

__all__ = [
    "load_session", "save_session", "load_analysis_file", "save_analysis_file", "analysis_path",
    "load_roi_file", "save_roi_file", "load_base_sidecar", "save_base_sidecar",
    "load_last_view", "save_last_view", "SessionFileError",
]


class SessionFileError(Exception):
    pass


# ----------------------------------------------------------------------------------------------
# mrSession.mat
# ----------------------------------------------------------------------------------------------
def load_session(home_dir, validate: bool = True):
    """loadSession: returns ``(session, groups, problems)``.

    ``groups`` is kept exactly as stored (a :class:`MatStructArray` for several groups, a
    :class:`MatStruct` for one). With ``validate`` every scanParams goes through
    :func:`isscan` (defaults filled, fields sorted), as MATLAB does on load; ``problems``
    lists scans MATLAB would report as invalid.
    """
    path = os.path.join(os.fspath(home_dir), "mrSession.mat")
    if not os.path.isfile(path):
        raise SessionFileError(f"No mrSession.mat in {home_dir}")
    d = matfile.loadmat(path)
    if "session" not in d:
        raise SessionFileError("No session variable in mrSession.mat (probably wrong version file)")
    session = d["session"]
    groups = d.get("groups")
    problems = []
    if validate and groups is not None:
        for gi, g in enumerate(as_list(groups)):
            sp = g.get("scanParams")
            scans = as_list(sp)
            if not scans:
                continue
            new = []
            for si, s in enumerate(scans):
                tf, s2 = isscan(s)
                if not tf:
                    problems.append(f"Scan {si + 1} in group {gi + 1} ({g.get('name')}) is invalid")
                new.append(s2)
            if isinstance(sp, MatStruct):
                g.scanParams = new[0]
            else:
                g.scanParams = MatStructArray(new, None, sp.shape)
    return session, groups, problems


def save_session(home_dir, session, groups, backup: bool = True) -> str:
    """saveSession: write mrSession.mat (MATLAB default v7 format).

    With ``backup`` an existing file is first copied to ``mrSession.mat.bak``.
    """
    path = os.path.join(os.fspath(home_dir), "mrSession.mat")
    if backup and os.path.isfile(path):
        shutil.copy2(path, path + ".bak")
    matfile.savemat(path, {"session": session, "groups": groups})
    return path


# ----------------------------------------------------------------------------------------------
# analyses
# ----------------------------------------------------------------------------------------------
def analysis_path(home_dir, analysis: MatStruct, name: str | None = None) -> str:
    """<home>/<groupName>/<analysis.type>/<name>.mat (viewGet 'analysisdir' + saveAnalysis)."""
    name = name or analysis.name
    return os.path.join(os.fspath(home_dir), analysis.groupName, analysis.type, name + ".mat")


def load_analysis_file(path, name: str | None = None) -> MatStruct:
    """The file part of loadAnalysis: first variable of the file; ``name`` := variable name
    (or the ``name`` argument). Validation/reconcile happen when installing into a view."""
    path = os.fspath(path)
    if not path.endswith(".mat"):
        path = stripext(path) + ".mat"
    if not os.path.isfile(path):
        # loadAnalysis also tries <dir>/<name>/<name>.mat
        alt = os.path.join(os.path.dirname(path), stripext(get_last_dir(path)), get_last_dir(path))
        if os.path.isfile(alt):
            path = alt
        else:
            raise FileNotFoundError(f"Analysis {path} not found.")
    d = matfile.loadmat(path)
    if not d:
        raise SessionFileError(f"{path} contains no variables")
    var, analysis = next(iter(d.items()))
    if not isinstance(analysis, MatStruct):
        raise SessionFileError(f"{path}: first variable is not a struct")
    analysis.name = name if name is not None else var
    return analysis


def save_analysis_file(analysis: MatStruct, path=None, home_dir=None) -> str:
    """The write part of saveAnalysis (overwrite; merging is done by the view layer).

    The file name is ``<analysis.name>.mat``; the variable name is fixBadChars(name).
    """
    if path is None:
        if home_dir is None:
            raise ValueError("give path or home_dir")
        path = analysis_path(home_dir, analysis)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    var = fix_bad_chars(analysis.name)
    matfile.savemat(path, {var: analysis})
    return path


# ----------------------------------------------------------------------------------------------
# ROIs
# ----------------------------------------------------------------------------------------------
def load_roi_file(path) -> MatStruct:
    """The file part of loadROI: first variable; ``roi.name`` := variable name."""
    path = stripext(os.fspath(path)) + ".mat"
    d = matfile.loadmat(path)
    if not d:
        raise SessionFileError(f"{path} contains no variables")
    var, roi = next(iter(d.items()))
    if not isinstance(roi, MatStruct):
        raise SessionFileError(f"{path}: first variable is not a struct")
    roi.name = var
    return roi


def save_roi_file(roi: MatStruct, roi_dir) -> str:
    """The write part of saveROI: <roiDir>/<fixBadChars(name)>.mat with that variable name."""
    var = fix_bad_chars(roi.name)
    os.makedirs(os.fspath(roi_dir), exist_ok=True)
    path = os.path.join(os.fspath(roi_dir), var + ".mat")
    matfile.savemat(path, {var: roi})
    return path


# ----------------------------------------------------------------------------------------------
# base anatomy sidecar
# ----------------------------------------------------------------------------------------------
def load_base_sidecar(image_path) -> MatStruct | None:
    """Return the ``base`` struct stored in <stem>.mat next to an anatomy image, or None.

    (A tseries sidecar may contain averaging/motion-comp params instead; then None.)"""
    mat = stripext(os.fspath(image_path)) + ".mat"
    if not os.path.isfile(mat):
        return None
    d = matfile.loadmat(mat)
    b = d.get("base")
    return b if isinstance(b, MatStruct) else None


def save_base_sidecar(base: MatStruct, image_path) -> str:
    """saveAnat's sidecar: ``base`` with data=[] and hdr=[] and handle fields emptied."""
    b = base.copy(deep=False)
    b.data = None
    b.hdr = None
    for f in ("h", "hROI"):
        if f in b:
            b[f] = None
    mat = stripext(os.fspath(image_path)) + ".mat"
    matfile.savemat(mat, {"base": b})
    return mat


# ----------------------------------------------------------------------------------------------
# mrLastView.mat
# ----------------------------------------------------------------------------------------------
def load_last_view(home_dir):
    """mlrLoadLastView: returns ``(view, viewSettings)`` or ``(None, None)`` if absent."""
    return load_last_view_file(os.path.join(os.fspath(home_dir), "mrLastView.mat"))


def load_last_view_file(path):
    """mlrLoadLastView(filename): ``(view, viewSettings)`` from a given file, or ``(None, None)``.

    Deviation: MATLAB >= R2014b refuses a file whose viewSettings.version is < 2 (old-style
    figure handles) and renames it to mrLastView.mat.old; we can read such files, so we load
    them with a warning and never rename anything."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        return None, None
    d = matfile.loadmat(path)
    vs = d.get("viewSettings")
    view = d.get("view")
    ver = vs.get("version") if isinstance(vs, MatStruct) else None
    if ver is None or float(ver) < 2.0:
        warnings.warn(f"{path} has no viewSettings.version >= 2 (old-style figure handles); "
                      "MATLAB >= R2014b would rename it to mrLastView.mat.old. Loading it anyway.")
    return view, vs


def _clear_handles(view: MatStruct) -> MatStruct:
    """Copy of a view with graphics handles replaced by [] (they cannot be written)."""
    v = view.copy(deep=False)
    bases = v.get("baseVolumes")
    if isinstance(bases, (MatStruct, MatStructArray)):
        nb = bases.copy(deep=False) if isinstance(bases, MatStructArray) else bases.copy(deep=False)
        for b in as_list(nb):
            for f in ("h", "hROI"):
                if f in b:
                    b[f] = None
        v.baseVolumes = nb
    if "figure" in v and not isinstance(v.figure, (float, int)):
        v.figure = None
    return v


def save_last_view(home_dir, view: MatStruct, view_settings: MatStruct | None = None,
                   compress: bool = False) -> str:
    """mrSaveView's file part: ``view`` + ``viewSettings`` (version 2.0, panels as given).

    MATLAB writes this file with ``-V6`` (uncompressed); ``compress=True`` writes a much
    smaller v7 file that MATLAB also reads.
    """
    vs = view_settings.copy(deep=False) if view_settings is not None else MatStruct(panels=None)
    vs.version = 2.0
    v = _clear_handles(view)
    path = os.path.join(os.fspath(home_dir), "mrLastView.mat")
    matfile.savemat(path, {"view": v, "viewSettings": vs}, compress=compress)
    return path
