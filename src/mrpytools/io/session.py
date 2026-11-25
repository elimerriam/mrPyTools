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

A second writer (not in MATLAB): the same session may be open in MATLAB's mrLoadRet and here, and
whoever saves mrSession.mat last silently discards what the other added. So the file is stamped
when it is read (:func:`load_session` with ``return_stamp``) and written (:func:`session_stamp`):
its size, mtime and the SHA-256 of its bytes (:class:`SessionStamp`); :func:`session_change` tells
whether the file on disk is still the one stamped, :func:`session_differences` what overwriting it
would discard. core/mlr.py's ``save_session`` asks before overwriting a changed file and raises
:class:`SessionChangedError` when it may not.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import shutil
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import matfile
from .matfile import MatStruct, MatStructArray, MatOpaque, as_list, is_empty
from ..core.mlrutil import fix_bad_chars, stripext, get_last_dir
from ..core.validate import isscan

__all__ = [
    "load_session", "save_session", "load_analysis_file", "save_analysis_file", "analysis_path",
    "load_roi_file", "save_roi_file", "load_base_sidecar", "save_base_sidecar",
    "load_last_view", "save_last_view", "SessionFileError", "SessionChangedError",
    "SessionStamp", "SessionChange", "session_stamp", "session_change", "session_differences",
    "keep_overwritten_copy",
]


class SessionFileError(Exception):
    pass


class SessionChangedError(SessionFileError):
    """mrSession.mat was **not** written: another program (MATLAB's mrLoadRet, another
    mrPyTools) changed it since this one read or last wrote it, and overwriting it was declined
    -- or there was nobody to ask (no GUI). ``change`` is the :class:`SessionChange`. What the
    command changed is in memory only; ``core.mlr.save_session(force=True)`` overwrites.

    ``declined``: core/ui.py ``report_error`` shows ``summary`` as a warning (log and status
    bar) instead of an error dialog with a traceback -- in the GUI the user has just answered
    Cancel to the question that explained it all."""

    declined = True
    summary = ("mrSession.mat was not saved (another program changed it, and overwriting it was "
               "cancelled): this command's change is in memory only")

    def __init__(self, message, change=None):
        super().__init__(message)
        self.change = change


# ----------------------------------------------------------------------------------------------
# mrSession.mat
# ----------------------------------------------------------------------------------------------
#: a MAT file's header: 116 bytes of text (which hold the time it was written), subsystem
#: offset, version, endian indicator; the variables follow
MAT_HEADER_BYTES = 128


def _session_file(home_dir) -> str:
    return os.path.join(os.fspath(home_dir), "mrSession.mat")


@dataclass(frozen=True)
class SessionStamp:
    """mrSession.mat as this program last read or wrote it: the file's real path, size,
    modification time (ns) and the SHA-256 of its bytes -- and of its bytes after the 128-byte
    MAT header, whose text holds the time the file was written, so that a save of the same
    session counts as no change. ``taken``: when the stamp was taken (seconds since the
    epoch)."""
    path: str
    size: int
    mtime_ns: int
    sha256: str
    content_sha256: str
    taken: float = field(default=0.0, compare=False)

    @classmethod
    def of_bytes(cls, path, data: bytes, st=None) -> "SessionStamp":
        """The stamp of ``data``, the bytes of ``path`` (``st``: their os.stat result)."""
        st = st if st is not None else os.stat(path)
        return cls(path=os.path.realpath(os.fspath(path)), size=len(data), mtime_ns=st.st_mtime_ns,
                   sha256=hashlib.sha256(data).hexdigest(),
                   content_sha256=hashlib.sha256(data[MAT_HEADER_BYTES:]).hexdigest(),
                   taken=time.time())

    def same_content(self, other) -> bool:
        """True if ``other`` is the same file, or the same session saved again."""
        return other is not None and (self.sha256 == other.sha256
                                      or self.content_sha256 == other.content_sha256)


def _read_stamped(path):
    """The bytes of ``path`` and their :class:`SessionStamp` (stat of the file read, so that a
    file replaced meanwhile cannot mix two versions)."""
    with open(path, "rb") as f:
        data = f.read()
        st = os.fstat(f.fileno())
    return data, SessionStamp.of_bytes(path, data, st)


def session_stamp(home_dir) -> SessionStamp | None:
    """The stamp of ``<home_dir>/mrSession.mat`` as it is now, or None if there is none."""
    try:
        return _read_stamped(_session_file(home_dir))[1]
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class SessionChange:
    """mrSession.mat is not the file this program last read or wrote: ``recorded`` is the stamp
    then, ``current`` the stamp now (None: the file is gone)."""
    path: str
    recorded: SessionStamp
    current: SessionStamp | None

    def describe(self) -> str:
        """'at 10:32:05; modified 10:41:17, now 391 kB, was 383 kB' -- when this program read or
        last wrote the file, when it was modified since and how its size changed ('...; the file
        is gone now' if it is); dates are added for another day."""
        text = f"at {_when(self.recorded.taken)}"
        if self.current is None:
            return text + "; the file is gone now"
        return (text + f"; modified {_when(self.current.mtime_ns / 1e9)}, now "
                f"{_kb(self.current.size)}, was {_kb(self.recorded.size)}")


def _when(seconds) -> str:
    t = datetime.datetime.fromtimestamp(seconds)
    return t.strftime("%H:%M:%S" if t.date() == datetime.date.today() else "%Y-%m-%d %H:%M:%S")


def _kb(n) -> str:
    return f"{n / 1000:.0f} kB" if n >= 10_000 else f"{n} bytes"


def session_change(home_dir, recorded: SessionStamp | None) -> SessionChange | None:
    """How ``<home_dir>/mrSession.mat`` differs from ``recorded`` -- the stamp of what this
    program read or last wrote -- or None: the same file (or the same session saved again), or
    nothing to compare with (no stamp: a session made in memory; a stamp of another file: the
    home directory changed)."""
    if recorded is None:
        return None
    path = _session_file(home_dir)
    if os.path.realpath(path) != recorded.path:
        return None
    current = session_stamp(home_dir)
    if current is not None and current.same_content(recorded):
        return None
    return SessionChange(path=path, recorded=recorded, current=current)


def session_differences(disk_groups, memory_groups, limit: int = 6) -> list:
    """What overwriting a changed mrSession.mat with ``memory_groups`` would discard, as far as
    its groups and scans tell (scans are known by their file names): groups, and scans of a
    group, that are in the file (``disk_groups``) and not in memory. Lines of text, at most
    ``limit`` (then '... and n more'); empty if no group or scan would go -- other fields
    (descriptions, frame counts, stimulus files, ...) may still differ."""
    def scans(groups):
        out = {}
        for g in as_list(groups):
            out.setdefault(str(g.get("name")), []).extend(
                str(sp.get("fileName")) for sp in as_list(g.get("scanParams")))
        return out
    disk, mem = scans(disk_groups), scans(memory_groups)
    lines = []
    for name, files in disk.items():
        if name not in mem:
            lines.append(f"group {name} ({len(files)} scan{'s' if len(files) != 1 else ''})")
            continue
        only = [f for f in files if f not in mem[name]]
        if only:
            shown = ", ".join(only[:3]) + (", ..." if len(only) > 3 else "")
            lines.append(f"{len(only)} scan{'s' if len(only) != 1 else ''} of group {name} "
                         f"({shown})")
    if len(lines) > limit:
        lines = lines[:limit - 1] + [f"... and {len(lines) - limit + 1} more"]
    return lines


def keep_overwritten_copy(home_dir) -> str | None:
    """Copy ``<home_dir>/mrSession.mat`` to ``mrSession.overwritten-<yyyymmdd-HHMMSS>.mat``
    (another name if that exists) before it is overwritten although another program changed it:
    that program's version stays recoverable (mrSession.mat.bak is replaced at every save).
    Returns the copy's path, or None if there is no file."""
    path = _session_file(home_dir)
    if not os.path.isfile(path):
        return None
    stem = os.path.join(os.path.dirname(path),
                        "mrSession.overwritten-" + time.strftime("%Y%m%d-%H%M%S"))
    out, k = stem + ".mat", 1
    while os.path.exists(out):
        k += 1
        out = f"{stem}-{k}.mat"
    shutil.copy2(path, out)
    return out


def load_session(home_dir, validate: bool = True, return_stamp: bool = False):
    """loadSession: returns ``(session, groups, problems)`` -- and, with ``return_stamp``, the
    :class:`SessionStamp` of the bytes read as a fourth value.

    ``groups`` is kept exactly as stored (a :class:`MatStructArray` for several groups, a
    :class:`MatStruct` for one). With ``validate`` every scanParams goes through
    :func:`isscan` (defaults filled, fields sorted), as MATLAB does on load; ``problems``
    lists scans MATLAB would report as invalid.
    """
    path = _session_file(home_dir)
    if not os.path.isfile(path):
        raise SessionFileError(f"No mrSession.mat in {home_dir}")
    data, stamp = _read_stamped(path)
    d = matfile.loadmat(data)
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
    if return_stamp:
        return session, groups, problems, stamp
    return session, groups, problems


def save_session(home_dir, session, groups, backup: bool = True) -> str:
    """saveSession's file part: write mrSession.mat (MATLAB default v7 format).

    With ``backup`` an existing file is first copied to ``mrSession.mat.bak``. Writes whatever
    is on disk: the check against a second writer is core/mlr.py's ``save_session``.
    """
    path = _session_file(home_dir)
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
