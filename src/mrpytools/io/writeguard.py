"""The write guard: the check the writers of files in mrpytools make before they write.

The GUI's ``--read-only`` means that nothing is written into the session (core/mlr.py
``mlr.read_only``). The commands that would write refuse before their dialogs (gui/mainwindow.py;
the registry's ``writes_session``, plugins/registry.py). Below them, as a safety net, the writers
refuse whatever calls them: before they write -- or make a folder, a temporary file or a link --
they call :func:`check_write` with the path they are about to write (None: the session itself,
e.g. mrSession.mat or a new scan), and the guard core/mlr.py installs raises
:class:`ReadOnlySessionError` when the session is open read-only and the path is inside its
folder (:func:`inside`) -- or, for a writer of the session's data that lives outside that folder
(``anywhere=True``: makeFlat's flat patch and Import FreeSurfer subject's surfRelax files, both in
the subject's FreeSurfer folder, at work the NFS master copy), wherever the path is. Nothing is
written then. (io/ cannot import core/mlr.py, which imports io/: hence the hook.) Without a guard
(core/mlr.py not imported) or with the session writable nothing is refused: scripts and tests
write as before, unless they set ``mlr.read_only`` themselves.

Who asks -- every writer the GUI can reach with a session open:

* the session's own writers, whatever the path: core/mlr.py ``save_session`` /
  ``check_session_file``, io/session.py (mrSession.mat, analyses, ROIs, bases' .mat,
  mrLastView.mat: core/lastview.py ``mr_save_view``), io/tseries.py (saveNewTSeries, the copies,
  links and moves into a group), edit/filesave.py, roi/ops.py ``save_roi``, edit/scans.py
  ``add_scan``, and core/viewset_session.py's setters that change mrSession.mat (newGroup,
  renameGroup, deleteGroup, newScan / updateScan, deleteScan, stimFilename: refused before the
  session in memory changes);
* for a path inside the session's folder, the generic ones: io/matfile.py ``savemat``,
  io/nifti.py, io/tiff.py, io/matsplice.py, io/mlrimage.py ``image_save``, io/surfexport.py;
  and the commands that make a folder or a temporary file there before they write
  (edit/exports.py ``mr_slice_export``, plot/editstimfile.py's Save, core/mrinit.py
  ``mr_readme``, gui/graphwindow.py ``save_view``, roi/fslabel.py's saveDir,
  analysis/prf/stimulus.py ``write_stim_image``: the stimfile through a link, and the file the
  link points to);
* wherever the file is (``anywhere``): analysis/makeflat.py ``write_patch_off`` and io/freesurfer.py's
  writers (freeSurfer2off, writeOFF, saveVFF, mri_convert's NIfTI) -- the window and
  ``mlr_import_freesurfer`` refuse before them.

Not guarded, on purpose: a file outside the session's folder that the user names (the exports,
Save As..., Edit Stimfile's Export, mlrVol's Save), the preferences (~/.mrDefaults.mat), the
log, and the temporary files in the system's temporary folder (pRF's workers, mlrVol's
decompressed volumes, Apply MotionComp's). Functions that make a new session (core/mrinit.py
``mr_init`` / ``make_empty_mlr_dir``) are scripts' and are not reached from a window.
"""

from __future__ import annotations

import os
import stat
import sys
import unicodedata

__all__ = ["ReadOnlySessionError", "check_write", "install", "installed", "inside",
           "not_written"]


class ReadOnlySessionError(Exception):
    """A write refused because the session is open read-only (core/mlr.py ``mlr.read_only``: the
    GUI's --read-only): nothing was written. ``path``: the file or folder refused (None: the
    session itself).

    ``declined``: core/ui.py ``report_error`` shows the message as a warning -- the status bar and
    the log, no error dialog --, as for a declined save of mrSession.mat (io/session.py
    ``SessionChangedError``): the user chose read-only. It is no OSError on purpose: a writer's
    ``except OSError`` fallback (another name, a copy instead of a link) must not catch it and
    write anyway."""

    declined = True

    def __init__(self, message, path=None):
        super().__init__(message)
        self.path = path
        self.summary = str(message)


_guard = None


def install(guard):
    """Make ``guard(path, what, anywhere)`` the check :func:`check_write` makes -- it raises
    :class:`ReadOnlySessionError` to refuse --, or None for none. core/mlr.py installs its
    read-only check when it is imported. Returns the guard it replaces."""
    global _guard
    previous, _guard = _guard, guard
    return previous


def installed():
    """The guard :func:`check_write` asks (None: none)."""
    return _guard


def check_write(path=None, *, what=None, anywhere=False):
    """Before a write: ``path`` is the file or folder about to be written (None: the session
    itself), ``what`` its name in the message (default: the file's name); ``anywhere``: refuse
    wherever ``path`` is -- for a writer of the session's data outside its folder (makeFlat's
    patch, Import FreeSurfer subject's files). Raises :class:`ReadOnlySessionError` -- write
    nothing -- when the guard refuses it; returns None otherwise."""
    guard = _guard
    if guard is not None:
        guard(path, what, anywhere)


def _norm(p: str) -> str:
    p = os.path.normpath(p)
    if sys.platform == "darwin":
        # (macOS disks ignore case and Unicode normalization by default: 'MySession' and
        # 'mysession' are one folder there, and so are a name written in NFC and in NFD)
        p = unicodedata.normalize("NFC", p).casefold()
    return p


def _file_key(path):
    """The identity of an existing file or folder -- os.stat's (device, inode), through symbolic
    links (plot/mlrvol.py's _file_key) -- or None when there is none."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino)


def _ancestors(p):
    """``p`` and each folder above it, the nearest first (``p`` absolute)."""
    while True:
        yield p
        parent = os.path.dirname(p)
        if parent == p:
            return
        p = parent


#: the most entries :func:`_linked_inside` looks at: a folder with more is taken as holding the
#: file's other name (refused: the safe side)
MAX_LINK_SEARCH = 200_000


def _linked_inside(st, folder) -> bool:
    """Whether the regular file of os.stat result ``st`` -- one with several hard links -- has a
    name inside ``folder`` (searched without following links to other folders)."""
    count = 0
    stack = [folder]
    while stack:
        try:
            it = os.scandir(stack.pop())
        except OSError:
            continue
        with it:
            for entry in it:
                count += 1
                if count > MAX_LINK_SEARCH:
                    return True
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.inode() == st.st_ino:
                        est = entry.stat(follow_symlinks=False)
                        if (est.st_dev, est.st_ino) == (st.st_dev, st.st_ino):
                            return True
                except OSError:
                    continue
    return False


def inside(path, folder) -> bool:
    """Whether ``path`` is ``folder`` or inside it.

    First as written: both made absolute and with symbolic links resolved, each against each (a
    file reached through a link in the folder is inside it, and so is a file of the folder's own
    target -- e.g. a session folder in ~/data that is a link to a folder on another disk); on
    macOS without regard to case or Unicode normalization. Then as the file system sees them: the
    identity of ``folder`` -- os.stat's (device, inode) -- against that of ``path`` and of each
    folder above it that exists (as written and resolved), so that another name of the folder is
    caught too -- macOS's /System/Volumes/Data/... (the firmlink of /Users), a name in another
    normalization on a disk that ignores it, a mount or a hard link of the folder; and an existing
    file with other hard links is inside when one of its names is (the folder is searched for it).
    Not caught: a hard link or mount of one of the folder's subfolders elsewhere (no common disk of
    macOS makes one). A path that is not a path: False."""
    try:
        path = os.fsdecode(os.fspath(path))
        folder = os.fsdecode(os.fspath(folder))
    except TypeError:
        return False
    if not path or not folder:
        return False
    try:
        paths = {os.path.abspath(path), os.path.realpath(path)}
        folders = {os.path.abspath(folder), os.path.realpath(folder)}
    except (OSError, ValueError):
        return False
    for p in {_norm(x) for x in paths}:
        for f in {_norm(x) for x in folders}:
            top = f if f.endswith(os.sep) else f + os.sep
            if p == f or p.startswith(top):
                return True
    key = _file_key(folder)
    if key is None:                         # (no such folder: nothing of it can be written)
        return False
    for p in paths:
        for a in _ancestors(p):
            if _file_key(a) == key:
                return True
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return False
    if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
        return _linked_inside(st, os.path.realpath(folder))
    return False


def not_written(what=None, path=None, *, outside=False) -> str:
    """The message of a refused write: ``what`` (default: the file's name) and, for a ``path``,
    where it would have gone; ``outside``: a path outside the session's folder, refused because
    it holds the session's data all the same (``check_write(..., anywhere=True)``)."""
    if path is None:
        name = what or "The session"
        return (f"{name}: not written -- the session is open read-only (--read-only), and "
                "nothing is written into it. Open the session without --read-only to write it.")
    try:
        p = os.fspath(path)
    except TypeError:
        p = str(path)
    name = what or os.path.basename(str(p).rstrip(os.sep)) or p
    if outside:
        return (f"{name}: not written -- the session is open read-only (--read-only), and "
                f"nothing of its data is written, also outside its folder (here {p}). Open the "
                "session without --read-only to write it.")
    return (f"{name}: not written -- the session is open read-only (--read-only), and {p} is in "
            "its folder: nothing is written there. Open the session without --read-only to "
            "write it (a file outside the session's folder can be written).")
