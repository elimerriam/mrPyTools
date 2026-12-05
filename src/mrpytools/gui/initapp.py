"""``mrpytools init [session]`` (also ``python -m mrpytools.gui.initapp``): MATLAB's ``mrInit``
with its dialogs -- what a MATLAB user types at the prompt in a new session folder to make its
mrSession.mat.

MATLAB: ``cd`` into the session folder and type ``mrInit``. Two dialogs follow: 'Initialize
session for mrTools' (description, subject, operator, magnet, coil, pulse sequence) and 'Choose
group parameters' -- one scan at a time, picked with the scanNum stepper: its name, totalFrames,
description, nFrames, junkFrames (a change sets nFrames = totalFrames - junkFrames) and, with mgl
stimfiles in Etc, its stimfile; 'Copy parameters' copies the scan's description and junkFrames to
the scans chosen. Then mrSession.mat and Readme.txt are written (with questions when they exist
already, and 'Do you want to append any notes?').

Here: the folder is checked before Qt starts -- it must hold ``Raw/TSeries`` and, unless it has
an mrSession.mat already (mrInit then takes the scans from it), at least one NIfTI image whose
name has no '.' other than the extension's, and no compressed one (.nii.gz: its time series
cannot be read, in MATLAB neither); otherwise the expected layout is printed on stderr,
nothing is created and the exit status is 1. Then core/mrinit.py's ``mr_init(home_dir=session)``
runs with the Qt dialogs (gui/dialogs.py QtUI without a main window: the dialogs stand alone;
the group dialog's per-scan rows are core/mrinit.py MrInitGroupDialog's), mrInit's messages on
stderr and in the log (~/Library/Logs/mrpytools/mrpytools.log on macOS), an error in an error
dialog with its traceback. It writes what ``mr_init`` writes (mrSession.mat, Readme.txt; with
Yes to 'Overwrite?' the old file becomes mrSession.old.mat), only in the session given. The last
line, on stdout, says what happened -- decided by comparing mrSession.mat before and after:
saved (exit status 0, with the command that opens the session) or not (1); after an error that
followed Yes to 'Overwrite?', that the session has no mrSession.mat now (the old one is
mrSession.old.mat).

Ctrl-C in the terminal ends the program at once while mrInit runs (SIGINT's default action, set
for the time of ``mr_init`` and put back afterwards): Python's own handler only sets a flag,
which nothing looks at while a dialog waits in Qt's event loop -- the KeyboardInterrupt would
come at the next Python call, as an error report. Nothing is written before the dialogs end, and
the writes take milliseconds; no last line is printed then (the process ends on SIGINT).
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import sys

__all__ = ["main", "check_layout", "LAYOUT"]

#: The folder layout mrInit expects, printed when the folder given does not have it.
LAYOUT = """\
mrInit makes a session from a folder laid out as mrTools expects:
  <session>/Raw/TSeries   one 3-D or 4-D NIfTI file per scan (.nii or .hdr/.img, not
                          compressed: gunzip .nii.gz files first), with no '.' in its name
                          other than the extension's (mrInit ignores such files: rename
                          run.01.nii to run_01.nii)
  <session>/Anatomy       anatomies (optional)
  <session>/Etc           mgl stimfiles yymmdd_stimNN.mat (optional)
Then run: mrpytools init <session>
Nothing was created or changed."""


def _parser():
    p = argparse.ArgumentParser(
        prog="mrpytools init",
        description="mrInit (mrpytools): make a session's mrSession.mat and Readme.txt from the "
                    "NIfTI files in <session>/Raw/TSeries, with mrInit's two dialogs")
    p.add_argument("session", nargs="?", default=".",
                   help="session folder holding Raw/TSeries (default: the current folder)")
    return p


def _image_names(tseries):
    """The NIfTI images of ``tseries`` mrInit can use and those it ignores for a '.' in the name
    (mlrImageGetAllFilenames with mustNotHaveDotInFilename=1, without its warning)."""
    from ..core.mlrutil import getext, stripext
    from ..io import mlrimage
    usable, dotted = [], []
    for name in mlrimage.get_all_filenames(tseries):
        stem = stripext(stripext(name) if getext(name) == "gz" else name)
        (dotted if "." in stem else usable).append(name)
    return usable, dotted


def check_layout(home):
    """What keeps ``home`` from being a session folder mrInit can make a session of -- a text
    for the user, ending with :data:`LAYOUT` --, or None. Reads only."""
    def problem(text):
        return f"mrpytools init: {text}\n\n{LAYOUT}"
    if not os.path.isdir(home):
        return problem(f"there is no folder {home}")
    tseries = os.path.join(home, "Raw", "TSeries")
    if not os.path.isdir(tseries):
        return problem(f"{home} has no Raw/TSeries folder")
    if os.path.isfile(os.path.join(home, "mrSession.mat")):
        return None                       # (mrInit takes the scans from mrSession.mat)
    usable, dotted = _image_names(tseries)
    compressed = [n for n in usable if n.lower().endswith(".gz")]
    if compressed:
        # mlrImageGetAllFilenames lists x.nii.gz (when there is no x.nii) and mrInit makes a scan
        # of it, but its time series cannot be read -- cbiReadNiftiHeader: 'No support for
        # zipped NIFTI-1 format' (io/nifti.py the same) --, and the session would name the .gz
        return problem(f"{tseries} holds compressed NIfTI files ({', '.join(compressed)}), "
                       "whose time series mrTools cannot read (MATLAB's cbiReadNifti neither). "
                       "Decompress them there first -- gunzip replaces each x.nii.gz with "
                       "x.nii -- and run mrpytools init again")
    if usable:
        return None
    text = f"there is no NIfTI image in {tseries}"
    if dotted:
        text += (" that mrInit can use: it ignores " + ", ".join(dotted)
                 + " (a '.' in the name other than the extension's)")
    return problem(text)


def _stat(path):
    """What tells whether ``path`` was written: (inode, size, mtime in ns), or None."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def _saved_group(session_file, group_params):
    """(number of scans, name) of the first group of the mrSession.mat written; from the group
    params if the file cannot be read."""
    from ..io import matfile
    from ..io.matfile import as_list, is_empty
    try:
        g = as_list(matfile.loadmat(session_file, variable_names=["groups"])["groups"])[0]
        scans = g.get("scanParams")
        return (0 if is_empty(scans) else len(as_list(scans))), str(g.get("name"))
    except Exception:  # noqa: BLE001  (the line still says what was saved)
        from ..mlab import as_cell_items
        names = as_cell_items((group_params or {}).get("name"))
        return len(names), "Raw"


def _summary(home, before, after, result, error, cancelled):
    """The last line and the exit status."""
    session_file = os.path.join(home, "mrSession.mat")
    saved = after is not None and after != before
    if error is not None:
        if saved:
            return (f"(mrInit) Stopped by an error after saving {session_file} (see the error "
                    "above)"), 1
        if before is not None and after is None:
            # (Yes to 'Overwrite?' moved it to mrSession.old.mat, then the save failed)
            return ("(mrInit) Stopped by an error after moving mrSession.mat to "
                    "mrSession.old.mat: the session has no mrSession.mat now (see the error "
                    "above)"), 1
        return f"(mrInit) Stopped by an error: nothing saved in {home}", 1
    if saved:
        n, group = _saved_group(session_file, result[1] if result else None)
        return (f"(mrInit) Saved {session_file} with {n} scan(s) in group {group}. Open the "
                f"session with: mrpytools gui {shlex.quote(home)}"), 0
    if result is None or result[0] is None or result[1] is None:
        if cancelled:
            return f"(mrInit) Cancelled: nothing saved in {home}", 1
        return f"(mrInit) Nothing saved in {home} (see the messages above)", 1
    if before is not None:
        return f"(mrInit) Nothing saved: {session_file} was kept as it was", 1
    return f"(mrInit) Nothing saved in {home} (see the messages above)", 1


def _sigint_default():
    """SIGINT's default action for the time of mr_init: Ctrl-C in the terminal ends the program
    at once (module docstring). Returns the function that puts the previous handler back (which
    does nothing when no handler could be set -- not the main thread -- or the previous one was
    not set from Python and cannot be named)."""
    try:
        previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    except (ValueError, OSError):         # (signals can be set in the main thread only)
        return lambda: None

    def restore():
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    return restore


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    home = os.path.abspath(os.path.expanduser(args.session))
    trouble = check_layout(home)
    if trouble:
        print(trouble, file=sys.stderr)
        return 1

    # the log (stderr + the log file) and the exception hooks first, as the mrLoadRet window
    # (gui/app.py): mrInit's messages and whatever fails reach the terminal and the log
    from .. import __version__
    from ..core.ui import configure_logging, install_excepthook, log, report_error, use_ui
    try:
        from PySide6 import QtCore, QtWidgets
    except ImportError as e:
        print(f"mrpytools init: the dialogs need PySide6, which cannot be imported ({e}): in the "
              "venv, pip install -e '.[gui]'. Nothing was created or changed.", file=sys.stderr)
        return 1
    log_file = configure_logging()
    restore_hooks = install_excepthook()
    # (from here on whatever happens puts the exception hooks and Qt's message handler back)
    qt_handler, handler_set = None, False
    try:
        from .app import _qt_message_handler
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        app.setApplicationName("mrInit")
        qt_handler = QtCore.qInstallMessageHandler(_qt_message_handler)
        handler_set = True
        log.debug("mrpytools %s mrInit on %s (Python %s, Qt %s); log file %s", __version__,
                  home, sys.version.split()[0], QtCore.qVersion(), log_file)
        from ..core import paramsinfo
        from ..core.mrinit import mr_init
        from .dialogs import QtUI
        session_file = os.path.join(home, "mrSession.mat")
        before = _stat(session_file)
        result = error = None
        paramsinfo.reset_dialog_end()
        with use_ui(QtUI(None)):
            restore_sigint = _sigint_default()
            try:
                result = mr_init(home_dir=home)
            except Exception as e:  # noqa: BLE001  (reported in the error dialog)
                error = e
                report_error(e, "(mrInit)")
            finally:
                restore_sigint()
        cancelled = paramsinfo.last_dialog_end() in (paramsinfo.DIALOG_CANCEL,
                                                     paramsinfo.DIALOG_CLOSED)
        line, status = _summary(home, before, _stat(session_file), result, error, cancelled)
        print(line)
        return status
    finally:
        if handler_set:
            QtCore.qInstallMessageHandler(qt_handler)        # (the one before ours)
        restore_hooks()


if __name__ == "__main__":
    sys.exit(main())
