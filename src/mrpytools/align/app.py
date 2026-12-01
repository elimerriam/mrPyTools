"""Start mrAlign: ``python -m mrpytools.align [--read-only] [destination] [source]`` (also
``mrpytools align ...``).

MATLAB's mrAlign takes no argument: the window opens empty (title 'mrAlignGUI') and File > Load
Destination (volume) / Load Source (inplane) ask for the files. Here the two optional arguments
are loaded as those menu items load a file (align/fileops.py load_vol / load_inplane with the
path given: a 4-D file still asks for its frame), destination first. ``--read-only`` sets
``state.read_only``: every command that writes an alignment, header, image or session file
refuses with a warning (File > Quit still saves the window's position in ~/.mrDefaults.mat, as
the main window's --read-only does).

The window (gui/alignwindow.py) opens where the figloc preference 'mrAlignGUI' puts it
(mrGetFigLoc -- MATLAB's figure Position in characters, the .fig's Units, converted with
MATLAB's character in pixels: align/runner.py MATLAB_CHAR_SIZE, an assumption until measured on
the user's Mac --, else the .fig's own Position; at least as large as its controls need), with
the log and the exception hooks of the mrLoadRet window (gui/app.py): every error reaches the log
(~/Library/Logs/mrpytools/mrpytools.log on macOS) and an error dialog with its traceback. The
application ends when the window closes (its close button, or File > Quit).
"""

from __future__ import annotations

import argparse
import os
import sys

__all__ = ["main"]


def _parser():
    p = argparse.ArgumentParser(
        prog="python -m mrpytools.align",
        description="mrAlign (mrpytools): align a source (inplane) anatomy to a destination "
                    "(volume) anatomy")
    p.add_argument("destination", nargs="?", default=None,
                   help="destination (volume) NIfTI file, loaded as File > Load Destination "
                        "(volume) would")
    p.add_argument("source", nargs="?", default=None,
                   help="source (inplane) NIfTI file, loaded as File > Load Source (inplane) "
                        "would")
    p.add_argument("--read-only", action="store_true",
                   help="every command that writes a file (alignments, NIfTI headers, images, "
                        "mrLoadRet sessions) refuses; Quit still saves the window position in "
                        "~/.mrDefaults.mat")
    return p


def _exec(app) -> int:
    """The application's event loop (tests replace this)."""
    return app.exec()


def main(argv=None) -> int:
    p = _parser()
    args = p.parse_args(argv)
    paths = []
    for what, path in (("destination", args.destination), ("source", args.source)):
        if path is None:
            continue
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(path):
            print(f"mrAlign: no {what} file {path}", file=sys.stderr)
            return 1
        paths.append((what, path))

    # the log (stderr + the log file) and the exception hooks first, so that whatever fails from
    # here on is reported with its traceback
    from .. import __version__, mlab
    from ..core.ui import configure_logging, install_excepthook, log
    from .state import MRALIGN_VERSION
    log_file = configure_logging()
    restore_hooks = install_excepthook()

    from PySide6 import QtCore, QtWidgets
    from ..gui.app import _qt_message_handler
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("mrAlign")
    QtCore.qInstallMessageHandler(_qt_message_handler)
    log.debug("mrpytools %s mrAlign (Python %s, Qt %s); log file %s", __version__,
              sys.version.split()[0], QtCore.qVersion(), log_file)
    try:
        from ..gui.alignwindow import AlignWindow
        log.info("mrAlign (version %s)", mlab.num2str(MRALIGN_VERSION))   # (mrAlign.m's disp)
        win = AlignWindow(read_only=args.read_only)
        # deleted when it closes: the application then ends (its last window)
        win.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        win.place()
        win.show()
        for what, path in paths:
            (win.load_destination if what == "destination" else win.load_source)(path)
        return _exec(app)
    finally:
        QtCore.qInstallMessageHandler(None)
        restore_hooks()


if __name__ == "__main__":
    sys.exit(main())
