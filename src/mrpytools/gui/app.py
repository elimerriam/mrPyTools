"""Start the mrLoadRet window: ``python -m mrpytools.gui [session] [--read-only]``.

The first window restores mrLastView.mat; Window > New Window opens more windows on the same
session (gui/mainwindow.py MainWindow._new_window, each with a view of its own, sharing one
user interface: core/windows.py). The application ends when the last window closes -- closing
it, File > Quit in any window, or the application's Quit (the Dock's, logging out: File > Quit of
the asking window) is mrQuit (mrLastView.mat saved unless --read-only). Every main window is
deleted when it closes (WA_DeleteOnClose): the first one too, which another window may outlive.

``--read-only``: nothing is written into the session (core/mlr.py ``mlr.read_only``, for the
whole process): every command that would write -- the analyses, motion compensation, Average,
Concatenate, the imports that add scans, Edit > Scan's and Edit > Group's writers, the File
menu's Save items, makeFlat, ... -- refuses before it runs, with a message in the status bar, and
mrLastView.mat is not saved; files the user names outside the session's folder (the exports)
are still written.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

__all__ = ["main"]

_qt_log = logging.getLogger("mrpytools.qt")


def _qt_message_handler(mode, context, message):
    """Qt's own messages (qWarning, qCritical, ...) into the log instead of bare stderr lines, so
    the log file has them next to our errors. Warnings and worse still reach stderr through the
    console handler."""
    try:
        from PySide6 import QtCore
        level = {QtCore.QtMsgType.QtDebugMsg: logging.DEBUG,
                 QtCore.QtMsgType.QtInfoMsg: logging.INFO,
                 QtCore.QtMsgType.QtWarningMsg: logging.WARNING,
                 QtCore.QtMsgType.QtCriticalMsg: logging.ERROR,
                 QtCore.QtMsgType.QtFatalMsg: logging.CRITICAL}.get(mode, logging.WARNING)
        _qt_log.log(level, "Qt: %s", message)
    except Exception:  # noqa: BLE001  (never raise into Qt, e.g. during interpreter shutdown)
        pass


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m mrpytools.gui",
                                description="mrLoadRet main window (mrpytools)")
    p.add_argument("session", nargs="?", default=".", help="session directory (with mrSession.mat)")
    p.add_argument("--read-only", action="store_true",
                   help="write nothing into the session: the commands that would write (the "
                        "analyses, motion compensation, Average, Concatenate, the imports that "
                        "add scans, the Save items, ...) refuse with a message in the status "
                        "bar, and mrLastView.mat is not saved when the last window is closed (or "
                        "File > Quit); the windows Window > New Window opens are read-only too")
    args = p.parse_args(argv)
    home = os.path.abspath(os.path.expanduser(args.session))
    if not os.path.isfile(os.path.join(home, "mrSession.mat")):
        import shlex
        print(f"No mrSession.mat in {home}\nTo create a session from the NIfTI files in "
              f"{os.path.join(home, 'Raw', 'TSeries')}: mrpytools init {shlex.quote(home)}",
              file=sys.stderr)
        return 1

    # the log (stderr + ~/Library/Logs/mrpytools/mrpytools.log) and the exception hooks first, so
    # that whatever fails from here on is reported with its traceback
    from .. import __version__
    from ..core.ui import configure_logging, install_excepthook, log
    log_file = configure_logging()
    restore_hooks = install_excepthook()

    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("mrLoadRet")
    QtCore.qInstallMessageHandler(_qt_message_handler)
    log.debug("mrpytools %s GUI on %s (Python %s, Qt %s); log file %s", __version__, home,
              sys.version.split()[0], QtCore.qVersion(), log_file)

    from ..core.mlr import mlr, open_session
    from ..edit.plugins import load_selected_plugins
    from .mainwindow import MainWindow
    # mlrPlugin(v): the plugins selected in the selectedPlugins preference (Edit > Select
    # Plugins) register their menu items and interrogators before the window builds its menus
    # (a change of plugins needs a restart, as in MATLAB); one that fails is reported and left out
    load_selected_plugins()
    os.chdir(home)                      # mrLoadRet runs in the session directory
    open_session(home)
    # --read-only: the session is read-only from now on, for every window (the window sets it
    # too when it opens its view)
    mlr.read_only = bool(args.read_only)
    win = MainWindow(read_only=args.read_only)
    # deleted when it closes, as the windows New Window opens: closed while another window stays
    # open, it would otherwise only be hidden, keeping its 3-D scene, image and GPU buffers
    win.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
    win.show()
    win.open_view()
    try:
        return app.exec()
    finally:
        QtCore.qInstallMessageHandler(None)
        restore_hooks()


if __name__ == "__main__":
    sys.exit(main())
