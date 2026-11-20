"""Start the mrLoadRet window: ``python -m mrpytools.gui [session] [--read-only]``."""

from __future__ import annotations

import argparse
import os
import sys

__all__ = ["main"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m mrpytools.gui",
                                description="mrLoadRet main window (mrpytools)")
    p.add_argument("session", nargs="?", default=".", help="session directory (with mrSession.mat)")
    p.add_argument("--read-only", action="store_true",
                   help="do not save mrLastView.mat when the window is closed")
    args = p.parse_args(argv)
    home = os.path.abspath(os.path.expanduser(args.session))
    if not os.path.isfile(os.path.join(home, "mrSession.mat")):
        print(f"No mrSession.mat in {home}", file=sys.stderr)
        return 1

    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("mrLoadRet")

    from ..core.mlr import open_session
    from .mainwindow import MainWindow
    os.chdir(home)                      # mrLoadRet runs in the session directory
    open_session(home)
    win = MainWindow(read_only=args.read_only)
    win.show()
    win.open_view()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
