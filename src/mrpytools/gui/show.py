"""The mrLoadRet window opened from Python code: what MATLAB's ``mrLoadRet`` does when
mrDispOverlay calls it -- ``mr_disp_overlay(map, 1, 2)`` (analysis/dispoverlay.py) opens a main
window on the session, as ``mrpytools gui`` does (gui/app.py), and installs the map there -- and
the wait for that window in a plain script.

* :func:`open_window` -- MATLAB's mrLoadRet / mrOpenWindow('Volume', 'mrLastView.mat'): the
  QApplication made if there is none, the selected plugins loaded with the first window of the
  process (mlrPlugin), a MainWindow on the session open in the process (the current folder's
  when none is open: MATLAB's mrGlobals), restoring mrLastView.mat. Each call opens another
  window (MATLAB's mrLoadRet always does), joining the user interface, graph windows and job
  runner of the windows already open, 30 pixels right of and below the last one. The window is
  read-only when the session is (``mlr.read_only``: a script's ``open_session(folder,
  read_only=True)`` or ``mlr.read_only = True``, a folder closed read-only earlier in the
  process -- core/mlr.py --, or the program's --read-only). A window whose view fails to open
  goes again without ending the session (:func:`_discard_window`).
* :func:`after_open` -- whether the call then returns or waits: analysis/dispoverlay.py
  ``_after_install`` decides, Qt-free, from :func:`loop_running` (Qt's event loop runs already
  -- this code runs inside it: the mrLoadRet program's; never a second loop) and
  ``ipython_state()`` (IPython with %gui qt -- or Jupyter's kernel, whose Qt loop runs between
  cells: ipykernel leaves it when a message arrives, so a cell runs outside it --: return;
  IPython without an event loop: Qt's turned on as %gui qt does, then return; a plain script:
  wait).
* :func:`wait_for_windows` -- the wait: Qt's event loop until no session window is open; Ctrl-C
  in the terminal is File > Quit of the asking window, then KeyboardInterrupt (Ctrl-C again
  stops waiting at once -- except while a modal dialog is open: its own event loop runs until
  it is answered); the rule is analysis/dispoverlay.py ``_Interrupts``. Scripts call
  analysis/dispoverlay.py's ``wait_for_windows`` (no Qt), which comes here.

Closing the last window is mrQuit, as for every main window (gui/mainwindow.py closeEvent:
mrLastView.mat saved unless read-only, the session closed -- a read-only session's folder
remembered, core/mlr.py --, the user interface that was installed before put back -- in IPython
the no-GUI behaviour).
"""

from __future__ import annotations

import signal
import sys
import threading

from PySide6 import QtCore, QtWidgets

from .mainwindow import NEW_WINDOW_OFFSET, MainWindow

__all__ = ["open_window", "after_open", "wait_for_windows", "loop_running", "session_windows",
           "application", "enable_ipython_qt", "install_message_handler"]

#: the selected plugins were loaded by a window this module opened (once per process: plugins
#: register their menu items before the first window builds its menus)
_PLUGINS = {"loaded": False}

#: how often the wait looks whether the windows are still open -- and lets Python run its
#: signal handlers (Ctrl-C), which wait while Qt's C++ event loop runs
_POLL_MS = 150


def application():
    """The QApplication -- the one running (IPython's, the mrLoadRet program's, matplotlib's), or
    a new one named 'mrLoadRet'."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1] or ["mrpytools"])
        app.setApplicationName("mrLoadRet")
    return app


def install_message_handler():
    """Qt's messages into the log, as ``mrpytools gui`` does (gui/app.py): the handler installed;
    returns the function that puts the previous one back (``mrpytools disp-overlay``)."""
    from .app import _qt_message_handler
    application()
    previous = QtCore.qInstallMessageHandler(_qt_message_handler)

    def restore():
        QtCore.qInstallMessageHandler(previous)
    return restore


def session_windows() -> list:
    """The main windows open on the session (the visible MainWindows that show a view)."""
    if QtWidgets.QApplication.instance() is None:
        return []
    return [w for w in QtWidgets.QApplication.topLevelWidgets()
            if isinstance(w, MainWindow) and w.isVisible() and getattr(w, "v", None) is not None]


def loop_running() -> bool:
    """Whether Qt's event loop runs in this thread now -- this code runs inside it: a menu
    command, a timer, a dialog's callback of the mrLoadRet program. (Not a Jupyter cell with
    %gui qt: ipykernel leaves Qt's loop when a message arrives and runs the cell outside it;
    nor an IPython prompt's code: %gui qt runs the loop while the prompt waits for input.)"""
    if QtCore.QCoreApplication.instance() is None:
        return False
    try:
        return QtCore.QThread.currentThread().loopLevel() > 0
    except AttributeError:                  # (a binding without QThread.loopLevel)
        return bool(session_windows()) and not _in_ipython()


def _in_ipython() -> bool:
    from ..analysis.dispoverlay import ipython_state
    return ipython_state() is not None


def open_window(*, read_only=None, last_view="mrLastView.mat"):
    """MATLAB's ``v = mrLoadRet`` (mrLoadRet.m, mrOpenWindow.m): a new mrLoadRet main window on
    the session open in this process -- the current folder's (mrSession.mat there) when none is
    open, as MATLAB's mrGlobals takes it --, restoring ``last_view`` (mrLastView.mat; None: none,
    as Window > New Window). Returns the window (its view: ``window.v``). Raises RuntimeError
    when no session can be opened, or when called outside the main thread (Qt's windows live
    there). A window that fails to open its view goes again -- its view deleted, nothing saved,
    the session left open (:func:`_discard_window`) -- and the error is raised.
    ``read_only``: None takes the session's (``mlr.read_only``)."""
    from ..core.mlr import mlr, mr_globals
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("(mrLoadRet) The mrLoadRet window can only be opened from the main "
                           "thread (Qt's windows live there)")
    if not mlr.is_open:
        mr_globals()                          # the current folder's session (mrGlobals)
        if not mlr.is_open:
            raise RuntimeError("(mrLoadRet) No mrSession.mat found in current directory -- and "
                               "no session is open in this process: open one first "
                               "(open_session(<session folder>))")
    application()
    others = session_windows()
    if not _PLUGINS["loaded"] and not others:
        from ..edit.plugins import load_selected_plugins
        load_selected_plugins()               # mlrPlugin (once: they register menu items)
        _PLUGINS["loaded"] = True
    ro = bool(mlr.read_only) if read_only is None else bool(read_only)
    w = MainWindow(read_only=ro)
    # deleted when it closes, as every main window (gui/app.py, Window > New Window)
    w.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
    if others:
        last = others[-1]
        w.resize(last.size())
        w.move(last.pos() + QtCore.QPoint(NEW_WINDOW_OFFSET, NEW_WINDOW_OFFSET))
    w.show()
    try:
        w.open_view(last_view=last_view)
    except BaseException:
        _discard_window(w)
        raise
    # (drawn when Qt's event loop runs: IPython's between prompts, the wait of a script, the
    #  mrLoadRet program's own)
    w.raise_()
    w.activateWindow()
    return w


def _discard_window(w):
    """A window whose view failed to open (open_window) goes without ending the session: closing
    it would be mrQuit when it is the session's only window -- the session closed under the
    script that opened it, and mrLastView.mat written when the view had been made (only the
    redraw failed). Instead it stops its timers and the job runner it made, leaves the
    application's event filter, the panel model and the user interface of the session's windows
    (the last one out puts back the interface installed before), its views are deleted with the
    session kept (core/view.py delete_view's keep_session), and it is marked closed, so that
    closing it is a no-op (gui/mainwindow.py closeEvent) and Qt deletes it (WA_DeleteOnClose).
    Nothing is saved. Errors on the way are logged, never raised (the open's error is the one
    to see)."""
    from ..core.ui import report_error
    from ..core.view import delete_view
    steps = []
    ui = getattr(w, "_ui", None)
    alone = ui is None or not ui.windows.others(w)
    steps.append(lambda: (w._sync_timer.stop(), w._refresh_timer.stop()))
    steps.append(lambda: w._stop_jobs(everything=alone))
    steps.append(lambda: QtWidgets.QApplication.instance().removeEventFilter(w))
    steps.append(w._end_interrogator)

    def views():
        w.v = None
        for view in w._window_views():
            delete_view(view, keep_session=True)
    steps.append(views)
    steps.append(w._drop_panels)
    steps.append(w._leave_ui)
    for step in steps:
        try:
            step()
        except Exception as e:  # noqa: BLE001  (the window goes anyway)
            report_error(e, "(mrLoadRet: closing the window that failed to open)", quiet=True)
    w._closed = True
    w._closing = False
    try:
        w.close()
    except Exception as e:  # noqa: BLE001
        report_error(e, "(mrLoadRet: closing the window that failed to open)", quiet=True)


def enable_ipython_qt() -> bool:
    """Turn on Qt's event loop in the running IPython -- what ``%gui qt`` does -- so that the
    window stays live while the prompt waits. True when it is on afterwards."""
    from ..analysis.dispoverlay import ipython_state
    mod = sys.modules.get("IPython")
    shell = mod.get_ipython() if mod is not None else None
    if shell is None:
        return False
    try:
        shell.enable_gui("qt")
    except Exception:  # noqa: BLE001  (an IPython that cannot: the call waits instead)
        return False
    return ipython_state() == "qt"


def after_open(window, block=None) -> bool:
    """What ``mr_disp_overlay`` does once its window is open: return at once, or wait until the
    session's windows are closed (analysis/dispoverlay.py ``_after_install``, with this module's
    loop_running, enable_ipython_qt and wait_for_windows). Returns True when it waited (the
    windows are closed then, and the session with them)."""
    from ..analysis import dispoverlay as D
    return D._after_install(sys.modules[__name__], block, opened=True)


def _quit_windows():
    """Ctrl-C: File > Quit of the asking window (one question for the session, its mrLastView.mat,
    every window closed). False when they stay open (a dialog waits, the quit was cancelled)."""
    from ..core.mlr import mlr
    from .dialogs import QtUI
    windows = session_windows()
    if not windows:
        return True
    ui = mlr.ui
    asking = ui.window if isinstance(ui, QtUI) and ui.window in windows else windows[-1]
    try:
        return bool(asking._quit())
    except Exception as e:  # noqa: BLE001  (Ctrl-C again stops the wait)
        print(f"(mrLoadRet) Could not close the windows: {e}", file=sys.stderr)
        return False


def wait_for_windows():
    """Run Qt's event loop until no session window is open (a plain script's wait: matplotlib's
    show()). Ctrl-C in the terminal closes the windows (File > Quit of the asking window); if
    they stay open (a dialog waits for its answer), Ctrl-C again stops the wait -- at once,
    unless a modal dialog is open: its own event loop runs until it is answered, and the wait
    ends then --, the windows left as they are (analysis/dispoverlay.py ``_Interrupts``). After
    a Ctrl-C, KeyboardInterrupt is raised."""
    from ..analysis.dispoverlay import _Interrupts
    application()
    if not session_windows():
        return
    loop = QtCore.QEventLoop()

    def check():
        if not session_windows():
            loop.quit()

    interrupts = _Interrupts(later=lambda f: QtCore.QTimer.singleShot(0, f),
                             quit_windows=_quit_windows, stop=loop.quit,
                             say=lambda text: print(text, file=sys.stderr))
    previous, handler_set = None, False
    if threading.current_thread() is threading.main_thread():
        try:
            previous = signal.signal(signal.SIGINT, interrupts)
            handler_set = True
        except (ValueError, OSError):       # (no signals here)
            handler_set = False
    timer = QtCore.QTimer()
    timer.timeout.connect(check)
    timer.start(_POLL_MS)
    try:
        loop.exec()
    finally:
        timer.stop()
        if handler_set:
            signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
    if interrupts.count:
        raise KeyboardInterrupt
