"""The main windows' user interface: core/ui.py's :class:`UserInterface` for Qt.

questdlg, selectInList, uigetfile/uiputfile, mrParamsDialog (gui/paramsdialog.py), corAnalGUI
(gui/coranaldialog.py), msgbox and mrWaitBar are Qt dialogs parented to the asking window
(mrWaitBar with a Cancel button for an analysis computing in the background, gui/jobs.py);
mlrGuiSet and refreshMLRDisplay schedule the (debounced) resync and redraw of the window that
shows the view; warnings go to the status bar; errors open a dialog with the full traceback
under Details, and their one-line text goes to the status bar. Figures (``show_figure``) are
drawn in graph windows (gui/graphwindow.py), each bound to a :class:`QtFigureHandle`, and 3-D
scenes (``show_scene``) in scene windows (gui/scenewindow.py, vispy), each bound to a
:class:`QtSceneHandle`; ``get_points`` (getpts) is a point-picking mode on the view's main image.

One :class:`QtUI` serves every main window open on the session (Window > New Window): which
window a call goes to is core/windows.py's :class:`~mrpytools.core.windows.WindowsUI` -- a view's
calls to the window that shows it, dialogs to the asking window (the one whose command, redraw or
job end runs, else the active one) --; the graph and scene windows, the error dialog and the job
runner (one analysis at a time) are shared, as MATLAB's MLR.graphFigure is. The first window's
``MainWindow.open_view`` installs it as ``mlr.ui``, the others join it, and the last window's
``closeEvent`` puts back the interface that was there before.

Nested event loops -- a progress bar's processEvents, drawnow, a floating dialog's wait -- run in
``windows.suspended()`` (core/windows.py): what runs inside them is not asked by the waiting
window, which stays busy meanwhile (quitting, closing it and the other windows' session commands
refuse: gui/mainwindow.py). With several windows open the synchronous commands' progress bar is
application-modal (one window: window-modal, a sheet on macOS), so that no other window's menu
runs a command under it.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.paramsinfo import DIALOG_CANCEL, DIALOG_CLOSED, DIALOG_OK, note_dialog_end
from ..core.ui import (FieldCallbacks, FigureHandle, ProgressHandle, SceneHandle, _echo,
                       log_file_path, report_error)
from ..core.windows import WindowsUI
from .paramsdialog import ParamsDialog

__all__ = ["QtUI", "QtProgress", "QtFigureHandle", "QtSceneHandle", "ParamsDialog",
           "request_quit"]

_log = logging.getLogger("mrpytools.gui")
_MAX_TEXT = 1000          # characters of the one-line text shown in an error dialog (all in Details)


def _suspended(ui):
    """``with _suspended(ui):`` around a nested event loop: the interface's windows'
    core/windows.py WindowSet.suspended (nothing for an interface without windows)."""
    suspended = getattr(getattr(ui, "windows", None), "suspended", None)
    return suspended() if suspended is not None else contextlib.nullcontext()


def request_quit():
    """Quit as the application's Quit event does -- the Dock's Quit, logging out, Cmd-Q in a window
    without a Quit item of its own --: the event goes to the application now, and the session's
    main windows answer it with File > Quit of the asking window (MainWindow._application_quit,
    which may refuse or be cancelled); without a main window Qt closes the windows and leaves its
    event loop. The Quit item of the windows that are not main windows (graph and scene windows)."""
    app = QtWidgets.QApplication.instance()
    if app is not None:
        QtCore.QCoreApplication.sendEvent(app, QtCore.QEvent(QtCore.QEvent.Type.Quit))


def default_suffix(filterspec) -> str:
    """The extension a save dialog adds to a name typed without one: that of the first pattern
    of the (first) filter -- 'Wavefront obj (*.obj);;STL (*.stl)' -> 'obj', '*.mat' -> 'mat',
    'Nifti files (*.img *.nii)' -> 'img' --; '' for none ('', '*', '*.*', a name)."""
    first = str(filterspec or "").split(";;")[0]
    m = re.search(r"\(([^)]*)\)", first)
    patterns = (m.group(1) if m else first).split()
    for pat in patterns:
        ext = re.fullmatch(r"\*\.([A-Za-z0-9_]+)", pat.strip())
        if ext:
            return ext.group(1)
    return ""


class QtProgress(ProgressHandle):
    """mrWaitBar as a Qt progress dialog.

    For a computation in the GUI thread (the time-series commands) it is modal and every update
    lets Qt process events so that it repaints -- the window meanwhile ignores its resync/redraw
    timers (MainWindow._run_registered), and the events are processed as a nested event loop of
    the window's command (core/windows.py WindowSet.suspended). Window-modal (on macOS a sheet on
    the window) while one main window is open; application-modal while several are, so that no
    other window's menu runs a command -- Quit, Delete Scan, Delete Group, another Average --
    under this one, half-way through it. For a computation in a worker thread (``background``: an
    analysis' compute stage, core/jobs.py) it is modeless, so the windows stay usable, and
    processes no events itself. ``cancellable``: a Cancel button; pressing it, or closing the
    dialog (QProgressDialog emits ``canceled`` for both), calls :meth:`cancel`, which sets
    ``cancelled`` and calls the on_cancel functions (the job runner cancels its job)."""

    def __init__(self, ui, text, *, cancellable=False, background=False):
        super().__init__(ui, text, cancellable=cancellable, background=background)
        d = QtWidgets.QProgressDialog(self.text, "Cancel" if cancellable else None, 0, 100,
                                      ui.window)
        if background:
            modality = QtCore.Qt.WindowModality.NonModal
        elif len(getattr(ui, "windows", ())) > 1:
            modality = QtCore.Qt.WindowModality.ApplicationModal
        else:
            modality = QtCore.Qt.WindowModality.WindowModal
        d.setWindowModality(modality)
        d.setMinimumDuration(0)
        d.setAutoClose(False)
        d.setAutoReset(False)
        if cancellable:
            # (emitted in the GUI thread; once the bar is closed cancel() does nothing, so the
            # 'canceled' that QProgressDialog emits when _close closes it changes nothing)
            d.canceled.connect(self.cancel)
        self._dlg = d
        if background:
            d.show()

    def _show(self):
        if self.cancelled:          # (Qt has hidden and reset the dialog)
            return
        self._dlg.setLabelText(self.text)
        if self.fraction is not None:
            self._dlg.setValue(int(round(100 * self.fraction)))
        if not self.background:
            with _suspended(self.ui):
                QtWidgets.QApplication.processEvents()

    def _close(self):
        self._dlg.close()
        self._dlg.deleteLater()


class QtFigureHandle(FigureHandle):
    """A figure in a :class:`~mrpytools.gui.graphwindow.GraphWindow` (``window``): drawing
    redraws the window, closing closes it; the window reports clicks, keys and its closing back
    to the handle. The figure's first drawing brings the window to the front; its updates
    (clicks, keys, an animation's frames) do not, so that a controlling dialog stays usable."""

    def __init__(self, ui, spec, name, window):
        super().__init__(ui, spec, name)
        self.window = window
        self._shown = False
        window.handle = self

    def _draw(self, drawnow):
        if self.window is None:
            return
        self.window.show_figure(self.spec, raise_window=not self._shown)
        self._shown = True
        if drawnow:
            with _suspended(self.ui):
                QtWidgets.QApplication.processEvents()

    def _close_window(self):
        w, self.window = self.window, None
        if w is not None and w.handle in (self, None):
            w.handle = None
            w.close()


class QtSceneHandle(SceneHandle):
    """A 3-D scene in a :class:`~mrpytools.gui.scenewindow.SceneWindow` (``window``): drawing
    redraws the window (only what changed), closing closes it; the window reports clicks, moves,
    keys, camera turns and its closing back to the handle. The scene's first drawing brings the
    window to the front; its updates do not, so that the controlling dialog stays usable."""

    def __init__(self, ui, scene, name, window):
        super().__init__(ui, scene, name)
        self.window = window
        self._shown = False
        window.handle = self

    def _draw(self, drawnow):
        if self.window is None:
            return
        self.window.show_scene(self.scene, raise_window=not self._shown)
        self._shown = True
        if drawnow:
            with _suspended(self.ui):
                QtWidgets.QApplication.processEvents()

    def _close_window(self):
        w, self.window = self.window, None
        if w is not None and w.handle in (self, None):
            w.handle = None
            w.close()


class QtUI(WindowsUI):
    """The user interface of the session's main windows (gui/mainwindow.py MainWindow), made
    with the first one (``window``; None: an interface that only shows graph windows, as
    tests/test_gui.py's bare_ui). :attr:`window` is the asking window (core/windows.py), which
    dialogs are parented to; ``gui_state`` is this interface's own widget values, used only
    while it has no window (each window keeps its view's). :attr:`jobs` is the job runner the
    windows share."""

    def __init__(self, window):
        super().__init__(window)
        self.gui_state = {}                 # (no window: logic.update_gui_state keeps it)
        self._error_dialog_open = False
        self._jobs = None

    def _active_window(self):
        """The main window that is active -- or whose dialog is -- in the window system, or
        None (no window of this application active, or a graph window: it has no parent)."""
        w = QtWidgets.QApplication.activeWindow()
        while w is not None:
            if w in self.windows:
                return w
            w = w.parentWidget()
        return None

    # -- the job runner the windows share (gui/jobs.py) ----------------------------------------
    @property
    def jobs(self):
        """The windows' job runner (core/jobs.py, gui/jobs.py): one analysis at a time,
        whichever window started it (MATLAB runs one thing at a time). Made at first use, in
        the GUI thread; the last window to close shuts it down (MainWindow._stop_jobs)."""
        if self._jobs is None:
            from .jobs import QtJobRunner
            self._jobs = QtJobRunner(on_state=self._job_state, can_end=self._job_can_end,
                                     context=self._job_context)
        return self._jobs

    def _job_window(self, task):
        """The window of the view a job computes for (else the asking one)."""
        w = self.windows.window_of(task.view)
        return w if w is not None else self.window

    def _job_state(self, task, state, message):
        """The runner's news (core/jobs.py JobRunner on_state) to every window: each sets its
        menus' enabling (one analysis at a time); the job's window shows the message and, when
        the job ended, resyncs and redraws -- the others resync (a job may add scans to a
        group they show). When the job's window is closing (its job stopped: JobRunner.stop
        from MainWindow.closeEvent) the message goes to the window that goes on instead."""
        own = self._job_window(task)
        told = own
        if getattr(own, "_closing", False):
            told = self.windows.heir(own, self._active_window()) or own
        for w in self.windows:
            try:
                w._job_state(task, state, message if w is told else None, own=w is own)
            except Exception as e:  # noqa: BLE001  (one window's trouble must not stop the rest)
                report_error(e, f"({task.name} job: {state})")

    def _job_can_end(self) -> bool:
        """A job's end -- install, which changes views and the session -- waits while any window
        is half-way through a command or picks points (MainWindow._job_can_end), and while any
        window's code waits in a nested event loop (core/windows.py WindowSet.busy_window: the
        end would run under it)."""
        return (self.windows.busy_window() is None
                and all(w._job_can_end() for w in self.windows))

    def _job_context(self, task):
        """The job's end runs as its view's window's code: its dialogs and messages go there."""
        return self.windows.acting(self._job_window(task))

    # -- messages: UserInterface logs them (to stderr and the log file once configured) --------
    def _show_info(self, msg):
        _echo(str(msg))                     # disp: the command window (stderr; was stdout)

    def _show_warning(self, msg):
        _echo(f"Warning: {msg}")            # mrWarnDlg prints to the command window ...
        show = getattr(self.window, "show_message", None)
        if show is not None:                # ... and the status bar shows it for 8 s
            show(str(msg))

    def _show_error(self, title, text, details):
        """The status-bar line (as before), and a dialog whose Details hold the traceback. One
        dialog at a time: an error while one is open (e.g. a redraw failing behind it) goes to the
        status bar and the log only."""
        _echo(f"Error: {text}\n{details}".rstrip())
        try:
            show = getattr(self.window, "show_message", None)
            if show is not None:
                show(text)
            if self._error_dialog_open:
                return
            self._error_dialog_open = True
            try:
                self._exec_error_dialog(self._error_box(title, text, details))
            finally:
                self._error_dialog_open = False
        except Exception:  # noqa: BLE001  (e.g. the window is being destroyed; the log has it)
            _log.debug("could not show the error report", exc_info=True)

    def _error_box(self, title, text, details):
        box = QtWidgets.QMessageBox(self.window)
        box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
        box.setWindowTitle(str(title or "mrLoadRet"))
        box.setText(text if len(text) <= _MAX_TEXT else text[:_MAX_TEXT] + " ...")
        box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        path = log_file_path()
        box.setInformativeText("Show Details... has the full traceback"
                               + (f"; it is also in {path}." if path else "."))
        if details:
            box.setDetailedText(details)
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Ok)
        return box

    def _exec_error_dialog(self, box):
        """Show the error dialog modally (tests replace this so that it does not block)."""
        try:
            return box.exec()
        finally:
            box.deleteLater()

    # -- questions -----------------------------------------------------------------------------
    def ask_question(self, question, choices, default=None):
        """questdlg: a message box with one button per choice (``default`` preselected)."""
        box = QtWidgets.QMessageBox(self.window)
        box.setText(str(question))
        buttons = {box.addButton(str(c), QtWidgets.QMessageBox.ButtonRole.AcceptRole): c
                   for c in choices}
        for b, c in buttons.items():
            if c == default:
                box.setDefaultButton(b)
        box.exec()
        return buttons.get(box.clickedButton(), default)

    def select_from_list(self, title, items, preselected=None, *, default=None):
        """selectInList: a multi-selection list; the 1-based numbers chosen, or None (Cancel /
        Esc, the window's close button, or OK with nothing chosen). How it ended is noted
        (core/paramsinfo.py note_dialog_end), since MATLAB's buttondlg tells Cancel (0 x 0) from
        the close button (0 x 1): glmAnalysisGUI goes back for the one and gives up for the
        other (analysis/glmv2/dialogs.py)."""
        dlg = _ListDialog(self.window)
        dlg.setWindowTitle(str(title))
        lay = QtWidgets.QVBoxLayout(dlg)
        lst = QtWidgets.QListWidget()
        lst.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        lst.addItems([str(x) for x in items])
        for i in preselected or []:
            if 1 <= i <= lst.count():
                lst.item(i - 1).setSelected(True)
        lay.addWidget(lst)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return sorted(lst.row(it) + 1 for it in lst.selectedItems()) or None

    def get_file(self, title, start_path=None, filterspec=None, *, multi_select=False,
                 default=None):
        """uigetfile (MATLAB's filterspec is not translated into a Qt filter)."""
        start = os.path.expanduser(str(start_path or ""))      # (a preference may hold '~/...')
        if multi_select:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self.window, str(title), start)
            return paths or None
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.window, str(title), start)
        return path or None

    def put_file(self, title, start_path=None, filterspec=None, *, default=None):
        """uiputfile: the save dialog, its default suffix the extension of the filter chosen
        (the first pattern of ``filterspec``, then of the filter the user picks: Export
        surface's 'Wavefront obj (*.obj);;STL (*.stl)' gives 'obj', or 'stl'). A name typed
        without an extension then gets it before the dialog asks whether to overwrite the file
        -- Qt's own (non-native) dialog would otherwise check '<name>' while the caller writes
        '<name>.obj' over a file nobody was asked about."""
        dlg = self._save_dialog(title, start_path, filterspec)
        try:
            if not self._exec_save_dialog(dlg):
                return None
            files = dlg.selectedFiles()
            return files[0] if files and files[0] else None
        finally:
            dlg.deleteLater()

    def _save_dialog(self, title, start_path=None, filterspec=None):
        """The QFileDialog put_file shows (separate so that tests can look at it): in the folder
        of ``start_path``, its file name proposed when it names a file."""
        dlg = QtWidgets.QFileDialog(self.window, str(title), "", str(filterspec or ""))
        dlg.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dlg.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
        start = os.path.expanduser(str(start_path or ""))      # (a preference may hold '~/...')
        if start and os.path.isdir(start):
            dlg.setDirectory(start)
        elif start:
            folder, name = os.path.split(start)
            if folder:
                dlg.setDirectory(folder)
            if name:
                dlg.selectFile(name)
        dlg.setDefaultSuffix(default_suffix(filterspec))
        dlg.filterSelected.connect(lambda f, d=dlg: d.setDefaultSuffix(default_suffix(f)))
        return dlg

    def _exec_save_dialog(self, dlg) -> bool:
        """Show the save dialog modally: True when a file was chosen (tests replace this)."""
        return bool(dlg.exec())

    def get_directory(self, title, start_path=None, *, default=None):
        """uigetdir."""
        path = QtWidgets.QFileDialog.getExistingDirectory(self.window, str(title),
                                                          os.path.expanduser(str(start_path or "")))
        return path or None

    def params_dialog(self, title, params_info, defaults=None, *, callback=None, callback_arg=None,
                      ok_callback=None, cancel_callback=None, modal=None, replace=None):
        """mrParamsDialog: modal (the values, or None) unless a callback is given; then modeless,
        returning the dialog, with the edits applied through the callbacks. ``replace``: an open
        modeless dialog this one takes the place of -- the new one opens where it is, then it is
        closed (its cancel_callback runs). Fields with their own callback in the paramsInfo
        have it called when they change (core/ui.py FieldCallbacks); a modal dialog with such
        fields floats beside the main window, which is disabled until it closes
        (:func:`_exec_floating`)."""
        if modal is None:
            modal = callback is None
        fields = FieldCallbacks(params_info, defaults)
        if fields:
            callback = _with_fields(callback, fields)
        dlg = ParamsDialog(title, params_info, defaults or {}, self.window, callback=callback,
                           callback_arg=callback_arg, ok_callback=ok_callback,
                           cancel_callback=cancel_callback, modal=modal)
        if fields:
            _track_set_values(dlg, fields)
        if modal:
            code = _exec_floating(dlg, self.window, self) if fields else dlg.exec()
            return dlg.values() if code == QtWidgets.QDialog.DialogCode.Accepted else None
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        old = _live_widget(replace)
        if old is not None:
            dlg.move(old.pos())
        dlg.show()
        if old is not None:
            old.close()
        return dlg

    def ask_params(self, title, params_info, default=None):
        """The old ``mlr.ask(title, paramsInfo, default)``: ``default`` updated with the values.
        Fields with their own callback have it called when they change (a preview beside the
        dialog follows its choices: the Import surface / Import flat dialogs, which then float
        beside the disabled main window, :func:`_exec_floating`)."""
        seed = default if isinstance(default, dict) else {}
        fields = FieldCallbacks(params_info, seed)
        dlg = ParamsDialog(title, params_info, seed, self.window,
                           callback=fields if fields else None)
        if fields:
            _track_set_values(dlg, fields)
            code = _exec_floating(dlg, self.window, self)
        else:
            code = dlg.exec()
        if code != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        out = dict(seed)
        out.update(dlg.values())
        return out

    def params_set(self, values):
        """mrParamsSet: show ``values`` in the parameter dialog whose callback is running (a push
        button's, a field's or the dialog's own: gui/paramsdialog.py active_dialog), without
        calling a callback; names it does not have are ignored. With no such dialog nothing
        happens (MATLAB's mrParamsSet needs an open dialog)."""
        from .paramsdialog import active_dialog
        dlg = active_dialog()
        if dlg is not None:
            dlg.set_values(dict(values))

    def coranal_dialog(self, group_name, params):
        """corAnalGUI: the per-scan table; returns the reconciled params or None."""
        from ..core.view import view_get
        from .coranaldialog import CorAnalDialog
        v = getattr(self.window, "v", None)
        n = int(np.size(params.recompute))
        try:
            g = view_get(v, "groupNum", group_name)
            descs = [str(view_get(v, "description", i, g)) for i in range(1, n + 1)]
        except Exception as e:  # noqa: BLE001  (the table works without the descriptions)
            report_error(e, "(corAnalGUI scan descriptions)", quiet=True)
            descs = []
        dlg = CorAnalDialog(group_name, params, descs, self.window)
        return dlg.params() if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted else None

    def average_gui(self, model):
        """averageTSeriesGUI: its figure (gui/mcdialogs.py) over ``model``, modal; True for OK."""
        from .mcdialogs import AverageTSeriesDialog
        dlg = AverageTSeriesDialog(model, self.window)
        try:
            return dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted
        finally:
            dlg.deleteLater()

    # -- progress and the window ---------------------------------------------------------------
    def progress(self, text, *, cancellable=False, background=False):
        return QtProgress(self, text, cancellable=cancellable, background=background)

    # (gui_set, refresh_display, update_interrogator, get_points: core/windows.py WindowsUI --
    #  the window of the view; nothing without one)

    def drawnow(self):
        """MATLAB's drawnow: paint what is pending now (the picked line), processing no user
        input -- the window's resync and redraw timers do nothing while a command runs
        (MainWindow.sync/refresh), and a background job's end waits for the command
        (gui/jobs.py can_end)."""
        self._record("drawnow")
        with _suspended(self):
            QtWidgets.QApplication.processEvents(
                QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def _set_wait_cursor(self, on):
        if on:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            with _suspended(self):
                QtWidgets.QApplication.processEvents(            # (shows it at once)
                    QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    # -- figures, points on the image, messages ------------------------------------------------
    def _new_figure(self, spec, name, reuse):
        """A graph window for the figure: the reused figure's window, or a new one."""
        window = getattr(reuse, "window", None) if reuse is not None else None
        if window is not None:
            reuse.window = None                 # the window now shows the new figure
        else:
            window = self._make_window()
        return QtFigureHandle(self, spec, name, window)

    def _make_window(self):
        try:
            from .graphwindow import GraphWindow
        except ImportError as e:      # pyqtgraph missing
            raise RuntimeError("Graph windows need pyqtgraph: pip install -e '.[gui]'") from e
        return GraphWindow()

    def figure_windows(self) -> list:
        """The graph windows of the figures open now (graph windows first, then named ones)."""
        handles = [h for h in self._graph_figures if not h.closed]
        handles += [h for h in self._named_figures.values() if not h.closed]
        return [h.window for h in handles if getattr(h, "window", None) is not None]

    def close_figures(self):
        """Close every viewer (plot/viewers.py: its dialog and window), every figure window and
        every scene window (the main window closes; the viewers' modeless dialogs, its children,
        would otherwise be destroyed with it without telling the viewers)."""
        from ..plot.viewers import close_viewers
        try:
            close_viewers()
        except Exception as e:  # noqa: BLE001  (the window closes anyway)
            report_error(e, "(closing the flat/surface viewers)", quiet=True)
        for h in [h for h in self._graph_figures] + list(self._named_figures.values()):
            h.close()
        self.close_scenes()

    # -- 3-D scenes (plot/scene3d.py) -----------------------------------------------------------
    draws = True

    def _new_scene(self, scene, name, reuse):
        """A scene window for the scene: the reused scene's window, or a new one."""
        window = getattr(reuse, "window", None) if reuse is not None else None
        if window is not None:
            reuse.window = None                 # the window now shows the new scene
        else:
            window = self._make_scene_window()
        return QtSceneHandle(self, scene, name, window)

    def _make_scene_window(self):
        from .scenewindow import SceneWindow
        return SceneWindow()

    def scene_windows(self) -> list:
        """The windows of the scenes open now."""
        return [h.window for h in self._scenes
                if not h.closed and getattr(h, "window", None) is not None]

    def _show_info_dialog(self, title, text):
        """msgbox: an information message box (its text selectable)."""
        self._exec_info_dialog(self._info_box(title, text))

    def _info_box(self, title, text):
        box = QtWidgets.QMessageBox(self.window)
        box.setIcon(QtWidgets.QMessageBox.Icon.Information)
        box.setWindowTitle(str(title or "mrLoadRet"))
        box.setText(str(title or ""))
        box.setInformativeText(text)
        box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Ok)
        return box

    def _show_info_box(self, title, text):
        """msgbox without 'modal': the same box, shown without waiting for its OK (the command
        goes on; the box closes with its OK). Kept referenced while it is open."""
        box = self._info_box(title, text)
        box.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._info_boxes = [b for b in getattr(self, "_info_boxes", []) if _live_widget(b)]
        self._info_boxes.append(box)
        box.show()
        return box

    def _exec_info_dialog(self, box):
        """Show the information dialog modally (tests replace this so that it does not block)."""
        try:
            return box.exec()
        finally:
            box.deleteLater()

    def _show_text_window(self, title, text):
        """A modeless window with ``text`` in a fixed-width font, selectable (what MATLAB prints
        in its command window, e.g. mlrDisplayEPI's nifti header)."""
        win = QtWidgets.QDialog(self.window)
        win.setWindowTitle(str(title or "mrLoadRet"))
        win.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        lay = QtWidgets.QVBoxLayout(win)
        edit = QtWidgets.QPlainTextEdit()
        edit.setReadOnly(True)
        edit.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        edit.setFont(font)
        edit.setPlainText(text)
        lay.addWidget(edit)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(win.close)
        lay.addWidget(bb)
        width = max((len(line) for line in text.splitlines()), default=40)
        metrics = QtGui.QFontMetrics(font)
        win.resize(min(1000, metrics.horizontalAdvance("x") * (width + 6) + 40),
                   min(700, metrics.lineSpacing() * (text.count("\n") + 4) + 80))
        self._text_windows = [w for w in getattr(self, "_text_windows", []) if _live_widget(w)]
        self._text_windows.append(win)          # (kept referenced while it is open)
        win.show()
        return win


def _live_widget(w):
    """``w`` if it is a Qt widget whose C++ object still exists, else None (a dialog closed with
    WA_DeleteOnClose is deleted under its Python wrapper)."""
    if w is None:
        return None
    try:
        from shiboken6 import isValid
        return w if isValid(w) else None
    except ImportError:                 # (shiboken6 comes with PySide6)
        try:
            w.objectName()
            return w
        except RuntimeError:
            return None


class _ListDialog(QtWidgets.QDialog):
    """selectInList's dialog (QtUI.select_from_list): notes how it ended -- OK, Cancel / Esc
    (QDialog's Esc calls reject), or the window's close button -- through core/paramsinfo.py
    note_dialog_end, as gui/paramsdialog.py's ParamsDialog does."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._finished = False
        self._closing = False             # closed with the window's close button

    def accept(self):
        if not self._finished:
            self._finished = True
            note_dialog_end(DIALOG_OK)
        super().accept()

    def reject(self):
        if not self._finished:
            self._finished = True
            note_dialog_end(DIALOG_CLOSED if self._closing else DIALOG_CANCEL)
        super().reject()

    def closeEvent(self, event):  # noqa: N802
        if not self._finished:
            self._closing = True          # (buttondlg's close button: a 0 x 1 answer)
            self.reject()
        event.accept()


def _with_fields(callback, fields):
    """The dialog's callback followed by its fields' own (mrParamsDialog's order)."""
    def both(values, *arg):
        if callback is not None:
            callback(values, *arg)
        fields(values)
    return both


def _track_set_values(dlg, fields):
    """mrParamsSet changes values without a callback: the field callbacks must not take them for
    edits at the next one."""
    plain = dlg.set_values

    def set_values(values):
        plain(values)
        fields.seen(dlg.values())
    dlg.set_values = set_values


class _RefuseClose(QtCore.QObject):
    """Event filter: the main window may not close while a floating dialog waits for its answer
    (a disabled window still gets the window system's close request); its status bar says so."""

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() == QtCore.QEvent.Type.Close:
            event.ignore()
            show = getattr(obj, "show_message", None)
            if show is not None:
                show("Close stopped: answer the dialog first")
            return True
        return False


def _exec_floating(dlg, window, ui=None):
    """Run ``dlg`` -- a dialog whose fields drive a window beside it (an import's 3-D preview) --
    as MATLAB's modal mrParamsDialog (uiwait) runs: the call waits for the answer, and the
    preview can still be turned with the mouse. The dialog is not Qt-modal: on macOS a
    window-modal dialog is a sheet fixed to the main window (it cannot be moved off the preview,
    which may end up behind it), and an application-modal one would block the preview too.
    Instead the main window is disabled until the dialog closes (the dialog, its child, is
    enabled explicitly; the scene windows have no parent and stay usable) and refuses to close,
    and the call waits in a local event loop, as MainWindow.pick_points does -- suspended on
    ``ui``'s windows (core/windows.py WindowSet.suspended: what runs in the loop is not asked by
    the disabled window; the window stays busy, so quitting and the other windows' session
    commands refuse meanwhile). The window counts as running a command (``_commands_running``):
    it neither resyncs nor redraws, and a background job's end waits (gui/jobs.py can_end) as it
    waits for a modal dialog. Returns the dialog's result code (Rejected if the dialog was
    destroyed)."""
    window = _live_widget(window) if isinstance(window, QtWidgets.QWidget) else None
    loop = QtCore.QEventLoop()
    dlg.finished.connect(loop.quit)
    dlg.destroyed.connect(loop.quit)
    counted = window is not None and isinstance(getattr(window, "_commands_running", None), int)
    disabled = window is not None and window.isEnabled()
    refuse = _RefuseClose()
    if counted:
        window._commands_running += 1
    try:
        if window is not None:
            window.installEventFilter(refuse)
        if disabled:
            window.setEnabled(False)
        dlg.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        dlg.setEnabled(True)            # (a window may be enabled while its parent is not)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        with _suspended(ui):
            loop.exec()
    finally:
        window = _live_widget(window)
        if window is not None:
            window.removeEventFilter(refuse)
            if disabled:
                window.setEnabled(True)
            if counted:
                window._commands_running -= 1
    live = _live_widget(dlg)
    return live.result() if live is not None else QtWidgets.QDialog.DialogCode.Rejected
