"""Several mrLoadRet windows on one session (Window > New Window): which window a call is for.

MATLAB opens a figure per view. mrOpenWindow (View/mrOpenWindow.m:19-25) makes a view with newView
and a mrLoadRetGUI figure whose ``handles.viewNum`` names it, and keeps the figure in
``view.figure``; Window > New Window is ``mrOpenWindow('',[])`` (GUI/mrLoadRetGUI.m:1777). What
shows something of a view goes to that view's figure: mlrGuiSet sets the controls of
``guidata(MLR.views{viewNum}.figure)`` and does nothing for a view without one (GUI/mlrGuiSet.m:
15-34), refreshMLRDisplay(viewNum) draws into ``viewGet(v,'figNum')`` (GUI/refreshMLRDisplay.m:
15-20), the GUI branches of viewGet read ``guidata(view.figure)`` (curClippingOverlay,
clippingOverlayList, alpha, overlayMin/Max, colorBlending: View/viewGet.m:3342-3380, 4268-4330,
4374-4382), mrInterrogator keeps ``MLR.interrogator{viewNum}``, getpts picks on the figure. The
session (MLR.session, MLR.groups), the graph window (MLR.graphFigure), the clipboard and the
panel list are shared, and the viewSet cases that change what every view shows -- a group added,
renamed or deleted, scans added or deleted -- call mlrGuiSet for each live view
(View/viewSet.m:225-230, 263-268, 306-330, 640-650, 686-692). Dialogs (questdlg, mrParamsDialog,
...) belong to no figure.

Here the views' windows are the GUI's main windows (gui/mainwindow.py MainWindow), and one user
interface serves all of them while any is open (gui/dialogs.py QtUI, installed as ``mlr.ui``):
:class:`WindowsUI` is its Qt-free part, which routes the calls --

* ``gui_set(view, ...)``, ``refresh_display(viewNum)``, ``update_interrogator(viewNum, name)``,
  ``get_points(view, ...)`` and ``view_gui_state(view)`` go to the window of that view: the one
  its ``figure`` field holds (core/lastview.py mr_open_window stores it before anything is
  restored, as MATLAB does), if that is one of the open windows. A view without one -- a
  script's, a deleted view's, File > Import > Group's temporary view -- has nothing to update and
  reads viewGet's no-GUI branches. Without a view (``None``) they go to the asking window.
* dialogs, warnings and error reports go to *the asking window*, :attr:`WindowsUI.window`: the
  window whose command, redraw or job end is running (:meth:`WindowSet.acting`), else the window
  system's active main window, else the one activated last, else the first one opened -- among
  those that can take a dialog (not disabled: a window floating a dialog is) when there is one.
  A window whose code waits in a nested event loop -- getpts' clicks (MainWindow.pick_points), a
  floating dialog's answer (gui/dialogs.py _exec_floating), a progress bar's or drawnow's
  processEvents -- asks no more for what runs inside that loop (:meth:`WindowSet.suspended`):
  another window's code asks for itself, anything else is asked by the active window.

What runs inside such a nested loop runs *under* the suspended command, half-way through it: a
window is **busy** (:meth:`WindowSet.busy_window`) while its code is on the stack (its command,
redraw or job end -- suspended when another window's code asks) or it says a command of its is
half-way (``in_command()``). Quitting, closing a busy window and the other windows' commands that
change the session refuse while a window is busy (gui/mainwindow.py), and an analysis' end waits
(gui/dialogs.py QtUI._job_can_end) -- MATLAB runs one thing at a time.

A window (anything with these attributes; tests use plain objects) has ``v`` (its view),
``gui_state`` (the widget values viewGet's GUI branches read, a dict), ``schedule_sync()``
(mlrGuiSet: re-read the view into the controls), ``schedule_refresh()`` (refreshMLRDisplay),
``_update_interrogator(viewNum, name)`` and ``pick_points(prompt)`` (getpts), and
``show_message(text)`` (the status bar); optionally ``in_command()`` (a command of the window is
half-way: MainWindow's counted commands, floating dialogs and point picking) and ``isEnabled()``
(Qt's: a disabled window takes no dialog).

What closing does (gui/mainwindow.py MainWindow.closeEvent, docs/differences.md "Window > New
Window"): closing one of several windows deletes its view -- MATLAB's figure DeleteFcn, deleteView
(GUI/mrLoadRetGUI.m:173-178, View/deleteView.m) -- and leaves the session open in the others;
closing the last one is mrQuit (its mrLastView.mat, the session closed); File > Quit is mrQuit
from that window (mrLoadRetGUI.m:1012-1017: ``mrQuit(1,v)``): one question for the session,
that window's view saved as mrLastView.mat, every window closed -- and so is the application's
Quit (the Dock's, logging out, a graph or scene window's File > Quit), from the asking window.
"""

from __future__ import annotations

import contextlib
import functools
import inspect

import numpy as np

from .mlr import mlr
from .ui import UserInterface

__all__ = ["WindowSet", "WindowsUI", "window_view", "window_method"]


def window_method(method):
    """Decorator for a main window's methods: run ``method`` as that window's code (``with
    self._acting():``) -- dialogs, warnings and errors on the way belong to it (core/windows.py
    WindowSet.acting); with several windows open, the one whose command, redraw or callback this
    is.

    The wrapper has the method's own positional parameters when they are fixed (no defaults, no
    ``*args``): PySide6 gives a slot as many of a signal's arguments as the slot's code takes
    (co_argcount), and gives a ``*args`` function none -- Plots > Interrogate Overlay's
    ``triggered(bool)`` reached ``_set_interrogate`` without its ``on`` (TypeError, the action did
    nothing; the user's GUI tests of 2026-11-30). A method with defaults or ``*args`` gets a
    ``*args`` wrapper: call it explicitly, or connect a signal through a lambda that names the
    arguments (``lambda checked=False: self.method(checked)``)."""
    params = list(inspect.signature(method).parameters.values())[1:]          # without self
    fixed = all(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
                for p in params)
    if fixed:
        names = ", ".join(p.name for p in params)
        source = (f"def run(self{', ' if names else ''}{names}):\n"
                  f"    with self._acting():\n"
                  f"        return method(self{', ' if names else ''}{names})\n")
        scope = {"method": method}
        exec(source, scope)                       # noqa: S102 (names from the method's signature)
        run = scope["run"]
    else:
        def run(self, *args, **kwargs):
            with self._acting():
                return method(self, *args, **kwargs)
    return functools.wraps(method)(run)


class _Suspended:
    """A mark on the acting stack (:meth:`WindowSet.suspended`): the code below it waits in a
    nested event loop."""

    __slots__ = ()

    def __repr__(self):
        return "<suspended>"


def _can_ask(window) -> bool:
    """Whether ``window`` can take a dialog: not disabled (Qt's isEnabled; a window without one
    can). A dialog parented to a disabled window is disabled too."""
    enabled = getattr(window, "isEnabled", None)
    if enabled is None:
        return True
    try:
        return bool(enabled())
    except RuntimeError:                # (its Qt object is gone)
        return False


def window_view(view):
    """The :class:`~mrpytools.core.view.View` that ``view`` names -- a View, or a view number
    (``MLR.views{viewNum}``) -- or None (no such view, deleted, or not a view)."""
    if view is None or isinstance(view, (bool, np.bool_, str)):
        return None
    if isinstance(view, (int, float, np.integer, np.floating)):
        if not np.isfinite(view):
            return None
        n = int(view)
        return mlr.views[n - 1] if 1 <= n <= len(mlr.views) else None
    return view if hasattr(view, "s") else None


class WindowSet:
    """The main windows open on the session, in the order they opened, and which of them is
    asking: the window whose code runs (:meth:`acting`; not one whose code waits in a nested
    event loop, :meth:`suspended`), else the window system's active one (given to
    :meth:`current`), else the one activated last (:meth:`activated`), else the first -- one
    that can take a dialog when there is one. Windows are compared by identity. Iterating gives
    a copy of the list (a window may close meanwhile)."""

    def __init__(self, windows=()):
        self._windows: list = []
        self._acting: list = []           # windows whose code runs, and _Suspended marks
        self._last_active = None
        for w in windows:
            self.add(w)

    def __repr__(self):
        return f"<WindowSet of {len(self._windows)}>"

    def __len__(self):
        return len(self._windows)

    def __bool__(self):
        return bool(self._windows)

    def __iter__(self):
        return iter(list(self._windows))

    def __contains__(self, window):
        return window is not None and any(w is window for w in self._windows)

    def add(self, window):
        """``window`` opened (a window already here is not added again)."""
        if window is not None and window not in self:
            self._windows.append(window)

    def remove(self, window):
        """``window`` closed: it is no longer routed to or asking."""
        self._windows = [w for w in self._windows if w is not window]
        if self._last_active is window:
            self._last_active = None

    def others(self, window) -> list:
        """The open windows but ``window``, in the order they opened."""
        return [w for w in self._windows if w is not window]

    def window_of(self, view):
        """The open window showing ``view`` (a View or a view number): its ``figure`` field, when
        that is one of these windows; None for a view without one."""
        v = window_view(view)
        if v is None:
            return None
        try:
            fig = v.s.get("figure")
        except AttributeError:
            return None
        return fig if fig in self else None

    @contextlib.contextmanager
    def acting(self, window):
        """``with windows.acting(w):`` -- the code in the block runs for window ``w`` (a command
        of its menus, its redraw, the end of a job computing for its view): dialogs, warnings
        and errors belong to it. Blocks nest (an event loop inside a command runs another
        window's handler); a window that closed meanwhile is skipped."""
        self._acting.append(window)
        try:
            yield window
        finally:
            self._pop(window)

    @contextlib.contextmanager
    def suspended(self):
        """``with windows.suspended():`` -- around a nested event loop in a window's code
        (getpts' clicks, a floating dialog's answer, a progress bar's or drawnow's
        processEvents). What runs inside the loop runs under that code but not for it: another
        window's handler acts for its own window, anything else (a graph window's, a modeless
        dialog's) is asked by the active window (:meth:`current`) -- not by the waiting window,
        which may be disabled (a floating dialog's) --, while the waiting window stays busy
        (:meth:`busy_window`)."""
        mark = _Suspended()
        self._acting.append(mark)
        try:
            yield
        finally:
            self._pop(mark)

    def _pop(self, entry):
        """Take ``entry`` -- the innermost occurrence -- off the acting stack."""
        for i in range(len(self._acting) - 1, -1, -1):
            if self._acting[i] is entry:
                del self._acting[i]
                break

    def activated(self, window):
        """``window`` became the window system's active window: it asks when nothing else
        says which window does."""
        if window in self:
            self._last_active = window

    def current(self, active=None):
        """The asking window: the innermost :meth:`acting` window still open above the innermost
        :meth:`suspended` mark; else ``active`` (the window system's active main window) if open,
        else the one activated last, else the first opened -- the first of these that can take a
        dialog (not disabled), or the first of them if none can; None without windows."""
        for w in reversed(self._acting):
            if isinstance(w, _Suspended):
                break
            if w in self:
                return w
        candidates = [w for w in (active, self._last_active) if w in self] + self._windows
        for w in candidates:
            if _can_ask(w):
                return w
        return candidates[0] if candidates else None

    def is_busy(self, window) -> bool:
        """Whether the open window ``window`` is in the middle of something that runs other
        code inside a nested event loop: its code is on the acting stack (a command, a redraw or
        a job's end of it -- suspended, when another window's code asks), or it says a command of
        its is half-way (``window.in_command()``: MainWindow's counted commands, a dialog it
        floats, the points it picks). Closing it, quitting and another window's commands that
        change the session would then run under that code (gui/mainwindow.py refuses them)."""
        if window not in self:
            return False
        if any(e is window for e in self._acting):
            return True
        in_command = getattr(window, "in_command", None)
        try:
            return bool(in_command()) if in_command is not None else False
        except RuntimeError:                # (its Qt object is gone)
            return False

    def busy_window(self, exclude=None):
        """The first open window but ``exclude`` that :meth:`is_busy`, or None."""
        return next((w for w in self._windows if w is not exclude and self.is_busy(w)), None)

    def heir(self, window, active=None):
        """The window that goes on when ``window`` closes -- the dialogs it parents are handed to
        it --: ``active`` or the one activated last if that is another open window, else the
        last opened of the others; None when ``window`` is the last one."""
        others = self.others(window)
        if not others:
            return None
        for w in (active, self._last_active):
            if w is not None and w is not window and w in self:
                return w
        return others[-1]


class WindowsUI(UserInterface):
    """The user interface of the session's main windows, without Qt: which window each call
    goes to (module docstring). gui/dialogs.py QtUI adds the Qt dialogs, the graph windows and
    the job runner the windows share; tests use this class with plain window objects.

    ``windows`` is the :class:`WindowSet`; ``previous_ui`` the interface the first window
    replaced as ``mlr.ui`` (the last window to close puts it back)."""

    def __init__(self, window=None):
        super().__init__()
        self.windows = WindowSet([window] if window is not None else [])
        self.previous_ui = None

    def __repr__(self):
        return f"<{type(self).__name__} of {len(self.windows)} window(s)>"

    # -- the windows ---------------------------------------------------------------------------
    def add_window(self, window):
        """A main window opened on the session: calls for its view reach it from now on."""
        self.windows.add(window)

    def remove_window(self, window):
        """A main window closed: calls for its view reach nothing any more."""
        self.windows.remove(window)

    def _active_window(self):
        """The window system's active main window (QtUI asks Qt); None here."""
        return None

    @property
    def window(self):
        """The asking window (:meth:`WindowSet.current`): dialogs are parented to it, warnings
        and errors go to its status bar. None without windows."""
        return self.windows.current(self._active_window())

    def window_of(self, view):
        """The open window showing ``view`` (a View or a view number), or None."""
        return self.windows.window_of(view)

    def busy_window(self, exclude=None):
        """A window in the middle of something that runs other code inside a nested event loop
        (:meth:`WindowSet.busy_window`; ``exclude``: a window not to count), or None."""
        return self.windows.busy_window(exclude)

    def _target(self, view):
        return self.window if view is None else self.windows.window_of(view)

    # -- what goes to the view's window ----------------------------------------------------------
    def gui_set(self, view, param=None, value=None, *args):
        """mlrGuiSet(view, ...): the view's window re-reads its controls (debounced: every
        control is set from the view, gui/logic.py widget_state). Nothing for a view without a
        window (mlrGuiSet's 'Return if no gui')."""
        self._record("gui_set", param, value, *args)
        w = self._target(view)
        if w is not None:
            w.schedule_sync()

    def refresh_display(self, view_num=None):
        """refreshMLRDisplay(viewNum): that view's window redraws (debounced)."""
        self._record("refresh_display", view_num)
        w = self._target(view_num)
        if w is not None:
            w.schedule_refresh()

    def update_interrogator(self, view_num, name):
        """mrInterrogator('updateInterrogator', viewNum, name): that view's window follows the
        current overlay's interrogator (while its Interrogate Overlay is on)."""
        self._record("update_interrogator", view_num, name)
        w = self._target(view_num)
        if w is not None:
            w._update_interrogator(view_num, name)

    def get_points(self, view, prompt="", *, default=None):
        """getpts on the main image of the view's window (its point-picking mode); None --
        nothing picked -- for a view without a window."""
        self._record("get_points", prompt, default=default)
        w = self._target(view)
        if w is None:
            return None
        pts = w.pick_points(prompt)
        return None if pts is None else np.asarray(pts, dtype=float).reshape(-1, 2)

    def view_gui_state(self, view, create=False):
        """MATLAB's ``guidata(view.figure)``: the widget values of the view's window (its
        ``gui_state``); None -- viewGet's no-GUI branches -- for a view without a window. While no
        window is open (a QtUI that only shows graph windows), the interface's own
        ``gui_state``, as :meth:`UserInterface.view_gui_state`."""
        if not self.windows:
            return super().view_gui_state(view, create)
        w = self.windows.window_of(view)
        return getattr(w, "gui_state", None) if w is not None else None
