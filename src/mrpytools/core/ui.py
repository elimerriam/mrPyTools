"""User-interface services: everything the core asks of a user, behind one interface.

mrLoadRet talks to its user through a handful of MATLAB functions -- ``disp``, ``mrWarnDlg``,
``mrErrorDlg``, ``questdlg``/``askuser``, ``selectInList``, ``uigetfile``/``uiputfile``,
``mrParamsDialog``, ``mrWaitBar``, ``mlrGuiSet``, ``refreshMLRDisplay``,
``mrInterrogator('updateInterrogator')``, the analysis GUIs, and the figures plots draw into
(``selectGraphWin``, ``mlrSmartfig``, ``getpts`` on the main image) -- each of which does
something else when no GUI is up. Here they are the methods of one :class:`UserInterface`, and
the one in use is ``mlr.ui`` (core/mlr.py):

* :class:`UserInterface` itself is the behaviour without a GUI: MATLAB's no-GUI branches, i.e.
  what the port did before this module existed (dialogs answer with their defaults, warnings are
  ``warnings.warn``, disp messages go nowhere but the log, figures are kept but not drawn);
* :class:`HeadlessUI` is the same and records every call, for tests (tests/conftest.py gives
  every test a fresh one);
* ``gui.dialogs.QtUI`` is the main windows': Qt dialogs, the windows' sync/redraw, error dialogs,
  graph windows -- one for every window open on the session (Window > New Window), its
  Qt-free part core/windows.py ``WindowsUI``: a view's calls go to its own window.

Install one with ``mlr.install_ui(ui)`` (which returns the previous one) or ``with use_ui(ui):``.
The old hooks ``mlr.warn``, ``mlr.disp``, ``mlr.ask``, ``mlr.params_dialog``, ``mlr.progress``,
``mlr.gui_set``, ``mlr.refresh_display``, ``mlr.update_interrogator``, ``mlr.gui_state`` and the
analysis-dialog hooks keep their call signatures and forward to ``mlr.ui``. New code should call
the explicit methods (``mlr.ui.select_from_list(...)`` rather than ``mlr.ask(title, {'dialog':
'selectInList', ...})``).

Figures: a plot builds a :class:`~mrpytools.plot.figure.FigureSpec` and shows it with
``handle = mlr.ui.show_figure(spec)`` -- the graph window as selectGraphWin picks it, or a named
window that persists (``name='mlrDisplayEPI'``, as mlrSmartfig). The :class:`FigureHandle` shows
another spec in the same window (``update``), closes it (``close``) and calls back when the
figure goes (``on_close``); the spec's click and key handlers run when the user clicks or types
in the window (``click`` / ``key``, which tests call directly). Text that MATLAB prints for the
user to read as a block (mlrDisplayEPI's nifti header) goes to ``text_window``.

3-D scenes: a viewer builds a :class:`~mrpytools.plot.scene3d.Scene` (meshes, lines, points,
image planes, a MATLAB view/camup camera) and shows it with ``handle = mlr.ui.show_scene(scene,
name=...)``; the :class:`SceneHandle` works as a FigureHandle does (``update``, ``close``,
``on_close``, and ``click`` / ``move`` / ``key`` / ``camera_moved`` for the scene's handlers).
``ui.draws`` tells whether anything is drawn at all (QtUI: True).

Logging: every message also goes to the ``"mrpytools"`` logger -- disp at INFO, warnings at
WARNING, errors at ERROR with the full traceback. :func:`configure_logging` (the GUI calls it at
start-up) sends that log to stderr and to a per-user log file; without it the package logs
nowhere (mrpytools/__init__.py attaches a NullHandler), so scripts see what they always saw.
:func:`report_error` is what the GUI's ``except Exception`` handlers call.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import logging.handlers
import os
import sys
import threading
import traceback
import warnings

__all__ = ["UserInterface", "HeadlessUI", "ProgressHandle", "FigureHandle", "SceneHandle",
           "FieldCallbacks", "UICall", "ReportedError", "use_ui", "report_error", "format_error",
           "configure_logging", "reset_logging", "default_log_file", "log_file_path",
           "install_excepthook", "log"]

log = logging.getLogger("mrpytools")

UICall = collections.namedtuple("UICall", "name args kwargs")
UICall.__doc__ = "One call recorded by HeadlessUI: the service's name, its arguments."
ReportedError = collections.namedtuple("ReportedError", "text details title")
ReportedError.__doc__ = "An error HeadlessUI was asked to show: the one-line text, the traceback."

# Frames skipped when a warning or an error report is attributed to the code that raised it:
# this module, and the forwarding shims of core/mlr.py (MLRState._ui_*).
_UI_FILE = __file__
_MLR_FILE = os.path.join(os.path.dirname(__file__), "mlr.py")


def _is_internal(code) -> bool:
    return code.co_filename == _UI_FILE or (code.co_filename == _MLR_FILE
                                            and code.co_name.startswith("_ui_"))


def _outside_frame():
    """The innermost frame of the caller's stack that is not part of this machinery."""
    f = sys._getframe(1)
    while f is not None and _is_internal(f.f_code):
        f = f.f_back
    return f


def _warn_stacklevel() -> int:
    """``warnings.warn`` stacklevel, for a call made from this module, that names the caller of
    the function that called ``mlr.warn`` / ``ui.warn`` -- the line the old hook (a lambda doing
    ``warnings.warn(msg, stacklevel=3)``) attributed warnings to, so that what scripts print and
    which repeats the warnings filter suppresses stay the same."""
    f = sys._getframe(1)            # the frame that calls warnings.warn = stacklevel 1
    level = 1
    while f is not None and _is_internal(f.f_code):
        f = f.f_back
        level += 1
    return level + 1


# ==============================================================================================
# the interface
# ==============================================================================================
class ProgressHandle:
    """A progress bar (the handle mrWaitBar returns), from :meth:`UserInterface.progress`.

    ``update(fraction, text)`` moves it (fraction 0..1; either may be None), ``close()`` removes
    it. A ``cancellable`` bar has a Cancel button in a GUI: pressing it -- or calling
    :meth:`cancel` -- makes ``cancelled`` true and calls the functions given to
    :meth:`on_cancel` (the job runner, core/jobs.py, cancels its job). ``background``: the
    computation runs in another thread, so a GUI shows the bar without blocking its window. Also a
    context manager that closes the bar. Without a GUI nothing is drawn (MATLAB's no-GUI branch
    prints disppercent lines; the port never did)."""

    def __init__(self, ui, text, *, cancellable=False, background=False):
        self.ui = ui
        self.text = str(text)
        self.fraction = None
        self.closed = False
        self.cancellable = bool(cancellable)
        self.background = bool(background)
        self._cancelled = False
        self._cancel_callbacks: list = []

    @property
    def cancelled(self) -> bool:
        """True once Cancel was pressed (:meth:`cancel`)."""
        return self._cancelled

    def cancel(self):
        """What the Cancel button does: ``cancelled`` becomes true and the :meth:`on_cancel`
        functions are called -- once, and not after the bar was closed."""
        if self._cancelled or self.closed:
            return
        self._cancelled = True
        self.ui._record("progress_cancel", self.text)
        for fn in list(self._cancel_callbacks):
            fn()

    def on_cancel(self, fn):
        """Call ``fn()`` when the bar is cancelled."""
        self._cancel_callbacks.append(fn)

    def update(self, fraction=None, text=None):
        if self.closed:
            return
        if text is not None:
            self.text = str(text)
        if fraction is not None:
            self.fraction = float(fraction)
        self.ui._record("progress_update", self.fraction, self.text)
        self._show()

    def close(self):
        if not self.closed:
            self.closed = True
            self.ui._record("progress_close", self.text)
            self._close()

    def _show(self):        # a GUI draws the bar here
        pass

    def _close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class FigureHandle:
    """A figure on the screen: what :meth:`UserInterface.show_figure` returns (MATLAB's figure
    handle; mlrSmartfig's for a named window).

    ``spec`` is the :class:`~mrpytools.plot.figure.FigureSpec` shown and ``name`` the window's
    name (None for a graph window). :meth:`update` shows another spec in the same window,
    :meth:`close` closes it (closeGraphWin), :meth:`on_close` registers ``fn()`` to be called
    once when the figure goes -- closed by the user or by code, or replaced in its window by
    another figure (a later show_figure that reuses the window returns a new handle). ``closed``
    tells whether it went. :meth:`click`, :meth:`key` and :meth:`move` run the spec's handlers
    (plot/figure.py) and show the spec they return; the window calls them on mouse and key
    events, and scripts and tests can too. Without a GUI nothing is drawn: the handle keeps the
    spec."""

    def __init__(self, ui, spec, name=None):
        self.ui = ui
        self.spec = spec
        self.name = name
        self.closed = False
        self._close_callbacks: list = []

    def __repr__(self):
        title = getattr(self.spec, "name", None)
        state = "closed" if self.closed else "open"
        return f"<{type(self).__name__} {title!r}{f' ({self.name})' if self.name else ''} {state}>"

    def update(self, spec, *, drawnow=False) -> bool:
        """Show ``spec`` in this figure's window. ``drawnow``: a GUI repaints at once and handles
        pending events (MATLAB's ``drawnow``), so that a loop can animate and still see a click
        that stops it. Does nothing, returning False, once the figure is closed."""
        if self.closed:
            return False
        self.ui._record("figure_update", spec, window=self.name, drawnow=drawnow)
        self.spec = spec
        self._draw(drawnow)
        return True

    def close(self):
        """Close the figure (its window goes); the on_close functions are called."""
        if self.closed:
            return
        self.ui._record("figure_close", self.name)
        self._finish()
        self._close_window()

    def on_close(self, fn):
        """Call ``fn()`` when the figure goes (once)."""
        self._close_callbacks.append(fn)

    def click(self, panel_index, x, y, modifiers=()):
        """A click at data coordinates (x, y) of panel ``panel_index`` (an index into
        ``spec.panels``) with ``modifiers`` (plot/figure.py MODIFIERS): the spec's ``on_click``
        runs and the spec it returns is shown. Returns that spec, or None."""
        from ..plot.figure import dispatch_click
        if self.closed:
            return None
        new = dispatch_click(self.spec, panel_index, x, y, modifiers)
        if new is not None:
            self.update(new)
        return new

    def key(self, key):
        """A key typed in the window ('left', 'escape', 'a', ...): ``on_key`` runs and its spec is
        shown. Returns that spec, or None."""
        from ..plot.figure import dispatch_key
        if self.closed:
            return None
        new = dispatch_key(self.spec, key)
        if new is not None:
            self.update(new)
        return new

    def move(self, panel_index, x, y):
        """The mouse moved to (x, y) of panel ``panel_index``: ``on_move`` runs and its spec is
        shown. Returns that spec, or None."""
        from ..plot.figure import dispatch_move
        if self.closed:
            return None
        new = dispatch_move(self.spec, panel_index, x, y)
        if new is not None:
            self.update(new)
        return new

    # -- for a GUI ---------------------------------------------------------------------------
    def _finish(self):
        """The figure is gone (closed, or replaced in its window): forget it, call back, once."""
        if self.closed:
            return
        self.closed = True
        self.ui._forget_figure(self)
        for fn in list(self._close_callbacks):
            try:
                fn()
            except Exception as e:  # noqa: BLE001  (one failing callback must not stop the rest)
                report_error(e, f"(close of figure {getattr(self.spec, 'name', '')})")

    def window_closed(self):
        """The user closed the figure's window (a GUI calls this)."""
        if not self.closed:
            self.ui._record("figure_closed_by_user", self.name)
            self._finish()

    def window_activated(self):
        """The user brought the figure's window to the front (a GUI calls this): a graph window
        becomes the current one, the one show_figure's 'Replace' reuses -- selectGraphWin takes
        the first of MLR.graphFigure in the figure stack, i.e. the most recently activated."""
        if not self.closed:
            self.ui._figure_activated(self)

    def _draw(self, drawnow):        # a GUI draws self.spec here
        pass

    def _close_window(self):         # a GUI closes the window here
        pass


class SceneHandle:
    """A 3-D scene on the screen: what :meth:`UserInterface.show_scene` returns -- the 3-D
    counterpart of :class:`FigureHandle` (plot/scene3d.py).

    ``scene`` is the :class:`~mrpytools.plot.scene3d.Scene` shown and ``name`` its window's
    name (None for a window of its own). :meth:`update` shows another scene in the same window,
    :meth:`close` closes it, :meth:`on_close` registers ``fn()`` to be called once when the
    scene goes -- closed by the user or by code, or replaced in its named window by a later
    show_scene (which returns a new handle). ``closed`` tells whether it went. :meth:`click`,
    :meth:`move`, :meth:`key` and :meth:`camera_moved` run the scene's handlers and show the
    scene they return; the window calls them on mouse, key and camera events, and scripts and
    tests can too. Without a GUI nothing is drawn: the handle keeps the scene."""

    def __init__(self, ui, scene, name=None):
        self.ui = ui
        self.scene = scene
        self.name = name
        self.closed = False
        self._close_callbacks: list = []

    def __repr__(self):
        title = getattr(self.scene, "name", None)
        state = "closed" if self.closed else "open"
        return f"<{type(self).__name__} {title!r}{f' ({self.name})' if self.name else ''} {state}>"

    def update(self, scene, *, drawnow=False) -> bool:
        """Show ``scene`` in this handle's window (only what changed is redrawn,
        plot/scene3d.py). ``drawnow``: a GUI repaints at once and handles pending events.
        Does nothing, returning False, once the scene is closed."""
        if self.closed:
            return False
        self.ui._record("scene_update", scene, window=self.name, drawnow=drawnow)
        self.scene = scene
        self._draw(drawnow)
        return True

    def close(self):
        """Close the scene (its window goes); the on_close functions are called."""
        if self.closed:
            return
        self.ui._record("scene_close", self.name)
        self._finish()
        self._close_window()

    def on_close(self, fn):
        """Call ``fn()`` when the scene goes (once)."""
        self._close_callbacks.append(fn)

    def _run(self, new):
        if new is not None:
            self.update(new)
        return new

    def click(self, hit, modifiers=()):
        """A click on ``hit`` (a :class:`~mrpytools.plot.scene3d.Hit`, or None for the
        background) with ``modifiers``: the scene's ``on_click`` runs and the scene it returns
        is shown. Returns that scene, or None."""
        from ..plot.scene3d import dispatch_click
        return None if self.closed else self._run(dispatch_click(self.scene, hit, modifiers))

    def move(self, hit):
        """The mouse moved over ``hit`` (None: over nothing): ``on_move`` runs."""
        from ..plot.scene3d import dispatch_move
        return None if self.closed else self._run(dispatch_move(self.scene, hit))

    def key(self, key):
        """A key typed in the window: ``on_key`` runs."""
        from ..plot.scene3d import dispatch_key
        return None if self.closed else self._run(dispatch_key(self.scene, key))

    def camera_moved(self, azimuth, elevation, up=(0.0, 0.0, 1.0)):
        """The user turned the (interactive) camera to MATLAB's ``view(azimuth, elevation)``
        with ``camup(up)``: ``on_camera`` runs. The window keeps the view it has; a scene
        returned with another camera moves it."""
        from ..plot.scene3d import dispatch_camera
        if self.closed:
            return None
        self.ui._record("scene_camera", self.name, float(azimuth), float(elevation))
        return self._run(dispatch_camera(self.scene, azimuth, elevation, up))

    # -- for a GUI ---------------------------------------------------------------------------
    def _finish(self):
        """The scene is gone (closed, or replaced in its window): forget it, call back, once."""
        if self.closed:
            return
        self.closed = True
        self.ui._forget_scene(self)
        for fn in list(self._close_callbacks):
            try:
                fn()
            except Exception as e:  # noqa: BLE001  (one failing callback must not stop the rest)
                report_error(e, f"(close of scene {getattr(self.scene, 'name', '')})")

    def window_closed(self):
        """The user closed the scene's window (a GUI calls this)."""
        if not self.closed:
            self.ui._record("scene_closed_by_user", self.name)
            self._finish()

    def _draw(self, drawnow):        # a GUI draws self.scene here
        pass

    def _close_window(self):         # a GUI closes the window here
        pass


class UserInterface:
    """What the core asks of a user interface. This class is the behaviour without a GUI.

    Messages (``disp``/``info``, ``warn``, ``error``) are logged here, for every interface, and
    shown by ``_show_info`` / ``_show_warning`` / ``_show_error``, which a GUI overrides. Every
    other service is overridden as a whole. Each service calls ``self._record(name, ...)``
    first, which does nothing here (HeadlessUI keeps the calls)."""

    #: Analysis parameter dialogs a GUI may provide (QtUI has corAnal's per-scan table). None:
    #: the analysis asks through params_dialog / ask / select_in_list itself, and corAnal without
    #: a dialog uses its reconciled parameters as they are. Each analysis' registration names
    #: its hook (plugins/registry.py AnalysisType.ui_dialog); the drivers read them.
    coranal_dialog = None        # fn(groupName, params) -> params | None            (corAnalGUI)
    eventrelated_dialog = None   # fn(groupName, scanList, useDefault) -> params | None
    glm_dialog = None            # fn(groupName, scanList, useDefault) -> params | None
    #: averageTSeriesGUI's figure (analysis/averagegui.py): fn(model) -> True for OK, False for
    #: Cancel; the model is an AverageGuiModel (QtUI shows it as gui/mcdialogs.py's
    #: AverageTSeriesDialog). None: analysis/average.py asks through params_dialog.
    average_gui = None

    def __init__(self):
        #: The values of the widgets viewGet's GUI branches read (MATLAB reads them from the
        #: figure's handles): 'clippingOverlaysListbox', 'clippingOverlaysValue',
        #: 'clipAcrossOverlays', 'alphaSlider', 'overlayMinSlider', 'overlayMaxSlider',
        #: 'colorBlendingPopup' (core/viewget_analysis.py). None = no GUI: MATLAB's no-GUI
        #: branches. The main window keeps it current (gui/logic.py update_gui_state); with
        #: windows, each window keeps its view's (view_gui_state, core/windows.py).
        self.gui_state = None
        self._graph_figures: list = []        # open graph-window figures (MLR.graphFigure)
        self._named_figures: dict = {}        # name -> the open figure of a named window
        self._scenes: list = []               # open 3-D scenes (show_scene), oldest first
        self._named_scenes: dict = {}         # name -> the open scene of a named scene window

    def __repr__(self):
        return f"<{type(self).__name__}>"

    def _record(self, name, *args, **kwargs):
        """Every service calls this with its arguments; HeadlessUI keeps them."""

    # ------------------------------------------------------------------------------ messages
    def disp(self, msg):
        """MATLAB ``disp`` of an informational message: logged at INFO; nothing else without a
        GUI (the port's ``mlr.disp`` printed nothing either)."""
        self._record("disp", msg)
        log.info("%s", msg)
        self._show_info(msg)

    def info(self, msg):
        """The same as :meth:`disp`."""
        self.disp(msg)

    def warn(self, msg):
        """mrWarnDlg: logged at WARNING. Without a GUI also ``warnings.warn``, attributed to the
        caller of the function that warned (as the old ``mlr.warn`` did); MATLAB prints
        'Warning: ...' in the command window."""
        self._record("warn", msg)
        log.warning("%s", msg)
        self._show_warning(msg)

    def error(self, exc_or_msg, *, title=None, context=None) -> str:
        """Report an error -- an exception (with its traceback) or a message -- to the user, like
        mrErrorDlg's dialog, without raising. Logged at ERROR with the full traceback (for a
        message: the stack it was reported from). Without a GUI the traceback is printed on
        stderr (unless :func:`configure_logging` already sends the log there). ``context`` goes
        before the one-line text (e.g. '(refreshMLRDisplay)'), ``title`` is a GUI's window title.
        Returns the one-line text, 'TypeName: message' for an exception."""
        text, details, exc_info = format_error(exc_or_msg, context)
        self._record("error", text, details, title=title)
        if exc_info is not None:
            log.error("%s", text, exc_info=exc_info)
        else:
            log.error("%s\n%s", text, details.rstrip())
        self._show_error(title, text, details)
        return text

    def _show_info(self, msg):
        pass

    def _show_warning(self, msg):
        warnings.warn(msg, stacklevel=_warn_stacklevel())

    def _show_error(self, title, text, details):
        _echo(f"Error: {text}\n{details}".rstrip())

    # ----------------------------------------------------------------------------- questions
    def ask_question(self, question, choices, default=None):
        """questdlg / askuser: one of the strings ``choices``, or ``default`` if the dialog is
        closed. Without a GUI ``default`` -- the answer MATLAB's dialog preselects (core/mrinit.py
        lists the choices made where askuser has no default)."""
        self._record("ask_question", question, list(choices), default)
        return default

    def select_from_list(self, title, items, preselected=None, *, default=None):
        """selectInList: the 1-based numbers of the chosen ``items`` (``preselected`` are ticked
        at first), or None if cancelled. Without a GUI ``default`` (every caller passes None:
        nothing is chosen)."""
        self._record("select_from_list", title, list(items), list(preselected or []),
                     default=default)
        return default

    def get_file(self, title, start_path=None, filterspec=None, *, multi_select=False,
                 default=None):
        """uigetfile: the chosen path (a list of paths with ``multi_select``), or None. Without a
        GUI ``default`` (None for every caller: cancelled)."""
        self._record("get_file", title, start_path=start_path, filterspec=filterspec,
                     multi_select=multi_select, default=default)
        return default

    def put_file(self, title, start_path=None, filterspec=None, *, default=None):
        """uiputfile: the path to write, or None. Without a GUI ``default``."""
        self._record("put_file", title, start_path=start_path, filterspec=filterspec,
                     default=default)
        return default

    def get_directory(self, title, start_path=None, *, default=None):
        """uigetdir: the chosen directory, or None. Without a GUI ``default``."""
        self._record("get_directory", title, start_path=start_path, default=default)
        return default

    def params_dialog(self, title, params_info, defaults=None, *, callback=None, callback_arg=None,
                      ok_callback=None, cancel_callback=None, modal=None, replace=None):
        """mrParamsDialog for a paramsInfo list (core/paramsinfo.py).

        Modal (unless a ``callback`` is given): the values, or None if cancelled. Without a GUI
        the paramsInfo defaults updated with ``defaults`` (so extra keys in ``defaults`` are
        kept). Modeless, with live callbacks (``callback(values[, callback_arg])`` after every
        edit, ``ok_callback(values)`` / ``cancel_callback()`` at the end): the dialog; without a
        GUI None, and no callback is called.

        ``replace``: an open modeless dialog (one this method returned) that the new one takes
        the place of -- MATLAB's mrParamsDialog called while one is open rebuilds that one in
        place (mlrSpikeDetector's controller does this to change its popup's entries): a GUI
        opens the new dialog where the old one is, then closes the old one (its
        cancel_callback runs, so a caller ignores the callbacks of a dialog it replaced)."""
        if modal is None:
            modal = callback is None
        extra = {} if replace is None else {"replace": True}
        self._record("params_dialog", title, defaults=defaults, modal=modal, **extra)
        if not modal:
            return None
        from .paramsinfo import defaults_of, parse_params_info
        vals = defaults_of(parse_params_info(params_info))
        vals.update(defaults or {})
        return vals

    def ask_params(self, title, params_info, default=None):
        """A modal mrParamsDialog seeded with the dict ``default`` that returns ``default``
        updated with the dialog's values, or None if cancelled; without a GUI ``default`` itself.
        This is the old ``mlr.ask(title, paramsInfo, default)``. Its answer holds different keys
        from :meth:`params_dialog`'s (``default``'s, plus the dialog's; params_dialog's headless
        answer adds the paramsInfo defaults), so both are kept: no caller's result changes."""
        self._record("ask_params", title, default)
        return default

    def params_set(self, values):
        """mrParamsSet(params): show ``values`` (field name -> value; names the dialog does not
        have are ignored, as mrParamsSet's 'Could not find var') in the parameter dialog whose
        callback is running -- a push button's or a field's callback of a modal dialog, which
        has no other way to reach the dialog that called it (MATLAB's mrParamsSet sets the open
        mrParamsDialog through its global gParams): ROI > Show > Set Group's 'all', 'none',
        'begins' and 'contains' (roi/groups.py). No callback runs without a GUI, so nothing is
        shown; HeadlessUI records the call. A modeless dialog a caller keeps is set with its
        own ``set_values`` (notes/05)."""
        self._record("params_set", dict(values))

    # ------------------------------------------------------------------------------ progress
    def progress(self, text, *, cancellable=False, background=False) -> ProgressHandle:
        """mrWaitBar: a new progress bar titled ``text`` (see :class:`ProgressHandle`): with a
        Cancel button if ``cancellable``; ``background`` when the computation runs in another
        thread (core/jobs.py), so that a GUI leaves its window usable."""
        self._record("progress", text, **{k: True for k, on in (("cancellable", cancellable),
                                                                ("background", background)) if on})
        return ProgressHandle(self, text, cancellable=cancellable, background=background)

    # ------------------------------------------------------------------------------- figures
    def show_figure(self, spec, *, name=None, new=False) -> FigureHandle:
        """Show the :class:`~mrpytools.plot.figure.FigureSpec` ``spec`` and return its
        :class:`FigureHandle`.

        Without ``name``, MATLAB's ``selectGraphWin``: with the 'graphWindow' preference
        'Replace' (the default) the current graph window -- the open one most recently shown or
        brought to the front by the user (FigureHandle.window_activated) -- is cleared and
        reused, otherwise (or with ``new=True``, selectGraphWin's 'make new') a new graph window
        opens. With ``name``, a named window that persists, like ``mlrSmartfig(name)``: shown
        again under the same name, the same window is reused (it is not one of the graph
        windows; ``new`` is ignored, as there is one window per name). A reused window's
        previous figure goes (its handle is closed and its on_close functions run). Without a
        GUI nothing is drawn; the handle keeps the spec."""
        self._record("show_figure", spec, window=name, new=new)
        old = None if (new and name is None) else self._figure_to_replace(name)
        handle = self._new_figure(spec, name, old)
        if old is not None:
            old._finish()
        if name is None:
            if old is not None and old in self._graph_figures:
                self._graph_figures.remove(old)
            self._graph_figures.append(handle)
        else:
            self._named_figures[name] = handle
        handle._draw(False)
        return handle

    def _figure_to_replace(self, name):
        """The open figure whose window show_figure reuses, or None."""
        if name is not None:
            old = self._named_figures.get(name)
            return old if old is not None and not old.closed else None
        if not self._replace_graph_window():
            return None
        open_ = [h for h in self._graph_figures if not h.closed]
        return open_[-1] if open_ else None

    @staticmethod
    def _replace_graph_window() -> bool:
        """mrGetPref('graphWindow') is 'Replace' (selectGraphWin's test)."""
        from .prefs import get_pref
        pref = get_pref("graphWindow")
        if isinstance(pref, (list, tuple)):
            pref = pref[0] if pref else "Replace"
        return str(pref or "Replace").lower() == "replace"

    def _new_figure(self, spec, name, reuse):
        """A new handle for ``spec``, in the window of the figure ``reuse`` (or a new window).
        A GUI makes and binds the window here."""
        return FigureHandle(self, spec, name)

    def _forget_figure(self, handle):
        """``handle``'s figure went: it is no longer a graph window or a named window."""
        if handle in self._graph_figures:
            self._graph_figures.remove(handle)
        if handle.name is not None and self._named_figures.get(handle.name) is handle:
            del self._named_figures[handle.name]

    def _figure_activated(self, handle):
        """``handle``'s window came to the front: a graph window moves to the end of the list
        (the current one); named windows are not graph windows."""
        self._record("figure_activated", handle.name)
        if handle in self._graph_figures and self._graph_figures[-1] is not handle:
            self._graph_figures.remove(handle)
            self._graph_figures.append(handle)

    def current_figure(self, name=None):
        """The open figure of the named window ``name``, or (no name) the current graph window's
        -- the figure show_figure would replace with 'Replace' -- or None."""
        if name is not None:
            h = self._named_figures.get(name)
        else:
            open_ = [h for h in self._graph_figures if not h.closed]
            h = open_[-1] if open_ else None
        return h if h is not None and not h.closed else None

    # -------------------------------------------------------------------------------- scenes
    #: Whether this interface draws figures and scenes on a screen. A command that opens a
    #: window only as an aid while the user decides something -- the 3-D preview beside the
    #: Import surface / Import flat dialogs -- skips loading and building it when this is False
    #: (no GUI: nobody would see it). QtUI sets it.
    draws = False

    def show_scene(self, scene, *, name=None) -> SceneHandle:
        """Show the 3-D :class:`~mrpytools.plot.scene3d.Scene` ``scene`` and return its
        :class:`SceneHandle`. With ``name``, the window of that name is reused if open (its
        previous scene goes: that handle is closed and its on_close functions run), as
        mlrSmartfig(name); without, a new window. Without a GUI nothing is drawn; the handle
        keeps the scene."""
        self._record("show_scene", scene, window=name)
        old = self._named_scenes.get(name) if name is not None else None
        if old is not None and old.closed:
            old = None
        handle = self._new_scene(scene, name, old)
        if old is not None:
            old._finish()
        self._scenes.append(handle)
        if name is not None:
            self._named_scenes[name] = handle
        handle._draw(False)
        return handle

    def _new_scene(self, scene, name, reuse):
        """A new handle for ``scene``, in the window of the scene ``reuse`` (or a new window).
        A GUI makes and binds the window here."""
        return SceneHandle(self, scene, name)

    def _forget_scene(self, handle):
        if handle in self._scenes:
            self._scenes.remove(handle)
        if handle.name is not None and self._named_scenes.get(handle.name) is handle:
            del self._named_scenes[handle.name]

    def current_scene(self, name=None):
        """The open scene of the named window ``name``, or (no name) the scene shown last, or
        None."""
        if name is not None:
            h = self._named_scenes.get(name)
        else:
            open_ = [h for h in self._scenes if not h.closed]
            h = open_[-1] if open_ else None
        return h if h is not None and not h.closed else None

    def close_scenes(self):
        """Close every open scene."""
        for h in list(self._scenes):
            h.close()

    def get_points(self, view, prompt="", *, default=None):
        """MATLAB's ``getpts`` on the view's main image: the points the user clicks -- a click adds
        a point, a double click ends (adding no further point), Backspace removes the last one
        (in the window: the one under the pointer first, and a point can be dragged until the
        picking ends -- roi/tools.py, "Editing"), Esc cancels -- as an n x 2 array of axes
        coordinates (x = column, y = row of the displayed image, pixel centres at integers), or
        None if cancelled. Without a GUI ``default``."""
        self._record("get_points", prompt, default=default)
        if default is None:
            return None
        import numpy as np
        return np.asarray(default, dtype=float).reshape(-1, 2)

    def info_dialog(self, text, *, title=None, modal=True):
        """An information dialog (MATLAB's msgbox): ``text``, logged at INFO. ``modal=False``:
        the box stays up while the command goes on, as MATLAB's msgbox without 'modal' (mrMsgBox's
        default: importROI's note). Without a GUI only logged."""
        self._record("info_dialog", text, title=title, **({} if modal else {"modal": False}))
        log.info("%s", text)
        if modal:
            self._show_info_dialog(title, str(text))
        else:
            self._show_info_box(title, str(text))

    def _show_info_dialog(self, title, text):
        pass

    def _show_info_box(self, title, text):      # a GUI shows a modeless message box here
        pass

    def text_window(self, text, *, title=None):
        """Show ``text`` -- several lines meant to be read as a block, in a fixed-width font --
        in a window of its own that stays open (what a MATLAB function prints in the command
        window for the user to read, such as mlrDisplayEPI's 'Display nifti header'). Logged at
        INFO; without a GUI only logged (the caller returns the text to scripts)."""
        self._record("text_window", text, title=title)
        log.info("%s", text)
        self._show_text_window(title, str(text))

    def _show_text_window(self, title, text):
        pass

    # ----------------------------------------------------------------------- the main window
    def gui_set(self, view, param=None, value=None, *args):
        """mlrGuiSet(view, param, value): show a changed value in the window's controls. Nothing
        without a GUI. (The view itself is not recorded: it would keep its arrays alive.)"""
        self._record("gui_set", param, value, *args)

    def refresh_display(self, view_num=None):
        """refreshMLRDisplay(viewNum): redraw that view's window. Nothing without a GUI."""
        self._record("refresh_display", view_num)

    def view_gui_state(self, view, create=False):
        """The widget values viewGet's GUI branches read for ``view`` -- MATLAB's
        ``guidata(view.figure)`` --: here :attr:`gui_state`, the same for every view (None without
        a GUI; ``create``: an empty dict made first). A GUI with several windows gives each
        view its window's (core/windows.py WindowsUI)."""
        if self.gui_state is None and create:
            self.gui_state = {}
        return self.gui_state

    def drawnow(self):
        """MATLAB's ``drawnow`` in the middle of a command: what was drawn so far is painted now
        (calcDist's picked line, before the surfaces load). A GUI repaints its windows without
        handling the user's clicks and keys meanwhile; nothing without a GUI."""
        self._record("drawnow")

    @contextlib.contextmanager
    def wait_cursor(self):
        """``with mlr.ui.wait_cursor():`` -- the busy cursor while the block computes in the GUI
        thread (calcDist loading two hemispheres and running Dijkstra). Put it around the
        computation only, never around a dialog or point picking. Nothing without a GUI."""
        self._record("wait_cursor")
        self._set_wait_cursor(True)
        try:
            yield
        finally:
            self._set_wait_cursor(False)

    def _set_wait_cursor(self, on):      # a GUI shows / removes the busy cursor here
        pass

    def update_interrogator(self, view_num, name):
        """mrInterrogator('updateInterrogator', viewNum, name): the current overlay (and so its
        interrogator) changed while Plots > Interrogate Overlay is on. Nothing without a GUI."""
        self._record("update_interrogator", view_num, name)


class HeadlessUI(UserInterface):
    """The no-GUI behaviour of :class:`UserInterface`, recording every call (for tests).

    ``calls`` lists :class:`UICall` (name, args, kwargs) in order -- ``gui_set`` records
    (param, value), ``progress`` also 'progress_update' / 'progress_close', ``show_figure``
    also 'figure_update' / 'figure_close', ``show_scene`` also 'scene_update' / 'scene_close';
    ``calls_to(name)`` filters it. ``warnings`` and ``messages`` are the warn / disp texts.
    ``figures`` lists every :class:`FigureHandle` show_figure returned (``figures[-1].spec`` is
    the last figure shown), ``scenes`` every :class:`SceneHandle` show_scene returned
    (``scenes[-1].scene``). ``errors`` lists the :class:`ReportedError` s shown;
    tests/conftest.py fails a test that leaves any there."""

    def __init__(self):
        super().__init__()
        self.calls: list[UICall] = []
        self.errors: list[ReportedError] = []
        self.figures: list[FigureHandle] = []
        self.scenes: list[SceneHandle] = []

    def _record(self, name, *args, **kwargs):
        self.calls.append(UICall(name, args, kwargs))

    def calls_to(self, name) -> list:
        return [c for c in self.calls if c.name == name]

    @property
    def warnings(self) -> list:
        return [c.args[0] for c in self.calls if c.name == "warn"]

    @property
    def messages(self) -> list:
        return [c.args[0] for c in self.calls if c.name == "disp"]

    def _new_figure(self, spec, name, reuse):
        handle = super()._new_figure(spec, name, reuse)
        self.figures.append(handle)
        return handle

    def _new_scene(self, scene, name, reuse):
        handle = super()._new_scene(scene, name, reuse)
        self.scenes.append(handle)
        return handle

    def _show_error(self, title, text, details):
        self.errors.append(ReportedError(text, details, title))
        super()._show_error(title, text, details)


@contextlib.contextmanager
def use_ui(ui):
    """``with use_ui(ui):`` -- ``ui`` is ``mlr.ui`` inside the block; the previous interface is
    put back afterwards, also when the block raises."""
    from .mlr import mlr
    previous = mlr.install_ui(ui)
    try:
        yield ui
    finally:
        mlr.install_ui(previous)


# ==============================================================================================
# mrParamsDialog's per-parameter callbacks
# ==============================================================================================
def _same_value(a, b) -> bool:
    """Whether a field holds the same value as before, NaN equal to NaN: a field holding NaN (a
    frame count read from a session, 'nan' typed) is not an edit at every callback round (mrInit's
    group dialog took its old scan's values into the new scan at a scan switch). Text and other
    values without NaN (isnan raises TypeError) are compared as they always were."""
    try:
        import numpy as np
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
        except TypeError:
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # noqa: BLE001
        return a == b


class FieldCallbacks:
    """mrParamsDialog's callbacks of single parameters: a paramsInfo row with ``'callback', fn``
    (and ``'callbackArg', arg``) on a field that is not a push button has ``fn(arg, params)``
    -- or ``fn(params)`` -- called when that field changes (mrParamsDialog.m:706-714, after the
    dialog's own callback). A dialog that reports only "something changed" with all its values
    calls this object; it finds the fields that changed since the last values it saw and calls
    their callbacks. :meth:`seen` takes values set without a callback (mrParamsSet). Callbacks
    that are not callables (a MATLAB function name) are not called. Without a GUI no dialog is
    edited, so none is ever called (MATLAB's no-GUI branch)."""

    def __init__(self, params_info, values=None):
        from .paramsinfo import defaults_of, parse_params_info
        params = parse_params_info(params_info)
        self.callbacks = {p.name: (p.callback, p.callback_arg) for p in params
                          if p.kind != "pushbutton" and callable(p.callback)}
        self.last = defaults_of(params)
        self.last.update(values or {})

    def __bool__(self):
        return bool(self.callbacks)

    def seen(self, values):
        """Values the dialog shows now without having called back."""
        self.last.update(values or {})

    def __call__(self, values):
        values = dict(values)
        changed = [k for k in self.callbacks if k in values
                   and not _same_value(values[k], self.last.get(k))]
        self.last.update(values)
        for k in changed:
            fn, arg = self.callbacks[k]
            try:
                if arg is not None:
                    fn(arg, values)
                else:
                    fn(values)
            except Exception as e:  # noqa: BLE001  (a failing callback must not kill the dialog)
                report_error(e, f"(callback of {k})")
        return changed


# ==============================================================================================
# error reports
# ==============================================================================================
def format_error(exc_or_msg, context=None):
    """``(text, details, exc_info)`` of an error report. ``text`` is the one-line form the status
    bar showed before: 'TypeName: message' for an exception, with ``context`` in front if given.
    ``details`` is the full traceback, chained exceptions included (for a message, or an exception
    that was never raised, the stack it was reported from). ``exc_info`` is the triple for logging,
    or None when there is no traceback."""
    exc_info = None
    if isinstance(exc_or_msg, BaseException):
        e = exc_or_msg
        try:
            msg = str(e)
        except Exception:  # noqa: BLE001  (a broken __str__ must not hide the error)
            msg = "<unprintable message>"
        core = f"{type(e).__name__}: {msg}" if msg else type(e).__name__
        if e.__traceback__ is not None:
            exc_info = (type(e), e, e.__traceback__)
            details = "".join(traceback.format_exception(*exc_info))
        else:
            details = _reported_from() + "".join(traceback.format_exception_only(type(e), e))
    else:
        core = str(exc_or_msg)
        details = _reported_from()
    text = f"{context} {core}" if context else core
    return text, details, exc_info


def _reported_from() -> str:
    f = _outside_frame()
    if f is None:
        return ""
    return "Reported from (most recent call last):\n" + "".join(traceback.format_stack(f))


_quiet_seen: set = set()


def report_error(exc_or_msg, context=None, *, title=None, quiet=False):
    """What a GUI ``except Exception`` handler calls (mrErrorDlg without the raise):
    ``mlr.ui.error`` logs the full traceback -- to stderr and the log file once
    :func:`configure_logging` has run -- and shows it: the Qt interface opens an error dialog
    whose Details hold the traceback and puts the one-line text in the status bar. Returns that
    text.

    ``quiet=True`` is for callbacks that run on every mouse move (the coordinate readout), where
    a dialog per event would be unusable: the traceback is logged at DEBUG level -- the log file
    only -- once per code location, and nothing is shown.

    An exception whose class sets ``declined = True`` reports something the user chose not to do
    (io/session.py ``SessionChangedError``: Cancel to overwriting a changed mrSession.mat): its
    ``summary`` (or its text) goes to :meth:`UserInterface.warn` -- the log and the status bar --
    with no error dialog."""
    if quiet:
        _log_quietly(exc_or_msg, context)
        return None
    from .mlr import mlr
    if isinstance(exc_or_msg, BaseException) and getattr(exc_or_msg, "declined", False):
        text = str(getattr(exc_or_msg, "summary", None) or exc_or_msg)
        mlr.ui.warn(text if context is None else f"{context} {text}")
        return text
    return mlr.ui.error(exc_or_msg, title=title, context=context)


def _log_quietly(exc_or_msg, context):
    tb = getattr(exc_or_msg, "__traceback__", None)
    if isinstance(exc_or_msg, BaseException) and tb is not None:
        while tb.tb_next is not None:
            tb = tb.tb_next
        key = (type(exc_or_msg).__name__, tb.tb_frame.f_code.co_filename, tb.tb_lineno, context)
    else:
        key = (repr(exc_or_msg), context)
    if key in _quiet_seen:
        return
    _quiet_seen.add(key)
    text, details, exc_info = format_error(exc_or_msg, context)
    if exc_info is not None:
        log.debug("%s (logged once per code location)", text, exc_info=exc_info)
    else:
        log.debug("%s (logged once)\n%s", text, details.rstrip())


def install_excepthook():
    """Route exceptions nobody catches to :func:`report_error` -- including those raised in Qt
    callbacks, which PySide6 hands to ``sys.excepthook`` -- so that they reach the log and the
    user. Exceptions in other threads are logged with their traceback (a dialog may only be
    opened from the GUI thread). KeyboardInterrupt goes to the previous hook. Returns a function
    that puts the previous hooks back. The GUI calls this at start-up (gui/app.py)."""
    previous, previous_thread = sys.excepthook, threading.excepthook

    def hook(etype, value, tb):
        if value is None or issubclass(etype, KeyboardInterrupt):
            return previous(etype, value, tb)
        try:
            if value.__traceback__ is None and tb is not None:
                value = value.with_traceback(tb)
            # (something the user chose not to do -- a write refused in a session open
            # read-only, a declined save -- is a warning, not a bug: its text alone)
            report_error(value, None if getattr(value, "declined", False)
                         else "(uncaught exception)")
        except BaseException:  # noqa: BLE001  (the hook itself must never fail)
            previous(etype, value, tb)

    def thread_hook(args):
        if issubclass(args.exc_type, SystemExit):
            return previous_thread(args)
        try:
            log.error("Uncaught exception in thread %s", getattr(args.thread, "name", "?"),
                      exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        except BaseException:  # noqa: BLE001
            pass
        if _console_handler is None:          # nothing printed it: the default hook does
            previous_thread(args)

    sys.excepthook, threading.excepthook = hook, thread_hook

    def restore():
        sys.excepthook, threading.excepthook = previous, previous_thread
    return restore


# ==============================================================================================
# logging to stderr and a log file
# ==============================================================================================
class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is at the time (pytest and IDEs replace it), as the
    standard library's last-resort handler does."""

    def __init__(self, level=logging.NOTSET):
        logging.Handler.__init__(self, level)

    @property
    def stream(self):
        return sys.stderr


class _ConsoleFormatter(logging.Formatter):
    """mrLoadRet's command-window style: disp messages as they are, 'Warning: ...' (mrWarnDlg),
    'Error: ...' followed by the traceback."""

    _PREFIX = {logging.WARNING: "Warning: ", logging.ERROR: "Error: ", logging.CRITICAL: "Error: "}

    def format(self, record):
        return self._PREFIX.get(record.levelno, "") + super().format(record)


_FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DEFAULT = object()
_console_handler = None
_file_handler = None
_log_file = None
_saved_level = None


def _log_file_candidates() -> list:
    env = os.environ.get("MRPY_LOG_FILE")
    if env is not None:
        return [os.path.expanduser(env)] if env else []
    home = os.path.expanduser("~")
    fallback = os.path.join(home, ".mrpytools", "mrpytools.log")
    if sys.platform == "darwin":
        return [os.path.join(home, "Library", "Logs", "mrpytools", "mrpytools.log"), fallback]
    return [fallback]


def default_log_file():
    """Where the GUI writes its log: ``$MRPY_LOG_FILE`` if set (empty: no log file), otherwise
    ~/Library/Logs/mrpytools/mrpytools.log on macOS (where Console.app shows it) and
    ~/.mrpytools/mrpytools.log elsewhere."""
    c = _log_file_candidates()
    return c[0] if c else None


def log_file_path():
    """The log file :func:`configure_logging` opened, or None."""
    return _log_file


def configure_logging(log_file=_DEFAULT, *, console=True, console_level=logging.INFO):
    """Send the package's log to stderr and to a log file; the GUI calls this at start-up.

    ``console``: INFO and up on stderr, as mrLoadRet's command window shows them (disp messages
    as they are, 'Warning: ...', 'Error: ...' with the traceback). ``log_file``: DEBUG and up,
    timestamped, rotated at 2 MB (three old files kept); by default :func:`default_log_file`,
    falling back to ~/.mrpytools/ if the macOS folder cannot be written; None: no file. Calling
    this again replaces what the earlier call set up; :func:`reset_logging` removes it. Returns
    the log file's path (None if there is none)."""
    global _console_handler, _file_handler, _log_file, _saved_level
    reset_logging()
    _saved_level = log.level
    log.setLevel(logging.DEBUG)
    if console:
        h = _StderrHandler(console_level)
        h.setFormatter(_ConsoleFormatter())
        log.addHandler(h)
        _console_handler = h
    if log_file is _DEFAULT:
        candidates = _log_file_candidates()
    else:
        candidates = [os.path.expanduser(os.fspath(log_file))] if log_file else []
    for path in candidates:
        path = os.path.abspath(path)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            h = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3,
                                                     encoding="utf-8")
        except OSError as e:
            sys.stderr.write(f"mrpytools: cannot write the log file {path}: {e}\n")
            continue
        h.setLevel(logging.DEBUG)
        h.setFormatter(logging.Formatter(_FILE_FORMAT))
        log.addHandler(h)
        _file_handler, _log_file = h, path
        break
    return _log_file


def reset_logging():
    """Undo :func:`configure_logging`: its handlers removed and closed, the logger's level put
    back."""
    global _console_handler, _file_handler, _log_file, _saved_level
    for h in (_console_handler, _file_handler):
        if h is not None:
            log.removeHandler(h)
            h.close()
    if _saved_level is not None:
        log.setLevel(_saved_level)
    _console_handler = _file_handler = _log_file = _saved_level = None


def _echo(text):
    """Print ``text`` on stderr -- unless configure_logging's console handler already prints the
    log there, so that nothing appears twice."""
    if _console_handler is None:
        try:
            print(text, file=sys.stderr)
        except Exception:  # noqa: BLE001  (no usable stderr)
            pass
