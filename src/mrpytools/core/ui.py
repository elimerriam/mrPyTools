"""User-interface services: everything the core asks of a user, behind one interface.

mrLoadRet talks to its user through a handful of MATLAB functions -- ``disp``, ``mrWarnDlg``,
``mrErrorDlg``, ``questdlg``/``askuser``, ``selectInList``, ``uigetfile``/``uiputfile``,
``mrParamsDialog``, ``mrWaitBar``, ``mlrGuiSet``, ``refreshMLRDisplay``,
``mrInterrogator('updateInterrogator')`` and the analysis GUIs -- each of which does something
else when no GUI is up. Here they are the methods of one :class:`UserInterface`, and the one in
use is ``mlr.ui`` (core/mlr.py):

* :class:`UserInterface` itself is the behaviour without a GUI: MATLAB's no-GUI branches, i.e.
  what the port did before this module existed (dialogs answer with their defaults, warnings are
  ``warnings.warn``, disp messages go nowhere but the log);
* :class:`HeadlessUI` is the same and records every call, for tests (tests/conftest.py gives
  every test a fresh one);
* ``gui.dialogs.QtUI`` is the main window's: Qt dialogs, the window's sync/redraw, error dialogs.

Install one with ``mlr.install_ui(ui)`` (which returns the previous one) or ``with use_ui(ui):``.
The old hooks ``mlr.warn``, ``mlr.disp``, ``mlr.ask``, ``mlr.params_dialog``, ``mlr.progress``,
``mlr.gui_set``, ``mlr.refresh_display``, ``mlr.update_interrogator``, ``mlr.gui_state`` and the
analysis-dialog hooks keep their call signatures and forward to ``mlr.ui``. New code should call
the explicit methods (``mlr.ui.select_from_list(...)`` rather than ``mlr.ask(title, {'dialog':
'selectInList', ...})``).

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

__all__ = ["UserInterface", "HeadlessUI", "ProgressHandle", "UICall", "ReportedError", "use_ui",
           "report_error", "format_error", "configure_logging", "reset_logging",
           "default_log_file", "log_file_path", "install_excepthook", "log"]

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

    def __init__(self):
        #: The values of the widgets viewGet's GUI branches read (MATLAB reads them from the
        #: figure's handles): 'clippingOverlaysListbox', 'clippingOverlaysValue',
        #: 'clipAcrossOverlays', 'alphaSlider', 'overlayMinSlider', 'overlayMaxSlider',
        #: 'colorBlendingPopup' (core/viewget_analysis.py). None = no GUI: MATLAB's no-GUI
        #: branches. The main window keeps it current (gui/logic.py update_gui_state).
        self.gui_state = None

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
                      ok_callback=None, cancel_callback=None, modal=None):
        """mrParamsDialog for a paramsInfo list (core/paramsinfo.py).

        Modal (unless a ``callback`` is given): the values, or None if cancelled. Without a GUI
        the paramsInfo defaults updated with ``defaults`` (so extra keys in ``defaults`` are
        kept). Modeless, with live callbacks (``callback(values[, callback_arg])`` after every
        edit, ``ok_callback(values)`` / ``cancel_callback()`` at the end): the dialog; without a
        GUI None, and no callback is called."""
        if modal is None:
            modal = callback is None
        self._record("params_dialog", title, defaults=defaults, modal=modal)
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

    # ------------------------------------------------------------------------------ progress
    def progress(self, text, *, cancellable=False, background=False) -> ProgressHandle:
        """mrWaitBar: a new progress bar titled ``text`` (see :class:`ProgressHandle`): with a
        Cancel button if ``cancellable``; ``background`` when the computation runs in another
        thread (core/jobs.py), so that a GUI leaves its window usable."""
        self._record("progress", text, **{k: True for k, on in (("cancellable", cancellable),
                                                                ("background", background)) if on})
        return ProgressHandle(self, text, cancellable=cancellable, background=background)

    # ----------------------------------------------------------------------- the main window
    def gui_set(self, view, param=None, value=None, *args):
        """mlrGuiSet(view, param, value): show a changed value in the window's controls. Nothing
        without a GUI. (The view itself is not recorded: it would keep its arrays alive.)"""
        self._record("gui_set", param, value, *args)

    def refresh_display(self, view_num=None):
        """refreshMLRDisplay(viewNum): redraw that view's window. Nothing without a GUI."""
        self._record("refresh_display", view_num)

    def update_interrogator(self, view_num, name):
        """mrInterrogator('updateInterrogator', viewNum, name): the current overlay (and so its
        interrogator) changed while Plots > Interrogate Overlay is on. Nothing without a GUI."""
        self._record("update_interrogator", view_num, name)


class HeadlessUI(UserInterface):
    """The no-GUI behaviour of :class:`UserInterface`, recording every call (for tests).

    ``calls`` lists :class:`UICall` (name, args, kwargs) in order -- ``gui_set`` records
    (param, value), ``progress`` also 'progress_update' / 'progress_close'; ``calls_to(name)``
    filters it. ``warnings`` and ``messages`` are the warn / disp texts. ``errors`` lists the
    :class:`ReportedError` s shown; tests/conftest.py fails a test that leaves any there."""

    def __init__(self):
        super().__init__()
        self.calls: list[UICall] = []
        self.errors: list[ReportedError] = []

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
    only -- once per code location, and nothing is shown."""
    if quiet:
        _log_quietly(exc_or_msg, context)
        return None
    from .mlr import mlr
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
            report_error(value, "(uncaught exception)")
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
