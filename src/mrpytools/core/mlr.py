"""Global mrLoadRet state: the Python counterpart of MATLAB's ``global MLR`` (mrGlobals.m).

MATLAB keeps one session per MATLAB process in ``MLR``::

    MLR.homeDir, MLR.session, MLR.groups, MLR.views{}, MLR.caches{}, MLR.callbacks, ...

Here the same lives in the module-level object :data:`mlr` (an :class:`MLRState`). Use
:func:`mr_globals` (like calling ``mrGlobals`` in a session directory) or :func:`open_session`.

Talking to the user (dialogs, warnings, GUI refreshes) goes through ``mlr.ui``, the installed
:class:`~mrpytools.core.ui.UserInterface` -- without a GUI the base class, whose answers are the
dialogs' defaults; the main window installs its Qt version while it is open (``mlr.install_ui``,
or ``with use_ui(ui):`` from core/ui.py). So the core never imports Qt.

The hooks the code called before ``mlr.ui`` existed keep their names and signatures and forward
to it; assigning one replaces it (``mlr.warn = my_function``, as tests and scripts do) until
``del mlr.warn`` or :meth:`MLRState.reset_hooks`:

* ``mlr.warn(msg)``                     -- mrWarnDlg  -> ``ui.warn``
* ``mlr.disp(msg)``                     -- disp       -> ``ui.disp``
* ``mlr.ask(question, choices, default)`` -- by the type of ``choices``: a list of strings ->
  ``ui.ask_question``; ``{'dialog': 'selectInList' | 'getfile' | 'putfile', ...}`` ->
  ``ui.select_from_list`` / ``ui.get_file`` / ``ui.put_file``; a paramsInfo list ->
  ``ui.ask_params``; anything else: ``default``. Without a GUI every form answers ``default``.
* ``mlr.params_dialog(title, paramsInfo, defaults, callback=...)`` -- mrParamsDialog -> ``ui.params_dialog``
* ``mlr.progress(text, fraction)``      -- mrWaitBar: one bar from the first call until fraction >= 1 -> ``ui.progress``
* ``mlr.gui_set(view, param, value)``   -- mlrGuiSet -> ``ui.gui_set``
* ``mlr.refresh_display(view_num)``     -- refreshMLRDisplay -> ``ui.refresh_display``
* ``mlr.update_interrogator(viewNum, name)`` -- mrInterrogator('updateInterrogator') -> ``ui.update_interrogator``
* ``mlr.coranal_dialog`` / ``mlr.eventrelated_dialog`` / ``mlr.glm_dialog`` -- the UI's
  analysis dialogs, or None (the analysis module asks itself)
* ``mlr.gui_state``                     -- the widget values viewGet's GUI branches read -> ``ui.gui_state``

A guard MATLAB does not have: :func:`open_session` stamps the mrSession.mat it reads
(``mlr.session_stamp``, io/session.py :class:`~mrpytools.io.session.SessionStamp`) and
:func:`save_session` checks that the file is still that one before overwriting it -- the same
session open in MATLAB's mrLoadRet may have saved scans added there meanwhile.
"""

from __future__ import annotations

import inspect
import os

from ..io import session as session_io
from ..io.matfile import MatStruct, MatStructArray, as_list
from ..io.session import SessionChangedError
from . import memo
from .ui import UserInterface

__all__ = ["MLRState", "mlr", "mr_globals", "open_session", "save_session", "close_session",
           "as_struct_array", "SessionChangedError", "OVERWRITE", "CANCEL"]


def as_struct_array(x) -> MatStructArray | None:
    """Normalise a struct / struct array / [] to a MatStructArray (None stays None)."""
    if x is None:
        return None
    if isinstance(x, MatStructArray):
        return x
    if isinstance(x, MatStruct):
        return MatStructArray([x], x.fieldnames, (1, 1))
    raise TypeError(f"expected a struct or struct array, got {type(x).__name__}")


_NOT_ASSIGNED = object()


class _Hook:
    """``mlr.<name>``: a service of ``mlr.ui`` under its old name and signature, unless something
    was assigned to it (``mlr.warn = f``; monkeypatching works the same way). Assigning the
    default back, ``del mlr.<name>`` or ``mlr.reset_hooks()`` makes it follow ``mlr.ui`` again.

    ``forward`` names the MLRState method that forwards to the interface at call time (so a
    saved ``h = mlr.warn`` keeps following whichever interface is installed); without it the hook
    is the interface's attribute of the same name (the analysis dialogs: a callable or None)."""

    def __init__(self, forward: str | None = None):
        self.forward = forward

    def __set_name__(self, owner, name):
        self.name = name

    def _default(self, obj):
        return getattr(obj, self.forward) if self.forward else getattr(obj.ui, self.name)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        value = obj._hook_overrides.get(self.name, _NOT_ASSIGNED)
        return self._default(obj) if value is _NOT_ASSIGNED else value

    def __set__(self, obj, value):
        default = self._default(obj)
        if value is default or (inspect.ismethod(value) and value == default):
            obj._hook_overrides.pop(self.name, None)
        else:
            obj._hook_overrides[self.name] = value

    def __delete__(self, obj):
        obj._hook_overrides.pop(self.name, None)


class MLRState:
    """Everything MATLAB keeps in ``global MLR``, plus the user interface (``ui``)."""

    # the old hooks (see the module docstring); kept across sessions, like mlr.ui
    gui_set = _Hook("_ui_gui_set")
    ask = _Hook("_ui_ask")
    params_dialog = _Hook("_ui_params_dialog")
    warn = _Hook("_ui_warn")
    disp = _Hook("_ui_disp")
    refresh_display = _Hook("_ui_refresh_display")
    progress = _Hook("_ui_progress")
    update_interrogator = _Hook("_ui_update_interrogator")
    coranal_dialog = _Hook()
    eventrelated_dialog = _Hook()
    glm_dialog = _Hook()

    def __init__(self):
        self._hook_overrides: dict = {}
        self._ui = UserInterface()
        self._compat_progress = None
        self.reset()

    def reset(self):
        """Forget the session and all views (the interface and the hooks are kept)."""
        self.home_dir: str | None = None
        self.session: MatStruct | None = None
        self.groups: MatStructArray | None = None
        #: the mrSession.mat this session was read from or last written to (io/session.py
        #: SessionStamp): save_session compares the file with it. None for a session made in
        #: memory (nothing to compare)
        self.session_stamp = None
        self.version: float = 4.7
        self.views: list = []          # index = viewNum - 1; deleted views are None
        self.caches: list = []
        self.callbacks: dict = {}      # name -> list of callables (MLR.callbacks)
        self.interrogator: dict = {}   # viewNum -> dict (MLR.interrogator{viewNum})
        self.default_interrogators: list = []
        self.clipboard: list = []      # MLR.clipboard: copied ROIs
        self.colormaps: list = []
        self.panels = None
        self.load_problems: list = []

    # ------------------------------------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self.session is not None

    def live_views(self):
        return [v for v in self.views if v is not None]

    # ------------------------------------------------------------------------------------------
    # the user interface
    # ------------------------------------------------------------------------------------------
    @property
    def ui(self) -> UserInterface:
        """The installed :class:`~mrpytools.core.ui.UserInterface` (assigning = install_ui)."""
        return self._ui

    @ui.setter
    def ui(self, ui):
        self.install_ui(ui)

    def install_ui(self, ui) -> UserInterface:
        """Make ``ui`` the interface the core talks to; returns the one it replaces, which the
        caller puts back when done (the main window does so when it closes)."""
        if not isinstance(ui, UserInterface):
            raise TypeError(f"expected a UserInterface, got {type(ui).__name__}")
        previous, self._ui = self._ui, ui
        return previous

    def reset_hooks(self):
        """Forget every assignment to the old hooks (``mlr.warn = ...``): they all follow
        ``mlr.ui`` again."""
        self._hook_overrides.clear()

    @property
    def gui_state(self):
        """``mlr.ui.gui_state``: the widget values viewGet's GUI branches read (None: no GUI)."""
        return self._ui.gui_state

    @gui_state.setter
    def gui_state(self, value):
        self._ui.gui_state = value

    # forwarding shims behind the hooks (names start with _ui_: core/ui.py skips these frames
    # when it attributes a warning or an error report to its caller)
    def _ui_warn(self, msg):
        return self._ui.warn(msg)

    def _ui_disp(self, msg):
        return self._ui.disp(msg)

    def _ui_gui_set(self, view, param=None, value=None, *args):
        return self._ui.gui_set(view, param, value, *args)

    def _ui_refresh_display(self, view_num=None):
        return self._ui.refresh_display(view_num)

    def _ui_update_interrogator(self, view_num, name):
        return self._ui.update_interrogator(view_num, name)

    def _ui_params_dialog(self, title, params_info, defaults=None, *, callback=None,
                          callback_arg=None, ok_callback=None, cancel_callback=None, modal=None):
        return self._ui.params_dialog(title, params_info, defaults, callback=callback,
                                      callback_arg=callback_arg, ok_callback=ok_callback,
                                      cancel_callback=cancel_callback, modal=modal)

    def _ui_ask(self, question, choices=None, default=None):
        """The old ``mlr.ask``: the form of dialog follows the type of ``choices`` (the dispatch
        gui/dialogs.py's Qt version did); without a GUI every form returns ``default``."""
        ui = self._ui
        if isinstance(choices, (list, tuple)) and choices and all(isinstance(c, str) for c in choices):
            return ui.ask_question(question, choices, default)
        if isinstance(choices, dict):
            kind = choices.get("dialog")
            if kind == "selectInList":
                return ui.select_from_list(question, choices.get("items", []),
                                           choices.get("preselected"), default=default)
            if kind == "putfile":
                return ui.put_file(question, choices.get("startPath"), choices.get("filterspec"),
                                   default=default)
            if kind == "getfile":
                return ui.get_file(question, choices.get("startPath"), choices.get("filterspec"),
                                   multi_select=bool(choices.get("multiSelect")), default=default)
        if isinstance(choices, (list, tuple)) and choices and isinstance(choices[0], (list, tuple)):
            return ui.ask_params(question, choices, default)
        return default

    def _ui_progress(self, text, fraction=None):
        """The old ``mlr.progress(text, fraction)``: the first call opens a bar, later calls move
        it (and change its text), a fraction >= 1 closes it."""
        h = self._compat_progress
        if h is None or h.closed or h.ui is not self._ui:
            h = self._compat_progress = self._ui.progress(text)
        h.update(fraction, text)
        if fraction is not None and fraction >= 1:
            h.close()
            self._compat_progress = None


mlr = MLRState()


def open_session(home_dir) -> MLRState:
    """Load ``<home_dir>/mrSession.mat`` into the global state (closing any open session).

    groups and each group's scanParams/auxParams are normalised to MatStructArray (a 1x1
    struct array is the same thing as a struct in MATLAB, so files written back are
    identical in MATLAB's eyes). The file read is stamped (``mlr.session_stamp``) for
    :func:`save_session`'s check against a second writer.
    """
    home_dir = os.path.abspath(os.path.expanduser(os.fspath(home_dir)))
    session, groups, problems, stamp = session_io.load_session(home_dir, return_stamp=True)
    close_session()
    mlr.home_dir = home_dir
    mlr.session = session
    mlr.session_stamp = stamp
    mlr.groups = as_struct_array(groups) if groups is not None else MatStructArray([], ["auxParams", "name", "scanParams"], (0, 0))
    for g in as_list(mlr.groups):
        for f in ("scanParams", "auxParams"):
            if f in g and g[f] is not None and not isinstance(g[f], MatStructArray):
                g[f] = as_struct_array(g[f])
    mlr.load_problems = problems
    for p in problems:
        mlr.warn(f"(loadSession) {p}")
    return mlr


def mr_globals(home_dir=None) -> MLRState:
    """mrGlobals: make sure a session is loaded (from ``home_dir`` or the current directory)."""
    if home_dir is None:
        if mlr.is_open:
            return mlr
        home_dir = os.getcwd()
    home_dir = os.path.abspath(os.path.expanduser(os.fspath(home_dir)))
    if mlr.is_open and mlr.home_dir == home_dir:
        return mlr
    if os.path.isfile(os.path.join(home_dir, "mrSession.mat")):
        open_session(home_dir)
    return mlr


#: the answers of save_session's question (``mlr.ui.ask_question``); Cancel is the default
OVERWRITE, CANCEL = "Overwrite", "Cancel"
_SAVE = "Save"                      # (the choice when the file has gone)


def save_session(backup: bool = True, *, force: bool = False):
    """saveSession: write MLR.session and MLR.groups to <homeDir>/mrSession.mat (with a copy of
    the old file as mrSession.mat.bak if ``backup``). Returns the path written.

    Not in MATLAB -- a guard against a second writer: if the file is no longer the one this
    session was read from or last saved to (``mlr.session_stamp``; e.g. MATLAB's mrLoadRet has
    the same session open and saved scans it added by averaging, concatenation or motion
    compensation), ``mlr.ui.ask_question`` asks whether to overwrite it. Cancel -- and the
    answer without a GUI, whose default is Cancel -- raises :class:`SessionChangedError` and
    writes nothing, so that the calling command stops instead of carrying on as if it had saved;
    its change stays in memory only. ``force=True`` overwrites without asking (scripts that mean
    it). Overwriting a changed file first copies it to mrSession.overwritten-<time>.mat. After
    every write the stamp is taken again. A session that was never read from this file has no
    stamp to compare with -- one built in memory by a script or test, or after viewSet homeDir
    moved it -- and is written as before (mrInit writes its new mrSession.mat itself; opening
    the session afterwards stamps it)."""
    if not mlr.is_open:
        raise RuntimeError("no session open")
    change = session_io.session_change(mlr.home_dir, mlr.session_stamp)
    if change is not None:
        if not force:
            lost = _what_would_go(change)
            choices = [OVERWRITE, CANCEL] if change.current is not None else [_SAVE, CANCEL]
            answer = mlr.ui.ask_question(_changed_question(change, lost), choices, CANCEL)
            if answer not in (OVERWRITE, _SAVE):
                raise SessionChangedError(_changed_message(change, lost), change)
        kept = session_io.keep_overwritten_copy(mlr.home_dir)
        if change.current is None:
            mlr.disp("(saveSession) mrSession.mat had been deleted or renamed since mrPyTools read "
                     "it; written again")
        else:
            mlr.disp("(saveSession) mrSession.mat had been changed by another program since "
                     "mrPyTools read it; overwritten"
                     + (f" (that version is kept as {os.path.basename(kept)})" if kept else ""))
    path = session_io.save_session(mlr.home_dir, mlr.session, mlr.groups, backup=backup)
    mlr.session_stamp = session_io.session_stamp(mlr.home_dir)
    return path


def _what_would_go(change) -> str:
    """The groups and scans in the changed file that mlr.groups lacks, as one sentence."""
    if change.current is None:
        return ""
    try:
        disk = session_io.load_session(mlr.home_dir, validate=False)[1]
    except Exception:  # noqa: BLE001  (a file being written, or not a session: say nothing)
        return ""
    lost = session_io.session_differences(disk, mlr.groups)
    if not lost:
        return ("No group or scan of the file is missing here, but other changes (descriptions, "
                "frames, stimulus files, ...) would be lost.")
    return "Only in the file, and lost if it is overwritten: " + "; ".join(lost) + "."


def _changed_question(change, lost) -> str:
    if change.current is None:
        return ("mrSession.mat has been deleted or renamed since mrPyTools read or last wrote it "
                f"({change.describe()}). Save mrPyTools' session there anyway, or Cancel: nothing "
                "is written, and what this command changed stays in mrPyTools' memory only.")
    return ("mrSession.mat was changed by another program after mrPyTools read or last wrote it "
            f"({change.describe()}). Is the same session open in MATLAB's mrLoadRet? {lost}\n\n"
            "Overwrite it with mrPyTools' session (the file on disk is kept as "
            "mrSession.overwritten-<date>-<time>.mat), or Cancel: nothing is written, and what "
            "this command changed stays in mrPyTools' memory only (to get the other program's "
            "changes, close and reopen the session).")


def _changed_message(change, lost) -> str:
    what = ("has been deleted or renamed" if change.current is None
            else "was changed by another program (MATLAB's mrLoadRet?)")
    return (f"mrSession.mat was not saved: it {what} after mrPyTools read or last wrote it "
            f"({change.describe()})." + (f" {lost}" if lost else "")
            + " What this command changed is in memory only. Reopen the session to get the other "
              "program's changes (losing this one's), or save_session(force=True) to overwrite "
              "them.")


def close_session():
    """mrQuit without saving / ``clear global MLR``. Also empties the memo caches
    (core/memo.py), which would otherwise keep the closed session's arrays alive."""
    mlr.reset()
    memo.clear_all()
