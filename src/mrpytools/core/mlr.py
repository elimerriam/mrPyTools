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
* ``mlr.gui_state``                     -- ``ui.gui_state``: the interface's own widget values.
  viewGet's GUI branches read ``ui.view_gui_state(v)`` -- MATLAB's ``guidata(view.figure)``: the
  values of the window that shows ``v`` (core/windows.py), None for a view without one --, which
  is this dict only while no window is open (a script's or a test's values, HeadlessUI)

A guard MATLAB does not have: :func:`open_session` stamps the mrSession.mat it reads
(``mlr.session_stamp``, io/session.py :class:`~mrpytools.io.session.SessionStamp`) and
:func:`save_session` checks that the file is still that one before overwriting it -- the same
session open in MATLAB's mrLoadRet may have saved scans added there meanwhile. A save declined
there leaves ``mlr.unsaved_change`` set until a later save succeeds: the window asks again
before it closes (:func:`confirm_quit`), and core/lastview.py's ``mr_save_view`` fits
mrLastView.mat to the session on disk. Commands that save while they work (Average, Concatenate,
motion compensation) ask once, before they start (:func:`check_session_file`).

Read-only (not in MATLAB, which has no such mode): ``mlr.read_only`` -- set by the GUI started
with ``--read-only`` (gui/app.py, and gui/mainwindow.py when a read-only window opens its view),
by a script (``mlr.read_only = True`` after :func:`open_session`, or ``open_session(folder,
read_only=True)``) -- means that nothing is written into the session. **It sticks to the folder
for the rest of the process**: :func:`close_session` remembers a folder whose session closes
read-only (and forgets it when it closes writable), and :func:`open_session` -- also when
:func:`mr_globals` or ``new_view`` open the current folder's session by themselves, e.g. after
the last window or the last view closed the session -- opens a remembered folder read-only again,
with a warning saying so; ``open_session(folder, read_only=False)`` makes it writable (and
forgets it). Once any session closed read-only in the process, :func:`mr_globals` opens every
folder read-only (with a warning): a script whose window closed its session must not reopen the
current folder's session -- maybe another one -- writable (2026-12-08). (Until 2026-12-07 the flag went with the session: a script's second window, or a
call after the session closed, was writable again -- and closing that window wrote
mrLastView.mat.) The window refuses the commands that would write before their dialogs, with
:func:`read_only_message` in the status bar (plugins/registry.py ``writes_session``,
``read_only_refusal``); below them every writer the window can reach refuses whatever calls it
(io/writeguard.py lists them): io/writeguard.py's
:func:`~mrpytools.io.writeguard.check_write`, whose guard this module installs
(:func:`check_writable` is the same check), raises :class:`ReadOnlySessionError` for a write into
the session or to a path inside its folder -- and, for the session's data outside its folder
(``anywhere``: makeFlat's patch, Import FreeSurfer subject's files), wherever it goes --, and
:func:`save_session` / :func:`check_session_file` refuse at once. Scripts and tests never set the
flag unless they mean it, so they write as before.
"""

from __future__ import annotations

import inspect
import os

from ..io import matfile
from ..io import session as session_io
from ..io import writeguard
from ..io.matfile import MatStruct, MatStructArray, as_list
from ..io.session import SessionChangedError
from ..io.writeguard import ReadOnlySessionError
from . import memo
from .ui import UserInterface

__all__ = ["MLRState", "mlr", "mr_globals", "open_session", "save_session", "close_session",
           "as_struct_array", "SessionChangedError", "OVERWRITE", "CANCEL", "check_session_file",
           "confirm_quit", "QUIT_WITHOUT_SAVING", "ReadOnlySessionError", "READ_ONLY_WHAT",
           "read_only_message", "check_writable", "read_only_folders"]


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
        #: set when a save of mrSession.mat was declined (io/session.py SessionChange): memory
        #: then holds changes the file lacks, until a save succeeds. confirm_quit asks about it;
        #: core/lastview.py mr_save_view fits mrLastView.mat to the file
        self.unsaved_change = None
        #: the session is open read-only (the GUI's --read-only: gui/app.py, and gui/mainwindow.py
        #: when a read-only window opens its view; a script's ``mlr.read_only = True`` or
        #: ``open_session(folder, read_only=True)``): nothing is written into it -- the window
        #: refuses the commands that would write, and the writers refuse whatever calls them
        #: (ReadOnlySessionError: io/writeguard.py, save_session). Cleared here with the session,
        #: but close_session remembers the folder, which open_session opens read-only again
        #: (module docstring)
        self.read_only: bool = False
        self.version: float = 4.7
        self.views: list = []          # index = viewNum - 1; deleted views are None
        self.caches: list = []
        self.callbacks: dict = {}      # name -> list of callables (MLR.callbacks)
        self.interrogator: dict = {}   # viewNum -> dict (MLR.interrogator{viewNum})
        self.default_interrogators: list = []
        self.clipboard: list = []      # MLR.clipboard: copied ROIs
        self.colormaps: list = []
        #: MLR.panels: the panels plugins added to the views' windows (core/panels.py Panel, in
        #: the order added; each reads as MATLAB's {name, handle, percentSize, visible}); None
        #: before the first, as MATLAB's MLR has no 'panels' field then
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
        """``mlr.ui.gui_state``: the interface's own widget values (None: no GUI). viewGet's GUI
        branches read ``mlr.ui.view_gui_state(v)`` -- the values of the window that shows the
        view (core/windows.py WindowsUI), each main window keeping its own --, which is this
        only while no window is open (core/ui.py UserInterface.view_gui_state)."""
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

#: the session folders whose session closed read-only in this process (each as
#: os.path.realpath): open_session opens them read-only again -- the module docstring's
#: "Read-only". close_session adds a folder when its session closes read-only and takes it out
#: when it closes writable; ``open_session(folder, read_only=True / False)`` adds / takes it out
#: at once. (tests/conftest.py empties it before every test.)
_read_only_folders: set = set()


def _folder_key(path) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _same_folders(key) -> set:
    """The remembered folders that are ``key`` -- spelt so, or another path of it (a symlink, the
    case of a letter on macOS: os.path.samefile)."""
    out = set()
    for other in _read_only_folders:
        if other == key:
            out.add(other)
            continue
        try:
            if os.path.samefile(other, key):
                out.add(other)
        except OSError:                     # (one of them gone: not the same folder now)
            continue
    return out


def read_only_folders() -> list:
    """The session folders this process opens read-only again (closed read-only: the module
    docstring's "Read-only"), sorted."""
    return sorted(_read_only_folders)


def _remember_read_only(home_dir, read_only) -> None:
    key = _folder_key(home_dir)
    _read_only_folders.difference_update(_same_folders(key))
    if read_only:
        _read_only_folders.add(key)


def _remembered_read_only(home_dir) -> bool:
    return bool(_same_folders(_folder_key(home_dir)))


def open_session(home_dir, read_only=None) -> MLRState:
    """Load ``<home_dir>/mrSession.mat`` into the global state (closing any open session).

    groups and each group's scanParams/auxParams are normalised to MatStructArray (a 1x1
    struct array is the same thing as a struct in MATLAB, so files written back are
    identical in MATLAB's eyes). The file read is stamped (``mlr.session_stamp``) for
    :func:`save_session`'s check against a second writer.

    ``read_only`` (``mlr.read_only``: nothing is written into the session -- the module
    docstring's "Read-only"): True / False open the session read-only / writable, and remember
    / forget the folder as one to open read-only again; None (the default) opens it writable,
    unless its session closed read-only earlier in this process (:func:`close_session`
    remembers that): then read-only again, with a warning '(open_session) <folder> was open
    read-only in this process: opened read-only again -- open_session(<folder>,
    read_only=False) to write'. :func:`mr_globals` and ``new_view``, which open the current
    folder's session when none is open, come here with None.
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
    if read_only is None:
        again = _remembered_read_only(home_dir)
        mlr.read_only = again
    else:
        again = False
        mlr.read_only = bool(read_only)
        _remember_read_only(home_dir, mlr.read_only)
    for p in problems:
        mlr.warn(f"(loadSession) {p}")
    if again:
        mlr.warn(f"(open_session) {home_dir} was open read-only in this process: opened "
                 f"read-only again -- open_session({home_dir!r}, read_only=False) to write")
    return mlr


def mr_globals(home_dir=None) -> MLRState:
    """mrGlobals: make sure a session is loaded (from ``home_dir`` or the current directory).
    Through :func:`open_session` (``read_only`` None): a folder whose session closed read-only
    earlier in this process is opened read-only again -- and so is any other folder once some
    session closed read-only in this process (port only, 2026-12-08), with a warning: a script
    that opened one session read-only by path, whose window was then closed, would otherwise
    open the current folder's session -- another one, writable -- at its next call (and closing
    that window wrote its mrLastView.mat). ``open_session(folder, read_only=False)`` opens a
    folder writable."""
    if home_dir is None:
        if mlr.is_open:
            return mlr
        home_dir = os.getcwd()
    home_dir = os.path.abspath(os.path.expanduser(os.fspath(home_dir)))
    if mlr.is_open and mlr.home_dir == home_dir:
        return mlr
    if os.path.isfile(os.path.join(home_dir, "mrSession.mat")):
        if _read_only_folders and not _remembered_read_only(home_dir):
            others = ", ".join(read_only_folders())
            open_session(home_dir, read_only=True)
            mlr.warn(f"(mrGlobals) No session was open: opened the current folder's session, "
                     f"{home_dir}, read-only -- a session was open read-only earlier in this "
                     f"process ({others}). To work on a session open it yourself: "
                     f"open_session(<folder>, read_only=True), or read_only=False to write")
        else:
            open_session(home_dir)
    return mlr


#: the answers of save_session's question (``mlr.ui.ask_question``); Cancel is the default
OVERWRITE, CANCEL = "Overwrite", "Cancel"
_SAVE = "Save"                      # (the choice when the file has gone)
#: confirm_quit's third answer
QUIT_WITHOUT_SAVING = "Quit without saving"
_ABSENT = object()                  # (save_session: the file was gone, and saving was agreed)
_MAX_CHECKS = 10


def save_session(backup: bool = True, *, force: bool = False):
    """saveSession: write MLR.session and MLR.groups to <homeDir>/mrSession.mat (with a copy of
    the file it replaces as mrSession.mat.bak if ``backup``). Returns the path written.

    Not in MATLAB -- a guard against a second writer: if the file is no longer the one this
    session was read from or last saved to (``mlr.session_stamp``; e.g. MATLAB's mrLoadRet has
    the same session open and saved scans it added by averaging, concatenation or motion
    compensation), ``mlr.ui.ask_question`` asks whether to overwrite it. Cancel -- and the
    answer without a GUI, whose default is Cancel -- raises :class:`SessionChangedError` and
    writes nothing, so that the calling command stops instead of carrying on as if it had saved;
    its change stays in memory only, and ``mlr.unsaved_change`` remembers that until a save
    succeeds (:func:`confirm_quit`). ``force=True`` overwrites without asking (scripts that mean
    it). Overwriting a changed file first keeps the version the user agreed to overwrite as
    mrSession.overwritten-<time>.mat.

    The session is serialised first (io/session.py :class:`PendingSessionFile`, ~60 ms for the
    example session); the file on disk is checked after that, immediately before the new file is
    renamed into place -- again after a question, which takes the user's time -- and the stamp
    is built from the bytes written, not by reading the file back. A file that holds the same
    content written by another program (MATLAB encodes text and numbers differently) is no
    change. A session that was never read from a file has no stamp to compare with -- one built
    in memory by a script or test -- and is written as before (mrInit writes its new
    mrSession.mat itself; opening the session afterwards stamps it); after viewSet homeDir the
    new directory's mrSession.mat, if there is one, is compared with the stamp all the same.

    A session open read-only (``mlr.read_only``) is not written: :class:`ReadOnlySessionError`,
    before anything else (the change stays in memory; ``mlr.unsaved_change`` is not set -- there
    is nothing to ask about when the window closes)."""
    return _save_session(backup, force)


def check_session_file(command: str):
    """Before a command that saves mrSession.mat while it works -- Average, Concatenate, the
    motion-compensation commands, which write time series and add scans one after another --
    ask now, once, if the file has changed since mrPyTools read or last wrote it: Overwrite
    writes mrPyTools' session at once (the command's own saves then ask nothing), Cancel raises
    :class:`SessionChangedError` before anything is computed or written (``command`` -- e.g.
    'Average time series' -- is named in the question and in the message). A Cancel here leaves
    no change of mrPyTools' in memory, so ``mlr.unsaved_change`` is not set. Nothing happens if
    the file is unchanged (or the session has no stamp). A session open read-only
    (``mlr.read_only``) raises :class:`ReadOnlySessionError` with :func:`read_only_message`
    instead -- the command is not run, nothing is written."""
    if mlr.is_open and mlr.read_only:
        raise ReadOnlySessionError(read_only_message(command))
    if not mlr.is_open or mlr.session_stamp is None:
        return
    if session_io.session_change(mlr.home_dir, mlr.session_stamp) is None:
        return
    _save_session(True, False, command=command)


def _save_session(backup, force, command=None):
    if not mlr.is_open:
        raise RuntimeError("no session open")
    check_writable(what="mrSession.mat")        # (read-only: refused, nothing written)
    home, recorded = mlr.home_dir, mlr.session_stamp
    pending = session_io.PendingSessionFile(home, mlr.session, mlr.groups)
    overwritten, kept = None, None
    try:
        expected = recorded              # the file that may be replaced without a question
        current = None
        for _ in range(_MAX_CHECKS):
            current = session_io.session_stamp(home)
            if expected is _ABSENT:
                change = (None if current is None
                          else session_io.SessionChange(pending.path, recorded, current))
            else:
                change = session_io.session_change(home, expected, current)
            if change is None:
                if (expected is None or expected is _ABSENT or current is None
                        or current.sha256 == expected.sha256
                        or current.content_sha256 == expected.content_sha256):
                    break
                # the same content written differently (decoded and compared, which takes a
                # while): accept that version, and check once more that it is still there
                expected = current
                continue
            if expected is not recorded:  # changed again while the question was up
                change = session_io.SessionChange(change.path, recorded, change.current)
            if not force:
                lost, readable = _what_would_go(change)
                choices = [OVERWRITE, CANCEL] if change.current is not None else [_SAVE, CANCEL]
                answer = mlr.ui.ask_question(_changed_question(change, lost, readable, command),
                                             choices, CANCEL)
                if answer not in (OVERWRITE, _SAVE):
                    if command is None:
                        mlr.unsaved_change = change
                    raise SessionChangedError(_changed_message(change, lost, readable, command),
                                              change, summary=_summary(change, command))
            if change.current is not None:
                kept = session_io.keep_overwritten_copy(home, change.current) or kept
            overwritten = change
            expected = change.current if change.current is not None else _ABSENT
        stamp = pending.commit(current, backup=backup)
    finally:
        pending.discard()
    mlr.session_stamp = stamp
    mlr.unsaved_change = None
    if pending.backup_problem:
        mlr.warn(f"(saveSession) {pending.backup_problem}")
    if overwritten is not None:
        if overwritten.current is None:
            mlr.disp("(saveSession) mrSession.mat had been deleted or renamed since mrPyTools read "
                     "it; written again")
        else:
            what = ("was another session's file" if overwritten.moved
                    else "had been changed by another program since mrPyTools read it")
            mlr.disp(f"(saveSession) mrSession.mat {what}; overwritten"
                     + (f" (that version is kept as {os.path.basename(kept)})" if kept else ""))
    return pending.path


#: what the question says when the file is a MAT v7.3 one (mrpytools cannot read HDF5)
_V73 = ("It is now a MAT v7.3 (HDF5) file, which mrPyTools cannot read: MATLAB saves "
        "mrSession.mat in the format of its MAT-file preference (Preferences > General > "
        "MAT-Files). With 'MATLAB Version 7 or later' chosen there -- or after "
        "save('mrSession.mat','session','groups','-v7') in MATLAB, in the session directory -- "
        "mrPyTools can read it.")


def _what_would_go(change):
    """``(sentence, readable)``: the groups and scans in the changed file that mlr.groups lacks,
    as one sentence, from the bytes the change stamped (what is overwritten); ``readable`` is
    False if mrPyTools cannot read the file (then the sentence says why)."""
    cur = change.current
    if cur is None:
        return "", True
    if cur.hdf5:
        return _V73, False
    try:
        disk = matfile.loadmat(cur.data).get("groups")
    except Exception as e:  # noqa: BLE001  (not a session file mrPyTools reads: say so)
        return f"mrPyTools cannot read it ({type(e).__name__}: {e}).", False
    lost = session_io.session_differences(disk, mlr.groups)
    if not lost:
        return ("No group or scan of the file is missing here, but other changes (descriptions, "
                "frames, stimulus files, ...) would be lost."), True
    return "Only in the file, and lost if it is overwritten: " + "; ".join(lost) + ".", True


def _what_happened(change) -> str:
    if change.current is None:
        return "has been deleted or renamed since mrPyTools read or last wrote it"
    if change.moved:
        return (f"in {os.path.dirname(change.path)} is not the file mrPyTools read or last wrote "
                f"({change.recorded.path}): the session's directory was changed (viewSet homeDir) "
                "or a link re-pointed, and it holds another session file")
    return "was changed by another program after mrPyTools read or last wrote it"


def _changed_question(change, lost, readable, command=None) -> str:
    if command:
        first = f"Before '{command}': mrSession.mat {_what_happened(change)} ({change.describe()})."
    else:
        first = f"mrSession.mat {_what_happened(change)} ({change.describe()})."
    if change.current is None:
        what = (f"Save mrPyTools' session there now, or Cancel: '{command}' is not run."
                if command else
                "Save mrPyTools' session there anyway, or Cancel: nothing is written, and what "
                "this command changed stays in mrPyTools' memory only.")
        return f"{first} {what}"
    who = "" if change.moved else " Is the same session open in MATLAB's mrLoadRet?"
    reopen = ""
    if readable and not change.moved:
        reopen = (" (to work on the other program's version instead, close and reopen the "
                  "session)" if command else
                  " (to get the other program's changes, close and reopen the session)")
    if command:
        cancel = f"Cancel: '{command}' is not run, and nothing is written{reopen}."
        how = "Overwrite it now with mrPyTools' session"
    else:
        cancel = ("Cancel: nothing is written, and what this command changed stays in "
                  f"mrPyTools' memory only{reopen}.")
        how = "Overwrite it with mrPyTools' session"
    return (f"{first}{who} {lost}\n\n{how} (the file on disk is kept as "
            f"mrSession.overwritten-<date>-<time>.mat), or {cancel}")


def _changed_message(change, lost, readable, command=None) -> str:
    what = ("has been deleted or renamed since mrPyTools read or last wrote it"
            if change.current is None
            else "is another session's file, not the one mrPyTools read or last wrote"
            if change.moved
            else "was changed by another program (MATLAB's mrLoadRet?) after mrPyTools read or "
                 "last wrote it")
    head = f"'{command}' was not run" if command else "mrSession.mat was not saved"
    what = f"mrSession.mat {what}" if command else f"it {what}"
    tail = (" Nothing was changed." if command else " What this command changed is in memory only.")
    if not readable:
        tail += " save_session(force=True) overwrites the file."
    elif command:
        tail += (" Reopen the session to work on the other program's version, or "
                 "save_session(force=True) to overwrite it.")
    else:
        tail += (" Reopen the session to get the other program's changes (losing this one's), or "
                 "save_session(force=True) to overwrite them.")
    return (f"{head}: {what} ({change.describe()})." + (f" {lost}" if lost else "") + tail)


def _summary(change, command=None) -> str:
    """The one line the GUI shows (status bar, log) for a declined save."""
    if command:
        why = ("was deleted or renamed, and saving it again" if change.current is None
               else "was changed by another program, and overwriting it")
        return f"'{command}' was not run: mrSession.mat {why} was cancelled"
    why = ("it was deleted or renamed, and saving it again was cancelled" if change.current is None
           else "another program changed it, and overwriting it was cancelled")
    return f"mrSession.mat was not saved ({why}): this command's change is in memory only"


def confirm_quit() -> bool:
    """mrQuit's question about unsaved changes, not in MATLAB: True to go on closing the window,
    False to keep it open. Only asked when a save of mrSession.mat was declined
    (``mlr.unsaved_change``): mrPyTools' memory then holds groups, scans or edits the file
    lacks, which would be lost without a word. ``mlr.ui.ask_question`` offers Overwrite (write
    mrPyTools' session now, keeping the version on disk as mrSession.overwritten-<time>.mat;
    Save if the file is gone), Quit without saving (those changes are lost; mrLastView.mat is
    then fitted to the session on disk by core/lastview.py ``mr_save_view``) or Cancel (the
    default, and the answer without a GUI: the window stays open). A failed write is reported
    and keeps the window open."""
    change = mlr.unsaved_change
    if change is None or not mlr.is_open:
        return True
    from .ui import report_error
    try:
        current, unreadable = session_io.session_stamp(mlr.home_dir), None
    except OSError as e:
        current, unreadable = None, str(e)
    gone = current is None and unreadable is None
    only_here, only_there = "", ""
    if gone:
        state = "and the file has since been deleted or renamed"
    elif unreadable is not None:
        state = f"and the file cannot be read now ({unreadable})"
    elif current.hdf5:
        state = "and the file is now a MAT v7.3 file, which mrPyTools cannot read"
    else:
        state = ("and the file was last modified at "
                 f"{session_io.format_time(current.mtime_ns / 1e9)}")
        try:
            disk = matfile.loadmat(current.data).get("groups")
            here = session_io.session_differences(mlr.groups, disk)
            there = session_io.session_differences(disk, mlr.groups)
            if here:
                only_here = (" Only in mrPyTools, and lost if you quit without saving: "
                             + "; ".join(here) + ".")
            if there:
                only_there = (" Only in the file, and lost if you overwrite it: "
                              + "; ".join(there) + ".")
        except Exception:  # noqa: BLE001  (an unreadable file: the question still stands)
            pass
    because = ("the file had been deleted or renamed" if change.current is None
               else "the file was another session's" if change.moved
               else "another program had changed the file")
    question = (
        f"mrPyTools' session has changes that are not in mrSession.mat: saving them was cancelled "
        f"because {because} ({change.describe()}), {state}."
        f"{only_here}{only_there}\n\n"
        + ("Save mrPyTools' session to mrSession.mat and quit" if gone else
           "Overwrite mrSession.mat with mrPyTools' session and quit (the version on disk is kept "
           "as mrSession.overwritten-<date>-<time>.mat)")
        + ", quit without saving (mrPyTools' unsaved changes are lost; time series files it "
          "wrote stay in their TSeries folders, unused; mrLastView.mat is fitted to the session "
          "on disk), or Cancel (do not quit).")
    first = _SAVE if gone else OVERWRITE
    answer = mlr.ui.ask_question(question, [first, QUIT_WITHOUT_SAVING, CANCEL], CANCEL)
    if answer == QUIT_WITHOUT_SAVING:
        return True
    if answer != first:
        return False
    try:
        save_session(force=True)
    except Exception as e:  # noqa: BLE001  (the window stays open; the user decides again)
        report_error(e, "Could not save mrSession.mat:", title="mrQuit")
        return False
    return True


def close_session():
    """mrQuit without saving / ``clear global MLR``. Also empties the memo caches
    (core/memo.py), which would otherwise keep the closed session's arrays alive. The panels
    plugins added to the views' windows are taken out of ``mlr.panels`` first, each with a
    'removed' event to the panel listeners (core/panels.py remove_panels), before ``mlr.reset()``
    discards them. A session open read-only (``mlr.read_only``) leaves its folder remembered:
    :func:`open_session` opens it read-only again (one closed writable is forgotten)."""
    if mlr.is_open and mlr.home_dir:
        _remember_read_only(mlr.home_dir, bool(mlr.read_only))
    if mlr.panels:
        from .panels import remove_panels
        remove_panels()
    mlr.reset()
    memo.clear_all()


# ----------------------------------------------------------------------------------------------
# read-only (the GUI's --read-only): nothing is written into the session
# ----------------------------------------------------------------------------------------------
#: what :func:`read_only_message` says a command would do, unless told otherwise
READ_ONLY_WHAT = "it writes into the session"


def read_only_message(title, what=None) -> str:
    """The status-bar message of a command that a session open read-only refuses before it runs:
    ``title`` is its name in messages (a registry entry's ``title``: 'Correlation analysis'),
    ``what`` why it is refused (default :data:`READ_ONLY_WHAT`)."""
    return (f"{title}: not run -- the session is open read-only (--read-only), and "
            f"{what or READ_ONLY_WHAT}. Open the session without --read-only to run it.")


def check_writable(path=None, *, what=None, anywhere=False):
    """Raise :class:`ReadOnlySessionError` -- write nothing -- when the session is open
    read-only (``mlr.read_only``) and ``path`` is inside its folder (io/writeguard.py inside), or
    ``path`` is None (a write into the session itself: mrSession.mat, a scan, an analysis, an ROI
    of the session), or ``anywhere`` (the session's data outside its folder: makeFlat's patch,
    Import FreeSurfer subject's files); ``what`` names it in the message. Nothing otherwise.
    (io/writeguard.py check_write, whose guard is :func:`_read_only_guard`.)"""
    writeguard.check_write(path, what=what, anywhere=anywhere)


def _read_only_guard(path, what, anywhere=False):
    """The guard io/writeguard.py's check_write asks while this module is loaded: while the
    session is open read-only it refuses a write into the session (``path`` None), to a path
    inside its folder, and -- ``anywhere`` -- to any path: :class:`ReadOnlySessionError`, with
    io/writeguard.py's message. (A path is compared with the folder only while the session is
    read-only: the comparison stats the path's folders.)"""
    if not mlr.read_only:
        return
    if path is None:
        raise ReadOnlySessionError(writeguard.not_written(what), None)
    in_folder = bool(mlr.home_dir) and writeguard.inside(path, mlr.home_dir)
    if not (in_folder or anywhere):
        return
    raise ReadOnlySessionError(writeguard.not_written(what, path, outside=not in_folder), path)


writeguard.install(_read_only_guard)
