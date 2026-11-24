"""Global mrLoadRet state: the Python counterpart of MATLAB's ``global MLR`` (mrGlobals.m).

MATLAB keeps one session per MATLAB process in ``MLR``::

    MLR.homeDir, MLR.session, MLR.groups, MLR.views{}, MLR.caches{}, MLR.callbacks, ...

Here the same lives in the module-level object :data:`mlr` (an :class:`MLRState`). Use
:func:`mr_globals` (like calling ``mrGlobals`` in a session directory) or :func:`open_session`.

Hooks for interactive behaviour (dialogs, GUI refreshes) are attributes of the state so the
non-GUI code never imports Qt:

* ``mlr.gui_set(view, param, value)``   — mlrGuiSet; no-op until a GUI installs itself
* ``mlr.ask(question, choices, default)`` — questdlg / mrParamsDialog; returns ``default``
  when no GUI is installed
* ``mlr.params_dialog(title, paramsInfo, defaults, callback=...)`` — mrParamsDialog (modeless with live callbacks)
* ``mlr.warn(msg)``                     — mrWarnDlg (default: ``warnings.warn``)
* ``mlr.progress(text, fraction)``      — progress bar (mrWaitBar); no-op until a GUI installs itself
* ``mlr.coranal_dialog(group, params)``  — corAnalGUI; None -> the (reconciled) params are used as they are
* ``mlr.eventrelated_dialog(group, scanList, useDefault)`` — eventRelatedGUI; None -> analysis/eventrelated.py's own dialog
* ``mlr.glm_dialog(group, scanList, useDefault)`` — eventRelatedGlmGUI; None -> analysis/glm.py's own dialog
* ``mlr.refresh_display(view_num)``     — refreshMLRDisplay; no-op until a GUI installs itself
"""

from __future__ import annotations

import os
import warnings

from ..io import session as session_io
from ..io.matfile import MatStruct, MatStructArray, as_list
from . import memo

__all__ = ["MLRState", "mlr", "mr_globals", "open_session", "save_session", "close_session",
           "as_struct_array"]


def _default_params_dialog(title, params_info, defaults=None, *, callback=None, callback_arg=None,
                           ok_callback=None, cancel_callback=None, modal=None):
    """No GUI: a modal dialog answers with its defaults; a modeless one (live callbacks) does nothing."""
    from .paramsinfo import defaults_of, parse_params_info
    if modal is None:
        modal = callback is None
    if not modal:
        return None
    vals = defaults_of(parse_params_info(params_info))
    vals.update(defaults or {})
    return vals


def as_struct_array(x) -> MatStructArray | None:
    """Normalise a struct / struct array / [] to a MatStructArray (None stays None)."""
    if x is None:
        return None
    if isinstance(x, MatStructArray):
        return x
    if isinstance(x, MatStruct):
        return MatStructArray([x], x.fieldnames, (1, 1))
    raise TypeError(f"expected a struct or struct array, got {type(x).__name__}")


class MLRState:
    """Everything MATLAB keeps in ``global MLR``."""

    def __init__(self):
        # interactive hooks (kept across sessions)
        self.gui_set = lambda view, param, value=None, *a: None
        self.ask = lambda question, choices=None, default=None: default
        # mrParamsDialog: modal -> the values (defaults without a GUI) / modeless with callbacks -> None
        self.params_dialog = _default_params_dialog
        self.warn = lambda msg: warnings.warn(msg, stacklevel=3)
        self.disp = lambda msg: None   # MATLAB disp() messages; set to print for verbosity
        self.refresh_display = lambda view_num: None   # refreshMLRDisplay(viewNum)
        self.progress = lambda text, fraction=None: None   # mrWaitBar: text, fraction 0..1 (>= 1 closes it)
        self.coranal_dialog = None                      # corAnalGUI: fn(groupName, params) -> params | None
        self.eventrelated_dialog = None                 # eventRelatedGUI: fn(groupName, scanList, useDefault) -> params | None
        self.glm_dialog = None                          # eventRelatedGlmGUI: fn(groupName, scanList, useDefault) -> params | None
        self.reset()

    def reset(self):
        """Forget the session and all views (hooks are kept)."""
        self.home_dir: str | None = None
        self.session: MatStruct | None = None
        self.groups: MatStructArray | None = None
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


mlr = MLRState()


def open_session(home_dir) -> MLRState:
    """Load ``<home_dir>/mrSession.mat`` into the global state (closing any open session).

    groups and each group's scanParams/auxParams are normalised to MatStructArray (a 1x1
    struct array is the same thing as a struct in MATLAB, so files written back are
    identical in MATLAB's eyes).
    """
    home_dir = os.path.abspath(os.path.expanduser(os.fspath(home_dir)))
    session, groups, problems = session_io.load_session(home_dir)
    close_session()
    mlr.home_dir = home_dir
    mlr.session = session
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


def save_session(backup: bool = True):
    """saveSession: write MLR.session and MLR.groups to <homeDir>/mrSession.mat."""
    if not mlr.is_open:
        raise RuntimeError("no session open")
    return session_io.save_session(mlr.home_dir, mlr.session, mlr.groups, backup=backup)


def close_session():
    """mrQuit without saving / ``clear global MLR``. Also empties the memo caches
    (core/memo.py), which would otherwise keep the closed session's arrays alive."""
    mlr.reset()
    memo.clear_all()
