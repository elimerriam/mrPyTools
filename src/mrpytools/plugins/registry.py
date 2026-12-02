"""The analysis registry: each analysis type and view-level menu command, defined in one place.

In mrLoadRet an analysis is spread over the Analysis menu of mrLoadRetGUI.fig and its callbacks,
the names its analysis struct stores (``type``, ``function``, ``guiFunction``,
``reconcileFunction``, ``mergeFunction``, resolved with feval/eval on the MATLAB path) and the
``interrogator`` its overlays name (mrInterrogator: ``which``). Plugins
(mrLoadRet/Plugin/<Name>/<Name>Plugin.m, installed by mlrPlugin when a view opens) add menu
items, interrogators and colormaps with mlrAdjustGUI. Here one registration holds all of that:

* :class:`AnalysisType` -- an analysis that installs an analysis struct (corAnal, erAnal,
  glmAnal, timeSeriesStats): its MATLAB names, its menu item, the driver that runs it, and the
  reconcile/merge functions and interrogators it brings;
* :class:`MenuCommand` -- a menu item that is not an analysis type: the Analysis menu's commands
  (motion compensation, averaging, concatenation, View/Modify Params & Recompute), the Plots
  menu's plots, Overlays, File > Import / Export, the imports of File > Base anatomy and File >
  ROI, Edit > Scan, Edit > Select Plugins, and disabled placeholders for what is not ported yet;
* :func:`register_interrogator` / :func:`register_function` -- functions found by name: the
  interrogators, and the reconcile/merge functions MATLAB calls with feval. An AnalysisType can
  bring its own;
* :func:`register_view_install` -- what a plugin does for each view whose window opens.

Built from the registry: the menus listed in :data:`REGISTRY_MENUS` (:func:`menu_description`,
a Qt-free tree that gui/mainwindow.py turns into QMenus and QActions); View/Modify Params &
Recompute (:func:`recompute_analysis`); and plot/interrogators.py's ``INTERROGATORS`` /
``find_interrogator`` and analysis/reconcile.py's ``RECONCILE_FUNCTIONS`` /
``register_function`` / ``feval``, which are views onto the two function tables here.

Which menus: a menu that holds view-level commands is built from the registry -- one
registration per item, nothing in the GUI. The window keeps hard-coded only the items that need
the window itself (Plots > Interrogate Overlay's check state, the file dialogs of the Load/Save
items, Quit, Close Window, the ROI drawing tools, ...); they sit outside the registry's menus or
sections (Interrogate Overlay heads the Plots menu, above the registry's items; the /Edit
section -- Select Plugins and what plugins add to Edit -- comes after the window's Edit > ROI
submenu, before Preferences; the /File/Base anatomy section -- Use current scan, Export surface,
the imports, and what plugins add there (mlrAnatomy's Make plane) -- comes after the window's
Load and Load from volume directory, before its Save and Save As...; the /File/ROI section --
Load from volume directory, Import, and what plugins add (Import Freesurfer Label) -- after the
window's Load, before its Save selected ROI(s), Save Many and Save All; the /ROI section --
GLM_v2's Transform and what plugins add to the ROI menu -- after the window's Combine, before its
Restrict submenu).

A plugin's per-view part -- MATLAB's ``<Name>Plugin('install', v)``, which mlrPlugin runs for
every view whose window opens: the panels and controls it adds to the window (core/panels.py) and
the viewSet callbacks it registers -- is :func:`register_view_install`'d; core/lastview.py's
mr_open_window runs the installs (:func:`run_view_installs`) when a view is opened with a window,
before mrLastView.mat is restored, as mrOpenWindow does.

Read-only (the GUI's ``--read-only``, core/mlr.py ``mlr.read_only``): an entry marked
``writes_session`` -- every analysis, and the commands that add scans or groups or save
mrSession.mat -- is refused before it runs (:func:`read_only_refusal`, asked by the window), as is
a click with an interrogator registered with ``writes_session`` (makeFlat:
:func:`interrogator_read_only_refusal`). View/Modify Params & Recompute shows the analysis'
parameters all the same -- its dialogs run -- and only the recompute after OK is refused
(:func:`recompute_analysis`, :func:`recompute_writes_session`).

Functions are given as callables or as ``'package.module:attribute'`` strings. A string is
imported when the function is first needed and looked up again at every call: analysis modules
load only when used, this module imports none of them (no import cycles), and a monkeypatched
module attribute is the one that runs. The built-in registrations are in plugins/builtin.py,
imported at the end of this module; a plugin is a module ``mrpytools.plugins.<name>`` that makes
the same calls when :func:`load_plugins` imports it.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, NamedTuple, Optional, Union

__all__ = ["ANALYSIS_MENU", "REGISTRY_MENUS", "WINDOW_MENUS", "AnalysisType", "MenuCommand",
           "MenuEntry", "MenuNode", "FunctionTable", "Recomputed", "INTERROGATORS", "FUNCTIONS",
           "register_analysis", "register_command", "register_interrogator",
           "register_function", "menu_entry", "analysis_type", "analysis_types", "commands",
           "analysis_by_type", "analysis_by_gui_function", "analysis_type_of",
           "recompute_type_of", "entry_by_label",
           "entry_by_path", "find_interrogator", "interrogator_names", "interrogator_acts",
           "get_function", "has_function", "menu_description", "menu_outline", "menu_section",
           "menu_entries", "entry_enabled", "entry_label", "recompute_analysis",
           "recompute_done", "check_registry", "check_analysis_struct", "resolve", "snapshot",
           "restore", "load_plugins", "available_plugins", "is_plugin_name", "NOT_PLUGINS",
           "NO_PLUGIN_HELP", "register_view_install", "view_installs", "run_view_installs",
           "entry_writes_session", "read_only_refusal", "recompute_writes_session",
           "recompute_read_only_message", "interrogator_writes_session",
           "interrogator_read_only_refusal"]

log = logging.getLogger("mrpytools.plugins")

#: The Analysis menu's path.
ANALYSIS_MENU = "/Analysis"
#: The menus the main window builds from the registry (each in one place, in this order of
#: precedence: an item belongs to the longest of these that its menu path starts with). Items
#: elsewhere are refused (no window would show them). '/Edit' is the section of the Edit menu
#: between the window's ROI submenu and Preferences (MATLAB's Select Plugins is there);
#: '/File/Base anatomy' the section of that submenu between the window's Load from volume
#: directory and Save, '/File/ROI' the section of File > ROI between the window's Load and Save
#: selected ROI(s) (the window's items there open its file dialogs); '/ROI' the section of the
#: ROI menu between the window's Combine and its Restrict submenu (GLM_v2's Transform).
REGISTRY_MENUS = (ANALYSIS_MENU, "/Plots", "/Overlays", "/File/Import", "/File/Export",
                  "/Edit/Scan", "/Edit", "/File/Base anatomy", "/File/ROI", "/ROI")
#: Submenus inside a registry section that the window builds itself (they hold window-level
#: items: the ROI drawing tools, the Show modes, ...); nothing can be registered into them.
WINDOW_MENUS = ("/Edit/Group", "/Edit/Base Anatomy", "/Edit/Analysis", "/Edit/Overlay",
                "/Edit/ROI", "/ROI/Create", "/ROI/Add", "/ROI/Subtract", "/ROI/Restrict",
                "/ROI/Remove", "/ROI/Convert", "/ROI/Show")

FunctionRef = Union[Callable[..., Any], str]


# ==============================================================================================
# function references
# ==============================================================================================
def _is_ref_string(ref) -> bool:
    if not isinstance(ref, str):
        return False
    module, sep, attr = ref.partition(":")
    return (bool(sep and module and attr) and all(p.isidentifier() for p in module.split("."))
            and all(p.isidentifier() for p in attr.split(".")))


def _check_ref(ref, what):
    """``ref`` if it is a callable or a 'package.module:attribute' string; TypeError otherwise."""
    if callable(ref) or _is_ref_string(ref):
        return ref
    raise TypeError(f"{what}: expected a function or a 'package.module:attribute' string, "
                    f"got {ref!r}")


def resolve(ref):
    """The function a reference names: a callable as it is; for 'package.module:attribute' the
    module is imported (once: later calls find it in sys.modules) and the attribute looked up --
    at every call, so a reloaded or monkeypatched attribute is the one returned."""
    if isinstance(ref, str):
        module, _, attr = ref.partition(":")
        obj = importlib.import_module(module)
        for part in attr.split("."):
            obj = getattr(obj, part)
        return obj
    return ref


def _same_ref(a, b) -> bool:
    return a is b or (isinstance(a, str) and a == b)


class FunctionTable(MutableMapping):
    """Functions by name, in registration order (the interrogator popup lists them in this order).

    Reading an entry returns the function (a 'module:attribute' entry is imported then); ``name
    in table`` and iterating over the names import nothing. Assigning and deleting entries
    (``table[name] = f``, ``table.pop(name)``) work as on the plain dicts these tables replace;
    the register functions also refuse a name that is taken by another function. ``options``
    holds what a registration said about a function besides the function (an interrogator's
    ``background``), by name; assigning an entry directly gives it no options."""

    def __init__(self, kind: str):
        self.kind = kind
        self._refs: dict = {}
        self.options: dict = {}

    def __getitem__(self, name):
        return resolve(self._refs[name])

    def __setitem__(self, name, fn):
        if not isinstance(name, str) or not name:
            raise ValueError(f"{self.kind} name: expected a non-empty string, got {name!r}")
        self._refs[name] = _check_ref(fn, f"{self.kind} {name!r}")
        self.options.pop(name, None)

    def __delitem__(self, name):
        del self._refs[name]
        self.options.pop(name, None)

    def __iter__(self):
        return iter(self._refs)

    def __len__(self):
        return len(self._refs)

    def __contains__(self, name):
        return name in self._refs

    def ref(self, name):
        """The registered reference (a callable or a 'module:attribute' string), not imported."""
        return self._refs[name]

    def __repr__(self):
        return f"<{type(self).__name__} of {self.kind}s: {', '.join(self._refs)}>"


# ==============================================================================================
# the records
# ==============================================================================================
def _check_menu_path(path, what):
    if path is None:
        return None
    if (not isinstance(path, str) or not path.startswith("/") or path.endswith("/")
            or "" in path[1:].split("/")):
        raise ValueError(f"{what}: a menu path is '/Menu' or '/Menu/Submenu', got {path!r}")
    return path


def _named_functions(items, what):
    """``functions`` / ``interrogators`` of an AnalysisType: a mapping {name: function or
    reference}, or names alone (registered separately: the value is None)."""
    if isinstance(items, str):
        items = (items,)
    pairs = items.items() if isinstance(items, Mapping) else ((n, None) for n in items)
    out = {}
    for name, fn in pairs:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{what}: {name!r} is not a function name")
        out[name] = None if fn is None else _check_ref(fn, f"{what} {name!r}")
    return MappingProxyType(out)


@dataclass(frozen=True, eq=False, kw_only=True)
class MenuEntry:
    """What :class:`AnalysisType` and :class:`MenuCommand` share: a name and a menu item.

    * ``name``: the registry key, unique among analyses and commands -- the MATLAB function's
      name (for an analysis, the ``function`` its struct stores); for the items of the other
      menus, the Tag of MATLAB's menu item (mrLoadRetGUI.fig, or the tag a plugin gives it), so
      that the name leads to its callback ``<tag>_Callback`` in mrLoadRetGUI.m.
    * ``label``: the menu item's text (it may contain '/').
    * ``run``: what the item does, called as ``run(view, *args)``; returns None when cancelled.
      A function or a 'module:attribute' string; None makes a disabled placeholder.
    * ``args``: further arguments of ``run`` (several items calling one function, as MATLAB's
      callbacks call plotMeanTSeries with different ROI and scan lists).
    * ``menu``: the menu it is in -- one of :data:`REGISTRY_MENUS` or a submenu of one, such as
      '/Analysis/Motion Compensation' or '/Plots/Mean Time Series' (a submenu is created by its
      first item); None: no menu item.
    * ``title``: its name in messages and error dialogs (default: ``label``); the status bar says
      '<title> done' when ``run`` returns something other than None.
    * ``after``: put the item after this one -- its full path, e.g. '/Analysis/Correlation
      Analysis' -- or first in its menu ('/Analysis/'), like mlrAdjustGUI's location argument;
      default: after the items registered before it. Several items after the same one keep
      their registration order.
    * ``separator``: a separator line above the item.
    * ``shortcut``: a key sequence in Qt's portable text ('Ctrl+R'), or None.
    * ``enable_if``: a rule ``enable_if(view) -> bool`` the GUI applies when the menu opens
      (mlrGuiSet's enabling, e.g. Calculate Distance only for flats); None: enabled whenever
      there is something to run. A submenu is disabled when none of its items is enabled.
    * ``label_for``: a rule ``label_for(view) -> str`` giving the item's text for the view when
      the menu opens (the Flat Viewer item reads 'Surface Viewer' for a surface, as mlrGuiSet
      'baseType' sets it); the registry key and ``path`` keep ``label``.
    * ``wait_cursor``: the GUI shows the wait cursor while it runs, dialogs included (as it did
      for the time-series commands).
    * ``done``: ``done(result) -> str | None``, the status-bar message instead of '<title> done'.
    * ``background``: ``run`` accepts a ``runner=`` keyword (core/jobs.py): the GUI passes its job
      runner, and when ``run`` hands its computation over it returns the started
      :class:`~mrpytools.core.jobs.BackgroundJob` at once; the runner then reports the job's end
      itself (status line, error dialog). The analyses split into prepare/compute/install set it,
      and View/Modify Params & Recompute, which hands the runner on.
    * ``concurrent``: the item may run while an analysis computes in the background (a command
      that only reads and plots, as the interrogators); the others wait for it (one analysis at
      a time; their items are disabled meanwhile).
    * ``writes_session``: running the item writes into the session -- an analysis, a new scan or
      group, mrSession.mat: a session open read-only (the GUI's --read-only, core/mlr.py
      ``mlr.read_only``) refuses it before it runs, before any dialog, with a status-bar message
      (:func:`read_only_refusal`; the item stays enabled, so that choosing it says why). True or
      False -- an :class:`AnalysisType` writes by default, a :class:`MenuCommand` not -- or a rule
      ``writes_session(view) -> bool`` for an item that writes only in some states, or whose
      writing part is refused later (Spike detection computes and saves only for a scan without
      stored spike information -- a stored one is shown; View/Modify Params & Recompute shows
      the parameters and refuses only the recompute: :func:`recompute_writes_session`). Items
      that write only a file the user chooses (the exports, Save As...) or the preferences are
      no writers here: io/writeguard.py refuses such a file inside the session's folder all the
      same.
    """
    name: str
    label: str
    run: Optional[FunctionRef] = None
    args: tuple = ()
    menu: Optional[str] = ANALYSIS_MENU
    title: Optional[str] = None
    after: Optional[str] = None
    separator: bool = False
    shortcut: Optional[str] = None
    enable_if: Optional[FunctionRef] = None
    label_for: Optional[FunctionRef] = None
    wait_cursor: bool = False
    done: Optional[Callable[[Any], Optional[str]]] = None
    background: bool = False
    concurrent: bool = False
    writes_session: Any = False

    def __post_init__(self):
        cls = self.__class__.__name__
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"{cls}: name must be a non-empty string, got {self.name!r}")
        what = f"{cls} {self.name!r}"
        if not isinstance(self.label, str) or not self.label:
            raise ValueError(f"{what}: label must be a non-empty string")
        if self.run is not None:
            _check_ref(self.run, f"{what} run")
        if isinstance(self.args, list):
            object.__setattr__(self, "args", tuple(self.args))
        if not isinstance(self.args, tuple):
            raise TypeError(f"{what}: args must be a tuple (the arguments of run after the view)")
        _check_menu_path(self.menu, f"{what} menu")
        if self.after is not None and (not isinstance(self.after, str)
                                       or not self.after.startswith("/")):
            raise ValueError(f"{what}: after must be a menu path, got {self.after!r}")
        for f in ("enable_if", "label_for"):
            if getattr(self, f) is not None:
                _check_ref(getattr(self, f), f"{what} {f}")
        if self.shortcut is not None and not isinstance(self.shortcut, str):
            raise TypeError(f"{what}: shortcut must be a string such as 'Ctrl+R'")
        if self.done is not None and not callable(self.done):
            raise TypeError(f"{what}: done must be callable")
        for f in ("background", "concurrent"):
            if not isinstance(getattr(self, f), bool):
                raise TypeError(f"{what}: {f} must be True or False")
        if not isinstance(self.writes_session, bool):
            if self.writes_session is None or isinstance(self.writes_session, (int, float)):
                raise TypeError(f"{what}: writes_session must be True, False or a rule "
                                "writes_session(view) -> bool")
            _check_ref(self.writes_session, f"{what} writes_session")
        if self.title is None:
            object.__setattr__(self, "title", self.label)

    @property
    def path(self) -> Optional[str]:
        """The item's full menu path ('/Analysis/Correlation Analysis'); None without a menu."""
        return None if self.menu is None else f"{self.menu}/{self.label}"

    def call(self, *args, **kwargs):
        """``run(view, *self.args, *more, **kwargs)`` for ``call(view, *more, **kwargs)``, the
        function looked up now."""
        if self.run is None:
            raise RuntimeError(f"{self.title} is not available")
        return resolve(self.run)(*args[:1], *self.args, *args[1:], **kwargs)

    def done_text(self, result) -> Optional[str]:
        """The status-bar message after ``run`` returned ``result`` (None: no message -- also for a
        job still computing in the background, which reports its own end)."""
        from ..core.jobs import is_background_job
        if is_background_job(result):
            return None
        if self.done is not None:
            return self.done(result)
        return None if result is None else f"{self.title} done"


@dataclass(frozen=True, eq=False, kw_only=True)
class MenuCommand(MenuEntry):
    """A menu item that is not an analysis type: motion compensation, averaging, concatenation,
    View/Modify Params & Recompute, the plots of the Plots menu, the Edit > Scan, File > Import
    / Export and Overlays commands -- or a disabled placeholder (``run=None``) that an entry
    registered later under the same name or menu path replaces in place. The fields are
    :class:`MenuEntry`'s."""


@dataclass(frozen=True, eq=False, kw_only=True)
class AnalysisType(MenuEntry):
    """An analysis that installs an analysis struct. Besides :class:`MenuEntry`'s fields:

    * ``run``: the driver, ``run(view, params=None, **options)``: with no params it asks with
      its parameter dialog; it returns None when cancelled (today's analysis functions).
    * ``type``: MATLAB's ``analysis.type`` ('corAnal', 'erAnal', ...), also the directory it is
      saved in (<group>/<type>/<name>.mat); ``other_types``: further types the same function
      installs ('glmcAnal').
    * ``gui_function``: MATLAB's ``analysis.guiFunction``. View/Modify Params & Recompute finds
      the registration of the current analysis by it, as MATLAB evals it.
    * ``reconcile_function`` / ``merge_function``: the names the analysis stores in
      ``reconcileFunction`` / ``mergeFunction`` (feval); defaults as isanalysis.
    * ``functions``: the reconcile/merge functions it brings, {MATLAB name: function}, or only
      names for functions registered with :func:`register_function`.
    * ``interrogators``: the interrogators it brings, {name: function} (added to the
      interrogator popup in that order), or names of ones registered with
      :func:`register_interrogator`; ``default_interrogator``: the one its overlays name
      (default: the first).
    * ``ui_dialog``: the ``mlr.ui`` hook (core/ui.py) through which a user interface may replace
      the analysis' own parameter dialog, e.g. 'coranal_dialog'; the driver reads it.
    * ``recompute``: View/Modify Params & Recompute -- True: ``run(view)`` (the driver asks with
      its dialog); False: not available; a function: called as ``recompute(view, analysis)``
      -- with ``runner=`` (the GUI's job runner) too when the registration is ``background``.
    * ``recomputes``: the guiFunctions of analyses made by *other* registrations whose View/
      Modify Params & Recompute this one takes over -- its ``recompute`` gets those analyses
      (GLM_v2's recomputeAnalysisCallback, GLM_v2Plugin.m:633-637, recomputes eventRelated's
      and eventRelatedGlm's -- guiFunction eventRelatedGUI / eventRelatedGlmGUI -- with
      glmAnalysisGUI and glmAnalysis). A guiFunction is taken over by one registration at most.
    * ``prepare`` / ``compute`` / ``install``: the analysis' three stages (core/jobs.py; notes/05
      "An analysis runs in three stages"), which ``run`` calls after its dialog:
      ``prepare(view, params, **options) -> job`` reads what the computation needs from the view
      (GUI thread; None: nothing to do), ``compute(job, progress, cancelled) -> result`` computes
      without touching ``mlr``, a view or Qt (in a worker thread in the GUI), and
      ``install(view, result)`` installs, redraws and saves (GUI thread) and returns what ``run``
      returns. :meth:`run_stages` runs them with given params, without the dialog.
    * ``writes_session``: True by default -- every analysis saves its file into the session, so
      a session open read-only refuses it (:class:`MenuEntry`).
    * ``recompute_writes_session``: View/Modify Params & Recompute of its analyses writes into
      the session (True: it computes and saves again); False for a ``recompute`` that only shows
      the parameters (pRF's, as MATLAB's pRFGUI('params',...)). A session open read-only runs
      the recompute all the same when it only shows the parameters, or when it is ``background``
      -- its dialogs show them; the computation it then hands the job runner is refused
      (:func:`recompute_analysis`) --, and refuses it before any dialog otherwise
      (:func:`recompute_writes_session`).
    """
    type: str
    other_types: tuple = ()
    gui_function: Optional[str] = None
    reconcile_function: Optional[str] = "defaultReconcileParams"
    merge_function: Optional[str] = "defaultMergeParams"
    functions: Any = ()
    interrogators: Any = ()
    default_interrogator: Optional[str] = None
    ui_dialog: Optional[str] = None
    recompute: Any = True
    recomputes: tuple = ()
    prepare: Optional[FunctionRef] = None
    compute: Optional[FunctionRef] = None
    install: Optional[FunctionRef] = None
    writes_session: Any = True
    recompute_writes_session: bool = True

    def __post_init__(self):
        super().__post_init__()
        what = f"AnalysisType {self.name!r}"
        if self.run is None:
            raise ValueError(f"{what}: an analysis needs run (its driver)")
        if not isinstance(self.recompute_writes_session, bool):
            raise TypeError(f"{what}: recompute_writes_session must be True or False")
        if not isinstance(self.type, str) or not self.type:
            raise ValueError(f"{what}: type must be a non-empty string")
        others = (self.other_types,) if isinstance(self.other_types, str) else self.other_types
        others = tuple(others)
        if not all(isinstance(t, str) and t for t in others):
            raise ValueError(f"{what}: other_types must be strings")
        object.__setattr__(self, "other_types", others)
        taken = (self.recomputes,) if isinstance(self.recomputes, str) else tuple(self.recomputes)
        if not all(isinstance(g, str) and g.isidentifier() for g in taken):
            raise ValueError(f"{what}: recomputes must be guiFunction names")
        if self.gui_function is not None and self.gui_function in taken:
            raise ValueError(f"{what}: recomputes names its own guiFunction")
        object.__setattr__(self, "recomputes", taken)
        for f in ("gui_function", "reconcile_function", "merge_function",
                  "default_interrogator", "ui_dialog"):
            val = getattr(self, f)
            if val is not None and (not isinstance(val, str) or not val):
                raise ValueError(f"{what}: {f} must be a non-empty string or None")
        object.__setattr__(self, "functions", _named_functions(self.functions,
                                                               f"{what} functions"))
        object.__setattr__(self, "interrogators", _named_functions(self.interrogators,
                                                                   f"{what} interrogators"))
        if self.default_interrogator is None and self.interrogators:
            object.__setattr__(self, "default_interrogator", next(iter(self.interrogators)))
        if not isinstance(self.recompute, bool):
            _check_ref(self.recompute, f"{what} recompute")
        for f in ("prepare", "compute", "install"):
            if getattr(self, f) is not None:
                _check_ref(getattr(self, f), f"{what} {f}")

    @property
    def types(self) -> tuple:
        """``(type, *other_types)``."""
        return (self.type,) + self.other_types

    def run_stages(self, view, params, *, runner=None, progress=None, **options):
        """Run the analysis' three stages with ``params`` -- as its dialog and reconciliation
        leave them; no dialog is shown --: ``prepare(view, params, **options)``, then compute and
        install in this thread (``progress(fraction, text)`` gets compute's reports), or by a job
        ``runner`` (core/jobs.py run_task). Returns install's value or the runner's
        BackgroundJob; None when prepare found nothing to do."""
        if self.prepare is None or self.compute is None or self.install is None:
            raise RuntimeError(f"{self.title} is not split into prepare/compute/install")
        from ..core.jobs import Task, run_task
        job = resolve(self.prepare)(view, params, **options)
        if job is None:
            return None
        return run_task(Task(self.name, view, job, resolve(self.compute), resolve(self.install)),
                        runner, progress)


# ==============================================================================================
# the registry
# ==============================================================================================
class _Registry:
    """The registry's contents (one per process, like MATLAB's path)."""

    def __init__(self):
        self.entries: dict = {}            # name -> AnalysisType | MenuCommand, in menu order
        self.interrogators = FunctionTable("interrogator")
        self.functions = FunctionTable("reconcile/merge function")
        self.view_installs: dict = {}      # plugin name -> install(view), in registration order
        #: interrogator name -> True or what it writes (register_interrogator writes_session)
        self.interrogator_writes: dict = {}


_registry = _Registry()

#: Interrogator functions by name -- plot/interrogators.py's ``INTERROGATORS`` is this object.
INTERROGATORS = _registry.interrogators
#: Reconcile/merge functions by MATLAB name -- analysis/reconcile.py's ``RECONCILE_FUNCTIONS``.
FUNCTIONS = _registry.functions


def _is_placeholder(entry) -> bool:
    return isinstance(entry, MenuCommand) and entry.run is None


def _register_into(table, name, fn, replace, options=None):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"(register) {table.kind} name: {name!r} is not a function name")
    fn = _check_ref(fn, f"{table.kind} {name!r}")
    if name in table and not replace and not _same_ref(table.ref(name), fn):
        raise ValueError(f"(register) {table.kind} {name!r} is already registered "
                         f"({table.ref(name)!r}); pass replace=True to replace it")
    table._refs[name] = fn              # an existing name keeps its place
    table.options.pop(name, None)
    if options:
        table.options[name] = dict(options)


def register_interrogator(name: str, fn, *, replace: bool = False, background: bool = False,
                          writes_session=False):
    """Make ``fn`` the interrogator called ``name`` (mlrAdjustGUI 'add','interrogator'; a click
    with Plots > Interrogate Overlay on calls ``fn(view, overlayNum, scan, x, y, z, rois,
    shift_down=...)``, see plot/interrogators.py). New names are added at the end of the
    interrogator popup. A name registered to another function raises unless ``replace``.

    ``background=True``: the interrogator acts rather than plots (makeFlat makes a flat base):
    it is also passed ``runner=`` (the GUI's job runner, core/jobs.py) to compute in the
    background, returns no figure, and no graph window opens for it (:func:`interrogator_acts`).

    ``writes_session``: a click writes data (makeFlat: a flat patch beside the surfaces, and a
    base), so a session open read-only refuses it before it runs, with a status-bar message
    (:func:`interrogator_read_only_refusal`). True, or a text saying what it writes for that
    message ('it writes a flat patch ...')."""
    if not isinstance(background, bool):
        raise TypeError(f"(register_interrogator) {name!r}: background must be True or False")
    if not (isinstance(writes_session, bool) or (isinstance(writes_session, str)
                                                 and writes_session.strip())):
        raise TypeError(f"(register_interrogator) {name!r}: writes_session must be True, False "
                        "or a text saying what it writes")
    _register_into(INTERROGATORS, name, fn, replace,
                   {"background": True} if background else None)
    if writes_session:
        _registry.interrogator_writes[name] = writes_session
    else:
        _registry.interrogator_writes.pop(name, None)


def register_function(name: str, fn, *, replace: bool = False):
    """Make ``fn`` the reconcile or merge function MATLAB code names ``name`` (what
    ``feval(analysis.reconcileFunction, ...)`` calls; analysis/reconcile.py). A name registered
    to another function raises unless ``replace``."""
    _register_into(FUNCTIONS, name, fn, replace)


def _menu_chain(menu) -> list:
    """'/Analysis/Motion Compensation' -> ['/Analysis', '/Analysis/Motion Compensation']."""
    parts = menu[1:].split("/")
    return ["/" + "/".join(parts[:k]) for k in range(1, len(parts) + 1)]


def _under(menu, top) -> bool:
    return menu == top or menu.startswith(top + "/")


def menu_section(menu) -> Optional[str]:
    """The registry menu (:data:`REGISTRY_MENUS`) that the menu path ``menu`` belongs to -- the
    longest one it starts with -- or None: '/Edit/Scan/Transforms' -> '/Edit/Scan', '/Plots/Mean
    Time Series' -> '/Plots', '/Edit' -> '/Edit', '/View' -> None. A window-built submenu
    (:data:`WINDOW_MENUS`) belongs to none."""
    if not isinstance(menu, str) or any(_under(menu, w) for w in WINDOW_MENUS):
        return None
    tops = [m for m in REGISTRY_MENUS if _under(menu, m)]
    return max(tops, key=len) if tops else None


def _check_menu(entry, others):
    if entry.menu is None:
        return
    if menu_section(entry.menu) is None:
        if any(_under(entry.menu, w) for w in WINDOW_MENUS):
            raise ValueError(f"(register) {entry.name!r}: the window builds {entry.menu!r} "
                             "itself; nothing can be registered into it")
        raise ValueError(f"(register) {entry.name!r}: only items of {', '.join(REGISTRY_MENUS)} "
                         "can be registered (no other menu is built from the registry), "
                         f"got menu {entry.menu!r}")
    chain = _menu_chain(entry.menu)
    for e in others:
        if e.path is None:
            continue
        if e.path in chain:
            raise ValueError(f"(register) {entry.name!r}: {e.path!r} is the menu item "
                             f"{e.name!r}, not a submenu")
        if e.menu == entry.path or e.menu.startswith(entry.path + "/"):
            raise ValueError(f"(register) {entry.name!r}: {entry.path!r} is a submenu (of "
                             f"{e.name!r}), not an item")
    if entry.path in REGISTRY_MENUS or entry.path in WINDOW_MENUS:
        raise ValueError(f"(register) {entry.name!r}: {entry.path!r} is a menu of the window, "
                         "not an item")


def _check_analysis(entry, others, replace):
    # Types may be shared (GLM_v2's glmAnalysis also installs 'glmAnal' analyses, like
    # eventRelatedGlm): View/Modify Params & Recompute tells them apart by their guiFunction,
    # which must therefore be unique -- and so must the guiFunctions whose Recompute an analysis
    # takes over (``recomputes``).
    for e in others:
        if (isinstance(e, AnalysisType) and entry.gui_function is not None
                and entry.gui_function == e.gui_function):
            raise ValueError(f"(register) {entry.name!r}: guiFunction {entry.gui_function!r} "
                             f"is already registered by {e.name!r}")
        if isinstance(e, AnalysisType):
            for gui in entry.recomputes:
                if gui in e.recomputes:
                    raise ValueError(f"(register) {entry.name!r}: the Recompute of {gui!r} "
                                     f"analyses is already taken over by {e.name!r}")
    for table, items in ((FUNCTIONS, entry.functions), (INTERROGATORS, entry.interrogators)):
        for name, fn in items.items():
            if (fn is not None and name in table and not replace
                    and not _same_ref(table.ref(name), fn)):
                raise ValueError(f"(register) {entry.name!r}: {table.kind} {name!r} is already "
                                 f"registered ({table.ref(name)!r}); pass replace=True")


def _register_entry(entry, replace):
    """Add ``entry`` after checking everything, so a refused registration changes nothing. It
    takes the place of what it replaces: an entry of the same name (allowed with ``replace``,
    or if that one is a placeholder), and the entry at its menu path (likewise)."""
    entries = _registry.entries
    replaced = []
    old = entries.get(entry.name)
    if old is not None:
        if not (replace or _is_placeholder(old)):
            raise ValueError(f"(register) {entry.name!r} is already registered ({old.label!r}); "
                             "pass replace=True to replace it")
        replaced.append(old)
    if entry.path is not None:
        for e in entries.values():
            if e is not old and e.path == entry.path:
                if not (replace or _is_placeholder(e)):
                    raise ValueError(f"(register) the menu item {entry.path!r} is already "
                                     f"registered as {e.name!r}; pass replace=True to replace it")
                replaced.append(e)
    others = [e for e in entries.values() if not any(e is r for r in replaced)]
    _check_menu(entry, others)
    if isinstance(entry, AnalysisType):
        _check_analysis(entry, others, replace)
    new, placed = {}, False
    for name, e in entries.items():
        if any(e is r for r in replaced):
            if not placed:
                new[entry.name], placed = entry, True
        else:
            new[name] = e
    if not placed:
        new[entry.name] = entry
    entries.clear()
    entries.update(new)
    if isinstance(entry, AnalysisType):
        for table, items in ((FUNCTIONS, entry.functions), (INTERROGATORS, entry.interrogators)):
            for name, fn in items.items():
                if fn is not None:
                    table._refs[name] = fn
                    table.options.pop(name, None)


def register_analysis(analysis: AnalysisType, *, replace: bool = False) -> AnalysisType:
    """Register an analysis type: its menu item, its MATLAB names, the functions and
    interrogators it brings. Raises ValueError, changing nothing, when its name, menu path,
    guiFunction or a function name is taken -- unless ``replace`` (name and menu path only) or
    what it would replace is a placeholder. Types may be shared. Returns ``analysis``."""
    if not isinstance(analysis, AnalysisType):
        raise TypeError(f"expected an AnalysisType, got {type(analysis).__name__}")
    _register_entry(analysis, replace)
    return analysis


def register_command(command: MenuCommand, *, replace: bool = False) -> MenuCommand:
    """Register a menu command -- in the Analysis, Plots or Overlays menu, File > Import /
    Export, Edit > Scan, the Edit section, the sections of File > Base anatomy and File > ROI or
    the ROI menu's section (:data:`REGISTRY_MENUS`) -- with the same rules as
    :func:`register_analysis`: registering the name or the menu path of a placeholder replaces
    it in place (that is how a later port enables a disabled item)."""
    if not isinstance(command, MenuCommand):
        raise TypeError(f"expected a MenuCommand, got {type(command).__name__}")
    _register_entry(command, replace)
    return command


# ----------------------------------------------------------------------------------------------
# lookups
# ----------------------------------------------------------------------------------------------
def menu_entry(name: str):
    """The analysis type or command registered as ``name``, or None."""
    return _registry.entries.get(name)


def analysis_type(name: str) -> Optional[AnalysisType]:
    """The analysis type registered as ``name`` (its MATLAB function: 'corAnal'), or None."""
    e = _registry.entries.get(name)
    return e if isinstance(e, AnalysisType) else None


def analysis_types() -> list:
    """The registered analysis types, in registration (menu) order."""
    return [e for e in _registry.entries.values() if isinstance(e, AnalysisType)]


def commands() -> list:
    """The registered menu commands, in registration (menu) order."""
    return [e for e in _registry.entries.values() if isinstance(e, MenuCommand)]


def analysis_by_type(type_name) -> Optional[AnalysisType]:
    """The first registered analysis type that installs analyses of MATLAB type ``type_name``,
    or None."""
    return next((a for a in analysis_types() if type_name in a.types), None)


def analysis_by_gui_function(gui_function) -> Optional[AnalysisType]:
    """The analysis type whose MATLAB guiFunction is ``gui_function``, or None."""
    return next((a for a in analysis_types()
                 if a.gui_function is not None and a.gui_function == gui_function), None)


def entry_by_label(label):
    """The first registered entry whose menu item reads ``label``, or None."""
    return next((e for e in _registry.entries.values() if e.label == label), None)


def entry_by_path(path):
    """The entry whose menu item is at ``path`` ('/Analysis/GLM Analysis'), or None."""
    return next((e for e in _registry.entries.values() if e.path == path), None)


def _str_field(s, name):
    get = getattr(s, "get", None)
    val = get(name) if callable(get) else getattr(s, name, None)
    return val if isinstance(val, str) and val else None


def analysis_type_of(analysis) -> Optional[AnalysisType]:
    """The registration of an installed analysis struct: found by its ``guiFunction`` -- the
    function MATLAB's View/Modify Params & Recompute evals -- or, for an analysis without one,
    by its ``type``. None if nothing registered matches (e.g. a pRF analysis: guiFunction
    'pRFGUI', not ported)."""
    gui = _str_field(analysis, "guiFunction")
    if gui is not None:
        return analysis_by_gui_function(gui)
    t = _str_field(analysis, "type")
    return None if t is None else analysis_by_type(t)


def recompute_type_of(analysis) -> Optional[AnalysisType]:
    """The registration whose View/Modify Params & Recompute runs for an installed analysis
    struct: the one whose ``recomputes`` names the analysis' guiFunction (GLM_v2's glmAnalysis
    for eventRelated's and eventRelatedGlm's analyses), otherwise :func:`analysis_type_of`."""
    gui = _str_field(analysis, "guiFunction")
    if gui is not None:
        taker = next((a for a in analysis_types() if gui in a.recomputes), None)
        if taker is not None:
            return taker
    return analysis_type_of(analysis)


def find_interrogator(name):
    """The function of an interrogator name (mrInterrogator's ``which(interrogator)``), or None."""
    return INTERROGATORS.get(str(name).strip())


def interrogator_names() -> list:
    """The interrogator names, in registration order (the interrogator popup's entries)."""
    return list(INTERROGATORS)


def interrogator_acts(name) -> bool:
    """True for an interrogator that acts rather than plots: registered with
    ``background=True`` (makeFlat) or -- the older convention, still honoured -- a function
    with the attribute ``background = True``. False for an unknown name."""
    name = str(name).strip()
    if name not in INTERROGATORS:
        return False
    if INTERROGATORS.options.get(name, {}).get("background"):
        return True
    return bool(getattr(INTERROGATORS[name], "background", False))


def interrogator_writes_session(name) -> bool:
    """True for an interrogator registered with ``writes_session`` (makeFlat): a session open
    read-only refuses its click (:func:`interrogator_read_only_refusal`). False for an unknown
    name."""
    name = str(name).strip()
    return name in INTERROGATORS and bool(_registry.interrogator_writes.get(name))


def interrogator_read_only_refusal(name) -> Optional[str]:
    """The status-bar message with which a session open read-only (core/mlr.py
    ``mlr.read_only``) refuses a click with the interrogator ``name`` -- core/mlr.py
    read_only_message, saying what it writes (the text it was registered with) -- or None: the
    session is writable, or the interrogator writes nothing (:func:`interrogator_writes_session`).
    gui/mainwindow.py asks before it calls the interrogator."""
    from ..core.mlr import mlr, read_only_message
    name = str(name).strip()
    if not mlr.read_only or not interrogator_writes_session(name):
        return None
    what = _registry.interrogator_writes.get(name)
    return read_only_message(name, what if isinstance(what, str) else None)


def get_function(name):
    """The reconcile/merge function MATLAB code names ``name``, or None."""
    return FUNCTIONS.get(name) if isinstance(name, str) else None


def has_function(name) -> bool:
    """True when a reconcile/merge function of that name is registered."""
    return isinstance(name, str) and name in FUNCTIONS


# ----------------------------------------------------------------------------------------------
# the menu
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MenuNode:
    """An element of :func:`menu_description`: a submenu (``kind`` 'menu'; ``children`` are its
    elements) or an item (``kind`` 'analysis' or 'command'; ``name`` is the registry entry it
    runs). ``separator``: a separator line above it. ``enabled`` is False for an item with
    nothing to run (a placeholder), and for a submenu none of whose items is enabled."""
    label: str
    path: str
    kind: str
    name: Optional[str] = None
    children: tuple = ()
    separator: bool = False
    shortcut: Optional[str] = None
    enabled: bool = True

    @property
    def is_menu(self) -> bool:
        return self.kind == "menu"


class _Building:
    __slots__ = ("label", "path", "entry", "children")

    def __init__(self, label, path, entry=None, children=None):
        self.label, self.path, self.entry, self.children = label, path, entry, children


def _freeze(b) -> MenuNode:
    if b.entry is None:
        children = tuple(_freeze(c) for c in b.children)
        return MenuNode(b.label, b.path, "menu", children=children,
                        enabled=any(c.enabled for c in children))
    e = b.entry
    return MenuNode(e.label, e.path, "analysis" if isinstance(e, AnalysisType) else "command",
                    name=e.name, separator=e.separator, shortcut=e.shortcut,
                    enabled=e.run is not None)


def menu_entries(menu: str = ANALYSIS_MENU) -> list:
    """The registered entries in ``menu`` and its submenus, in registration order -- without
    those of a registry menu nested in it, which is built on its own ('/Edit' leaves out
    '/Edit/Scan')."""
    section = menu_section(menu)
    return [e for e in _registry.entries.values()
            if e.menu is not None and _under(e.menu, menu) and menu_section(e.menu) == section]


def menu_description(menu: str = ANALYSIS_MENU) -> tuple:
    """The elements of ``menu`` as the registry describes them, as :class:`MenuNode` s (Qt-free;
    the main window builds its registry menus -- :data:`REGISTRY_MENUS` -- from this): the items
    of mrLoadRetGUI.fig's menu plus what plugins add with mlrAdjustGUI 'add','menu', in
    registration order, except those placed with ``after``; an item whose ``after`` names no item
    of its menu goes at the end (with a logged warning). A registry menu nested in ``menu`` is
    left out (it is built on its own). ``enable_if`` and ``label_for`` rules are for the GUI to
    apply when the menu opens."""
    _check_menu_path(menu, "menu_description")
    top = _Building(menu.rsplit("/", 1)[-1], menu, children=[])
    nodes = {menu: top}

    def submenu(path):
        node = nodes.get(path)
        if node is None:
            parent, _, label = path.rpartition("/")
            node = _Building(label, path, children=[])
            submenu(parent).children.append(node)
            nodes[path] = node
        return node

    def place(entry, parent, pos=None):
        node = _Building(entry.label, entry.path, entry)
        if pos is None:
            parent.children.append(node)
        else:
            parent.children.insert(pos, node)
        nodes[entry.path] = node
        return node

    entries = menu_entries(menu)
    for e in entries:
        if e.after is None:
            place(e, submenu(e.menu))
    pending = [e for e in entries if e.after is not None]
    last_after = {}                     # anchor -> the item put after it most recently
    progress = True
    while pending and progress:
        progress = False
        for e in list(pending):
            parent = submenu(e.menu)
            first = e.after == e.menu + "/"
            anchor = None if first else nodes.get(e.after)
            if not first and (anchor is None or not any(c is anchor for c in parent.children)):
                continue                # not placed yet, or not in this menu
            prev = last_after.get(e.after, anchor)
            pos = 0 if prev is None else next(i for i, c in enumerate(parent.children)
                                              if c is prev) + 1
            last_after[e.after] = place(e, parent, pos)
            pending.remove(e)
            progress = True
    for e in pending:
        log.warning("(menu_description) %s: no item %s in %s to put it after; it goes at the "
                    "end", e.path, e.after, e.menu)
        place(e, submenu(e.menu))
    return _freeze(top).children


def menu_outline(nodes, depth: int = 0) -> list:
    """``(depth, kind, label, enabled, shortcut)`` rows of a menu description, one per line of
    the menu: 'separator' rows for separator lines, 'menu' rows for submenus (their items follow
    one level deeper), 'item' rows for items. tests/test_gui.py reads the same rows off the
    window's QMenu."""
    rows = []
    for n in nodes:
        if n.separator:
            rows.append((depth, "separator", "", True, ""))
        if n.is_menu:
            rows.append((depth, "menu", n.label, n.enabled, ""))
            rows.extend(menu_outline(n.children, depth + 1))
        else:
            rows.append((depth, "item", n.label, n.enabled, n.shortcut or ""))
    return rows


def entry_enabled(entry, view=None) -> bool:
    """Whether a menu entry's item is enabled: it has something to run and its ``enable_if``
    rule, if any, holds for ``view``. A rule that raises counts as true (its traceback goes to
    the log), so that choosing the item shows the error."""
    if isinstance(entry, str):
        entry = menu_entry(entry)
    if entry is None or entry.run is None:
        return False
    if entry.enable_if is None:
        return True
    try:
        return bool(resolve(entry.enable_if)(view))
    except Exception as e:  # noqa: BLE001
        from ..core.ui import report_error
        report_error(e, f"({entry.name} enable_if)", quiet=True)
        return True


def entry_label(entry, view=None) -> Optional[str]:
    """The text of a menu entry's item for ``view``: its ``label_for`` rule's answer, or its
    label (also when the rule raises or answers something other than a non-empty string; the
    traceback goes to the log). None for an unknown name."""
    if isinstance(entry, str):
        entry = menu_entry(entry)
    if entry is None:
        return None
    if entry.label_for is None:
        return entry.label
    try:
        text = resolve(entry.label_for)(view)
    except Exception as e:  # noqa: BLE001
        from ..core.ui import report_error
        report_error(e, f"({entry.name} label_for)", quiet=True)
        return entry.label
    return text if isinstance(text, str) and text else entry.label


def entry_writes_session(entry, view=None) -> bool:
    """Whether running the menu entry ``entry`` (an entry or its name) writes into the session:
    its ``writes_session`` -- True or False, or its rule's answer for ``view``. A rule that
    raises counts as True (a read-only session then refuses the item: the safe side; the
    traceback goes to the log). False for an unknown name."""
    if isinstance(entry, str):
        entry = menu_entry(entry)
    if entry is None:
        return False
    writes = entry.writes_session
    if isinstance(writes, bool):
        return writes
    try:
        return bool(resolve(writes)(view))
    except Exception as e:  # noqa: BLE001
        from ..core.ui import report_error
        report_error(e, f"({entry.name} writes_session)", quiet=True)
        return True


def read_only_refusal(entry, view=None) -> Optional[str]:
    """The status-bar message with which a session open read-only (core/mlr.py
    ``mlr.read_only``: the GUI's --read-only) refuses the menu entry ``entry`` (an entry or its
    name) on ``view`` -- core/mlr.py read_only_message with the entry's title -- or None: the
    session is writable, or the entry writes nothing into it (:func:`entry_writes_session`).
    gui/mainwindow.py's _run_registered asks first: a refused item runs nothing and opens no
    dialog."""
    from ..core.mlr import mlr, read_only_message
    if isinstance(entry, str):
        entry = menu_entry(entry)
    if entry is None or not mlr.read_only or not entry_writes_session(entry, view):
        return None
    return read_only_message(entry.title)


# ----------------------------------------------------------------------------------------------
# View/Modify Params & Recompute
# ----------------------------------------------------------------------------------------------
class Recomputed(NamedTuple):
    """What :func:`recompute_analysis` returns: the registration it ran, and what that returned
    (None if its dialog was cancelled)."""
    analysis_type: AnalysisType
    result: Any


def _join(words) -> str:
    words = list(words)
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def _not_recomputable(analysis) -> str:
    t = analysis.get("type") if callable(getattr(analysis, "get", None)) else None
    gui = _str_field(analysis, "guiFunction")
    ported = [a.type for a in analysis_types() if a.recompute is not False]
    only = f"only {_join(ported)} {'is' if len(ported) == 1 else 'are'} ported" if ported \
        else "none is ported"
    if gui is not None and analysis_by_gui_function(gui) is None and \
            analysis_by_type(t) is not None:
        return (f"Recomputing '{t}' analyses made by {gui} is not available ({gui} is not "
                f"ported; {only})")
    return f"Recomputing '{t}' analyses is not available ({only})"


def recompute_analysis(v, runner=None) -> Recomputed:
    """Analysis > View/Modify Params & Recompute (mrLoadRetGUI's
    recomputeAnalysisMenuItem_Callback, as GLM_v2Plugin.m:239 replaces it with its
    recomputeAnalysisCallback): run the current analysis again through its own parameter
    dialog. MATLAB evals the analysis' guiFunction with its params, then its function with the
    result -- GLM_v2's callback maps the guiFunctions eventRelatedGUI and eventRelatedGlmGUI to
    glmAnalysisGUI / glmAnalysis first; here the registration is found by
    :func:`recompute_type_of` (the one that takes the guiFunction over -- ``recomputes`` --, else
    the guiFunction's own, by the type for an analysis without one) and its ``recompute`` runs:
    by default the driver, which asks with its dialog; a function gets the view and the analysis.
    Either gets ``runner`` (a job runner, core/jobs.py; the GUI passes its own) when it can
    compute in the background (``background``). Raises RuntimeError when there is no analysis or
    nothing registered can recompute it.

    In a session open read-only (core/mlr.py ``mlr.read_only``: the GUI's --read-only) a
    recompute that computes and saves (``recompute_writes_session``) still shows the analysis'
    parameters -- its dialogs run, as MATLAB's -- when it is ``background``: it gets a job runner
    that refuses what it hands over (:class:`_RecomputeRefused`), so that after OK nothing is
    computed, installed or saved -- ReadOnlySessionError with
    :func:`recompute_read_only_message`, a warning in the status bar --, and Cancel just
    cancels. One that is not background is refused before its dialog (the window's rule,
    :func:`recompute_writes_session`, refuses it first). pRF's, which only shows the parameters,
    runs as always."""
    from ..core.mlr import mlr
    from ..core.view import view_get
    a = view_get(v, "analysis")
    if a is None:
        raise RuntimeError("No current analysis")
    at = recompute_type_of(a)
    if at is None or at.recompute is False:
        raise RuntimeError(_not_recomputable(a))
    if mlr.read_only and at.recompute_writes_session:
        if not at.background:
            from ..io.writeguard import ReadOnlySessionError
            raise ReadOnlySessionError(recompute_read_only_message(at.title, shown=False))
        runner = _RecomputeRefused(at.title)
    if at.recompute is True:
        if runner is not None and at.background:
            return Recomputed(at, at.call(v, runner=runner))
        return Recomputed(at, at.call(v))
    if runner is not None and at.background:
        return Recomputed(at, resolve(at.recompute)(v, a, runner=runner))
    return Recomputed(at, resolve(at.recompute)(v, a))


class _RecomputeRefused:
    """The job runner :func:`recompute_analysis` hands a background recompute in a session open
    read-only: the analysis' dialogs have shown its parameters (and its prepare stage, which
    changes nothing, has run); the task it submits -- the computation, then the install that
    saves -- is refused: ReadOnlySessionError (declined: a warning), nothing computed, installed
    or saved. (core/jobs.py run_task asks only ``submit`` of a runner.)"""

    busy = False
    job = None

    def __init__(self, title):
        self.title = title

    def submit(self, task):
        from ..io.writeguard import ReadOnlySessionError
        raise ReadOnlySessionError(recompute_read_only_message(self.title))


def recompute_read_only_message(title, shown=True) -> str:
    """The status-bar message with which a session open read-only refuses to recompute the
    analysis ``title`` (its registration's title: 'Correlation analysis') -- ``shown``: after its
    parameters were shown (a background recompute), else before (not background)."""
    what = ("its parameters were only shown: nothing was computed or saved" if shown
            else "nothing was shown, computed or saved")
    return (f"View/Modify Params & Recompute: {title} not recomputed -- the session is open "
            f"read-only (--read-only), and recomputing writes into the session ({what}). Open "
            "the session without --read-only to recompute it.")


def recompute_done(result) -> Optional[str]:
    """The status-bar message after View/Modify Params & Recompute: '<analysis title> done' (None
    while the analysis computes in the background: the job runner says it when it ends)."""
    from ..core.jobs import is_background_job
    if result is None or result.result is None or is_background_job(result.result):
        return None
    return f"{result.analysis_type.title} done"


def recompute_writes_session(view) -> bool:
    """View/Modify Params & Recompute's ``writes_session`` rule: whether a session open read-only
    refuses the command before it runs -- only when the registration that recomputes the view's
    current analysis (:func:`recompute_type_of`) computes and saves
    (``recompute_writes_session``) without a job runner (not ``background``). A background one --
    every built-in that recomputes: corAnal, GLM analysis (v2) and the GLM and event-related
    analyses it takes over -- runs: its dialogs show the analysis' parameters, and
    :func:`recompute_analysis` refuses only the computation after OK (as Spike detection shows a
    stored result and refuses only to compute); pRF's only shows the parameters. False when the
    view has no analysis or nothing registered recomputes it (the command then only says so);
    True without a view."""
    from ..core.view import view_get
    from ..io.matfile import is_empty
    if view is None:
        return True
    a = view_get(view, "analysis")
    if a is None or is_empty(a):
        return False
    at = recompute_type_of(a)
    if at is None or at.recompute is False:
        return False
    return bool(at.recompute_writes_session and not at.background)


# ----------------------------------------------------------------------------------------------
# checks, tests, plugins
# ----------------------------------------------------------------------------------------------
def check_registry() -> list:
    """Problems with the registrations, as messages (empty: none): references that do not import
    or are not callable -- the interrogators, the reconcile/merge functions, the entries'
    functions and the plugins' view installs (:func:`register_view_install`, which would
    otherwise fail only when a window opens) -- and names an analysis uses (its reconcile/merge
    functions and interrogators, and the guiFunctions it ``recomputes``) that nothing
    registered. tests/test_plugins.py runs it on the built-ins."""
    problems = []

    def check(what, ref):
        try:
            fn = resolve(ref)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{what}: {ref!r} does not import ({type(e).__name__}: {e})")
            return
        if not callable(fn):
            problems.append(f"{what}: {ref!r} is not callable")

    for table in (INTERROGATORS, FUNCTIONS):
        for name in table:
            check(f"{table.kind} {name!r}", table.ref(name))
    for name, ref in _registry.view_installs.items():
        check(f"view install {name!r}", ref)
    for e in _registry.entries.values():
        fields = ["run", "enable_if", "label_for"]
        if not isinstance(e.writes_session, bool):
            fields.append("writes_session")
        if isinstance(e, AnalysisType):
            fields += ["recompute", "prepare", "compute", "install"]
        for f in fields:
            ref = getattr(e, f)
            if ref is not None and not isinstance(ref, bool):
                check(f"{e.name} {f}", ref)
        if isinstance(e, AnalysisType):
            stages = [f for f in ("prepare", "compute", "install") if getattr(e, f) is not None]
            if stages and len(stages) != 3:
                problems.append(f"{e.name}: has {' and '.join(stages)} but not all three of "
                                "prepare, compute and install")
            for name in (e.reconcile_function, e.merge_function, *e.functions):
                if name is not None and name not in FUNCTIONS:
                    problems.append(f"{e.name}: function {name!r} is not registered")
            for name in (*e.interrogators, e.default_interrogator):
                if name is not None and name not in INTERROGATORS:
                    problems.append(f"{e.name}: interrogator {name!r} is not registered")
            for gui in e.recomputes:
                if analysis_by_gui_function(gui) is None:
                    problems.append(f"{e.name}: recomputed guiFunction {gui!r} is not registered")
    return problems


def check_analysis_struct(analysis) -> list:
    """How an installed analysis struct disagrees with its registration, as messages (empty: it
    agrees): the registration :func:`analysis_type_of` finds, then the analysis' type, function,
    guiFunction, reconcileFunction and mergeFunction, and its overlays' function, interrogator
    and reconcile/merge functions. The tests run it on what each built-in driver installs, so the
    names a driver writes cannot drift from its registration."""
    from ..io.matfile import as_list, is_empty
    at = analysis_type_of(analysis)
    if at is None:
        return [f"no registration for type {_str_field(analysis, 'type')!r}, guiFunction "
                f"{_str_field(analysis, 'guiFunction')!r}"]
    problems = []
    t = _str_field(analysis, "type")
    if t not in at.types:
        problems.append(f"type {t!r} is not one of {at.name}'s {at.types}")
    for field, want in (("function", at.name), ("guiFunction", at.gui_function),
                        ("reconcileFunction", at.reconcile_function),
                        ("mergeFunction", at.merge_function)):
        have = _str_field(analysis, field)
        if have != want:
            problems.append(f"{field} {have!r}, registered {want!r}")
    overlays = analysis.get("overlays")
    for o in ([] if is_empty(overlays) else as_list(overlays)):
        name = _str_field(o, "name")
        if _str_field(o, "function") != at.name:
            problems.append(f"overlay {name}: function {_str_field(o, 'function')!r}, "
                            f"registered {at.name!r}")
        interrogator = _str_field(o, "interrogator")
        if at.interrogators and interrogator not in at.interrogators:
            problems.append(f"overlay {name}: interrogator {interrogator!r} is not one of "
                            f"{at.name}'s {tuple(at.interrogators)}")
        for field in ("reconcileFunction", "mergeFunction"):
            fname = _str_field(o, field)
            if fname is not None and fname not in FUNCTIONS:
                problems.append(f"overlay {name}: {field} {fname!r} is not registered")
    return problems


def snapshot():
    """The registry's contents, for :func:`restore` (tests/conftest.py undoes each test's
    registrations with the two): entries, the two function tables, the interrogators' options,
    the plugins' view installs and the interrogators that write."""
    return (dict(_registry.entries), dict(INTERROGATORS._refs), dict(FUNCTIONS._refs),
            {k: dict(o) for k, o in INTERROGATORS.options.items()},
            dict(_registry.view_installs), dict(_registry.interrogator_writes))


def restore(state):
    """Put back what :func:`snapshot` returned. The two function tables stay the same objects
    (INTERROGATORS and RECONCILE_FUNCTIONS elsewhere refer to them)."""
    entries, interrogators, functions = state[:3]
    options = state[3] if len(state) > 3 else {}
    installs = state[4] if len(state) > 4 else {}
    writes = state[5] if len(state) > 5 else {}
    _registry.entries.clear()
    _registry.entries.update(entries)
    INTERROGATORS._refs.clear()
    INTERROGATORS._refs.update(interrogators)
    INTERROGATORS.options.clear()
    INTERROGATORS.options.update({k: dict(o) for k, o in options.items()})
    FUNCTIONS._refs.clear()
    FUNCTIONS._refs.update(functions)
    _registry.view_installs.clear()
    _registry.view_installs.update(installs)
    _registry.interrogator_writes.clear()
    _registry.interrogator_writes.update(writes)


# ----------------------------------------------------------------------------------------------
# a plugin's per-view install
# ----------------------------------------------------------------------------------------------
def _plugin_name_of(fn) -> Optional[str]:
    module = fn.partition(":")[0] if isinstance(fn, str) else getattr(fn, "__module__", None)
    if isinstance(module, str) and module.startswith(f"{__package__}."):
        name = module[len(__package__) + 1:].split(".")[0]
        if is_plugin_name(name):
            return name
    return None


def register_view_install(fn, *, name: Optional[str] = None):
    """Make ``fn(view)`` the part of a plugin that MATLAB's ``<Name>Plugin('install', v)`` does
    for each view: what it adds to the view's window -- panels and controls (core/panels.py
    adjust_gui) -- and the viewSet callbacks it registers. MATLAB's mrOpenWindow runs mlrPlugin,
    which installs every selected plugin, after the window is made and *before* mrLastView.mat
    is restored (mrOpenWindow.m:101), so that the callbacks a plugin registers fill its panel as
    the bases load; core/lastview.py mr_open_window runs the installs at that point when a view
    is opened with a window (:func:`run_view_installs`). A script or test that opens a view
    without one calls the plugin's install itself. (What a plugin adds to the menus is
    registered when the module is imported: :func:`register_command`.)

    ``name``: the plugin's (default: the plugin module ``fn`` belongs to); registering a name
    again replaces its install in place. ``fn`` is a function or a 'module:attribute' string.
    Returns ``fn``."""
    _check_ref(fn, "view install")
    if name is None:
        name = _plugin_name_of(fn)
    if not isinstance(name, str) or not name:
        raise ValueError(f"(register_view_install) {fn!r}: give the plugin's name (name=...)")
    _registry.view_installs[name] = fn
    return fn


def view_installs() -> dict:
    """The registered view installs, {plugin name: function or reference}, in registration
    order."""
    return dict(_registry.view_installs)


def run_view_installs(v) -> list:
    """mlrPlugin(v): run every registered view install on the view ``v``, in registration order
    (MATLAB: each selected plugin's ``<Name>Plugin('install',v)``). An install that raises is
    reported through ``mlr.ui`` with its traceback and the others still run -- the window opens
    without that plugin's part (MATLAB's mrOpenWindow would stop with the error). Returns the
    names installed."""
    from ..core.ui import report_error
    done = []
    for name, fn in list(_registry.view_installs.items()):
        try:
            resolve(fn)(v)
        except Exception as e:  # noqa: BLE001
            report_error(e, f"(mlrPlugin) Could not install plugin {name}:")
            continue
        done.append(name)
    return done


def load_plugins(names) -> list:
    """Import the plugin modules ``mrpytools.plugins.<name>``; each registers its analyses,
    commands, interrogators and functions with the calls above when imported, and the part it
    does for every view whose window opens with :func:`register_view_install` (MATLAB: mlrPlugin(v)
    evals ``<Name>Plugin('install',v)`` for each selected plugin, which adds both). ``names`` is a
    list or a comma-separated string. A plugin already imported is not imported again. Load
    plugins before the main window is created: it builds its registry menus once (MATLAB also
    needs a restart after a change of plugins). Returns the modules, in order; raises
    ImportError naming the plugin if there is no such module. (Which plugins the GUI loads at
    start: the selectedPlugins preference, edit/plugins.py.)"""
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    modules = []
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"(load_plugins) {name!r} is not a plugin name")
        module_name = f"{__package__}.{name}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            if e.name != module_name:
                raise
            raise ImportError(f"(load_plugins) there is no plugin {name!r} (no module "
                              f"{module_name})", name=module_name) from e
        modules.append(module)
    return modules


#: Modules of this package that are not plugins.
NOT_PLUGINS = ("registry", "builtin")
#: mlrPlugin's text for a plugin that gives no help.
NO_PLUGIN_HELP = "No help information for plugin"


def is_plugin_name(name) -> bool:
    """A name both programs accept for a plugin: a MATLAB identifier (a letter, then letters,
    digits and underscores; at most 63 characters -- MATLAB's plugin is the function
    ``<Name>Plugin``) and so also a Python module name."""
    import re
    return (isinstance(name, str) and len(name) <= 63
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is not None)


def available_plugins() -> dict:
    """The plugins there are to choose from (mlrPlugin's getPlugins): the modules of this
    package (``mrpytools.plugins.<name>``, a module or a subpackage) other than registry and
    builtin, whose names are plugin names (:func:`is_plugin_name`; so not private ``_x``
    modules), sorted by name, each with its help text -- the first paragraph of its docstring,
    read from the source without importing it (importing a plugin installs it), or
    :data:`NO_PLUGIN_HELP`. Returns {name: help}."""
    import ast
    import importlib.util
    import pkgutil
    package = importlib.import_module(__package__)
    out = {}
    for info in pkgutil.iter_modules(package.__path__):
        name = info.name
        if name in NOT_PLUGINS or name in out or not is_plugin_name(name):
            continue
        text = None
        try:
            spec = importlib.util.find_spec(f"{__package__}.{name}")
            origin = getattr(spec, "origin", None)
            if origin and origin.endswith(".py"):
                with open(origin, encoding="utf-8") as f:
                    text = ast.get_docstring(ast.parse(f.read(), origin))
        except Exception as e:  # noqa: BLE001  (a broken plugin is still listed)
            log.debug("(available_plugins) %s: no help text (%s: %s)", name,
                      type(e).__name__, e)
        help_text = " ".join((text or "").strip().split("\n\n")[0].split())
        out[name] = help_text or NO_PLUGIN_HELP
    return dict(sorted(out.items()))


# The built-in analyses, commands, interrogators and functions -- everything the port has, in one
# place. Keep this import last: builtin.py uses the definitions above.
from . import builtin  # noqa: E402,F401
