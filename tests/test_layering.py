"""The package's import direction: a module imports only its own layer and the layers below it
(notes/05_phase1_design.md, "Layers, and the two ratchet tests").

The import graph is read from the source with ``ast`` -- no module is imported (one test checks
the model against what Python loads, in a fresh process). Its edges are every import of one
mrpytools module by another:

* every ``import`` / ``from ... import`` statement, at module level and inside functions alike
  (relative imports resolved; a name is mapped to the longest module that exists: ``from ..core
  import mlr`` is core/mlr.py, ``from ..mlab import num2str`` is mlab.py). Function-level imports
  count: they are how the cycles hid (949 of the 1807 import statements of the package's own
  modules were inside functions on 2026-12-15);
* the imports a call of an importer (:data:`IMPORTERS`: ``importlib.import_module``, the builtin
  ``__import__`` and importlib's and builtins' -- also as ``__builtins__['__import__']`` --,
  ``pkgutil.resolve_name``, ``runpy.run_module``, under any alias) names in a string literal:
  ``importlib.import_module('mrpytools.x')`` (or ``'.x'`` with the package ``__package__``,
  ``__name__`` or a literal), ``__import__('mrpytools.x', ..., fromlist=[...])``. An importer
  given a name the test cannot read -- a variable, an f-string --, or passed around (``f =
  importlib.import_module``, ``getattr(importlib, 'import_module')``), is allowed only in the
  modules :data:`DYNAMIC_IMPORTS` lists, and in those every string that names a module of the
  package counts as an import of it (core/view.py's HANDLER_MODULES); elsewhere the test fails.
  The plugin registry's ``'package.module:attribute'`` strings are no imports: they are the one
  sanctioned way up;
* attribute chains on a package the module binds by import (``import mrpytools`` and then
  ``mrpytools.gui.show.f()``: gui/show.py; none on 2026-12-16).

An edge records where its imports sit: at module level (importing the module runs them) or only
inside functions (a def's or a lambda's body: run when the function first runs) -- unless the
module itself calls that function when it is imported (``_load()`` or ``X = _make()`` at module
level, a decorator ``@_register``, a class instantiated there: its __init__; not under ``if
__name__ == "__main__":``), whose imports are then at module level (:func:`functions_run_at_import`).

The layers, lowest first (a module's layer is that of the longest entry of :data:`LAYERS` its
name starts with; an entry '<package>.__init__' places that package's __init__ alone):

  0 base       the package itself, mlab, specfun -- MATLAB's built-ins and special functions on
               numpy alone (tests/test_mlab.py: mlab imports nothing of the package)
  1 combine    the MATLAB expression evaluator (mexpr, builtins) and the combine functions, on
               mlab and specfun: core's str2num / mrStr2num and getArgs evaluate MATLAB
               expressions with it (MATLAB's eval), so it sits below core
  2 io         file formats: MAT, NIfTI, session / analysis / ROI / anatomy / surface files
  3 core       the session and view model -- viewGet / viewSet, transforms, preferences, the UI
               interface, jobs -- and plot/figure.py and plot/scene3d.py: the FigureSpec and Scene
               that core/ui.py's show_figure / show_scene take and that every layer builds
               ("A plot is a FigureSpec", "A 3-D view is a scene": plain data, Qt-free); with
               them plot/__init__.py, which importing either runs first
  4 render, roi, flatmesh   the display pipeline, ROI operations, flat maps
  5 plugins    the analysis registry (plugins/registry.py) and the plugins that fill it:
               analysis/reconcile.py, plot/interrogators.py and the window read it by design;
               what a registration names in a higher layer is a 'package.module:attribute'
               string, imported when first used
  6 edit       the Edit / File menus' commands and saving (an analysis saves through
               edit/filesave.py)
  7 analysis   the analyses, their dialogs and drivers
  8 plot       the Plots menu, interrogators, viewers (they read the analyses' results)
  9 gui, align, cli   the Qt window, mrAlign, the terminal command

Modules of one layer may import each other (render <-> roi, gui <-> align, ...).

Why this order and not the design review's ``mlab/specfun < io < core < render, roi, flatmesh,
combine < analysis, edit < plot < plugins < gui, align, cli`` (checked against the graph of
2026-12-15): combine below core -- its top-level imports are mlab and specfun only, and core
needs it (str2num, getArgs); plugins below edit / analysis / plot -- the registry is read by
analysis/reconcile.py and plot/interrogators.py by design and imports only io and core itself;
edit below analysis -- eight analyses save through edit/filesave.py, while edit's three imports
of analysis are reconcile (which notes/07 moves into the model layer) and concat's private
helpers (the analysis <-> edit cycle notes/07 wants broken: edit beside analysis would save these
three entries and let the cycle grow); plot/figure.py and plot/scene3d.py with core -- core/ui.py
shows them and analyses build them. With the review's order the graph has 69 upward imports (31
at module level), with this one 57 (30 at module level), none of them by design.

:data:`ALLOWED_UPWARD` lists the upward imports that existed on 2026-12-15, as (importer,
imported) module pairs without 'mrpytools.', each with where its imports may sit -- FUNCTION
(only inside functions: 27 of the 57, whose importer loads without the higher layer) or MODULE
(at module level too) -- and why. The test fails on any other upward import (it says which, and
how to fix it), on a FUNCTION pair that gains a module-level import (importing the module would
then load the higher layer: ``from ..gui.show import *`` at the top of analysis/dispoverlay.py
passed before, and the module then failed to import without PySide6), and on an entry whose
import is gone, no longer upward or no longer at module level (tighten it: the list only shrinks).

Packages: importing ``a.b.c`` runs ``a/__init__.py`` and ``a/b/__init__.py`` first. Every import
also reaches the __init__ files of the packages above the module it names; that reach is checked
where it goes higher than the module itself (plot/figure.py is in core, so its importers in core
run plot/__init__.py: it is placed in core and must import nothing above it). And a package's
__init__ that imports modules at module level loads them for every import of any module of the
package: :data:`EAGER_INITS` lists those __init__ files, each with why (it only shrinks too;
combine/__init__.py, whose re-exports made core's lazy ``from ..combine import builtins`` load
combine/functions.py and its two upward imports, re-exports lazily since 2026-12-16).

Import-time reach: importing a module loads its module-level imports, theirs, and so on, each
with the __init__ files above it. Only the modules :data:`IMPORT_REACH` lists load a higher layer
that way -- through a MODULE pair, their own or one further down the chain --; a module-level
import of one of them from anywhere else (also from its own layer: io/matfile.py importing
io/tseries.py) fails, so the MODULE pairs' reach cannot grow unseen.

Fast: the source is parsed once, statements only, and expressions only where a module names an
importer or binds a package (~0.8 s for 128,000 lines in the sandbox). Not followed: code run from
a string (``exec('import ...')``), files loaded by path (importlib.util.spec_from_file_location --
the user's combine and ROI-transform functions, no modules of the package), and lookups in
``sys.modules`` (no import).
"""

from __future__ import annotations

import ast
import functools
import gc
import os
import re
from typing import NamedTuple, Optional

import pytest

import mrpytools                          # (the package's __init__ only: no module is imported)

PKG = "mrpytools"
PKG_DIR = os.path.dirname(os.path.abspath(mrpytools.__file__))

#: The layers, lowest first: (name, the module names -- without 'mrpytools.' -- that start it;
#: '' is the package itself; '<package>.__init__' that package's __init__ alone). The longest
#: matching entry wins: plot/figure.py is in core.
LAYERS = (
    ("base", ("", "mlab", "specfun")),
    ("combine", ("combine",)),
    ("io", ("io",)),
    ("core", ("core", "plot.__init__", "plot.figure", "plot.scene3d")),
    ("render/roi/flatmesh", ("render", "roi", "flatmesh")),
    ("plugins", ("plugins",)),
    ("edit", ("edit",)),
    ("analysis", ("analysis",)),
    ("plot", ("plot",)),
    ("gui/align/cli", ("gui", "align", "cli")),
)

#: Where an allowed upward import may sit: only inside functions (the importer loads without the
#: higher layer, which comes in when the function first runs) ...
FUNCTION = "function"
#: ... or at module level too (importing the importer loads the higher layer)
MODULE = "module"

# --- why each upward import exists (shared reasons) -----------------------------------------
_MLR = "MATLAB's reader talks through mlr (warn / disp) and reads the session state"
_UTIL = ("mrTools' file-name / text helpers (getext, setext, stripext, getLastDir, fixBadChars, "
         "str2num, disppercent) live in core/mlrutil.py: they could move below io")
_PREF = "reads a preference (mrGetPref)"
_XFORM = "getPermutationMatrix lives in core/xforms.py"
_ERR = "raises MatlabError, which lives in core/viewget_analysis.py"
_VIEW = ("a view-level reader (loadTSeries / loadAnat / loadROITSeries take the view): notes/07 "
         "planned to move these out of io")
_RECONCILE = ("analysis/reconcile.py's feval of the reconcile / merge functions: notes/07 moves "
              "reconcile into the model layer")
_PRF = "pRF (analysis/prf, refactored in parallel 2026-12-15): "

#: (importer, imported, where its imports may sit, why)
_ALLOWED = (
    # io -> core: io's session-level readers use the model's services and the view
    ("io.anat", "core.mlr", MODULE, _MLR),
    ("io.anat", "core.mlrutil", MODULE, _UTIL),
    ("io.anat", "core.prefs", MODULE, _PREF),
    ("io.anat", "core.view", FUNCTION, _VIEW),
    ("io.anat", "core.viewget_analysis", FUNCTION, _ERR),
    ("io.anat", "core.xforms", FUNCTION, _XFORM),
    ("io.dicomheader", "core.mlr", FUNCTION, _MLR),
    ("io.dicomheader", "core.mlrutil", FUNCTION, _UTIL),
    ("io.dicomheader", "core.viewget_analysis", FUNCTION, _ERR),
    ("io.flat", "core.mlr", MODULE, _MLR),
    ("io.flat", "core.mlrutil", MODULE, _UTIL),
    ("io.flat", "core.prefs", FUNCTION, _PREF),
    ("io.flat", "core.xforms", FUNCTION, _XFORM),
    ("io.freesurfer", "core.mlr", MODULE, _MLR + " (and read_only_message)"),
    ("io.freesurfer", "core.mlrutil", MODULE, _UTIL),
    ("io.freesurfer", "core.prefs", FUNCTION, _PREF),
    ("io.mlrimage", "core.mlr", MODULE, _MLR),
    ("io.mlrimage", "core.mlrutil", MODULE, _UTIL),
    ("io.mlrimage", "core.prefs", FUNCTION, _PREF),
    ("io.mlrimage", "core.validate", FUNCTION,
     "loadAssociatedMatlabHeader checks the .mat's base with isbase"),
    ("io.mlrimage", "core.viewget_analysis", FUNCTION, _ERR),
    ("io.roitseries", "core.getargs", MODULE, "loadROITSeries parses its arguments with getArgs"),
    ("io.roitseries", "core.mlr", MODULE, _MLR),
    ("io.roitseries", "core.mlrutil", MODULE, _UTIL),
    ("io.roitseries", "core.prefs", FUNCTION, _PREF),
    ("io.roitseries", "core.roi_coords", MODULE, _VIEW + " (getROICoordinates)"),
    ("io.roitseries", "core.view", MODULE, _VIEW),
    ("io.session", "core.mlrutil", MODULE, _UTIL),
    ("io.session", "core.validate", MODULE, "loadSession checks the scans with isscan"),
    ("io.surface", "core.mlr", MODULE, _MLR),
    ("io.surface", "core.xforms", FUNCTION, _XFORM),
    ("io.surfexport", "core.mlr", MODULE, _MLR),
    ("io.surfexport", "core.mlrutil", MODULE, _UTIL),
    ("io.tseries", "core.mlr", MODULE, _MLR),
    ("io.tseries", "core.prefs", MODULE, _PREF),
    ("io.tseries", "core.view", MODULE, _VIEW),
    ("io.varian", "core.mlr", MODULE, _MLR),
    ("io.varian", "core.mlrutil", MODULE, _UTIL),
    # io -> render, flatmesh
    ("io.flat", "flatmesh.distortion", FUNCTION,
     "the flat file reader measures distortion with flatmesh"),
    ("io.flat", "flatmesh.patch", FUNCTION, "the flat file reader orients faces with flatmesh"),
    ("io.mlrimage", "render.imgproc", FUNCTION, "MATLAB's interp3 lives in render/imgproc.py"),
    # combine -> core, analysis
    ("combine.functions", "core.prefs", FUNCTION, "the 'overlayCombineTransformPaths' preference"),
    ("combine.functions", "analysis.signalproc", FUNCTION,
     "the coherence-to-p correction detrends with percent_tseries (corAnal's)"),
    # core -> render, plugins, analysis
    ("core.roi_coords", "render.rois", MODULE,
     "getROICoordinates calls xformROIcoords (render/rois.py)"),
    ("core.jobs", "plugins.registry", FUNCTION, "a job's title is its registry entry's"),
    ("core.lastview", "plugins.registry", FUNCTION,
     "mrOpenWindow runs the plugins' view installs (mlrPlugin)"),
    ("core.viewset_analysis", "analysis.reconcile", MODULE, _RECONCILE),
    # edit -> analysis, plot
    ("edit.combinebase", "analysis.concat", FUNCTION,
     "exportToNewGroup's rollback reuses concat's private group helpers"),
    ("edit.combinebase", "analysis.reconcile", MODULE,
     "registers its function in reconcile's feval table (notes/07 moves reconcile into the model "
     "layer)"),
    ("edit.filesave", "analysis.reconcile", MODULE, _RECONCILE + " (saveAnalysis' merge)"),
    ("edit.surfaces", "plot.viewers", MODULE,
     "the import dialogs preview in mrSurfViewer / mrFlatViewer"),
    # analysis -> plot, gui
    ("analysis.makeflat", "plot.viewers", FUNCTION, "makeFlat shows the patch in mrFlatViewer"),
    ("analysis.motioncompgui", "plot.cropregion", MODULE,
     "motion compensation's dialog opens selectCropRegion"),
    ("analysis.prf.fit", "plot.prfplot", FUNCTION,
     _PRF + "the fit's figure uses pRFPlot's stimulus image and parula"),
    ("analysis.prf.gui", "plot.mlrvol", FUNCTION, _PRF + "Display stimulus shows it in mlrVol"),
    ("analysis.prf.stimulus", "plot.editstimfile", FUNCTION,
     _PRF + "the stimulus replay reads the stimfile's traces with editStimfile's code"),
    ("analysis.dispoverlay", "gui.show", FUNCTION,
     "mr_disp_overlay opens the mrLoadRet window in-process (mrDispOverlay does): only when a "
     "window is to open -- the module itself has no Qt"),
)

#: (importer, imported) -> (where its imports may sit: FUNCTION or MODULE, why): the upward
#: imports allowed -- today's, until they are removed.
ALLOWED_UPWARD = {(a, b): (level, why) for a, b, level, why in _ALLOWED}

#: package -> why: the package __init__ files that import modules at module level (each import of
#: any module of the package loads those too) -- today's, until they are made lazy. An __init__
#: not listed imports nothing at module level.
EAGER_INITS = {
    "flatmesh": "re-exports mrFlatMesh's steps (flatten, mesh, sparse): one subsystem, one layer",
    "plugins": ("re-exports the registry's records and functions (the plugin API: 'from "
                "mrpytools.plugins import register_analysis'); the registry imports its builtin "
                "registrations at its end, which name higher layers by strings only"),
    "analysis.glmv2": ("re-exports GLM_v2's statistics, design, HRF and estimate functions (its "
                       "API); all in the analysis layer"),
}

#: module -> why: the modules that import a module by a name the test cannot read -- an importer
#: (:data:`IMPORTERS`) called with a variable or an expression, or passed around --, today's
#: (2026-12-16), each with why; it only shrinks. In these modules every string that is exactly
#: the name of a module of the package (or a relative name, '.fit') counts as an import of it.
#: Anywhere else, write the name into the call as a string literal (then it is an edge), or name
#: a registration's function as a 'package.module:attribute' string (plugins/registry.py).
DYNAMIC_IMPORTS = {
    "plugins.registry": ("resolve(): the registrations' 'package.module:attribute' strings -- the "
                         "one sanctioned way up --; load_plugins / available_plugins: "
                         "mrpytools.plugins.<name>, the plugins package's own modules"),
    "core.view": ("HANDLER_MODULES: core's viewGet / viewSet handler modules, imported on first "
                  "use (their names count as imports)"),
    "core.cpus": ("worker_start runs the 'module:function' its caller names -- a callback by name "
                  "(analysis/prf/pool.py's worker start, in its own module), so that a spawned "
                  "worker imports nothing before its BLAS threads are set"),
    "analysis.prf.pool": ("FIT_SWITCHES: the pRF modules whose switches each worker process sets "
                          "('.optim', '.fit', ...: analysis/prf's own; their names count as "
                          "imports)"),
}

#: The modules whose import loads a module of a higher layer (:func:`import_time_reach`) --
#: through a MODULE pair of ALLOWED_UPWARD, their own or that of a module they import at module
#: level (core/viewset_session.py imports core/viewset_analysis.py, which imports
#: analysis/reconcile.py) --, today's (2026-12-16); it only shrinks. Every other module loads only
#: its own layer and those below when it is imported: a module-level import of a module listed
#: here makes the importer one of them, and the test fails until the import is made lazy (or the
#: module is listed, with the higher layer it then loads).
IMPORT_REACH = frozenset({
    # io -> core.mlr / mlrutil / getargs (the io -> core MODULE pairs)
    "io.anat", "io.flat", "io.freesurfer", "io.mlrimage", "io.roitseries", "io.session",
    "io.surface", "io.surfexport", "io.tseries", "io.varian",
    # core -> render.rois (getROICoordinates), analysis.reconcile (reconcile's feval)
    "core.roi_coords", "core.viewset_analysis", "core.viewset_session",
    # edit -> analysis.reconcile, plot.viewers
    "edit.combinebase", "edit.combine", "edit.filesave", "edit.transforms", "edit.surfaces",
    # analysis -> plot.cropregion
    "analysis.motioncompgui",
})

FIX = ("How to fix it: import what is needed from a lower layer, or move the code down to the "
       "lowest layer that uses it (MATLAB's built-ins go into mlab.py); pass a function in -- a "
       "callback, an mlr.ui hook -- instead of importing the higher layer; a registration names "
       "a higher function as a 'package.module:attribute' string (plugins/registry.py). Only if "
       "none of that is possible yet, add the pair to ALLOWED_UPWARD in tests/test_layering.py "
       "with where its imports sit (FUNCTION if only inside functions) and a comment saying why "
       "(notes/05_phase1_design.md, 'Layers').")


# ----------------------------------------------------------------------------------------------
# the import graph
# ----------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def module_files(pkg_dir=PKG_DIR, pkg=PKG) -> dict:
    """Every module of the package: dotted name -> (path, is a package's __init__)."""
    mods = {}
    root = os.path.dirname(pkg_dir)
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            if f.endswith(".py"):
                parts = os.path.relpath(os.path.join(dirpath, f), root)[:-3].split(os.sep)
                ispkg = parts[-1] == "__init__"
                mods[".".join(parts[:-1] if ispkg else parts)] = (os.path.join(dirpath, f), ispkg)
    return mods


#: statements that hold no statements (the walk skips them at once)
_SIMPLE = {ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return, ast.Pass, ast.Break,
           ast.Continue, ast.Raise, ast.Assert, ast.Delete, ast.Global, ast.Nonlocal}
_FUNCTIONS = {ast.FunctionDef, ast.AsyncFunctionDef}


def import_statements(tree, run_ids=frozenset()) -> list:
    """(node, inside a function) of every import statement of a parsed module. Imports are
    statements, so only statement lists are walked -- of def, class, if, for, while, with, try,
    match and any other compound statement --: far faster than ast.walk over every expression.
    A def's body is inside a function unless the module calls it when imported (``run_ids``:
    :func:`functions_run_at_import`)."""
    out = []

    def walk(body, in_function):
        for node in body:
            kind = type(node)
            if kind is ast.Import or kind is ast.ImportFrom:
                out.append((node, in_function))
            elif kind in _SIMPLE:
                continue
            elif kind in _FUNCTIONS:
                walk(node.body, in_function or id(node) not in run_ids)
            else:                       # class, if, for, while, with, try, match, ...
                for field in ("body", "orelse", "finalbody"):
                    sub = getattr(node, field, None)
                    if sub and isinstance(sub, list) and isinstance(sub[0], ast.stmt):
                        walk(sub, in_function)
                for part in tuple(getattr(node, "handlers", None) or ()) + \
                        tuple(getattr(node, "cases", None) or ()):
                    walk(part.body, in_function)
    walk(tree.body, False)
    return out


def resolve_relative(module, ispkg, level, name) -> Optional[str]:
    """The absolute name of ``from <level dots><name> import ...`` written in ``module`` (None
    beyond the top-level package, which Python refuses)."""
    if not level:
        return name or ""
    base = module.split(".") if ispkg else module.split(".")[:-1]
    if level - 1 >= len(base):
        return None
    base = base[:len(base) - (level - 1)]
    return ".".join(base + ([name] if name else []))


def imported_names(module, ispkg, node, pkg=PKG) -> list:
    """The absolute dotted names a statement imports, as written (``from a import b`` gives
    'a.b': a module or an attribute of a), those of the package only."""
    if isinstance(node, ast.Import):
        names = [a.name for a in node.names]
    else:
        full = resolve_relative(module, ispkg, node.level, node.module)
        if full is None:
            return []
        names = [full if a.name == "*" else f"{full}.{a.name}" for a in node.names]
    return [n for n in names if n == pkg or n.startswith(pkg + ".")]


def longest_module(name, mods) -> str | None:
    """The longest module that ``name`` starts with ('a.b.attr' -> 'a.b')."""
    parts = name.split(".")
    while parts:
        if ".".join(parts) in mods:
            return ".".join(parts)
        parts.pop()
    return None


def _const_str(node) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _dotted(node) -> Optional[list]:
    """['a', 'b', 'c'] of the expression ``a.b.c`` (None for anything else)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


def _absolute(name, base) -> Optional[str]:
    """``name`` made absolute as ``importlib.import_module(name, base)`` does ('.x' in package
    'a.b' is 'a.b.x', '..x' is 'a.x'); None for a relative name without a usable base."""
    if not name.startswith("."):
        return name
    level = len(name) - len(name.lstrip("."))
    if not base:
        return None
    parts = base.split(".")
    if level - 1 >= len(parts):
        return None
    rest = name[level:]
    return ".".join(parts[:len(parts) - (level - 1)] + ([rest] if rest else []))


#: The functions that import the module a string names: (module, function) -> the test's name
#: for them. Called with a string literal they are edges; given a name the test cannot read --
#: a variable, an expression --, or passed around themselves, they are :data:`DYNAMIC_IMPORTS`.
IMPORTERS = {("importlib", "import_module"): "import_module",
             ("importlib", "__import__"): "__import__",
             ("builtins", "__import__"): "__import__",
             ("pkgutil", "resolve_name"): "resolve_name",
             ("runpy", "run_module"): "run_module"}
_IMPORTER_MODULES = frozenset(m for m, _ in IMPORTERS)
_IMPORTER_FUNCTIONS = frozenset(f for _, f in IMPORTERS)


class Bindings(NamedTuple):
    """The names a module's import statements bind that the expression scan follows."""
    modules: dict          # name -> 'importlib' / 'builtins' / 'pkgutil' / 'runpy' it is bound to
    functions: dict        # name -> the importer it is bound to (IMPORTERS' names)
    packages: dict         # name -> the package of mrpytools it is bound to


def bindings(module, ispkg, statements, pkg=PKG) -> Bindings:
    """The :class:`Bindings` of a module's import statements (``statements``:
    :func:`import_statements`; a binding inside a function counts for the whole module). The
    builtin ``__import__`` and ``__builtins__`` are bound in every module."""
    mods = module_files()
    modules, functions, packages = {"__builtins__": "builtins"}, {"__import__": "__import__"}, {}
    for node, _ in statements:
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top in _IMPORTER_MODULES and (a.name == top or not a.asname):
                    modules[a.asname or top] = top          # ('import importlib.util' binds it)
                elif top == pkg:
                    target = a.name if a.asname else pkg       # ('import a.b' binds a)
                    if mods.get(target, (None, False))[1]:
                        packages[a.asname or pkg] = target
            continue
        full = resolve_relative(module, ispkg, node.level, node.module)
        for a in node.names:
            if (full, a.name) in IMPORTERS:
                functions[a.asname or a.name] = IMPORTERS[(full, a.name)]
            elif full and a.name != "*" and (full == pkg or full.startswith(pkg + ".")):
                if mods.get(f"{full}.{a.name}", (None, False))[1]:
                    packages[a.asname or a.name] = f"{full}.{a.name}"
    return Bindings(modules, functions, packages)


def importer_of(func, b) -> Optional[str]:
    """The importer (:data:`IMPORTERS`' name) the expression ``func`` is, or None:
    ``import_module`` / ``im`` (from importlib), ``importlib.import_module``, ``il.__import__``,
    ``__import__``, ``builtins.__import__``, ``__builtins__['__import__']``, ..."""
    if isinstance(func, ast.Name):
        return b.functions.get(func.id)
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return IMPORTERS.get((b.modules.get(func.value.id), func.attr))
    if (isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name)
            and b.modules.get(func.value.id) == "builtins"
            and _const_str(func.slice) == "__import__"):
        return "__import__"
    return None


def _call_targets(call, kind, module, package) -> Optional[list]:
    """The absolute names a call of the importer ``kind`` imports, or None when the test cannot
    read them (a name that is no string literal, a relative one without a literal package)."""
    args = list(call.args)
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    first = {"import_module": "name", "__import__": "name", "resolve_name": "name",
             "run_module": "mod_name"}[kind]
    name = _const_str(args[0] if args else kw.get(first))
    if name is None:
        return None
    if kind == "import_module":
        pk = args[1] if len(args) > 1 else kw.get("package")
        if isinstance(pk, ast.Name) and pk.id == "__package__":
            base = package
        elif isinstance(pk, ast.Name) and pk.id == "__name__":
            base = module
        elif pk is None or (isinstance(pk, ast.Constant) and pk.value is None):
            base = None
        else:
            base = _const_str(pk)
            if base is None:
                return None
        name = _absolute(name, base)
        return [name] if name else None
    if kind == "resolve_name":                  # 'package.module:attribute' or a dotted name
        return [name.partition(":")[0]]
    if kind == "run_module":
        return [name]
    fromlist = args[3] if len(args) > 3 else kw.get("fromlist")
    level = args[4] if len(args) > 4 else kw.get("level")
    if level is not None and not (isinstance(level, ast.Constant)
                                  and isinstance(level.value, int)):
        return None
    if level is not None and level.value:
        name = _absolute("." * int(level.value) + name, package)
        if not name:
            return None
    names = [name]
    if isinstance(fromlist, (ast.List, ast.Tuple)):
        names += [f"{name}.{s}" for s in map(_const_str, fromlist.elts) if s and s != "*"]
    return names


def _docstrings(tree) -> set:
    """ids of the docstring constants of a module and its classes and functions."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and _const_str(body[0].value) is not None:
                out.add(id(body[0].value))
    return out


def _is_main_guard(node) -> bool:
    """``if __name__ == "__main__":`` -- its body runs only when the module is run as a script."""
    t = node.test
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
            and t.left.id == "__name__" and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
            and _const_str(t.comparators[0]) == "__main__")


#: the methods that run when a class is called
_RUN_ON_CALL = ("__init__", "__new__", "__post_init__")


def functions_run_at_import(tree) -> frozenset:
    """ids of the def nodes whose bodies run when the module is imported: the module's own
    functions that its module-level code calls (``_load()``, ``X = _make()``) or decorates with
    (``@_register``) -- not under ``if __name__ == "__main__":`` --, the __init__ / __new__ /
    __post_init__ of its classes called there, and in turn the module's functions and classes
    those bodies call. Their imports are imports at module level."""
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    if not defs and not classes:
        return frozenset()

    def called(nodes) -> set:
        """Names called (or decorating) in these statements, not inside the body of a def or a
        lambda (its decorators, defaults and annotations run where the def is)."""
        out, stack = set(), list(nodes)
        while stack:
            n = stack.pop()
            if isinstance(n, ast.If) and _is_main_guard(n):
                stack.extend(n.orelse)
                continue
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                for d in getattr(n, "decorator_list", ()):
                    if isinstance(d, ast.Name):
                        out.add(d.id)
                    stack.append(d)
                if isinstance(n, ast.ClassDef):
                    stack.extend(n.bases + [k.value for k in n.keywords] + n.body)
                else:
                    stack.append(n.args)
                    if getattr(n, "returns", None) is not None:
                        stack.append(n.returns)
                continue
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                out.add(n.func.id)
            stack.extend(ast.iter_child_nodes(n))
        return out

    def run_on_call(cls) -> list:
        return [m for m in cls.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name in _RUN_ON_CALL]

    run, todo, ids = set(), list(called(tree.body)), set()
    while todo:
        name = todo.pop()
        if name in run or (name not in defs and name not in classes):
            continue
        run.add(name)
        nodes = [defs[name]] if name in defs else run_on_call(classes[name])
        for node in nodes:
            ids.add(id(node))
            todo.extend(called(node.body) - run)
    return frozenset(ids)


class ExpressionScan(NamedTuple):
    """What a module's expressions import (:func:`scan_expressions`)."""
    imports: list          # (line, inside a function, absolute name) of the package's modules
    dynamic: list          # (line, inside a function, what) of the imports the test cannot read


def scan_expressions(tree, module, ispkg, statements, run_ids=frozenset(), pkg=PKG
                     ) -> ExpressionScan:
    """The imports a module's expressions make: calls of the :data:`IMPORTERS` with a string
    literal (under any name the module's imports give them) and attribute chains on a name bound
    to a package of mrpytools by an import (``import mrpytools``: ``mrpytools.gui.show.f()``);
    and, as ``dynamic``, the imports it makes by names the test cannot read -- an importer called
    with a variable or an expression, an importer referred to without being called (``f =
    importlib.import_module``, ``map(importlib.import_module, names)``), an importer's name as a
    string (``getattr(importlib, 'import_module')``). A def's or lambda's body is inside a
    function, unless its module calls it when imported (``run_ids``:
    :func:`functions_run_at_import`); its decorators and defaults, a class body and the module's
    own statements are not."""
    b = bindings(module, ispkg, statements, pkg)
    bound = b.packages
    package = module if ispkg else module.rpartition(".")[0]
    imports, dynamic = [], []
    called = set()                        # ids of the importers that are a call's func

    def visit(node, in_function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for d in getattr(node, "decorator_list", ()):
                visit(d, in_function)
            visit(node.args, in_function)             # defaults, annotations
            if getattr(node, "returns", None) is not None:
                visit(node.returns, in_function)
            inner = in_function or id(node) not in run_ids
            for s in (node.body if isinstance(node.body, list) else [node.body]):
                visit(s, inner)
            return
        if isinstance(node, ast.Call):
            kind = importer_of(node.func, b)
            if kind is not None:
                called.add(id(node.func))
                names = _call_targets(node, kind, module, package)
                if names is None:
                    dynamic.append((node.lineno, in_function,
                                    f"{kind}() of a name the test cannot read"))
                else:
                    imports.extend((node.lineno, in_function, n) for n in names)
        elif isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            kind = importer_of(node, b)
            if kind is not None:
                if id(node) not in called:
                    dynamic.append((node.lineno, in_function,
                                    f"{kind} passed on, not called with a literal"))
                return                  # (not into __builtins__['__import__']'s string)
            if isinstance(node, ast.Attribute) and bound:
                parts = _dotted(node)
                if parts and parts[0] in bound:
                    imports.append((node.lineno, in_function,
                                    ".".join([bound[parts[0]]] + parts[1:])))
                    return
        elif isinstance(node, ast.Constant) and node.value in _IMPORTER_FUNCTIONS:
            dynamic.append((node.lineno, in_function,
                            f"the importer's name {node.value!r} as a string"))
        for child in ast.iter_child_nodes(node):
            visit(child, in_function)
    visit(tree, False)
    return ExpressionScan([(line, f, n) for line, f, n in imports
                           if n == pkg or n.startswith(pkg + ".")], dynamic)


def expression_imports(tree, module, ispkg, statements, pkg=PKG) -> list:
    """(line, inside a function, absolute name) of the imports the module's expressions make
    (:func:`scan_expressions`' ``imports``; the module's run-at-import functions found here)."""
    return scan_expressions(tree, module, ispkg, statements, functions_run_at_import(tree),
                            pkg).imports


_MODULE_NAME = re.compile(r"\.*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\Z")


def named_modules(tree, module, ispkg, mods, pkg=PKG) -> list:
    """(line, inside a function, absolute name) of the strings -- not docstrings -- that are
    exactly the name of a module of the package, absolute ('mrpytools.core.caches') or relative
    to the module's package ('.fit'): in a module of :data:`DYNAMIC_IMPORTS` each counts as an
    import (core/view.py's HANDLER_MODULES). 'package.module:attribute' strings are the
    registry's and are no imports anywhere."""
    docs = _docstrings(tree)
    package = module if ispkg else module.rpartition(".")[0]
    out = []

    def visit(node, in_function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                visit(child, in_function or child in (node.body if isinstance(node.body, list)
                                                      else [node.body]))
            return
        s = _const_str(node)
        if s is not None and id(node) not in docs and _MODULE_NAME.match(s):
            name = _absolute(s, package)
            if name in mods and name != module and (name == pkg or name.startswith(pkg + ".")):
                out.append((node.lineno, in_function, name))
        for child in ast.iter_child_nodes(node):
            visit(child, in_function)
    visit(tree, False)
    return out


class Edge(NamedTuple):
    """Where the imports of one module by another sit: (line, by a string) of the first at
    module level and of the first inside a function, each None when there is none."""
    module_level: Optional[tuple]
    function_level: Optional[tuple]

    @property
    def at_module_level(self) -> bool:
        return self.module_level is not None

    def first(self) -> tuple:
        """(line, inside a function, by a string) of the first import (module level first)."""
        if self.module_level is not None:
            return self.module_level[0], False, self.module_level[1]
        return self.function_level[0], True, self.function_level[1]


def _add(edges, key, line, in_function, by_string):
    old = edges.get(key)
    mod, fun = (old.module_level, old.function_level) if old else (None, None)
    if in_function:
        fun = fun or (line, by_string)
    else:
        mod = mod or (line, by_string)
    edges[key] = Edge(mod, fun)


@functools.lru_cache(maxsize=None)
def _scan() -> tuple:
    """(the import graph, the dynamic imports): one parse of every module (:func:`import_graph`,
    :func:`dynamic_imports`)."""
    mods = module_files()
    edges, dynamic = {}, {}
    was = gc.isenabled()
    gc.disable()                    # (the parse makes millions of objects and no cycles)
    try:
        for module, (path, ispkg) in mods.items():
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            tree = ast.parse(text, path)
            run_ids = functions_run_at_import(tree)
            statements = import_statements(tree, run_ids)
            for node, in_function in statements:
                for name in imported_names(module, ispkg, node):
                    target = longest_module(name, mods)
                    if target is not None and target != module:
                        _add(edges, (module, target), node.lineno, in_function, False)
            # (expressions are walked only where a call or an attribute chain can import: the
            # text names an importer -- an alias is bound by a statement that names it too --,
            # or an import binds a package)
            if (any(f in text for f in _IMPORTER_FUNCTIONS)
                    or bindings(module, ispkg, statements).packages):
                scan = scan_expressions(tree, module, ispkg, statements, run_ids)
                for line, in_function, name in scan.imports:
                    target = longest_module(name, mods)
                    if target is not None and target != module:
                        _add(edges, (module, target), line, in_function, True)
                if scan.dynamic:
                    # (the names are imported where the module's dynamic imports are: at module
                    # level if one of them is, else inside functions)
                    dynamic[short(module)] = [(line, what) for line, _, what in scan.dynamic]
                    lazy = all(f for _, f, _ in scan.dynamic)
                    for line, _, name in named_modules(tree, module, ispkg, mods):
                        _add(edges, (module, name), line, lazy, True)
            del tree
    finally:
        if was:
            gc.enable()
    return edges, dynamic


def import_graph() -> dict:
    """(importer, imported) -> :class:`Edge`, for every import of one module of the package by
    another (statements, string imports, attribute chains on a bound package, and the modules
    a :data:`DYNAMIC_IMPORTS` module names in its strings)."""
    return _scan()[0]


def dynamic_imports() -> dict:
    """module (short name) -> [(line, what)] of the imports by names the test cannot read."""
    return _scan()[1]


def parent_packages(module, mods) -> list:
    """The packages whose __init__ files importing ``module`` runs first, outermost first
    ('mrpytools.plot.figure' -> ['mrpytools', 'mrpytools.plot'])."""
    parts = module.split(".")
    return [p for p in (".".join(parts[:k]) for k in range(1, len(parts)))
            if mods.get(p, (None, False))[1]]


@functools.lru_cache(maxsize=None)
def package_edges() -> dict:
    """(importer, package) -> (Edge, a module whose import runs the package's __init__): the
    __init__ files of the packages above each imported module, which Python runs first."""
    mods = module_files()
    out = {}
    for (a, b), edge in import_graph().items():
        for p in parent_packages(b, mods):
            if p == a:
                continue
            old = out.get((a, p))
            if old is None:
                out[(a, p)] = (edge, b)
            else:
                e0 = old[0]
                out[(a, p)] = (Edge(e0.module_level or edge.module_level,
                                    e0.function_level or edge.function_level), old[1])
    return out


def short(module) -> str:
    """'mrpytools.core.mlr' -> 'core.mlr' (the package itself: '')."""
    return module[len(PKG) + 1:] if module.startswith(PKG + ".") else ""


def layer_of(module):
    """(index, name) of the module's layer, or None when no entry of :data:`LAYERS` covers it.
    A package's __init__ is placed by an entry '<package>.__init__' before any other."""
    rel, best = short(module), None
    is_package = module_files().get(module, (None, False))[1]
    for index, (name, starts) in enumerate(LAYERS):
        for s in starts:
            if s.endswith(".__init__"):
                if is_package and rel == s[:-len(".__init__")]:
                    return index, name
            elif rel == s or (s and rel.startswith(s + ".")):
                if best is None or len(s) > best[2]:
                    best = (index, name, len(s))
    return None if best is None else best[:2]


def upward_imports() -> dict:
    """(importer, imported) short names -> (Edge, importer's layer, imported layer) of every
    import of a higher layer."""
    out = {}
    for (a, b), edge in import_graph().items():
        la, lb = layer_of(a), layer_of(b)
        if la is not None and lb is not None and lb[0] > la[0]:
            out[(short(a), short(b))] = (edge, la, lb)
    return out


@functools.lru_cache(maxsize=None)
def import_time_reach() -> dict:
    """module (short name) -> the chain of imports, as short names, by which importing it loads
    a module of a higher layer: its parent packages' __init__ files, then its module-level
    imports and theirs (each with the __init__ files above it), breadth first -- for the modules
    whose import does."""
    mods = module_files()
    succ = {}
    for (a, b), edge in import_graph().items():
        if edge.at_module_level:
            succ.setdefault(a, []).append(b)
    out = {}
    for module in mods:
        own = layer_of(module)
        start = parent_packages(module, mods) + [module]
        prev = dict.fromkeys(start)
        queue, k = list(start), 0
        hit = next((x for x in start if layer_of(x)[0] > own[0]), None)
        while hit is None and k < len(queue):
            x = queue[k]
            k += 1
            for y in sorted(succ.get(x, ())):
                group = parent_packages(y, mods) + [y]
                if any(layer_of(z)[0] > own[0] for z in group):
                    prev.setdefault(y, x)
                    hit = y             # (the module the import names, its __init__s with it)
                    break
                for z in group:
                    if z not in prev:
                        prev[z] = x
                        queue.append(z)
        if hit is not None:
            chain = []
            while hit is not None:
                chain.append(short(hit) or PKG)
                hit = prev[hit]
            out[short(module)] = chain[::-1]
    return out


def _where(a, line, in_function, by_string=False) -> str:
    path = os.path.relpath(module_files()[f"{PKG}.{a}" if a else PKG][0],
                           os.path.dirname(os.path.dirname(PKG_DIR)))
    return (f"{path}:{line}, {'inside a function' if in_function else 'at module level'}"
            f"{', by a string' if by_string else ''}")


# ----------------------------------------------------------------------------------------------
# the tests
# ----------------------------------------------------------------------------------------------
def test_every_module_has_a_layer():
    missing = sorted(m for m in module_files() if layer_of(m) is None)
    assert not missing, (
        "no layer for %s: add the package (or module) to LAYERS in tests/test_layering.py, at "
        "the place its imports and its users give it (notes/05_phase1_design.md, 'Layers')"
        % ", ".join(missing))


def test_every_layer_entry_names_a_module():
    mods = module_files()
    names = {short(m) for m in mods}
    for name, starts in LAYERS:
        for s in starts:
            if s.endswith(".__init__"):
                pkg = s[:-len(".__init__")]
                assert mods.get(f"{PKG}.{pkg}", (None, False))[1], \
                    f"LAYERS: '{s}' ({name}): '{pkg}' is no package of the package"
            else:
                assert s == "" or s in names, f"LAYERS: '{s}' ({name}) is no module of the package"


def test_no_new_upward_import():
    """Every import of a higher layer is one of ALLOWED_UPWARD."""
    new = {k: v for k, v in upward_imports().items() if k not in ALLOWED_UPWARD}
    lines = []
    for (a, b), (edge, la, lb) in sorted(new.items()):
        lines.append(f"  {PKG}.{a} imports {PKG}.{b} ({_where(a, *edge.first())}): layer "
                     f"{la[0]} '{la[1]}' imports layer {lb[0]} '{lb[1]}', upwards")
    assert not new, ("an import goes up the layers:\n" + "\n".join(lines) + "\n" + FIX)


def test_allowed_imports_stay_inside_functions():
    """A pair ALLOWED_UPWARD allows only inside functions has no import at module level -- nor
    in a function the module calls when it is imported (:func:`functions_run_at_import`): the
    importer loads without the higher layer (a module-level ``from ..gui.show import *`` in
    analysis/dispoverlay.py would make it fail to import without PySide6)."""
    up = upward_imports()
    moved = []
    for (a, b), (level, _why) in sorted(ALLOWED_UPWARD.items()):
        if level == FUNCTION and (a, b) in up and up[(a, b)][0].at_module_level:
            line, by_string = up[(a, b)][0].module_level
            moved.append(f"  {PKG}.{a} imports {PKG}.{b} when it is imported "
                         f"({_where(a, line, False, by_string)})")
    assert not moved, (
        "an upward import that ALLOWED_UPWARD allows only inside functions moved to module level "
        "(or into a function the module calls at its import) -- importing the module would now "
        "load the higher layer:\n" + "\n".join(moved) + "\n"
        "Import it inside the function that needs it again (better: remove the upward import, "
        "tests/test_layering.py's FIX).")


def test_import_time_reach_only_shrinks():
    """Importing a module loads a higher layer only for the modules IMPORT_REACH lists (through
    the MODULE pairs of ALLOWED_UPWARD); a module-level import of one of them from another module
    -- also of the same layer -- would extend that reach (io/matfile.py importing io/tseries.py at
    module level would load the view model with every MAT file read). A listed module that
    loads only lower layers now must go (the list only shrinks)."""
    reach = import_time_reach()
    new = sorted(m for m in reach if m not in IMPORT_REACH)
    assert not new, (
        "importing these modules now loads a higher layer (through an allowed module-level "
        "import further down the chain):\n"
        + "\n".join(f"  {PKG}.{m}: {' -> '.join(reach[m])} (layer '{layer_of(f'{PKG}.{m}')[1]}' "
                    f"loads '{layer_of(f'{PKG}.{reach[m][-1]}')[1]}')" for m in new)
        + "\nImport the first module of the chain inside the functions that need it (or remove "
          "the upward import at its end). Only if that is not possible yet, add the module to "
          "IMPORT_REACH in tests/test_layering.py.")
    gone = sorted(IMPORT_REACH - set(reach))
    assert not gone, ("IMPORT_REACH lists modules whose import loads no higher layer now -- "
                      "delete them (the list only shrinks): " + ", ".join(gone))


def test_no_new_dynamic_import():
    """An import by a name the test cannot read -- ``importlib.import_module(name)``, ``f =
    importlib.import_module``, ``getattr(importlib, 'import_module')`` -- only in the modules
    DYNAMIC_IMPORTS lists (where the strings naming modules count as imports); a listed module
    that no longer imports so must go (the list only shrinks)."""
    found = dynamic_imports()
    new = sorted(m for m in found if m not in DYNAMIC_IMPORTS)
    assert not new, (
        "an import by a name the test cannot read (so it cannot tell which layer it reaches):\n"
        + "\n".join(f"  {PKG}.{m} ({_where(m, line)}): {what}"
                    for m in new for line, what in found[m])
        + "\nWrite the module's name into the call as a string literal -- "
          "importlib.import_module('mrpytools.x.y') is then checked as any import --, or name a "
          "registration's function as a 'package.module:attribute' string (plugins/registry.py). "
          "Only if neither is possible, add the module to DYNAMIC_IMPORTS in "
          "tests/test_layering.py with why.")
    gone = sorted(set(DYNAMIC_IMPORTS) - set(found))
    assert not gone, ("DYNAMIC_IMPORTS lists modules that import no module by a name in a "
                      "variable now -- delete them (the list only shrinks): " + ", ".join(gone))


def test_allow_list_only_shrinks():
    """An entry of ALLOWED_UPWARD whose import is gone, or no longer goes up, must go; a MODULE
    entry whose imports are all inside functions now becomes FUNCTION."""
    up = upward_imports()
    graph = {(short(a), short(b)) for a, b in import_graph()}
    stale = []
    for key, (level, _why) in sorted(ALLOWED_UPWARD.items()):
        a, b = key
        if key in up:
            if level == MODULE and not up[key][0].at_module_level:
                stale.append(f"  ('{a}', '{b}', MODULE): {PKG}.{a} imports {PKG}.{b} only inside "
                             "functions now -- make it FUNCTION")
            continue
        why = "no longer imports" if key not in graph else "no longer goes up the layers to"
        stale.append(f"  ('{a}', '{b}'): {PKG}.{a} {why} {PKG}.{b} -- delete it")
    assert not stale, ("ALLOWED_UPWARD holds entries wider than the imports -- tighten them in "
                       "tests/test_layering.py (the list only shrinks):\n" + "\n".join(stale))


def test_allow_list_is_well_formed():
    assert len(ALLOWED_UPWARD) == len(_ALLOWED), "a pair is listed twice in _ALLOWED"
    for (a, b), (level, why) in ALLOWED_UPWARD.items():
        assert level in (FUNCTION, MODULE), f"({a!r}, {b!r}): where? FUNCTION or MODULE"
        assert why.strip(), f"({a!r}, {b!r}) needs a reason"
    for pkg, why in EAGER_INITS.items():
        assert module_files().get(f"{PKG}.{pkg}", (None, False))[1] and why.strip(), pkg
    for module, why in DYNAMIC_IMPORTS.items():
        assert f"{PKG}.{module}" in module_files() and why.strip(), module
    for module in IMPORT_REACH:
        assert f"{PKG}.{module}" in module_files(), module


def test_a_package_init_runs_nothing_higher_than_its_modules():
    """Importing a module runs the __init__ files of the packages above it first: an __init__ in
    a higher layer than a module it holds (plot/__init__.py by plot/figure.py, which is in core)
    would let that module's importers run the higher layer. Such an __init__ is placed with the
    module ('<package>.__init__' in LAYERS) -- and its own imports are then checked against that
    layer, as any module's."""
    bad = []
    for (a, p), (edge, via) in sorted(package_edges().items()):
        la, lp, lv = layer_of(a), layer_of(p), layer_of(via)
        if None in (la, lp, lv) or lp[0] <= la[0] or lp[0] <= lv[0]:
            continue            # (not upward, or no higher than the import that runs it)
        bad.append(f"  {PKG}.{short(a) or ''} imports {via} ({_where(short(a), *edge.first())}),"
                   f" which runs {p}/__init__.py first: layer {lp[0]} '{lp[1]}' above {via}'s "
                   f"layer {lv[0]} '{lv[1]}'")
    assert not bad, (
        "a package's __init__ is in a higher layer than a module of it that is imported from "
        "below:\n" + "\n".join(bad) + "\nPlace the __init__ in the module's layer (an entry "
        "'<package>.__init__' in LAYERS) and keep it free of imports above that layer -- best, "
        "of imports.")


def test_package_inits_import_nothing():
    """A package's __init__ imports no module at module level -- each import of one module of
    the package would load those too -- except EAGER_INITS', each with why (only shrinks)."""
    mods = module_files()
    eager = {}
    for (a, b), edge in import_graph().items():
        if mods[a][1] and edge.at_module_level:
            eager.setdefault(short(a), []).append(short(b))
    new = sorted(set(eager) - set(EAGER_INITS))
    gone = sorted(set(EAGER_INITS) - set(eager))
    assert not new, ("a package's __init__ imports at module level -- every import of one of "
                     "its modules then loads these too:\n" + "\n".join(
                         f"  {p}/__init__.py: {', '.join(sorted(eager[p]))}" for p in new)
                     + "\nImport inside the functions that need it, or list the package in "
                       "EAGER_INITS (tests/test_layering.py) with why.")
    assert not gone, ("EAGER_INITS lists __init__ files that import nothing at module level "
                      "now -- delete them (the list only shrinks): " + ", ".join(gone))


def test_python_agrees_with_the_model():
    """What Python loads, in a fresh process, is what the graph says (the only test here that
    imports): the window's module is not loaded by mr_disp_overlay's module (a FUNCTION pair);
    core's lazy import of the expression evaluator loads combine/builtins.py and mexpr.py, not
    combine/functions.py (combine/__init__.py imports nothing); plot/figure.py loads no other
    module of plot."""
    import subprocess
    import sys
    code = "\n".join([
        "import sys",
        "import mrpytools.analysis.dispoverlay",
        "import mrpytools.combine.builtins",
        "import mrpytools.plot.figure",
        "print(sorted(m for m in sys.modules if m == 'PySide6' or m.startswith(('mrpytools.gui',"
        " 'mrpytools.combine.', 'mrpytools.plot.'))))"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [os.path.dirname(PKG_DIR)] + [p for p in os.environ.get("PYTHONPATH", "").split(
            os.pathsep) if p]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    loaded = ast.literal_eval(out.stdout.strip().splitlines()[-1])     # (a list of names)
    assert loaded == ["mrpytools.combine.builtins", "mrpytools.combine.mexpr",
                      "mrpytools.plot.figure"], loaded


def test_the_graph_is_read():
    """The parser finds the imports (a parser that found none would let everything pass):
    module-level and function-level ones, relative at every level, string imports, and the
    package __init__ files an import runs."""
    graph = import_graph()
    assert len(graph) > 500                                     # (1421 on 2026-12-16)
    assert sum(e.function_level is not None for e in graph.values()) > 50   # (636)
    assert graph[(f"{PKG}.core.mlr", f"{PKG}.io.matfile")].at_module_level  # 'from ..io.matfile'
    assert (f"{PKG}.plugins", f"{PKG}.plugins.registry") in graph          # 'from .registry'
    # cli.py's subcommands import the window by a string: __import__("mrpytools.gui.app", ...)
    edge = graph[(f"{PKG}.cli", f"{PKG}.gui.app")]
    assert edge.function_level and edge.function_level[1] and not edge.at_module_level
    # core/view.py imports its handler modules by the names in HANDLER_MODULES (a DYNAMIC_IMPORTS
    # module: the names count)
    assert "core.view" in dynamic_imports()                 # (imported in _ensure_handlers)
    edge = graph[(f"{PKG}.core.view", f"{PKG}.core.viewset_analysis")]
    assert edge.function_level[1] and not edge.at_module_level
    # core/ui.py imports plot/figure.py inside functions, which runs plot/__init__.py first
    edge, via = package_edges()[(f"{PKG}.core.ui", f"{PKG}.plot")]
    assert via.startswith(f"{PKG}.plot.") and not edge.at_module_level
    # the levels of today's allowed pairs: 27 only inside functions, 30 at module level too
    assert sum(level == FUNCTION for level, _ in ALLOWED_UPWARD.values()) >= 20


def test_resolution_of_import_statements():
    """Relative imports at each level, names that are modules or attributes, and imports in
    every kind of block (a synthetic module: mrpytools.a.b, a module of package mrpytools.a)."""
    src = "\n".join([
        "import os, mrpytools.core.mlr as m",
        "from . import c, d",
        "from .. import mlab",
        "from ..core.view import view_get",
        "from mrpytools.io import matfile",
        "class K:",
        "    from ..plot import figure",
        "def f():",
        "    if x:",
        "        from ..analysis.glm import make_glm",
        "    try:",
        "        pass",
        "    except E:",
        "        from ..edit import filesave",
        "    else:",
        "        import mrpytools.gui",
        "    finally:",
        "        from ...mrpytools import x",
        "for i in y:",
        "    pass",
        "else:",
        "    from ..roi.ops import new_roi",
        "with z:",
        "    while w:",
        "        from ..render import rois",
    ])
    found = []
    for node, in_function in import_statements(ast.parse(src)):
        found += [(n, in_function) for n in imported_names("mrpytools.a.b", False, node)]
    assert sorted(found) == sorted([
        ("mrpytools.core.mlr", False), ("mrpytools.a.c", False), ("mrpytools.a.d", False),
        ("mrpytools.mlab", False), ("mrpytools.core.view.view_get", False),
        ("mrpytools.io.matfile", False), ("mrpytools.plot.figure", False),
        ("mrpytools.analysis.glm.make_glm", True), ("mrpytools.edit.filesave", True),
        ("mrpytools.gui", True), ("mrpytools.roi.ops.new_roi", False),
        ("mrpytools.render.rois", False)])                 # ('from ...mrpytools' leaves the package)
    mods = {"mrpytools": 0, "mrpytools.core": 0, "mrpytools.core.view": 0}
    assert longest_module("mrpytools.core.view.view_get", mods) == "mrpytools.core.view"
    assert longest_module("mrpytools.core.nothing", mods) == "mrpytools.core"
    # a package's __init__ resolves 'from . import x' inside itself
    node = ast.parse("from . import registry").body[0]
    assert imported_names("mrpytools.plugins", True, node) == ["mrpytools.plugins.registry"]


def test_string_imports_and_attribute_chains():
    """The imports a string literal names in an importer's call (importlib.import_module,
    __import__ -- the builtin, importlib's, builtins', __builtins__' --, pkgutil.resolve_name,
    runpy.run_module; any alias, relative names, fromlist), and attribute chains on a bound
    package; not a registry string. Lambda and def bodies are inside a function, a def's defaults
    are not. (A synthetic module mrpytools.analysis.x.)"""
    src = "\n".join([
        "import importlib, importlib as il, builtins, pkgutil, runpy as rp",
        "import mrpytools",
        "from importlib import import_module as im, __import__ as imp",
        "from .. import plot",
        "importlib.import_module('mrpytools.gui.show')",                     # 5
        "def f(a=il.import_module('mrpytools.plot.plots')):",                # 6: the default
        "    im('.prf.fit', __package__)",                                    # 7
        "    __import__('mrpytools.gui', fromlist=['app', 'initapp'])",       # 8
        "    il.__import__('mrpytools.edit.scans')",                          # 9
        "    mrpytools.align.app.main()",                                     # 10
        "    run = 'mrpytools.plot.viewers:flat_viewer_command'",             # 11: a registry str
        "g = lambda: plot.mlrvol.mlrvol()",                                   # 12
        "imp('mrpytools.edit.objects')",                                      # 13
        "builtins.__import__('mrpytools.roi.ops')",                           # 14
        "__builtins__['__import__']('mrpytools.roi.draw')",                   # 15
        "pkgutil.resolve_name('mrpytools.plot.epi:display_epi_command')",     # 16
        "rp.run_module('mrpytools.cli')",                                     # 17
        "importlib.import_module('..core.mlr', 'mrpytools.analysis')",        # 18
    ])
    tree = ast.parse(src)
    mods = module_files()
    scan = scan_expressions(tree, "mrpytools.analysis.x", False, import_statements(tree))
    got = sorted((line, f, longest_module(n, mods)) for line, f, n in scan.imports)
    assert got == sorted([
        (5, False, "mrpytools.gui.show"), (6, False, "mrpytools.plot.plots"),
        (7, True, "mrpytools.analysis.prf.fit"), (8, True, "mrpytools.gui"),
        (8, True, "mrpytools.gui.app"), (8, True, "mrpytools.gui.initapp"),
        (9, True, "mrpytools.edit.scans"), (10, True, "mrpytools.align.app"),
        (12, True, "mrpytools.plot.mlrvol"), (13, False, "mrpytools.edit.objects"),
        (14, False, "mrpytools.roi.ops"), (15, False, "mrpytools.roi.draw"),
        (16, False, "mrpytools.plot.epi"), (17, False, "mrpytools.cli"),
        (18, False, "mrpytools.core.mlr")])
    assert scan.dynamic == []


def test_dynamic_imports_are_found():
    """Imports by names the test cannot read: an importer called with a variable, an f-string or
    a relative name without a literal package, an importer passed around, its name as a string
    -- each found (they are allowed only in DYNAMIC_IMPORTS' modules); a literal call is not."""
    src = "\n".join([
        "import importlib",
        "from importlib import import_module",
        "name = 'mrpytools.gui.show'",
        "importlib.import_module(name)",                                      # 4: a variable
        "importlib.import_module(f'mrpytools.gui.{name}')",                   # 5: an f-string
        "f = importlib.import_module",                                        # 6: passed on
        "list(map(import_module, ['mrpytools.gui.show']))",                   # 7: passed on
        "getattr(importlib, 'import_module')('mrpytools.gui.show')",          # 8: the name
        "importlib.import_module('.show', pkg)",                              # 9: package unread
        "__import__(name)",                                                   # 10
        "importlib.import_module('mrpytools.gui.show')",                      # 11: literal: an edge
    ])
    tree = ast.parse(src)
    scan = scan_expressions(tree, "mrpytools.analysis.x", False, import_statements(tree))
    assert sorted(line for line, _, _ in scan.dynamic) == [4, 5, 6, 7, 8, 9, 10]
    assert [(line, n) for line, _, n in scan.imports] == [(11, "mrpytools.gui.show")]
    # in such a module the strings naming modules count (not a 'module:attribute' string, not a
    # docstring, not a name that is no module, as '.mat')
    named = named_modules(ast.parse("\n".join([
        '"""mrpytools.gui.show"""',
        "HANDLERS = ['mrpytools.core.caches', '.fit', '.mat', 'mrpytools.nothing']",
        "def f():",
        "    return 'mrpytools.plot.viewers:flat_viewer_command', 'mrpytools.edit.scans'"])),
        "mrpytools.analysis.prf.pool", False, module_files())
    assert sorted(named) == [(2, False, "mrpytools.analysis.prf.fit"),
                             (2, False, "mrpytools.core.caches"),
                             (4, True, "mrpytools.edit.scans")]


def test_functions_called_at_import_are_module_level():
    """A function the module's own code calls when it is imported -- directly, as a decorator, by
    a call in its body, or as the __init__ of a class instantiated there -- runs its imports at
    module level; one called only under ``if __name__ == "__main__":``, or only from a lambda or
    another function, does not."""
    src = "\n".join([
        "def _load():",                                         # 1
        "    from ..gui import show",                           # 2: _load() at line 26
        "def _deco(f):",                                        # 3
        "    from ..plot import plots",                         # 4: @_deco
        "    return f",
        "def _helper():",                                       # 6
        "    from ..edit import scans",                         # 7: called by _make
        "def _make():",                                         # 8
        "    return _helper()",
        "class K:",                                             # 10
        "    def __init__(self):",
        "        from ..roi import ops",                        # 12: K() at module level
        "    def later(self):",
        "        from ..roi import draw",                       # 14: never called at import
        "def main():",                                          # 15
        "    from ..gui import app",                            # 16: only under __main__
        "def _lazy():",                                         # 17
        "    from ..plot import mlrvol",                        # 18: only from a lambda
        "def _outer():",                                        # 19
        "    def _inner():",
        "        from ..plot import epi",                       # 21: nested, never called
        "    return _inner",
        "@_deco",
        "def h():",
        "    pass",
        "_load()",                                              # 26
        "X = _make()",
        "k = K()",
        "f = lambda: _lazy()",
        "_outer()",
        "if __name__ == '__main__':",
        "    main()",
    ])
    tree = ast.parse(src)
    found = []
    for node, in_function in import_statements(tree, functions_run_at_import(tree)):
        found += [(n, in_function) for n in imported_names("mrpytools.a.b", False, node)]
    assert sorted(found) == sorted([
        ("mrpytools.gui.show", False), ("mrpytools.plot.plots", False),
        ("mrpytools.edit.scans", False), ("mrpytools.roi.ops", False),
        ("mrpytools.roi.draw", True), ("mrpytools.gui.app", True),
        ("mrpytools.plot.mlrvol", True), ("mrpytools.plot.epi", True)])
    # (and the expression scan agrees: a string import in a run-at-import function)
    tree = ast.parse("import importlib\ndef _w():\n    importlib.import_module('mrpytools.gui')"
                     "\n_w()\n")
    scan = scan_expressions(tree, "mrpytools.a.b", False, import_statements(tree),
                            functions_run_at_import(tree))
    assert scan.imports == [(3, False, "mrpytools.gui")]


@pytest.mark.parametrize("module, layer", [
    ("mrpytools", "base"), ("mrpytools.mlab", "base"), ("mrpytools.combine.mexpr", "combine"),
    ("mrpytools.combine", "combine"), ("mrpytools.io.matfile", "io"),
    ("mrpytools.plot.figure", "core"), ("mrpytools.plot.scene3d", "core"),
    ("mrpytools.plot", "core"), ("mrpytools.plot.plots", "plot"),
    ("mrpytools.analysis.prf.fit", "analysis"), ("mrpytools.cli", "gui/align/cli"),
    ("mrpytools.plotx", None)])
def test_layer_of(module, layer):
    got = layer_of(module)
    assert (got[1] if got else None) == layer
