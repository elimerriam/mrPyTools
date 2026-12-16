"""One copy of each MATLAB-emulation helper: in mlab.py (MATLAB's built-ins) or specfun.py (its
special functions) -- or, for the few helpers that live elsewhere, in the one module
:data:`HELPERS` names --, not a private copy per module (notes/05_phase1_design.md, "Layers, and
the two ratchet tests"; mlab.py's docstring). Copies drift: six of seven ``round`` copies were
wrong for 0.49999999999999994 (notes/07, item 4), and by 2026-12-15 four more had drifted --
reconcile's num2str stored a contingent default 0.123456 as '0.1235' (MATLAB: '0.12346'), the
window's slider edit boxes showed four significant digits below 1 (and read them back), Average's
num2str padded for a minus sign, averageTSeriesGUI rounded 0.49999999999999994 up --, and by
2026-12-16 three more: the overlay Min/Max boxes' thisNum2str wrote NaN as 'nan' and 1e16 with
all its digits, averageTSeriesGUI's str2double read '1_0' as 10 and refused '1,000' and '0x10'.

The test: every binding of one of the watched names (:data:`HELPERS` -- the names MATLAB's
helpers have been re-implemented under) anywhere in a module outside mlab.py and specfun.py fails,
unless it is one of :data:`ALLOWED_COPIES` (today's copies, each with why) or it is the helper's
own home:

* a ``def`` or a ``class`` -- at module level, in a class (a staticmethod), nested in a function;
* an assignment -- ``mround = np.round``, ``num2str = functools.partial(...)``, ``a, num2str =
  ...``, a lambda, a ``for`` / ``with`` / walrus target --, unless it binds the home's function
  itself (``_round = mlab.mround``);
* an import -- ``from numpy import round as mround`` --, unless it imports the home's function
  (also through a re-export: ``from ..combine.mexpr import num2str`` is mlab's), or reuses one of
  :data:`ALLOWED_COPIES` (``from .mexpr import _num``);

in either branch of a ``try`` / ``except`` (a fallback ``def num2str`` too). Every module is
parsed (~0.6 s). An entry of :data:`ALLOWED_COPIES` whose copy is gone fails too (delete it: the
list only shrinks). The names are few on purpose: the point is to stop new copies, not to police
every helper. A function that only delegates to the home under one of these names is listed (its
reason says so); one that follows another rule on purpose gets another name.
"""

from __future__ import annotations

import ast
import functools
import gc
import os
import re

import mrpytools

PKG = "mrpytools"
PKG_DIR = os.path.dirname(os.path.abspath(mrpytools.__file__))

#: The modules where MATLAB's built-ins and special functions live: every name is at home there.
HOMES = ("mlab", "specfun")

_NO_HOME = None
_ROUND = "mlab.mround"
_NUM2STR = "mlab.num2str"
_THIS_NUM2STR = "core.paramsinfo.this_num2str"

#: The helper names watched -> (where the one copy lives -- 'module.function', short module
#: name -- or None when there is no shared helper yet, what to use).
HELPERS = {
    "_round": (_ROUND, "mlab.mround"), "round_": (_ROUND, "mlab.mround"),
    "mround": (_ROUND, "mlab.mround"),
    "num2str": (_NUM2STR, "mlab.num2str"), "_num2str": (_NUM2STR, "mlab.num2str"),
    "num2str_row": (_NO_HOME, "mlab.num2str of the raveled row: mlab.num2str(np.ravel(x))"),
    "_num2str_row": (_NO_HOME, "mlab.num2str of the raveled row: mlab.num2str(np.ravel(x))"),
    "int2str": (_NO_HOME, "mlab.num2str(mlab.mround(x)) (int2str.m rounds, then writes integers)"),
    "_int2str": (_NO_HOME, "mlab.num2str(mlab.mround(x)) (int2str.m rounds, then writes "
                           "integers)"),
    "_colon": ("mlab.mcolon", "mlab.mcolon"), "colon": ("mlab.mcolon", "mlab.mcolon"),
    "mcolon": ("mlab.mcolon", "mlab.mcolon"),
    "mat2str": ("combine.mexpr.mat2str", "combine.mexpr.mat2str (the one implementation, until "
                                         "it moves to mlab)"),
    "_mat2str": ("combine.mexpr.mat2str", "combine.mexpr.mat2str (the one implementation, until "
                                          "it moves to mlab)"),
    "nanmean": ("mlab.nanmean", "mlab.nanmean"), "_nanmean": ("mlab.nanmean", "mlab.nanmean"),
    "brighten": ("mlab.brighten", "mlab.brighten"),
    "_betacf": ("specfun._betacf", "specfun (betainc's continued fraction; tcdf / fcdf for "
                                   "p-values)"),
    "_num": (_NO_HOME, "no shared helper yet: add one to mlab (MATLAB's x(1) of a numeric value, "
                       "a default for []) and use it, rather than a new copy"),
    "thisNum2str": (_THIS_NUM2STR, "core.paramsinfo.this_num2str (mrParamsDialog's and "
                                   "mlrGuiSet's thisNum2str)"),
    "this_num2str": (_THIS_NUM2STR, "core.paramsinfo.this_num2str"),
    "_thisNum2str": (_THIS_NUM2STR, "core.paramsinfo.this_num2str"),
    "_this_num2str": (_THIS_NUM2STR, "core.paramsinfo.this_num2str"),
    "num2str6": (_THIS_NUM2STR, "core.paramsinfo.this_num2str (the window's copy until "
                                "2026-12-16)"),
    "str2double": ("mlab.str2double", "mlab.str2double"),
    "_str2double": ("mlab.str2double", "mlab.str2double"),
    "sprintf_f": ("mlab.sprintf_f", "mlab.sprintf_f (sprintf('%.<n>f', x) with MATLAB's NaN / "
                                    "Inf)"),
    "_sprintf_f": ("mlab.sprintf_f", "mlab.sprintf_f (sprintf('%.<n>f', x) with MATLAB's NaN / "
                                     "Inf)"),
    "isempty": ("io.matfile.is_empty", "io.matfile.is_empty (MATLAB's isempty)"),
    "_isempty": ("io.matfile.is_empty", "io.matfile.is_empty (MATLAB's isempty)"),
}

_NUM = "MATLAB's x(1) of a numeric value as a float (each with its own default / bool rule)"

#: (module, name) -> why: today's copies (2026-12-16), until they are replaced.
ALLOWED_COPIES = {
    ("analysis.glm", "num2str_row"): "delegates to mlab.num2str (contrast names)",
    ("plot.glmv2_interrogators", "num2str_row"): "delegates to mlab.num2str",
    ("edit.imports", "_num2str_row"):
        "own copy: equal to mlab.num2str for the image dimensions it writes (non-negative "
        "integers); pads for a minus sign",
    ("analysis.glmv2.design", "_mat2str"): "delegates to combine.mexpr.mat2str",
    ("combine.mexpr", "_num"): "an operand of MATLAB arithmetic (bool to double, text refused)",
    ("plot.projectionplot", "_num"): "formats NaN / Inf as MATLAB's %f prints them",
    ("plot.mlrvol", "_num"): "a number from a getArgs-style value ('1', 1, [1], True)",
    ("analysis.glmv2.dialogs", "_num"): _NUM,
    ("analysis.makeflat", "_num"): _NUM,
    ("analysis.prf.crossval", "_num"): _NUM + " (pRF)",
    ("analysis.prf.driver", "_num"): _NUM + " (pRF)",
    ("analysis.prf.fit", "_num"): "a coordinate for '%2.f', NaN when empty (pRF)",
    ("analysis.prf.gui", "_num"): _NUM + " (pRF)",
    ("analysis.prf.stimulus", "_num"): _NUM + " (pRF)",
    ("core.viewset_session", "_num"): _NUM,
    ("edit.objects", "_num"): _NUM,
    ("gui.logic", "_num"): _NUM,
    ("gui.mainscene", "_num"): _NUM,
    ("plot.editstimfile", "_num"): _NUM,
    ("plot.editstimfile_car", "_num"): _NUM,
    ("plot.glmplot", "_num"): _NUM,
    ("plot.interrogators", "_num"): _NUM,
    ("plot.mrprint", "_num"): _NUM,
    ("plot.prfplot", "_num"): _NUM,
    ("plot.render3d", "_num"): _NUM,
    ("plot.roiconfidence", "_num"): _NUM,
    ("plot.searchvoxel", "_num"): _NUM,
    ("plot.spikes", "_num"): _NUM,
    ("plot.viewers", "_num"): _NUM,
    ("plugins.mlrAnatomy", "_num"): _NUM,
    ("render.multibase", "_num"): _NUM,
    ("render.surfcontours", "_num"): _NUM,
    ("roi.convert", "_num"): _NUM,
}


# ----------------------------------------------------------------------------------------------
# the scan
# ----------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def module_files(pkg_dir=PKG_DIR) -> dict:
    """short module name ('' for the package itself) -> (path, is a package's __init__)."""
    out = {}
    root = os.path.dirname(pkg_dir)
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            if f.endswith(".py"):
                path = os.path.join(dirpath, f)
                parts = os.path.relpath(path, root)[:-3].split(os.sep)[1:]
                ispkg = parts[-1] == "__init__"
                out[".".join(parts[:-1] if ispkg else parts)] = (path, ispkg)
    return out


def _parse(path, text=None):
    """The module's tree (the garbage collector paused: a parse makes many objects, no cycles)."""
    if text is None:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    was = gc.isenabled()
    gc.disable()
    try:
        return ast.parse(text, path)
    finally:
        if was:
            gc.enable()


def _absolute_from(module, ispkg, node) -> str | None:
    """The short name of the module a ``from ... import`` names ('' for the package itself);
    None for a module outside the package."""
    if node.level:
        base = module.split(".") if ispkg else module.split(".")[:-1]
        if module == "":
            base = []
        if node.level - 1 > len(base):
            return None
        base = base[:len(base) - (node.level - 1)]
        full = ".".join(base + ([node.module] if node.module else []))
        return full
    name = node.module or ""
    if name == PKG:
        return ""
    return name[len(PKG) + 1:] if name.startswith(PKG + ".") else None


def _module_level(body):
    """The module-level statements: those of the body, and of the if / try / with blocks in it
    (not of defs and classes)."""
    for node in body:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            sub = getattr(node, field, None)
            if sub and isinstance(sub, list) and isinstance(sub[0], ast.stmt):
                yield from _module_level(sub)
        for handler in getattr(node, "handlers", None) or ():
            yield from _module_level(handler.body)


def module_bindings(module, ispkg, tree) -> dict:
    """A module's module-level names that its imports bind or its defs define: name -> ('def',)
    or ('from', short module, attribute) (what ``from <module> import name`` gets from it)."""
    out = {}
    for node in _module_level(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ("def",)
        elif isinstance(node, ast.ImportFrom):
            src = _absolute_from(module, ispkg, node)
            for a in node.names:
                if a.name != "*":
                    out[a.asname or a.name] = ("from", src, a.name) if src is not None else \
                        ("outside",)
        elif isinstance(node, ast.Import):
            for a in node.names:
                inside = a.asname and (a.name == PKG or a.name.startswith(PKG + "."))
                if inside:                      # ('import mrpytools.mlab as mlab')
                    parent, _, last = a.name[len(PKG) + 1:].rpartition(".")
                    out[a.asname] = ("from", parent, last) if last else ("outside",)
                else:
                    out[a.asname or a.name.split(".")[0]] = ("outside",)
    return out


@functools.lru_cache(maxsize=None)
def _bindings_of(module) -> dict:
    path, ispkg = module_files()[module]
    return module_bindings(module, ispkg, _parse(path))


def resolve(module, name, depth=0) -> tuple | None:
    """(module, name) where ``module.name`` is defined, following re-exports (``from .x import
    name`` in module: x's name); None for a name from outside the package or not found. A
    module named by the attribute (``from .. import mlab``) is (that module, '')."""
    srcs = module_files()
    if depth > 20 or module not in srcs:
        return None
    if name and (f"{module}.{name}" if module else name) in srcs:
        return ((f"{module}.{name}" if module else name), "")
    entry = _bindings_of(module).get(name)
    if entry is None:
        return None
    if entry[0] == "def":
        return (module, name)
    if entry[0] == "from":
        return resolve(entry[1], entry[2], depth + 1)
    return None


def _home(name):
    home = HELPERS[name][0]
    return None if home is None else tuple(home.rsplit(".", 1))


def _accepted(module, name, target) -> bool:
    """A binding of the watched ``name`` in ``module`` to ``target`` ((module, function) it
    resolves to) is no copy: the home's function, or a reuse of an allowed copy."""
    if target is None:
        return False
    return target == _home(name) or target in ALLOWED_COPIES


def _value_target(module, ispkg, value, imported) -> tuple | None:
    """What a plain assignment's value refers to: ``mround`` (a name the module imports) or
    ``mlab.mround`` (an attribute of an imported module) -> (module, function)."""
    if isinstance(value, ast.Name):
        entry = imported.get(value.id)
        if entry and entry[0] == "from":
            return resolve(entry[1], entry[2])
        return None
    if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
        entry = imported.get(value.value.id)
        if entry and entry[0] == "from":
            where = resolve(entry[1], entry[2])
            if where is not None and where[1] == "":
                return resolve(where[0], value.attr)
    return None


def bindings_of_watched_names(module, ispkg, tree) -> list:
    """(name, line, what) of every binding of a watched name in a module that is no re-export of
    the home's function and no reuse of an allowed copy (the module docstring's list)."""
    imported = module_bindings(module, ispkg, tree)
    out = []

    def visit(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if child.name in HELPERS and not (
                        _home(child.name) == (module, child.name)):
                    out.append((child.name, child.lineno, type(child).__name__))
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                src = _absolute_from(module, ispkg, child) \
                    if isinstance(child, ast.ImportFrom) else None
                for a in child.names:
                    bound = a.asname or a.name.split(".")[0]
                    if bound not in HELPERS or a.name == "*":
                        continue
                    target = resolve(src, a.name) if src is not None else None
                    if not _accepted(module, bound, target):
                        out.append((bound, child.lineno, "import"))
            elif isinstance(child, ast.AnnAssign) and child.value is None:
                continue                        # (an annotation alone binds nothing)
            elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id in HELPERS:
                        if child.value is not None and _accepted(
                                module, t.id, _value_target(module, ispkg, child.value,
                                                            imported)):
                            continue
                        out.append((t.id, child.lineno, "assignment"))
                    elif not isinstance(t, ast.Name):
                        out.extend((n.id, child.lineno, "assignment") for n in ast.walk(t)
                                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                                   and n.id in HELPERS)
                if child.value is not None:
                    visit_expr(child.value)
                continue
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store) \
                    and child.id in HELPERS:
                out.append((child.id, child.lineno, "assignment"))       # for, with, walrus, ...
            visit(child)

    def visit_expr(node):
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in HELPERS:
                out.append((n.id, n.lineno, "assignment"))               # (a walrus)
    visit(tree)
    return out


#: a watched name as a word of the text: a module without one binds none (the files worth parsing)
_WATCHED = re.compile(r"\b(?:%s)\b" % "|".join(sorted(map(re.escape, HELPERS), key=len,
                                                       reverse=True)))


@functools.lru_cache(maxsize=None)
def copies() -> dict:
    """(module, name) -> (path, line, what) of every binding of a watched name outside
    :data:`HOMES` that is no copy's home, re-export or reuse (the first, when there are
    several). Only modules whose text holds a watched name as a word are parsed (a binding names
    it: the filter is exact, and ast tells a binding from a use or text in a string)."""
    out = {}
    root = os.path.dirname(os.path.dirname(PKG_DIR))
    for module, (path, ispkg) in module_files().items():
        if module in HOMES:
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        if not _WATCHED.search(text):
            continue
        for name, line, what in bindings_of_watched_names(module, ispkg, _parse(path, text)):
            out.setdefault((module, name), (os.path.relpath(path, root), line, what))
    return out


# ----------------------------------------------------------------------------------------------
# the tests
# ----------------------------------------------------------------------------------------------
def test_no_new_copy_of_a_matlab_helper():
    new = {k: v for k, v in copies().items() if k not in ALLOWED_COPIES}
    lines = [f"  {PKG}.{m}: {name} ({path}:{line}, {what}): use {HELPERS[name][1]}"
             for (m, name), (path, line, what) in sorted(new.items())]
    assert not new, (
        "a module keeps its own copy of a MATLAB helper (copies drift -- notes/07, item 4):\n"
        + "\n".join(lines) + "\nImport the shared one instead (a new MATLAB-behaviour helper "
        "goes into mlab.py, tested in tests/test_mlab.py). A function that follows another rule "
        "on purpose gets another name; only if neither is possible yet, add (module, name) to "
        "ALLOWED_COPIES in tests/test_mlab_rule.py with why.")


def test_allowed_copies_only_shrink():
    found = copies()
    gone = sorted(k for k in ALLOWED_COPIES if k not in found)
    assert not gone, ("ALLOWED_COPIES lists copies that are gone -- remove them from the list "
                      "in tests/test_mlab_rule.py (it only shrinks): "
                      + ", ".join(f"('{m}', '{n}')" for m, n in gone))


def test_the_lists_are_well_formed():
    for (module, name), why in ALLOWED_COPIES.items():
        assert name in HELPERS and why.strip() and module not in HOMES, (module, name)
        assert module in module_files(), (module, name)
    for name, (home, use) in HELPERS.items():
        assert use.strip(), name


def test_the_homes_define_them():
    """The helpers the names point to exist where :data:`HELPERS` says."""
    import importlib
    for name, (home, _) in HELPERS.items():
        if home is not None:
            module, function = home.rsplit(".", 1)
            assert callable(getattr(importlib.import_module(f"{PKG}.{module}"), function)), home


def _scan(text, module="a.b"):
    """The watched-name bindings the scan reports for ``text`` as the module ``mrpytools.<module>``
    (a module of the package named so that its relative imports resolve)."""
    return [(name, what) for name, _, what in
            bindings_of_watched_names(module, False, ast.parse(text))]


def test_the_scan_finds_copies():
    """Every binding of a watched name is found -- defs at any depth (a staticmethod, a nested
    function, a fallback under try / except), assignments of any shape, imports from elsewhere --
    and not a name in a string, a different name, nor a binding of the home's own function."""
    text = "\n".join([
        '"""', "def num2str(x):", '"""',                          # (text in a string)
        "def _round(x):",                                         # a def
        "    def _num(y):",                                       # a nested function
        "        pass",
        "_nanmean = lambda a: a",                                 # a lambda
        "nanmean: object = lambda a: a",
        "num2str_x = 1",                                          # (another name)
        "mround = np.round",                                      # an alias of numpy's
        "from numpy import round as round_",                      # an import from elsewhere
        "import functools",
        "num2str = functools.partial(format, '%g')",              # a partial
        "try:",
        "    from ..mlab import str2double",                      # (the home's: fine)
        "except ImportError:",
        "    def str2double(s):",                                 # a fallback
        "        return float(s)",
        "a, _colon = 1, 2",                                       # a tuple
        "class K:",
        "    @staticmethod",
        "    def int2str(x):",                                    # a staticmethod
        "        return str(x)",
        "for brighten in ():",                                    # a loop target
        "    pass",
        "if (sprintf_f := None):",                                # a walrus
        "    pass",
    ])
    assert sorted(_scan(text)) == sorted([
        ("_round", "FunctionDef"), ("_num", "FunctionDef"), ("_nanmean", "assignment"),
        ("nanmean", "assignment"), ("mround", "assignment"), ("round_", "import"),
        ("num2str", "assignment"), ("str2double", "FunctionDef"), ("_colon", "assignment"),
        ("int2str", "FunctionDef"), ("brighten", "assignment"), ("sprintf_f", "assignment")])


def test_the_scan_accepts_the_homes_function():
    """Re-exports of the home's function -- under its name or a watched alias, directly or
    through another module's re-export, or assigned (``_round = mlab.mround``) -- and reuses of
    an allowed copy are no copies; the home's own definition is none either; the home's module
    with another function, or a different home, is one."""
    text = "\n".join([
        "from ..mlab import mround, num2str as _num2str",          # the home's functions
        "from .. import mlab",
        "_round = mlab.mround",                                     # assigned from the home
        "round_ = mround",
        "from ..combine.mexpr import num2str",                     # mexpr re-exports mlab's
        "from ..combine.mexpr import _num",                        # an allowed copy, reused
        "from ..core.paramsinfo import this_num2str as num2str6",  # thisNum2str's home
        "from ..mlab import num2str as nanmean",                   # the wrong function
        "from ..io.matfile import is_empty as _isempty",           # isempty's home
        "_nanmean = mlab.mround",                                  # the wrong function
    ])
    assert sorted(_scan(text, "edit.x")) == sorted([("nanmean", "import"),
                                                   ("_nanmean", "assignment")])
    assert _scan("def mat2str(x):\n    pass\n", "combine.mexpr") == []      # (the home)
    assert _scan("def mat2str(x):\n    pass\n", "combine.functions") == [
        ("mat2str", "FunctionDef")]


def test_the_text_filter_is_a_word_match():
    """A module is parsed when a watched name is a word of its text: a binding names it, so the
    filter loses nothing (``a, num2str = ...``, ``from numpy import round as mround``); a longer
    identifier holding one (``my_round``, ``num2strings``) is no match."""
    for text in ("a, num2str = 1, 2", "from numpy import round as mround", "x = (_num := 1)",
                 "class K:\n    sprintf_f = staticmethod(f)"):
        assert _WATCHED.search(text), text
    assert not _WATCHED.search("def num2strings(x):\n    my_round = mrounded = 1\n")


def test_resolve_follows_re_exports():
    assert resolve("combine.mexpr", "num2str") == ("mlab", "num2str")
    assert resolve("gui.logic", "num2str") == ("mlab", "num2str")
    assert resolve("", "mlab") == ("mlab", "")
    assert resolve("mlab", "mround") == ("mlab", "mround")
    assert resolve("combine.builtins", "_num") == ("combine.mexpr", "_num")
    assert resolve("mlab", "nothing_of_that_name") is None
