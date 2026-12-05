"""Checks of the test modules themselves.

A test module that defines a top-level function or class twice runs every caller with the
second definition -- module-level names are looked up when a test runs, not where it was
written --, so a helper added at the end of a long module under the name of an older one breaks
the older tests that call it, and only where those run (tests/test_gui.py's GUI tests run only
on a desktop machine: a mrInit helper named like the radius dialog's ``_type_into`` and the scene
tests' ``_choose`` broke ten of them, 2026-12-05). Parsed with ``ast`` only: nothing is
imported, so this runs everywhere."""

import ast
import glob
import os

TESTS = os.path.dirname(os.path.abspath(__file__))


def _top_level_definitions(path):
    """name -> the lines of the module's top-level ``def`` / ``async def`` / ``class`` of that
    name (not those nested in an ``if`` or ``try``, where two branches may define one name)."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.setdefault(node.name, []).append(node.lineno)
    return found


def _defined_twice(paths):
    """'file: name defined at lines a, b' for each top-level name defined more than once."""
    out = []
    for path in paths:
        for name, lines in _top_level_definitions(path).items():
            if len(lines) > 1:
                out.append(f"{os.path.basename(path)}: {name} defined at lines "
                           + ", ".join(str(n) for n in lines))
    return out


def test_no_test_module_defines_a_top_level_name_twice():
    paths = sorted(glob.glob(os.path.join(TESTS, "test_*.py")))
    assert len(paths) > 100                      # (the modules are where they should be)
    twice = _defined_twice(paths)
    assert not twice, ("a later definition replaces the earlier one for every test of the "
                       "module:\n" + "\n".join(twice))


def test_the_check_names_file_name_and_lines(tmp_path):
    """The check itself: a module with a function and a class defined twice is reported with
    its file, the names and their lines; definitions in the branches of an ``if`` or a ``try``
    and methods of the same name in two classes are not."""
    path = tmp_path / "test_example.py"
    path.write_text("def helper(a):\n    return a\n\n\n"
                    "class Thing:\n    def run(self):\n        pass\n\n\n"
                    "class Other:\n    def run(self):\n        pass\n\n\n"
                    "try:\n    def maybe():\n        pass\nexcept ImportError:\n"
                    "    def maybe():\n        pass\n\n\n"
                    "def helper(a, b):\n    return b\n\n\n"
                    "class Thing:\n    pass\n", encoding="utf-8")
    assert _defined_twice([str(path)]) == ["test_example.py: helper defined at lines 1, 23",
                                           "test_example.py: Thing defined at lines 5, 27"]
