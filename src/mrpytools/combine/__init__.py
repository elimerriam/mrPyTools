"""Combine/Transform Overlays (GLM_v2's combineTransformOverlays) without MATLAB.

* :mod:`.functions` -- the 14 functions of Plugin/GLM_v2/combineTransformOverlayFunctions,
  ported (statistics errors fixed, ``matlab=True`` reproducing MATLAB), and the table of combine
  functions the dialog lists (plugins add to it with :func:`register_combine_function`; the
  'overlayCombineTransformPaths' preference's folders add their ``.py`` files).
* :mod:`.mexpr` -- the MATLAB expressions typed into the dialog (additional arguments, anonymous
  functions such as ``@(x,y)x-y``), parsed and evaluated with numpy.
* :mod:`.builtins` -- the MATLAB built-in functions those expressions and the combine-function
  field may name ('max', 'mean', 'norminv', ...), with MATLAB's semantics.

The command itself (dialog, masking, input/output types, combination modes, output overlays) is
mrpytools.edit.combine.

The names of :data:`__all__` (``combine.register_combine_function``, ``combine.evaluate``, ...)
are imported from their modules when first used (a module ``__getattr__``), so that importing one
module of the package loads only what it needs: core's str2num and getArgs evaluate MATLAB
expressions with :mod:`.mexpr` and :mod:`.builtins`, and do not load :mod:`.functions` (which
reads a preference and corAnal's detrending when a combine function runs) until an expression
names a combine function (tests/test_layering.py, EAGER_INITS).
"""

#: the names the package re-exports -> the module of the package that holds each
_EXPORTS = {
    "COMBINE_FUNCTIONS": "functions", "combine_function_names": "functions",
    "find_combine_function": "functions", "matlab_statistics": "functions",
    "register_combine_function": "functions",
    "MatlabExprError": "mexpr", "NotSupported": "mexpr", "evaluate": "mexpr",
    "parse_arguments": "mexpr", "str2func": "mexpr",
}

__all__ = ["COMBINE_FUNCTIONS", "combine_function_names", "find_combine_function",
           "matlab_statistics", "register_combine_function", "MatlabExprError", "NotSupported",
           "evaluate", "parse_arguments", "str2func"]


def __getattr__(name):
    """A re-exported name (:data:`_EXPORTS`), imported from its module when first asked for."""
    where = _EXPORTS.get(name)
    if where == "functions":
        from . import functions as module
    elif where == "mexpr":
        from . import mexpr as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
