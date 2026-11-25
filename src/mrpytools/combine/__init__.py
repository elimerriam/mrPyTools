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
"""

from .functions import (COMBINE_FUNCTIONS, combine_function_names, find_combine_function,
                        matlab_statistics, register_combine_function)
from .mexpr import MatlabExprError, NotSupported, evaluate, parse_arguments, str2func

__all__ = ["COMBINE_FUNCTIONS", "combine_function_names", "find_combine_function",
           "matlab_statistics", "register_combine_function", "MatlabExprError", "NotSupported",
           "evaluate", "parse_arguments", "str2func"]
