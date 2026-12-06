"""getArgs (mrUtilities/MatlabUtilities/getArgs.m): MATLAB's option lists, parsed as getArgs
parses them, with its messages -- for the ported functions that take getArgs options
(io/roitseries.py's loadROITSeries is the first to use this module; the older ports parse their
few options themselves).

MATLAB's ``getArgs(varargin, validVars)`` creates variables in its caller's workspace (assignin);
:func:`get_args` returns them instead, in :attr:`Args.values`. The rules, all MATLAB's:

* ``'name=value'``: the text before the first '=' is the name; the value is ``[]`` when the '='
  is the last character, else mrStr2num of the text after the first '=' when that is a number
  (``'x=3'``, ``'x=[1 2]'``, ``'x=-inf'``), else -- when the character after the '=' is a quote
  -- MATLAB's ``eval`` of that text (``"x='a b'"`` gives the text ``a b``), else the text itself,
  ``'[]'`` and ``'{}'`` meaning ``[]`` (``'x=vox'`` gives 'vox'; ``'x=true'`` gives the *text*
  'true', since mrStr2num refuses the names of functions).
* A name without '=' takes the next argument as its value -- anything but a text holding an '='
  --, or 1 when it is the last argument or the next one holds an '='.
* An argument that is no text and not taken as a value: ``(getArgs:<function>) Argument <i> is
  not a variable name``.
* A name given more than once: ``(<function>) Warning: Variable '<name>' has been set <n> times``
  (one line per name, the names in sorted order); the last value is the one assigned.
* With ``validVars`` (a list such as ``['loadType=block', 'keepNAN', False, ...]``, itself parsed
  by these rules into names and defaults): a name that matches one of them but for case is
  corrected, ``(<function>) Mis-capitalized argument <name> changed to <validName>``; any other
  name is reported, ``(<function>) Unknown argument <name>``, unless the caller takes the third
  output (``nargout=3``), and listed in :attr:`Args.invalid` as name, value, name, value, ...
  MATLAB still assigns such a variable in its caller (under fixBadChars of its name), so an
  unknown option can overwrite one of the caller's own variables: the callers of this module
  read only their valid names (and can say so in a line of their own after the message:
  ``note_unknown``). Each valid name not given -- or given with an empty value -- gets
  its default; "given" is decided by the *first* occurrence of the name, while the value
  assigned is the last one's (``'x=[]','x=3'`` gives the default, ``'x=3','x=[]'`` gives
  ``[]``).

Python keywords are not getArgs arguments: a caller hands them over as ``pairs`` -- (name, value)
appended after the parsed arguments, never parsed as text, but counted, corrected, reported and
defaulted as the arguments are.

mrStr2num is core/mlrutil.py ``mr_str2num`` (MATLAB's str2num through combine/mexpr.py's
evaluator; ranges such as '1:3' are refused there, so such a text stays text); ``eval`` of a quoted
value is combine/mexpr.py's ``evaluate`` (one that cannot be evaluated raises ValueError, where
MATLAB's eval errors).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..io.matfile import is_empty
from ..mlab import num2str
from .mlrutil import fix_bad_chars, mr_str2num

__all__ = ["Args", "get_args", "parse_args"]


@dataclass
class Args:
    """What getArgs leaves: ``values`` the variables it assigns in its caller (name -> value; the
    arguments' in their order under fixBadChars of their names, then the defaults), ``names`` and
    ``arg_values`` its argNames / argValues (mis-capitalized names corrected, as MATLAB's
    assignment loop leaves argNames), ``invalid`` its invalidArgs (name, value, name, value ...),
    ``given`` the valid names set by an argument with a non-empty value (the first occurrence
    decides: the defaults rule), ``valid_names`` / ``defaults`` the parsed validVars."""
    values: dict = field(default_factory=dict)
    names: list = field(default_factory=list)
    arg_values: list = field(default_factory=list)
    invalid: list = field(default_factory=list)
    given: set = field(default_factory=set)
    valid_names: list = field(default_factory=list)
    defaults: list = field(default_factory=list)


def _default_disp(msg):
    from .mlr import mlr
    mlr.disp(msg)


def _evaluate(text, funname):
    """MATLAB's ``eval`` of a quoted value (combine/mexpr.py's evaluator)."""
    from ..combine import builtins as B
    from ..combine.mexpr import MatlabExprError, evaluate
    try:
        value = evaluate(text, resolve=B.BUILTINS.get)
    except MatlabExprError as e:
        raise ValueError(f"(getArgs:{funname}) Could not evaluate {text}: {e}") from e
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            value = float(value)
    return value


def _equals_value(text, eq, funname):
    """The value of a 'name=value' text (``eq``: the 0-based positions of its '=' signs)."""
    # length(args{i}) == strfind(args{i},'='): true only for one '=' that is the last character
    if all(len(text) == p + 1 for p in eq):
        return None
    rest = text[eq[0] + 1:]
    num = mr_str2num(rest)
    if not is_empty(num):
        return num
    # args{i}(strfind(args{i},'=')+1)=='''': the character after *every* '=' (an '=' at the end
    # is an index error in MATLAB; here it is no quote)
    if all(p + 1 < len(text) and text[p + 1] == "'" for p in eq):
        return _evaluate(rest, funname)
    if rest in ("[]", "{}"):
        return None
    return rest


def parse_args(args, *, funname="getArgs", disp=None):
    """getArgs' loop over its arguments: ``(argNames, argValues)``, with the message for an
    argument that is no variable name (module docstring)."""
    disp = disp or _default_disp
    names, values = [], []
    args = list(args)
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if isinstance(a, str) and "=" in a:
            eq = [k for k, c in enumerate(a) if c == "="]
            names.append(a[:eq[0]])
            values.append(_equals_value(a, eq, funname))
        elif isinstance(a, str):
            if i + 1 < len(args) and (not isinstance(args[i + 1], str) or "=" not in args[i + 1]):
                names.append(a)
                values.append(args[i + 1])
                skip = True
            else:
                names.append(a)
                values.append(1.0)
        else:
            disp(f"(getArgs:{funname}) Argument {i + 1} is not a variable name")
    return names, values


def _disp_var_setting(disp, funname, name, value):
    """getArgs' dispVarSetting (verbose)."""
    if isinstance(value, str):
        disp(f"({funname}) Setting {name}={value}")
    elif is_empty(value):
        disp(f"({funname}) Setting {name}=[]")
    elif isinstance(value, (int, float, np.integer, np.floating, bool, np.ndarray)):
        disp(f"({funname}) Setting {name}={num2str(value)}")
    else:
        disp(f"({funname}) Setting {name}")


def get_args(args, valid_vars=None, *, funname="getArgs", pairs=(), verbose=False,
             do_assignment=True, suppress_unknown_arg_message=False,
             suppress_multiple_setting_message=False, nargout=0, disp=None,
             note_unknown=None) -> Args:
    """``[argNames argValues invalidArgs] = getArgs(args, validVars, <options>)``: an
    :class:`Args`. ``args`` is MATLAB's varargin (a list), ``valid_vars`` its validVars (None:
    no checking, no defaults; a list of plain names: checking only), ``funname`` the name its
    messages carry (MATLAB's caller found with dbstack), ``pairs`` (name, value) pairs appended
    after the parsed arguments (a Python caller's keywords), ``nargout`` how many outputs the
    caller takes (3: no 'Unknown argument' message), ``disp`` where the messages go (default
    ``mlr.disp``). ``verbose``, ``do_assignment``, ``suppress_unknown_arg_message`` and
    ``suppress_multiple_setting_message`` are getArgs' own options (MATLAB's 'verbose=1', ...).
    ``note_unknown`` (port only): a function of an unknown name returning a line printed right
    after its 'Unknown argument' line, or None (a caller's hint; not printed when that line is
    not)."""
    disp = disp or _default_disp
    out = Args()
    check = valid_vars is not None and not is_empty(valid_vars)
    set_valid_vars = False
    if check:
        valid_vars = [valid_vars] if isinstance(valid_vars, str) else list(valid_vars)
        set_valid_vars = any(not isinstance(x, str) or "=" in x for x in valid_vars)
        if set_valid_vars:
            out.valid_names, out.defaults = parse_args(valid_vars, funname=funname, disp=disp)
        else:
            out.valid_names = list(valid_vars)
    names, values = parse_args(args, funname=funname, disp=disp)
    for name, value in pairs:
        names.append(name)
        values.append(value)

    # test to make sure each variable got set once (unique: the names sorted)
    if len(set(names)) != len(names) and not suppress_multiple_setting_message:
        for name in sorted(set(names)):
            count = names.count(name)
            if count > 1:
                disp(f"({funname}) Warning: Variable '{name}' has been set {count} times")

    # now go and assign the values
    for i, name in enumerate(names):
        if check and name not in out.valid_names:
            match = [vn for vn in out.valid_names if vn.lower() == name.lower()]
            if match:
                disp(f"({funname}) Mis-capitalized argument {name} changed to {match[0]}")
                names[i] = match[0]
            else:
                if nargout < 3 and not suppress_unknown_arg_message:
                    disp(f"({funname}) Unknown argument {name}")
                    note = note_unknown(name) if note_unknown is not None else None
                    if note:
                        disp(note)
                out.invalid += [name, values[i]]
        if do_assignment:
            out.values[fix_bad_chars(names[i])] = values[i]
        if verbose:
            _disp_var_setting(disp, funname, names[i], values[i])

    # the defaults: a valid name not set, or whose first setting is empty
    if set_valid_vars:
        for vn, default in zip(out.valid_names, out.defaults):
            first = next((k for k, n in enumerate(names) if n == vn), None)
            if first is None or is_empty(values[first]):
                out.values[vn] = default
                if verbose:
                    _disp_var_setting(disp, funname, vn, default)
            else:
                out.given.add(vn)
    elif check:
        out.given = {n for n in names if n in out.valid_names}
    out.names, out.arg_values = names, values
    return out
