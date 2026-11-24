"""paramsInfo parsing for the parameter dialogs (the Qt-free half of ``mrParamsDialog`` /
``mrParamsParse``).

``paramsInfo`` is a list of entries ``[name, default, *options]`` as in mrTools. Options:

* ``'type=popupmenu'`` (also ``checkbox``, ``string``, ``numeric``, ``array``, ``pushbutton``,
  ``statictext``); without ``type=`` the kind follows the default: bool -> checkbox, number ->
  numeric, list/array of numbers -> array, str -> string, list of str -> popupmenu (the default
  is the list; the first entry is selected)
* ``'incdec=[-1 1]'`` (arrow buttons), ``'minmax=[0 10]'``, ``'round=1'``, ``'contingent=name'``
  (enabled only while that parameter is true), ``'visible=0'``, ``'editable=0'``,
  ``'buttonString=Text'``, ``'passParams=1'``, ``'passCallbackOutput=0'``
* key/value pairs written as two items ``'callback', fn``, ``'callbackArg', obj`` (or as tuples
  ``('callback', fn)``)
* any other string is the description (tooltip)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..mlab import mround

__all__ = ["Param", "parse_params_info", "defaults_of", "format_value", "parse_value", "parse_numbers"]

_KEY_VALUE = {"callback", "callbackarg", "cancelcallback", "okcallback"}


@dataclass
class Param:
    name: str
    default: object
    kind: str = "string"
    options: list = field(default_factory=list)       # popupmenu entries
    incdec: tuple | None = None
    minmax: tuple | None = None
    round: float = 0.0
    contingent: str | None = None
    visible: bool = True
    editable: bool = True
    callback: object = None
    callback_arg: object = None
    button_string: str = ""
    pass_params: bool = False
    description: str = ""


def parse_numbers(text) -> list:
    """Numbers in ``'[1 2, 3]'`` / ``'1 2 3'`` / ``'1,2'`` / ``'pi'`` is not evaluated (numbers only)."""
    toks = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)", str(text), flags=re.I)
    return [float(t) for t in toks]


def _is_number(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _kind_of(default) -> str:
    if isinstance(default, (bool, np.bool_)):
        return "checkbox"
    if _is_number(default):
        return "numeric"
    if isinstance(default, str):
        return "string"
    if isinstance(default, (list, tuple)) and default and all(isinstance(x, str) for x in default):
        return "popupmenu"
    if isinstance(default, np.ndarray) and default.dtype == object and default.size and \
            all(isinstance(x, str) for x in default.ravel()):
        return "popupmenu"
    if isinstance(default, (list, tuple, np.ndarray)):
        return "array"
    return "string"


def parse_params_info(info) -> list:
    out = []
    for entry in info:
        entry = list(entry)
        name = str(entry[0])
        default = entry[1] if len(entry) > 1 else ""
        p = Param(name, default, _kind_of(default))
        if p.kind == "popupmenu":
            p.options = [str(x) for x in (default.ravel() if isinstance(default, np.ndarray) else default)]
        i = 2
        desc = []
        while i < len(entry):
            o = entry[i]
            i += 1
            if isinstance(o, dict):
                items = list(o.items())
            elif isinstance(o, tuple) and len(o) == 2 and isinstance(o[0], str):
                items = [o]
            elif isinstance(o, str) and o.lower() in _KEY_VALUE and i < len(entry):
                items = [(o, entry[i])]
                i += 1
            elif isinstance(o, str) and "=" in o and re.match(r"^\w+=", o):
                k, v = o.split("=", 1)
                items = [(k, v)]
            elif isinstance(o, str):
                desc.append(o)
                continue
            else:
                continue
            for k, v in items:
                k = k.lower()
                if k == "type":
                    p.kind = str(v).lower()
                    if p.kind in ("popupmenu", "popup") and not p.options and isinstance(default, (list, tuple)):
                        p.options = [str(x) for x in default]
                    if p.kind == "popup":
                        p.kind = "popupmenu"
                elif k == "incdec":
                    nums = parse_numbers(v) if isinstance(v, str) else list(np.ravel(v))
                    p.incdec = (float(nums[0]), float(nums[1])) if len(nums) >= 2 else None
                elif k == "minmax":
                    nums = parse_numbers(v) if isinstance(v, str) else list(np.ravel(v))
                    p.minmax = (float(nums[0]), float(nums[1])) if len(nums) >= 2 else None
                elif k == "round":
                    # mrParamsDialog: round=1 rounds to an integer, an integer round=N > 1 to N-1
                    # decimal digits (stored as the number; still truthy when set)
                    p.round = float(v) if isinstance(v, str) else float(np.ravel(v)[0])
                elif k == "contingent":
                    p.contingent = str(v)
                elif k in ("visible", "editable"):
                    setattr(p, k, bool(float(v)) if isinstance(v, str) else bool(v))
                elif k == "callback":
                    p.callback = v
                elif k == "callbackarg":
                    p.callback_arg = v
                elif k == "buttonstring":
                    p.button_string = str(v)
                elif k == "passparams":
                    p.pass_params = bool(float(v)) if isinstance(v, str) else bool(v)
        p.description = " ".join(desc)
        out.append(p)
    return out


def defaults_of(params) -> dict:
    """The values a dialog returns when nothing is edited."""
    out = {}
    for p in params:
        if p.kind in ("pushbutton", "statictext"):
            if p.kind == "pushbutton":
                out[p.name] = 0
            continue
        if p.kind == "popupmenu":
            out[p.name] = p.options[0] if p.options else ""
        elif p.kind == "checkbox":
            out[p.name] = 1 if p.default else 0
        else:
            out[p.name] = p.default
    return out


def format_value(p: Param, value) -> str:
    """Text shown in an edit field (MATLAB ``num2str``/``mat2str`` style)."""
    if value is None:
        return ""
    if p.kind == "string":
        return str(value)
    if p.kind == "numeric":
        x = float(np.ravel(value)[0]) if np.size(value) else 0.0
        return ("%d" % x) if x == int(x) and abs(x) < 1e15 else ("%.6g" % x)
    if p.kind == "array":
        a = np.asarray(value, dtype=float)
        f = lambda x: ("%d" % x) if x == int(x) and abs(x) < 1e15 else ("%.6g" % x)
        if a.ndim == 2 and a.shape[0] > 1:                       # mat2str: rows separated by ';'
            return "[" + "; ".join(" ".join(f(x) for x in row) for row in a) + "]"
        return "[" + " ".join(f(x) for x in np.ravel(a)) + "]"
    return str(value)


def parse_value(p: Param, text, previous):
    """Edit-field text -> value of the parameter's kind; invalid text keeps ``previous``."""
    if p.kind == "string":
        return text
    nums = parse_numbers(text)
    if p.kind == "numeric":
        if len(nums) != 1:
            return previous
        x = nums[0]
        if p.round:
            # mrParamsDialog.m:565-573, with MATLAB's round (halves away from zero: -2.5 -> -3;
            # the port used floor(x+0.5), which gave -2)
            r = float(p.round)
            if r == int(r) and r > 1:
                x = float(mround(x * 10 ** (r - 1)) / 10 ** (r - 1))
            else:
                x = float(mround(x))
        if p.minmax is not None:
            x = min(max(x, p.minmax[0]), p.minmax[1])
        return x
    if p.kind == "array":
        if not nums:
            return previous
        if p.minmax is not None:
            nums = [min(max(x, p.minmax[0]), p.minmax[1]) for x in nums]
        n_prev = np.size(previous)
        if n_prev and len(nums) != n_prev:
            return previous
        if n_prev and np.ndim(previous) == 2 and np.shape(previous)[0] > 1:
            nums = [x for x in nums]          # a row-major list from 'a b; c d' -> reshape like previous
        shape = np.shape(previous) if n_prev else (1, -1)
        return np.array(nums, dtype=float).reshape(shape)      # row-major, as typed
    return text
