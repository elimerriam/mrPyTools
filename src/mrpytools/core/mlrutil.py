"""Small mrTools utilities: fixBadChars, getLastDir, stripext/getext/setext, datestr(now),
mrStr2num (and the MATLAB str2num it calls), disppercent's elapsed-time text.

Each function is a port of the MATLAB function of the same name (mrUtilities/...). MATLAB's
colormaps (jet, hot, hsv, gray) now live in :mod:`mrpytools.mlab` and color2RGB with the
colormaps in :mod:`mrpytools.core.colormaps`; they are re-exported here so existing imports work.
"""

from __future__ import annotations

import datetime as _dt
import os
import re

import numpy as np

from ..mlab import gray, hot, hsv, jet                      # noqa: F401  (re-exported)
from ..mlab import mround
from .colormaps import COLOR_NAMES, color2rgb               # noqa: F401  (re-exported)

__all__ = [
    "fix_bad_chars", "get_last_dir", "stripext", "datestr_now", "jet", "hot", "hsv", "gray",
    "color2rgb", "COLOR_NAMES", "str2num", "mr_str2num", "disppercent_time",
]

_FIX_LIST = [
    ("-", "_"), (" ", "_"), ("*", "star"), ("+", "plus"), ("%", "percent"), ("[", ""), ("]", ""),
    ("(", ""), (")", ""), ("/", "_div_"), ("=", "_eq_"), ("^", "_pow_"), (".", "_period_"),
    (":", "_"), ("&", "_and_"), ("!", "_bang_"), ("#", "_hash_"), ("$", "_dollar_"), ("{", ""),
    ("}", ""), ("|", "_bar_"), ("\\", "_backslash_"), (";", "_"), ("?", "_question_"),
    (",", "_comma_"), ("<", "_less_"), (">", "_greater_"), ("~", "_tilde_"), ("`", "_backtick_"),
]


def fix_bad_chars(s: str, fix_list=None, replace_list=None, clip_length: int = 63) -> str:
    """fixBadChars: turn a string into a valid MATLAB variable name (same rules, same order)."""
    user_defined = fix_list is not None
    fl = [tuple(x) for x in (fix_list if user_defined else _FIX_LIST)]
    if replace_list:
        for a, b in replace_list:
            for j, (fa, _) in enumerate(fl):
                if fa == a:
                    fl[j] = (fa, b)
                    break
            fl.append((a, b))
    for a, b in fl:
        s = s.replace(a, b)
    if not user_defined and s and re.match(r"^[^a-zA-Z]", s):
        s = "x" + s
    if clip_length and clip_length > 0 and len(s) > clip_length:
        s = s[:clip_length]
    return s


def get_last_dir(path: str, levels: int = 1) -> str:
    """getLastDir: last component of a path (ignores a trailing separator)."""
    p = path.rstrip("/\\")
    return os.path.basename(p)


def stripext(name: str) -> str:
    """stripext: remove the extension (everything after the last '.')."""
    base, _ = os.path.splitext(name)
    return base


def getext(filename: str, separator: str = ".") -> str:
    """getext: text after the last ``separator`` ('' if none or if it is the last character).

    MATLAB quirk kept: the search runs over the whole string, so for an extension-less file
    in a directory whose name contains a dot the "extension" includes part of the path."""
    k = filename.rfind(separator)
    if k < 0 or k == len(filename) - 1:
        return ""
    return filename[k + 1:]


def setext(filename: str, ext: str, override: bool = True) -> str:
    """setext: replace (override=True) or add, if different, the extension of ``filename``."""
    if ext and ext[0] == ".":
        ext = ext[1:]
    if override:
        return f"{stripext(filename)}.{ext}"
    if getext(filename) != ext:
        return f"{filename}.{ext}"
    return filename


_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def datestr_now(t: _dt.datetime | None = None) -> str:
    """MATLAB ``datestr(now)`` -> 'dd-mmm-yyyy HH:MM:SS' (English month names)."""
    t = t or _dt.datetime.now()
    return f"{t.day:02d}-{_MONTHS[t.month - 1]}-{t.year:04d} {t.hour:02d}:{t.minute:02d}:{t.second:02d}"


def disppercent_time(elapsed: float) -> str:
    """The time text of ``disppercent(inf)`` (mrUtilities/MatlabUtilities/disppercent.m:79-97),
    which ends a progress line with 'took <text>': '0 secs 52 ms'; past a minute '2 min 5 secs 3
    ms'; past an hour '1 hours 3 min 0 secs 999 ms'. As MATLAB's: the milliseconds are rounded
    (half away from zero) separately from the whole seconds, so 0.9996 s is '0 secs 1000 ms', and
    the minutes start only above 60 seconds ('60 secs 0 ms'), the hours above 60 minutes. (Not
    mlrDispElapsedTime's text, which analysis/prf/driver.py ``elapsed_text`` ports.)"""
    elapsed = float(elapsed)
    numms = int(mround(1000.0 * (elapsed - np.floor(elapsed))))
    numsecs = int(np.floor(elapsed))
    if numsecs > 60:
        nummin = numsecs // 60
        numsecs -= nummin * 60
        if nummin > 60:
            numhours = nummin // 60
            nummin -= numhours * 60
            return f"{numhours} hours {nummin} min {numsecs} secs {numms} ms"
        return f"{nummin} min {numsecs} secs {numms} ms"
    return f"{numsecs} secs {numms} ms"


# ----------------------------------------------------------------------------------------------
# str2num and mrStr2num
# ----------------------------------------------------------------------------------------------
# a MATLAB number literal ('3', '-0.5', '.5', '1e-3')
_NUMBER = re.compile(r"\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*")
# a MATLAB name: what mrStr2num's test finds to be a function (see mr_str2num)
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# functions str2num does not call here: those that make an array of a size given as a number
# (MATLAB's str2num('ones(1e5)') asks for 75 GB and fails; numpy would try to fill it)
_SIZED_ARRAY_FUNCTIONS = ("ones", "zeros", "NaN", "nan", "Inf", "inf")


def _bounded(node) -> bool:
    """Whether a parsed expression (combine/mexpr.py's AST) can only make arrays as large as the
    text: numbers, names (constants, functions called without arguments), operators,
    parentheses, matrices and calls of functions other than the sized-array ones -- no range
    (``a:b``), text, function handle or anonymous function."""
    kind = node[0]
    if kind in ("num", "ident"):
        return True
    if kind == "paren":
        return _bounded(node[1])
    if kind in ("un", "post"):
        return _bounded(node[2])
    if kind == "bin":
        return _bounded(node[2]) and _bounded(node[3])
    if kind == "matrix":
        return all(_bounded(e) for row in node[1] for e in row)
    if kind == "call":
        return (node[1][0] == "ident" and node[1][1] not in _SIZED_ARRAY_FUNCTIONS
                and all(_bounded(a) for a in node[2]))
    return False


def str2num(s):
    """MATLAB ``str2num``: the value of the text ``s`` as a MATLAB expression in brackets
    (``[s]``) -- '0.3' 0.3, '1 2' [1 2], '45+10' 55, '45 +10' [45 10] (MATLAB's matrix rules),
    'pi/4' 0.7854, '1;2' a column, 'nan' NaN -- or None (MATLAB's []) when it cannot be
    evaluated: str2num catches the error. Returns a float for one value, a 2-D float array for
    several (a logical result as 0/1).

    A plain number is read directly; anything else is evaluated by Combine/Transform's MATLAB
    expression evaluator (combine/mexpr.py, imported then) with MATLAB's built-ins that
    combine/builtins.py has. Deviations (MATLAB evaluates any expression, with its whole path):
    a range (``1:3``), text (``'a'``, whose character codes MATLAB returns), function handles,
    the functions that make an array of a size given as a number (ones, zeros, NaN(n), Inf(n))
    and functions the evaluator does not have (rand, ...) give None, as does a complex result."""
    if not isinstance(s, str):
        return None
    if _NUMBER.fullmatch(s):
        return float(s)
    import warnings
    try:
        from ..combine import builtins as B
        from ..combine.mexpr import evaluate, parse_expression
        text = f"[{s}]"
        if not _bounded(parse_expression(text)):
            return None
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            value = evaluate(text, resolve=B.BUILTINS.get)
    except Exception:  # noqa: BLE001  (str2num returns [] for anything it cannot evaluate)
        return None
    if isinstance(value, str):
        return None
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.size == 0:
        return None
    a = a.astype(float)
    if a.size == 1:
        return float(a.ravel()[0])
    return a.reshape(a.shape if a.ndim == 2 else (1, -1))


def mr_str2num(s):
    """mrStr2num (mrUtilities/MatlabUtilities/mrStr2num.m): :func:`str2num` -- unless a word of
    the text names a function, when it returns None (MATLAB's []) rather than call it. MATLAB
    lowers the text, takes 'nan', 'inf' and '-' out of it (fixBadChars, which also cuts it to 63
    characters), splits it at spaces and returns [] when a word is a built-in or MEX function
    or an m-file on the path (``exist``). So 'pi' gives None where str2num gives 3.1416, while
    'pi/4' (one word, not a name) gives 0.7854, '45+10' 55 and '1 2' [1 2]; '-inf', 'NaN' are
    numbers. Here every word that is a MATLAB name (a letter, then letters, digits and
    underscores) counts as a function -- a name that is not one ('x', 'sixty') cannot be
    evaluated either, so MATLAB returns [] for it too. A value that is not text is returned as it
    is (as analysis/reconcile.py's callers expect)."""
    if not isinstance(s, str):
        return s
    if s == "":
        return None
    test = fix_bad_chars(s.lower(), [("nan", ""), ("inf", ""), ("-", "")])
    if any(_NAME.fullmatch(word) for word in test.split(" ")):
        return None
    return str2num(s)
