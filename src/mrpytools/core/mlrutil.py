"""Small mrTools utilities: fixBadChars, getLastDir, stripext/getext/setext, datestr(now).

Each function is a port of the MATLAB function of the same name (mrUtilities/...). MATLAB's
colormaps (jet, hot, hsv, gray) now live in :mod:`mrpytools.mlab` and color2RGB with the
colormaps in :mod:`mrpytools.core.colormaps`; they are re-exported here so existing imports work.
"""

from __future__ import annotations

import datetime as _dt
import os
import re

from ..mlab import gray, hot, hsv, jet                      # noqa: F401  (re-exported)
from .colormaps import COLOR_NAMES, color2rgb               # noqa: F401  (re-exported)

__all__ = [
    "fix_bad_chars", "get_last_dir", "stripext", "datestr_now", "jet", "hot", "hsv", "gray",
    "color2rgb", "COLOR_NAMES",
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
