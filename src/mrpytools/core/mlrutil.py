"""Small mrTools utilities: fixBadChars, getLastDir, datestr(now), colormaps, color names.

Each function is a port of the MATLAB function of the same name (mrUtilities/...).
"""

from __future__ import annotations

import colorsys
import datetime as _dt
import os
import re

import numpy as np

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


# ----------------------------------------------------------------------------------------------
# colormaps (exact MATLAB formulas; matplotlib's versions differ slightly)
# ----------------------------------------------------------------------------------------------
def jet(m: int = 256) -> np.ndarray:
    """MATLAB ``jet(m)`` (R2014b+ definition)."""
    n = int(np.ceil(m / 4))
    u = np.concatenate([np.arange(1, n + 1) / n, np.ones(n - 1), np.arange(n, 0, -1) / n])
    g = int(np.ceil(n / 2)) - (1 if (m % 4) == 1 else 0) + np.arange(1, len(u) + 1)
    r = g + n
    b = g - n
    J = np.zeros((m, 3))
    ok = r <= m
    J[r[ok] - 1, 0] = u[ok]
    ok = g <= m
    J[g[ok] - 1, 1] = u[ok]
    ok = b >= 1
    J[b[ok] - 1, 2] = u[len(u) - ok.sum():]
    return J


def hot(m: int = 256) -> np.ndarray:
    """MATLAB ``hot(m)``."""
    n = int(np.trunc(3 / 8 * m))   # MATLAB fix() (np.fix is deprecated in numpy 2.5)
    r = np.concatenate([np.arange(1, n + 1) / n, np.ones(m - n)])
    g = np.concatenate([np.zeros(n), np.arange(1, n + 1) / n, np.ones(m - 2 * n)])
    b = np.concatenate([np.zeros(2 * n), np.arange(1, m - 2 * n + 1) / (m - 2 * n)])
    return np.column_stack([r, g, b])


def hsv(m: int = 256) -> np.ndarray:
    """MATLAB ``hsv(m)``: hsv2rgb with h = (0:m-1)/m, s = v = 1."""
    h = np.arange(m) / m
    return _hsv2rgb(h, np.ones(m), np.ones(m))


def _hsv2rgb(h, s, v):
    # MATLAB hsv2rgb algorithm
    h = np.asarray(h, float)
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    h6 = 6 * h
    k = np.floor(h6)
    p = h6 - k
    t = 1 - s
    n = 1 - s * p
    p = 1 - (s * (1 - p))
    kc = (k == 0) | (k == 6)
    r = kc * 1.0
    g = kc * p
    b = kc * t
    for kk, (rr, gg, bb) in {1: ("n", 1, "t"), 2: ("t", 1, "p"), 3: ("t", "n", 1),
                             4: ("p", "t", 1), 5: (1, "t", "n")}.items():
        mask = k == kk
        vals = {"n": n, "t": t, "p": p}
        r = r + mask * (vals[rr] if isinstance(rr, str) else rr)
        g = g + mask * (vals[gg] if isinstance(gg, str) else gg)
        b = b + mask * (vals[bb] if isinstance(bb, str) else bb)
    out = np.column_stack([r, g, b]) * v[:, None]
    return out


def gray(m: int = 256) -> np.ndarray:
    """MATLAB ``gray(m)``."""
    g = np.arange(m) / max(m - 1, 1)
    return np.column_stack([g, g, g])


COLOR_NAMES = ["yellow", "magenta", "cyan", "red", "green", "blue", "orange", "purple", "white", "black"]
_COLOR_RGB = {
    "yellow": (1, 1, 0), "y": (1, 1, 0), "magenta": (1, 0, 1), "m": (1, 0, 1),
    "cyan": (0, 1, 1), "c": (0, 1, 1), "red": (1, 0, 0), "r": (1, 0, 0),
    "green": (0, 1, 0), "g": (0, 1, 0), "blue": (0, 0, 1), "b": (0, 0, 1),
    "white": (1, 1, 1), "w": (1, 1, 1), "black": (0, 0, 0), "k": (0, 0, 0),
    "orange": (255 / 255, 165 / 255, 0.0), "o": (255 / 255, 165 / 255, 0.0),
    "purple": (160 / 255, 32 / 255, 240 / 255), "p": (160 / 255, 32 / 255, 240 / 255),
}


def color2rgb(color, color_names=None):
    """color2RGB: color name (or RGB triple) -> RGB triple.

    User color names (pref ``colorNames``: list of (name, rgb)) are matched case-insensitively;
    unknown names and empty input give white, as in MATLAB.
    """
    if color is None or (not isinstance(color, str) and np.size(color) == 0):
        return (1.0, 1.0, 1.0)
    if not isinstance(color, str):
        return tuple(float(x) for x in np.ravel(color)[:3])
    if color in _COLOR_RGB:
        return tuple(float(x) for x in _COLOR_RGB[color])
    for name, rgb in (color_names or []):
        if name.lower() == color.lower():
            return tuple(float(x) for x in np.ravel(rgb)[:3])
    return (1.0, 1.0, 1.0)
