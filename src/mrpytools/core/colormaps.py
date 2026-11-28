"""Colours and colormaps by name: mrTools' ``colormapFunctions`` and ``color2RGB``, and the two
ways mrLoadRet turns a colormap name into a map. MATLAB's own colormaps (gray, hot, jet, ...)
are in :mod:`mrpytools.mlab`.

There is one implementation of each colormap, with MATLAB's signature and defaults, and both
call paths use it with the argument meaning they have in MATLAB:

* Edit Overlay (editOverlayGUImrParams) evaluates ``name(numGrays, numColors)`` for the eight
  names in :data:`EDIT_OVERLAY_TWO_ARG` and ``name(numColors)`` for any other:
  :func:`make_colormap`.
* viewSet 'overlayCmap' evaluates ``name(256)``: :func:`eval_colormap`. A two-argument mrTools
  colormap takes that single argument as numGrays and uses its own default numColors (96), so
  ``overlapCmap(256)`` is 256 grays followed by 96 colours.

This module imports only numpy and mlab (never the view), so any module can use it; the colour
names of the colorNames preference (:func:`pref_color_names`, :func:`color_names`) are read with
core/prefs.py, imported when they are asked for.
"""

from __future__ import annotations

import numpy as np

from ..mlab import bone, cool, copper, flag, gray, hot, hsv, hsv2rgb, jet, mround, pink, rgb2hsv

__all__ = ["BUILTIN_COLORMAPS", "TWO_ARG_COLORMAPS", "EDIT_OVERLAY_TWO_ARG", "COLORMAP_FUNCTIONS",
           "make_colormap", "eval_colormap", "register_colormap", "color2rgb", "COLOR_NAMES",
           "color_names", "pref_color_names", "pink", "cool", "bone", "copper", "flag"]


# ----------------------------------------------------------------------------------------------
# color2RGB (mrUtilities/ImageProcessing/color2RGB.m)
# ----------------------------------------------------------------------------------------------
#: color2RGB's own colour names, in its order
COLOR_NAMES = ["yellow", "magenta", "cyan", "red", "green", "blue", "orange", "purple", "white",
               "black"]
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


def pref_color_names() -> list:
    """The user's colour names as color2RGB.m reads them from the colorNames preference
    (``mrSetPref('colorNames',{{'mycolor',[0.3 0.8 0.2]},...})``): ``[(fixBadChars(name), rgb),
    ...]`` -- what :func:`color2rgb` takes as its second argument. [] when the preference is not
    set, and (with color2RGB's message) when an entry is not a name and an RGB triplet."""
    from ..io.matfile import as_list, is_empty
    from .prefs import get_pref
    cn = get_pref("colorNames")
    if is_empty(cn):
        return []
    from .mlrutil import fix_bad_chars
    out = []
    for item in as_list(cn):
        el = as_list(item) if (isinstance(item, (list, tuple))
                               or (isinstance(item, np.ndarray) and item.dtype == object)) else None
        ok = (el is not None and len(el) == 2 and isinstance(el[0], str)
              and not isinstance(el[1], str) and np.size(el[1]) == 3)
        if not ok:
            from .mlr import mlr
            mlr.disp("(color2RGB) colorNames preference is of an unrecognized fromat, so ignoring.")
            return []
        out.append((fix_bad_chars(el[0]), el[1]))
    return out


def color_names() -> list:
    """``color2RGB`` with no argument: its ten colour names (:data:`COLOR_NAMES`), then the
    user's from the colorNames preference (:func:`pref_color_names`) -- the list MATLAB's colour
    popups show (searchForVoxel's colour, mlrAnatomy's base Overlay)."""
    return list(COLOR_NAMES) + [name for name, _ in pref_color_names()]


# ----------------------------------------------------------------------------------------------
# mrLoadRet/colormapFunctions
# ----------------------------------------------------------------------------------------------
def bicolor_cmap(num_grays, num_colors):
    """bicolorCmap(numGrays, numColors): reversed cool below zero, black where the range
    crosses zero, hot above, after numGrays grays. Neither argument has a default."""
    rng = np.linspace(-1, 1, num_colors)
    neg = int(np.sum(rng < 0))
    colors = np.zeros((num_colors, 3))
    colors[neg - 1] = 0                                      # black where it crosses
    colors[:neg - 1] = cool(neg - 1)[::-1]
    colors[neg:] = hot(num_colors - neg)
    return np.vstack([gray(num_grays), colors])


def cmap_hsv(hsv_colors):
    """cmapHSV(hsvColors): hsv with the magenta/blue boundary in the middle."""
    magenta = np.array([0.1, 0, 1])
    mp = hsv(hsv_colors)
    idx = int(np.argmin(np.abs(mp - magenta).sum(axis=1))) + 1          # 1-based, first minimum
    shift = -int(mround(idx - hsv_colors / 2))
    return np.roll(mp, shift, axis=0)


def cool_cmap(num_grays=128, num_colors=96):
    """coolCmap(numGrays, numColors): numGrays grays, then cool."""
    return np.vstack([gray(num_grays), cool(num_colors)])


def extended_hsv_cmap(num_grays=128, num_colors=96, rng=1.2):
    """cmapExtendedHSV(numGrays, numColors, range): cmapHSV with round(numColors/range)
    colours, extended to numColors by repeating its first colours, after numGrays grays.

    Deviation (docs/differences.md, Edit Overlay): without a range MATLAB asks for one in a
    dialog whose default is 1.2; here the range defaults to 1.2.
    """
    if rng < 1 or rng > 2:
        raise ValueError("Range must be betweem 1 and 2.")    # (MATLAB's message)
    n_hsv = int(mround(num_colors / rng))
    extra = num_colors - n_hsv
    m = cmap_hsv(n_hsv)
    # MATLAB then circshifts the map by round(extra/2), but into a variable it never uses
    return np.vstack([gray(num_grays), m, m[:extra]])


def gray_circ(num_grays):
    """grayCirc(numGrays): gray up and back down (an even number of rows)."""
    n = num_grays
    if not (np.floor(n / 2) * 2 == n):
        n = n + 1
    a = gray(int(n / 2 + 1))
    b = np.flipud(a)
    return np.vstack([a[:n // 2], b[:n // 2]])


def hot_cold_cmap(n):
    """hotColdCmap(n): hot with its colour channels reversed (cold) below, hot above."""
    h = hot(int(np.floor(n / 2)))
    c = np.column_stack([h[:, 2], h[:, 1], h[:, 0]])
    # MATLAB quirk: iseven(h) on the whole matrix (true only if every entry is even)
    if np.all(np.floor(h / 2) * 2 == h):
        return np.vstack([np.flipud(c), h])
    return np.vstack([np.flipud(c), [[0.0, 0.0, 0.0]], h])


def hsv_double_cmap(num_grays=128, num_colors=96, symmetric=1):
    """hsvDoubleCmap(numGrays, numColors, symmetric): numGrays grays, then hsv twice over
    numColors (the second one reversed when symmetric)."""
    lo, hi = num_colors // 2, int(np.ceil(num_colors / 2))
    second = hsv(hi)[::-1] if symmetric else hsv(hi)
    return np.vstack([gray(num_grays), hsv(lo), second])


def modified_hot(num_colors):
    """modifiedHot(numColors): the last numColors rows of hot(round(numColors*312/256))."""
    cm = hot(int(mround(num_colors * 312 / 256)))
    return cm[-num_colors:]


def overlap_cmap(num_grays=128, num_colors=96):
    """overlapCmap(numGrays, numColors): numGrays grays, then a third each of red, green and
    blue (0.7); the blue third starts one row early, overlapping green, as in MATLAB.

    Deviation (docs/differences.md): when numColors is not divisible by 3 MATLAB's subscripts
    (``numGrays+numColors/3+1:...``) are not integers and it errors; here the bounds are
    truncated, so 256 colours give red rows 1-85, green 86-170 and blue 170-256.
    """
    c = np.zeros((num_colors, 3))
    third = num_colors / 3
    c[:int(third), 0] = 0.7
    c[int(third):int(2 * third), 1] = 0.7
    c[int(2 * third) - 1:, 2] = 0.7          # numGrays+2*numColors/3:end (overlaps one row)
    return np.vstack([gray(num_grays), c])


def red_green_cmap(num_grays=128, num_colors=96):
    """redGreenCmap(numGrays, numColors): numGrays grays, then red to green as
    ``[x^.5, (1-x)^.5, 0]`` for x = (1:numColors)/numColors."""
    i = np.arange(1, num_colors + 1)
    ramp = np.column_stack([(i / num_colors) ** 0.5, (1 - i / num_colors) ** 0.5, np.zeros(num_colors)])
    return np.vstack([gray(num_grays), ramp])


def rygb_cmap(num_grays, num_colors):
    """rygbCmap(numGrays, numColors): numGrays grays, then blocks of red, yellow, green, blue.
    (numGrays has a default of 128 in MATLAB but numColors has none, so both are needed.)"""
    nr = num_colors // 4
    ny = num_colors // 2 - nr
    ng = (3 * num_colors) // 4 - nr - ny
    nb = num_colors - ng - ny - nr
    blocks = [np.tile(c, (n, 1)) for n, c in ((nr, [1, 0, 0]), (ny, [1, 1, 0]), (ng, [0, 1, 0]), (nb, [0, 0, 1]))]
    return np.vstack([gray(num_grays)] + blocks)


def stats_color_map(number_colors):
    """statsColorMap(numberColors): reversed hot over the first 5%, then flat."""
    threshold = 0.05
    below = int(np.floor(number_colors * threshold))
    hot_range = int(np.ceil(number_colors * threshold))
    reduced = np.flipud(hot(hot_range))
    cm = np.repeat(reduced[below:below + 1], number_colors, axis=0)
    cm[:below] = reduced[:below]
    return cm


def two_cond_cmap(num_grays):
    """twoCondCmap(numGrays): 1 - [red; blue] Gaussian ramps (mygauss) over
    ``x = 0:0.5/(numGrays/2):0.5``."""
    minx, maxx = 0.0, 0.5
    # The colon is evaluated forwards (minx + k*step), not with MATLAB's symmetric algorithm
    # (mlab.mcolon); kept as it was ported.
    step = (maxx - minx) / (num_grays / 2)
    m = int(np.floor((maxx - minx) / step + 1e-10)) + 1
    x = minx + np.arange(m) * step
    y = np.exp(-((x - 0) ** 2) / (2 * 0.25 ** 2)) + 0
    red = np.column_stack([np.zeros(len(y)), y, y])
    y = y[::-1]
    blue = np.column_stack([y, y, np.zeros(len(y))])
    return 1 - np.vstack([red, blue])


def two_cond_circ_cmap(num_grays):
    """twoCondCircCmap(numGrays): twoCondCmap(numGrays/2) and its reverse."""
    n = num_grays
    if not (np.floor(n / 2) * 2 == n):
        n = n + 1
    a = two_cond_cmap(n / 2)
    return np.vstack([a, np.flipud(a)])


def _value_ramp_cmap(name, rgb):
    """red.m, blue.m, ...: the hue and saturation of ``rgb`` with the value rising from 0.2 to
    1 over the map."""
    def cmap(number_colors):
        min_value = 0.2
        hsv_c = rgb2hsv(np.asarray(rgb, dtype=float).reshape(1, 3))
        cm = np.repeat(hsv_c, number_colors, axis=0)
        cm[:, 2] = np.arange(1, number_colors + 1) / number_colors * (1 - min_value) + min_value
        return hsv2rgb(cm[:, 0], cm[:, 1], cm[:, 2])
    cmap.__name__ = cmap.__qualname__ = name
    cmap.__doc__ = f"{name}(numberColors): the {name} hue with its value rising from 0.2 to 1."
    return cmap


# ----------------------------------------------------------------------------------------------
# colormaps by name
# ----------------------------------------------------------------------------------------------
COLORMAP_FUNCTIONS = {
    # MATLAB
    "jet": jet, "hot": hot, "hsv": hsv, "gray": gray, "cool": cool, "pink": pink, "bone": bone,
    "copper": copper, "flag": flag,
    # mrLoadRet/colormapFunctions
    "bicolorCmap": bicolor_cmap,
    "cmapExtendedHSV": extended_hsv_cmap,
    "cmapHSV": cmap_hsv,
    "coolCmap": cool_cmap,
    "grayCirc": gray_circ,
    "hotColdCmap": hot_cold_cmap,
    "hsvDoubleCmap": hsv_double_cmap,
    "modifiedHot": modified_hot,
    "overlapCmap": overlap_cmap,
    "redGreenCmap": red_green_cmap,
    "rygbCmap": rygb_cmap,
    "statsColorMap": stats_color_map,
    "twoCondCircCmap": two_cond_circ_cmap,
    "twoCondCmap": two_cond_cmap,
    "red": _value_ramp_cmap("red", color2rgb("red")),
    "blue": _value_ramp_cmap("blue", color2rgb("blue")),
    "green": _value_ramp_cmap("green", color2rgb("green")),
    "magenta": _value_ramp_cmap("magenta", color2rgb("magenta")),
    "orange": _value_ramp_cmap("orange", color2rgb("orange")),
    "purple": _value_ramp_cmap("purple", color2rgb("purple")),
    "crimson": _value_ramp_cmap("crimson", [1, 0, 0.3]),
    "blue2": _value_ramp_cmap("blue2", [0, 0.33, 1]),
}

# The Edit Overlay dialog's list (editOverlayGUImrParams.m:265): these get (numGrays, numColors).
EDIT_OVERLAY_TWO_ARG = ("hsvDoubleCmap", "cmapExtendedHSV", "cmapHSV", "overlapCmap",
                        "redGreenCmap", "rygbCmap", "bicolorCmap", "coolCmap")
# The dialog's popup: MATLAB's ten names, then the two-argument functions (cmapHSV only when
# registered with viewSet 'colormaps').
BUILTIN_COLORMAPS = ["default", "hot", "hsv", "pink", "cool", "bone", "copper", "flag", "gray", "jet"]
TWO_ARG_COLORMAPS = [k for k in EDIT_OVERLAY_TWO_ARG if k != "cmapHSV"]


def register_colormap(name: str, func):
    """Make ``func(n) -> n x 3 array`` available as colormap ``name`` (to both call paths)."""
    COLORMAP_FUNCTIONS[name] = func


def make_colormap(name, num_colors=256, num_grays=0):
    """The colormap Edit Overlay makes: ``eval(sprintf('%s(%i,%i)',name,numGrays,numColors))``
    for the names in :data:`EDIT_OVERLAY_TWO_ARG`, ``eval(sprintf('%s(%i)',name,numColors))``
    for any other. None for an unknown name ('default' is not handled here).

    Deviation (docs/differences.md, Edit Overlay): MATLAB's list includes cmapHSV, which takes
    one argument, so MATLAB errors; here it gets numColors.
    """
    num_colors, num_grays = int(num_colors), int(num_grays)
    f = COLORMAP_FUNCTIONS.get(name) if isinstance(name, str) else None
    if f is None:
        return None
    if name in EDIT_OVERLAY_TWO_ARG and name != "cmapHSV":
        return f(num_grays, num_colors)
    return f(num_colors)


def eval_colormap(name, n: int = 256) -> np.ndarray:
    """``eval([name '(' n ')'])``, as viewSet 'overlayCmap' does with n = 256: the colormap
    function called with one argument, which a two-argument mrTools colormap takes as numGrays.

    Raises NotImplementedError for a name that is not ported, and for rygbCmap and
    bicolorCmap, whose numColors has no default (MATLAB errors as well).
    """
    f = COLORMAP_FUNCTIONS.get(name) if isinstance(name, str) else None
    if f is None:
        raise NotImplementedError(f"colormap function '{name}' not ported")
    if f is rygb_cmap or f is bicolor_cmap:
        raise NotImplementedError(f"{name}({n}): numColors has no default (MATLAB errors too)")
    return np.asarray(f(n), dtype=float)
